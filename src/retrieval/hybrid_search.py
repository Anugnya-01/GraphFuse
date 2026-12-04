"""Hybrid retrieval: vector + BM25 -> RRF -> amendment awareness -> graph expansion -> rerank.

Eight named modes are the eight experiment configurations (each switches components on or off):

    mode                             vector bm25 graph amendment rerank
    "vector"                           yes    -     -      -        -
    "bm25"                              -    yes    -      -        -
    "hybrid"                           yes   yes    -      -        -     (RRF fusion)
    "hybrid_amendment"                 yes   yes    -     yes       -
    "hybrid_graph"                     yes   yes   yes     -        -
    "hybrid_graph_amendment"           yes   yes   yes    yes       -
    "hybrid_graph_amendment_rerank"    yes   yes   yes    yes      yes    (full GraphFuse)
    "hybrid_rerank"                    yes   yes    -      -       yes    (hybrid + cross-encoder baseline)

The old name "hybrid_graph_rerank" still works: it is an alias of the full GraphFuse mode.

In the two reranked modes the final order is a rank fusion of the first-stage RRF rank and the cross-encoder
rank: 1 / (k + rrf_rank) + 1 / (k + rerank_rank). Candidates without an RRF score (graph/amendment additions)
are ranked through their cross-encoder rank only.

For ablation studies you can also pass a custom ``RetrievalConfig``.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx

from config.settings import Settings, settings as default_settings
from src.knowledge_graph.entity_extractor import EntityExtractor
from src.knowledge_graph.graph_expansion import expand_from_seeds
from src.retrieval.bm25_search import BM25Index
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_search import VectorStore
from src.schemas import Clause, RetrievalResult


@dataclass(frozen=True)
class RetrievalConfig:
    """Which components are switched on."""

    use_vector: bool = True
    use_bm25: bool = True
    use_graph: bool = False
    use_amendment: bool = False
    use_rerank: bool = False


MODE_PRESETS: dict[str, RetrievalConfig] = {
    "vector": RetrievalConfig(use_vector=True, use_bm25=False, use_graph=False, use_amendment=False, use_rerank=False),
    "bm25": RetrievalConfig(use_vector=False, use_bm25=True, use_graph=False, use_amendment=False, use_rerank=False),
    "hybrid": RetrievalConfig(use_vector=True, use_bm25=True, use_graph=False, use_amendment=False, use_rerank=False),
    "hybrid_amendment": RetrievalConfig(
        use_vector=True, use_bm25=True, use_graph=False, use_amendment=True, use_rerank=False),
    "hybrid_graph": RetrievalConfig(
        use_vector=True, use_bm25=True, use_graph=True, use_amendment=False, use_rerank=False),
    "hybrid_graph_amendment": RetrievalConfig(
        use_vector=True, use_bm25=True, use_graph=True, use_amendment=True, use_rerank=False),
    "hybrid_graph_amendment_rerank": RetrievalConfig(
        use_vector=True, use_bm25=True, use_graph=True, use_amendment=True, use_rerank=True),
    # Baseline for judging the graph and amendment components inside the full system: the same cross-encoder
    # over the same hybrid candidates, with graph expansion and amendment awareness switched off.
    "hybrid_rerank": RetrievalConfig(
        use_vector=True, use_bm25=True, use_graph=False, use_amendment=False, use_rerank=True),
}

# Names used before the named-configuration design. They keep working but are not listed as presets.
MODE_ALIASES: dict[str, str] = {"hybrid_graph_rerank": "hybrid_graph_amendment_rerank"}

DEFAULT_MODE = "hybrid_graph_amendment_rerank"   # full GraphFuse


def reciprocal_rank_fusion(rankings: dict[str, list[str]], k: int = 60) -> dict[str, float]:
    """Combine several ranked lists of clause ids.

    Each list contributes ``1 / (k + rank)`` to a clause's score (rank starts at 1),
    so clauses ranked high by *several* retrievers win, and raw scores from
    different systems never have to be compared. ``k`` damps the influence of
    the very top ranks (60 is the value from the original RRF paper).
    """
    fused: dict[str, float] = defaultdict(float)
    for ranked_ids in rankings.values():
        for rank, clause_id in enumerate(ranked_ids, start=1):
            fused[clause_id] += 1.0 / (k + rank)
    return dict(fused)


def fuse_rrf_with_rerank(
    pool_ids: list[str], rrf_ids: list[str], rerank_scores: list[float], k: int = 60,
) -> dict[str, tuple[int | None, int, float]]:
    """Combine the first-stage RRF ranking with the cross-encoder ranking (rank-based fusion).

    Args:
        pool_ids: every candidate that was scored by the cross-encoder.
        rrf_ids: the candidates that have an RRF score, best first (a subset of ``pool_ids``).
        rerank_scores: cross-encoder scores, one per entry of ``pool_ids`` (higher is better).
        k: the RRF constant (the same ``rrf_k`` as first-stage fusion).

    Returns ``clause_id -> (rrf_rank, rerank_rank, combined_score)`` with ranks starting at 1 and
    ``combined_score = 1 / (k + rrf_rank) + 1 / (k + rerank_rank)``.

    * A candidate without an RRF score (found only by graph expansion or amendment links) has
      ``rrf_rank = None`` and contributes 0 for that part, exactly as a document missing from one list
      does in ordinary RRF. It stays eligible through its cross-encoder rank.
    * Ties in the cross-encoder score are broken by position in ``pool_ids`` (hybrid candidates in RRF
      order first), so the result is deterministic.
    """
    rrf_rank = {clause_id: position for position, clause_id in enumerate(rrf_ids, start=1)}
    order = sorted(range(len(pool_ids)), key=lambda i: (-rerank_scores[i], i))
    rerank_rank = {pool_ids[i]: position for position, i in enumerate(order, start=1)}
    fusion: dict[str, tuple[int | None, int, float]] = {}
    for clause_id in pool_ids:
        first_stage = rrf_rank.get(clause_id)
        combined = 1.0 / (k + rerank_rank[clause_id])
        if first_stage is not None:
            combined += 1.0 / (k + first_stage)
        fusion[clause_id] = (first_stage, rerank_rank[clause_id], combined)
    return fusion


# ---- Query used only for cross-encoder scoring --------------------------------------------------------------
# A leading "scope" phrase of a question, e.g. "Under the <document name>, what ...": the opening word, then
# everything up to the first comma that is followed by a question word. Commas inside the document name
# ("... Rules, 2022,") are fine because the phrase may contain commas.
_SCOPE_PREFIX = re.compile(
    r"^\s*(?:under|according to|as per|pursuant to|in terms of|as provided (?:in|under)|as defined (?:in|under))\b"
    r"(?P<phrase>[^?;]{3,160}?),\s+"
    r"(?=(?:what|which|who|whom|when|where|how|why|is|are|does|do|can|must|may|shall|should)\b)",
    re.IGNORECASE,
)
# A phrase that points at a specific rule, schedule, amendment or date carries information, so it is never removed.
# ("rule 5", "rule 4A", "rule 9(4)" and "rule 123" are kept; "Rules 2022" is not, because a four-digit number is a
# year, not a rule number: after 1-3 digits and at most two letters the number must end - (?!\w) rejects "202|2".)
_KEEP_PHRASE = re.compile(
    r"\b(?:rules?\s+\d{1,3}[a-z]{0,2}(?!\w)|sub-rule|schedule|clause|item|annexure|form|part|notification|dated|g\.?s\.?r|"
    r"amend\w*|insert\w*|omit\w*|substitut\w*|replac\w*|chang\w*|modif\w*|revis\w*|updat\w*|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)


def normalise_rerank_query(query: str, min_words: int = 4) -> str:
    """Query for the cross-encoder ONLY: drop a leading "Under <document name>," framing phrase.

    Generic rules, no question-specific words:
    * the phrase is kept when it names a rule, schedule, amendment, notification or month;
    * the query is returned unchanged if it has no such leading phrase, or if fewer than ``min_words``
      words would remain;
    * otherwise the rest of the question is returned with its first letter capitalised.
    """
    match = _SCOPE_PREFIX.match(query)
    if not match or _KEEP_PHRASE.search(match.group("phrase")):
        return query
    rest = query[match.end():].strip()
    if len(rest.split()) < min_words:
        return query
    return rest[0].upper() + rest[1:]


class AmendmentResolver:
    """Links amendment clauses to the original clauses they modify.

    Link rule: an amendment clause lists the rule numbers it mentions
    (``amends_rules``). An original clause is linked when its ``rule_number``
    is in that list and, if the amendment names the documents it amends
    (manifest field ``amends_document_ids``), when it belongs to one of them.
    The links come from text patterns, so they are a strong hint, not legal fact.
    """

    def __init__(self, clauses: list[Clause]) -> None:
        self.clauses_by_id = {c.clause_id: c for c in clauses}
        self.amended_by: dict[str, list[str]] = defaultdict(list)  # original -> amendments
        self.amends: dict[str, list[str]] = defaultdict(list)      # amendment -> originals

        originals_by_rule: dict[str, list[Clause]] = defaultdict(list)
        for clause in clauses:
            if not clause.is_amendment and clause.rule_number:
                originals_by_rule[clause.rule_number].append(clause)

        for amendment in (c for c in clauses if c.is_amendment):
            for rule_number in amendment.amends_rules:
                for original in originals_by_rule.get(rule_number, []):
                    if amendment.amends_document_ids and original.doc_id not in amendment.amends_document_ids:
                        continue
                    self.amended_by[original.clause_id].append(amendment.clause_id)
                    self.amends[amendment.clause_id].append(original.clause_id)

    def related(self, clause_id: str) -> list[str]:
        """Amendments of an original clause, or originals changed by an amendment."""
        return list(self.amended_by.get(clause_id, [])) + list(self.amends.get(clause_id, []))

    def amendment_notes(self, clause_id: str, as_of_year: int | None = None) -> list[str]:
        """Human readable 'amended by ...' notes for an original clause."""
        notes = []
        for amendment_id in self.amended_by.get(clause_id, []):
            amendment = self.clauses_by_id[amendment_id]
            if as_of_year is not None and amendment.document_year and amendment.document_year > as_of_year:
                continue
            notes.append(f"Affected by amendment: {amendment.document_name}, {amendment.clause_ref}")
        return notes


@dataclass
class RetrievalOutput:
    """Everything a retrieval call produces."""

    results: list[RetrievalResult]
    mode: str
    timings: dict[str, float] = field(default_factory=dict)   # seconds per stage
    query_entities: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rerank_query: str = ""        # the question exactly as the cross-encoder saw it ("" when no reranking ran)

    @property
    def total_seconds(self) -> float:
        return sum(self.timings.values())


class HybridRetriever:
    def __init__(
        self,
        clauses: list[Clause],
        vector_store: VectorStore | None,
        bm25_index: BM25Index | None,
        graph: nx.MultiDiGraph | None = None,
        reranker: CrossEncoderReranker | None = None,
        config: Settings | None = None,
    ) -> None:
        self.clauses_by_id = {c.clause_id: c for c in clauses}
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.graph = graph
        self.reranker = reranker
        self.settings = config or default_settings
        self.amendments = AmendmentResolver(clauses)
        self._entity_extractor: EntityExtractor | None = None

    # ------------------------------------------------------------------
    def _allowed(self, clause_id: str, as_of_year: int | None) -> bool:
        """Amendment-aware filtering: hide documents newer than ``as_of_year``."""
        clause = self.clauses_by_id.get(clause_id)
        if clause is None:
            return False
        if as_of_year is None or clause.document_year is None:
            return True
        return clause.document_year <= as_of_year

    def _query_entities(self, query: str) -> list[str]:
        if self._entity_extractor is None:
            self._entity_extractor = EntityExtractor()
        return self._entity_extractor.extract_entities(query)

    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        mode: str = DEFAULT_MODE,
        top_k: int | None = None,
        as_of_year: int | None = None,
        config: RetrievalConfig | None = None,
    ) -> RetrievalOutput:
        """Run retrieval and return the ranked clauses with timing information."""
        mode = MODE_ALIASES.get(mode, mode)          # accept legacy names
        if config is None:
            if mode not in MODE_PRESETS:
                raise ValueError(f"Unknown mode '{mode}'. Choose from {list(MODE_PRESETS)}.")
            config = MODE_PRESETS[mode]
        top_k = top_k or self.settings.context_top_k
        cfg_s = self.settings
        timings: dict[str, float] = {}
        warnings: list[str] = []

        if not query.strip():
            return RetrievalOutput([], mode, timings, [], ["Empty question."])
        if config.use_vector and self.vector_store is None:
            raise ValueError("Vector retrieval requested but no vector store is configured.")
        if config.use_bm25 and self.bm25_index is None:
            raise ValueError("BM25 retrieval requested but no BM25 index is configured.")
        if config.use_graph and self.graph is None:
            raise ValueError("Graph expansion requested but no knowledge graph is loaded.")
        if config.use_rerank and self.reranker is None:
            raise ValueError("Reranking requested but no reranker is configured.")

        # 1. First-stage retrieval ------------------------------------------------
        rankings: dict[str, list[str]] = {}
        component_scores: dict[str, dict[str, float]] = defaultdict(dict)
        sources: dict[str, list[str]] = defaultdict(list)

        for name, enabled, searcher in (
            ("vector", config.use_vector, self.vector_store),
            ("bm25", config.use_bm25, self.bm25_index),
        ):
            if not enabled:
                continue
            started = time.perf_counter()
            hits = searcher.search(query, cfg_s.candidate_k)  # type: ignore[union-attr]
            timings[name] = time.perf_counter() - started
            hits = [h for h in hits if self._allowed(h.clause_id, as_of_year)]
            rankings[name] = [h.clause_id for h in hits]
            for hit in hits:
                component_scores[hit.clause_id][name] = hit.score
                sources[hit.clause_id].append(name)

        # 2. Fusion ----------------------------------------------------------------
        started = time.perf_counter()
        fused = reciprocal_rank_fusion(rankings, k=cfg_s.rrf_k)
        timings["fusion"] = time.perf_counter() - started
        ordered_ids = sorted(fused, key=fused.get, reverse=True)  # type: ignore[arg-type]
        max_fused = fused[ordered_ids[0]] if ordered_ids else 1.0

        # 3. Amendment links + graph expansion ---------------------------------------
        extra_notes: dict[str, list[str]] = defaultdict(list)
        graph_scores: dict[str, float] = {}        # normalised to 0-1 per query before they are used for ranking
        raw_graph_scores: dict[str, float] = {}    # as returned by graph expansion (kept for diagnostics)
        amendment_flags: set[str] = set()
        query_entities: list[str] = []
        seeds = ordered_ids[: cfg_s.graph_seed_k]

        if config.use_amendment and seeds:
            started = time.perf_counter()
            added = 0
            for seed_id in seeds:
                for related_id in self.amendments.related(seed_id):
                    if not self._allowed(related_id, as_of_year) or related_id in amendment_flags:
                        continue
                    if related_id not in seeds and added >= cfg_s.graph_max_added:
                        continue
                    amendment_flags.add(related_id)
                    added += related_id not in fused
                    seed_ref = self.clauses_by_id[seed_id].clause_ref
                    extra_notes[related_id].append(f"Linked by amendment to {seed_ref}")
            timings["amendment"] = time.perf_counter() - started

        if config.use_graph and seeds:
            started = time.perf_counter()
            query_entities = self._query_entities(query)
            seed_scores = {cid: fused[cid] / max_fused for cid in seeds}
            candidates = expand_from_seeds(
                self.graph, seed_scores, query_entities,  # type: ignore[arg-type]
                max_hops=cfg_s.graph_max_hops, max_candidates=cfg_s.graph_max_added * 2,
                hub_fraction=cfg_s.graph_hub_fraction,
            )
            kept = 0
            for candidate in candidates:
                if not self._allowed(candidate.clause_id, as_of_year):
                    continue
                if candidate.clause_id not in fused and kept >= cfg_s.graph_max_added:
                    continue
                kept += candidate.clause_id not in fused
                graph_scores[candidate.clause_id] = candidate.score
                extra_notes[candidate.clause_id].extend(candidate.reasons)
            # Expansion scores add up over every seed and path, so they can be far above 1 (e.g. 10.0), while the
            # fused RRF score is scaled to 0-1. Divide by the best graph score of THIS query (over the candidates
            # actually kept) so the graph signal is on the same 0-1 scale before it enters the final blend.
            raw_graph_scores = dict(graph_scores)
            top_graph_score = max(graph_scores.values(), default=0.0)
            if top_graph_score > 0:
                graph_scores = {cid: score / top_graph_score for cid, score in graph_scores.items()}
            timings["graph"] = time.perf_counter() - started

        # 4. Build the candidate pool -------------------------------------------------
        pool_ids = list(ordered_ids)
        for clause_id in list(graph_scores) + sorted(amendment_flags):
            if clause_id not in pool_ids:
                pool_ids.append(clause_id)
        for clause_id in graph_scores:
            sources[clause_id].append("graph")
        for clause_id in amendment_flags:
            sources[clause_id].append("amendment")

        # 5. Final ordering --------------------------------------------------------------
        rerank_query = ""
        if config.use_rerank and pool_ids:
            started = time.perf_counter()
            pool_clauses = [self.clauses_by_id[cid] for cid in pool_ids]
            # Only the cross-encoder may see a normalised question; every other stage above and below used,
            # and keeps using, the original `query`.
            rerank_query = normalise_rerank_query(query) if cfg_s.rerank_query_normalisation else query
            rerank_scores = [float(s) for s in self.reranker.score(rerank_query, pool_clauses)]  # type: ignore[union-attr]
            timings["rerank"] = time.perf_counter() - started
            # Rank-based fusion: the first-stage (RRF) rank and the cross-encoder rank are combined as
            # 1 / (k + rrf_rank) + 1 / (k + rerank_rank), so a clause the cross-encoder dislikes but hybrid
            # retrieval ranks very high is not thrown away. The raw cross-encoder score stays in "rerank".
            fusion = fuse_rrf_with_rerank(pool_ids, ordered_ids, rerank_scores, k=cfg_s.rrf_k)
            final_scores = {clause_id: fusion[clause_id][2] for clause_id in pool_ids}
            for clause_id, value in zip(pool_ids, rerank_scores):
                first_stage_rank, rerank_rank, _ = fusion[clause_id]
                component_scores[clause_id]["rerank"] = value                       # raw cross-encoder score
                component_scores[clause_id]["rerank_rank"] = float(rerank_rank)
                if first_stage_rank is not None:
                    component_scores[clause_id]["rrf_rank"] = float(first_stage_rank)
        else:
            # Conservative scoring used when no cross-encoder is switched on.
            #  * A clause that hybrid retrieval already found keeps exactly its normalised RRF score, so the hybrid
            #    order is never disturbed by graph or amendment signals.
            #  * A clause found ONLY by graph expansion or amendment links is scored below the weakest hybrid
            #    clause: weakest_hybrid_score * (0.5 * graph_score + 0.5 * amendment_flag). The factor is at most
            #    1.0, so an addition can at best tie the weakest hybrid clause, and the stable sort below keeps
            #    hybrid clauses first on a tie (they come first in pool_ids).
            # If there is no hybrid pool at all (cannot happen with seeds, kept only as a safe fallback) the
            # additions are simply scaled by 1.0.
            weakest_hybrid = fused[ordered_ids[-1]] / max_fused if ordered_ids else 1.0
            final_scores = {}
            for clause_id in pool_ids:
                if clause_id in fused:
                    final_scores[clause_id] = fused[clause_id] / max_fused
                else:
                    boost = 0.5 * graph_scores.get(clause_id, 0.0) + (0.5 if clause_id in amendment_flags else 0.0)
                    final_scores[clause_id] = weakest_hybrid * boost
        for clause_id, value in graph_scores.items():
            component_scores[clause_id]["graph"] = value                       # normalised 0-1 (used in ranking)
            component_scores[clause_id]["graph_raw"] = raw_graph_scores[clause_id]   # un-normalised, diagnostics only
        for clause_id in pool_ids:
            if clause_id in fused:
                component_scores[clause_id]["rrf"] = fused[clause_id]

        final_ids = sorted(pool_ids, key=lambda cid: final_scores[cid], reverse=True)[:top_k]

        # 6. Package results (+ "affected by amendment" notes) ----------------------------
        results: list[RetrievalResult] = []
        for rank, clause_id in enumerate(final_ids, start=1):
            notes = list(dict.fromkeys(extra_notes.get(clause_id, [])))
            if config.use_amendment:
                notes += [n for n in self.amendments.amendment_notes(clause_id, as_of_year)
                          if n not in notes]
            results.append(RetrievalResult(
                clause=self.clauses_by_id[clause_id], score=final_scores[clause_id], rank=rank,
                sources=list(dict.fromkeys(sources[clause_id])),
                component_scores=dict(component_scores[clause_id]), notes=notes,
            ))
        if not results:
            warnings.append("No clauses were retrieved for this question.")
        return RetrievalOutput(results, mode, timings, query_entities, warnings, rerank_query=rerank_query)