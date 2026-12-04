"""Diagnostic (read-only): why does graph expansion hurt retrieval, and which scoring is better?

This script does NOT change any project file, the index or the graph. It uses the real GraphFuse retriever
objects (vector store, BM25, amendment resolver, knowledge graph, cross-encoder) and:

  1. Re-computes the first-stage results, amendment links and graph expansion for every verified question.
  2. Traces every graph candidate path by path (seed, edge types, hops, contribution) and checks that the
     traced scores add up to the real ``expand_from_seeds`` scores.
  3. Re-implements the CURRENT final-score blend and checks it reproduces ``retriever.retrieve`` exactly.
  4. Scores a fixed list of alternative blends on all verified questions (the list is fixed in the code,
     it is not tuned to any single question).
  5. Adds rerank baselines: Hybrid + Rerank WITHOUT graph/amendment, and with each signal added to the pool.
  6. Reports Recall@5, MRR, nDCG@5, latency, paired differences with bootstrap confidence intervals.

Usage:
    python scripts/diagnose_graph_scoring.py                  # everything (reranker runs: slow on CPU)
    python scripts/diagnose_graph_scoring.py --no-rerank      # fast first look, no cross-encoder
    python scripts/diagnose_graph_scoring.py --focus Q002     # which question to print in detail
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config.settings import settings  # noqa: E402
from src.evaluation import metrics  # noqa: E402
from src.evaluation.experiment_runner import NoVerifiedQuestionsError, load_evaluation_questions  # noqa: E402
from src.knowledge_graph import graph_expansion as ge  # noqa: E402
from src.knowledge_graph.graph_builder import (  # noqa: E402
    CLAUSE, ENTITY, build_knowledge_graph, clause_node, entity_node, graph_stats, load_graph,
)
from src.pipeline import create_retriever, load_clauses  # noqa: E402
from src.retrieval.hybrid_search import RetrievalConfig, reciprocal_rank_fusion  # noqa: E402


# =====================================================================================================
# 0. Input verification and read-only guarantee
# =====================================================================================================
def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_inputs() -> dict:
    """Fingerprint of every input file (hash) and of the vector DB folder (file count and total bytes)."""
    snap: dict = {}
    for name, path in (("clauses", settings.clauses_path), ("graph", settings.graph_path),
                       ("evaluation questions", settings.evaluation_questions_path)):
        snap[name] = _sha(path) if path.is_file() else None
    db = settings.vector_db_dir
    files = [f for f in db.rglob("*") if f.is_file()] if db.is_dir() else []
    snap["vector_db"] = (len(files), sum(f.stat().st_size for f in files))
    return snap


def _norm(value):
    """JSON round-trip so a graph read from the JSON file and one built in memory compare fairly."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def compare_graphs(a, b) -> dict:
    """Compare two NetworkX graphs completely: every node id + all node attributes, every edge
    (source, target, key) + all edge attributes, and the graph-level meta values."""
    nodes_a = {n: _norm(d) for n, d in a.nodes(data=True)}
    nodes_b = {n: _norm(d) for n, d in b.nodes(data=True)}
    edges_a = {(u, v, k): _norm(d) for u, v, k, d in a.edges(keys=True, data=True)}
    edges_b = {(u, v, k): _norm(d) for u, v, k, d in b.edges(keys=True, data=True)}

    def attr_diff(x: dict, y: dict) -> dict:
        return {key: (x.get(key, "<absent>"), y.get(key, "<absent>"))
                for key in sorted(set(x) | set(y)) if x.get(key, "<absent>") != y.get(key, "<absent>")}

    return {
        "nodes": (len(nodes_a), len(nodes_b)), "edges": (len(edges_a), len(edges_b)),
        "nodes_only_in_a": sorted(set(nodes_a) - set(nodes_b)),
        "nodes_only_in_b": sorted(set(nodes_b) - set(nodes_a)),
        "node_attribute_diffs": [(n, attr_diff(nodes_a[n], nodes_b[n])) for n in sorted(set(nodes_a) & set(nodes_b))
                                 if nodes_a[n] != nodes_b[n]],
        "edges_only_in_a": sorted(set(edges_a) - set(edges_b)),
        "edges_only_in_b": sorted(set(edges_b) - set(edges_a)),
        "edge_attribute_diffs": [(e, attr_diff(edges_a[e], edges_b[e])) for e in sorted(set(edges_a) & set(edges_b))
                                 if edges_a[e] != edges_b[e]],
        "meta_diff": attr_diff(_norm(dict(a.graph)), _norm(dict(b.graph))),
    }


def report_graph_comparison(title: str, name_a: str, name_b: str, diff: dict, examples: int = 5) -> bool:
    """Print a PASS/FAIL verdict and the first few differences. Returns True on PASS."""
    problems = {key: diff[key] for key in ("nodes_only_in_a", "nodes_only_in_b", "node_attribute_diffs",
                                           "edges_only_in_a", "edges_only_in_b", "edge_attribute_diffs",
                                           "meta_diff") if diff[key]}
    passed = not problems
    print(f"  [{'PASS' if passed else 'FAIL'}] {title}")
    print(f"         compared {diff['nodes'][0]} vs {diff['nodes'][1]} nodes (ids + all attributes), "
          f"{diff['edges'][0]} vs {diff['edges'][1]} edges (source, target, key + all attributes), graph meta")
    labels = {"nodes_only_in_a": f"nodes only in {name_a}", "nodes_only_in_b": f"nodes only in {name_b}",
              "node_attribute_diffs": "nodes with different attributes",
              "edges_only_in_a": f"edges only in {name_a}", "edges_only_in_b": f"edges only in {name_b}",
              "edge_attribute_diffs": "edges with different attributes", "meta_diff": "different graph meta values"}
    for key, items in problems.items():
        size = len(items)
        print(f"         - {labels[key]}: {size}")
        shown = list(items.items())[:examples] if isinstance(items, dict) else items[:examples]
        for item in shown:
            print(f"             {item}")
        if size > examples:
            print(f"             ... and {size - examples} more")
    return passed


# Largest allowed ABSOLUTE difference between a cross-encoder score I cached (from one big batch) and the score the
# real retriever computes for the same clause in its own batch. Cross-encoder scores are logits of order 1-10; batching
# and padding only cause float32 rounding noise (about 1e-6), so 1e-4 is generous but still far below any real change.
RERANK_SCORE_TOLERANCE = 1e-4


def compare_with_real(real_results: list, my_ids: list[str], my_rerank: dict[str, float] | None = None,
                      tol: float = RERANK_SCORE_TOLERANCE) -> dict:
    """Compare my full ranked pool with the one returned by the real retriever (called with a huge top_k).

    A comparison passes only if ALL of these hold: same pool, same ranking (differences allowed only between
    clauses whose scores are within ``tol``), and - for reranked modes - every cached score within ``tol`` of the
    real score. The ranking and the scores are judged separately; a matching order never excuses a score difference.
    """
    real_ids = [r.clause.clause_id for r in real_results]
    out = {"pool_ok": set(real_ids) == set(my_ids) and len(real_ids) == len(my_ids), "rank_ok": False,
           "score_ok": True, "max_score_diff": None, "non_finite_count": 0, "note": ""}
    if not out["pool_ok"]:
        out["score_ok"] = my_rerank is None            # scores are not comparable when the pools differ
        out["note"] = (f"pool differs: real {len(real_ids)} clauses, mine {len(my_ids)}; "
                       f"only in real {len(set(real_ids) - set(my_ids))}, only in mine {len(set(my_ids) - set(real_ids))}")
        return out
    notes = []
    if my_rerank is not None:
        diffs = [abs(r.score - my_rerank[r.clause.clause_id]) for r in real_results]
        # Every difference is checked individually. max() is NOT used to detect NaN, because max() can skip a NaN
        # depending on where it sits in the list (max([1.0, nan]) == 1.0). A NaN or infinite difference means a
        # score is missing or broken, and it fails the comparison wherever it appears.
        non_finite = [d for d in diffs if not math.isfinite(d)]
        over_tolerance = [d for d in diffs if math.isfinite(d) and d > tol]
        out["non_finite_count"] = len(non_finite)
        out["max_score_diff"] = float("nan") if non_finite else max(diffs, default=0.0)
        out["score_ok"] = not non_finite and not over_tolerance
        if non_finite:
            notes.append(f"{len(non_finite)} rerank score difference(s) are NaN or infinite (always a FAIL)")
        if over_tolerance:
            notes.append(f"max rerank score difference {max(over_tolerance):.3e} exceeds tolerance {tol:.0e} "
                         f"({len(over_tolerance)} clause(s))")
    if real_ids == my_ids:
        out["rank_ok"] = True
    else:
        real_score = {r.clause.clause_id: r.score for r in real_results}
        swapped = [(a, b) for a, b in zip(real_ids, my_ids) if a != b]
        if my_rerank is not None and all(abs(real_score[a] - real_score[b]) <= tol for a, b in swapped):
            out["rank_ok"] = True
            notes.append(f"order differs only between near-tied scores (<= {tol:.0e})")
        else:
            notes.append(f"ranking order differs at {len(swapped)} position(s)")
    out["note"] = "; ".join(notes)
    return out


def verify_inputs(retriever, clauses: list, strict_freshness: bool = False) -> bool:
    """Print where every input comes from and fail if the retriever is not using the saved graph."""
    ok = True
    print("\nINPUT CHECK - what this run is using")
    for name, path in (("clauses", settings.clauses_path), ("knowledge graph", settings.graph_path),
                       ("evaluation questions", settings.evaluation_questions_path),
                       ("vector DB folder", settings.vector_db_dir)):
        exists = path.exists()
        ok &= exists
        print(f"  {name:22s} {path}  [{'found' if exists else 'MISSING'}]")

    # --- the graph the retriever really holds must be the saved graph file, element by element --------
    saved = load_graph(settings.graph_path)
    live = retriever.graph
    stats = graph_stats(saved)
    print(f"  saved graph file : {stats['nodes']} nodes, {stats['edges']} edges, node types {stats['node_types']}")
    print(f"  edge types       : {stats['edge_types']}")
    print(f"  unresolved amendment targets: {stats['unresolved_amendment_targets']}")
    same = report_graph_comparison("retriever's graph == saved graph file (complete comparison)",
                                   "saved file", "retriever", compare_graphs(saved, live))
    ok &= same

    clause_ids = {c.clause_id for c in clauses}
    graph_clause_ids = {d["clause_id"] for _, d in saved.nodes(data=True) if d.get("node_type") == CLAUSE}
    exact = clause_ids == graph_clause_ids
    print(f"  clause nodes match clauses.json exactly ({len(graph_clause_ids)} vs {len(clause_ids)}): "
          f"{'YES' if exact else 'NO  <-- ERROR (missing ' + str(len(clause_ids - graph_clause_ids)) + ', extra ' + str(len(graph_clause_ids - clause_ids)) + ')'}")
    ok &= exact

    # --- is the saved graph exactly what the current code builds from these clauses? (in memory only) --
    try:
        fresh = build_knowledge_graph(clauses)
        fresh_ok = report_graph_comparison("saved graph file == fresh in-memory build from clauses.json "
                                           "(complete comparison)", "saved file", "fresh build",
                                           compare_graphs(saved, fresh))
        if not fresh_ok:
            print("         The saved file differs from what the current code would build. It may be older than the "
                  "code, or the build script may use other settings. Nothing was rebuilt or overwritten.")
            if strict_freshness:
                ok = False
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        print(f"  [FAIL] could not rebuild the graph in memory for comparison: {exc}")
        if strict_freshness:
            ok = False

    # --- entity hubs: which entities are excluded by graph_hub_fraction? ------------------------------
    total = len(clause_ids)
    mentions: dict[str, int] = defaultdict(int)
    for _, target, key in saved.edges(keys=True):
        if key == "MENTIONS":
            mentions[target] += 1
    print(f"  entity share of clauses (hub cut-off = {retriever.settings.graph_hub_fraction:.0%}):")
    for node, count in sorted(mentions.items(), key=lambda p: p[1], reverse=True):
        share = count / total
        verdict = "HUB (ignored)" if share > retriever.settings.graph_hub_fraction else "used"
        print(f"      {saved.nodes[node].get('label', node):28s} {count:3d} clauses = {share:5.1%}  {verdict}")

    # --- real models / real index? ---------------------------------------------------------------------
    vs, rr = retriever.vector_store, retriever.reranker
    print(f"  vector store     : {type(vs).__module__}.{type(vs).__name__}   embedding model: {settings.embedding_model_name}")
    print(f"  reranker         : {type(rr).__module__}.{type(rr).__name__}   model: {settings.reranker_model_name}")
    if "fake" in (type(vs).__module__ + type(rr).__module__).lower():
        print("  [ERROR] a fake/test component is in use")
        ok = False
    count = None
    for attr in ("collection", "_collection"):
        col = getattr(vs, attr, None)
        if col is not None and hasattr(col, "count"):
            try:
                count = col.count()
            except Exception:  # noqa: BLE001
                pass
            break
    if count is None:
        print("  ChromaDB count   : could not be read by this script (earlier ingestion reported 172)")
    else:
        flag = "OK" if count == len(clauses) else "<-- differs from clauses.json"
        print(f"  ChromaDB count   : {count} indexed clauses vs {len(clauses)} in clauses.json  {flag}")
    return ok


# =====================================================================================================
# 1. Path tracing (mirrors graph_expansion.expand_from_seeds, but remembers every path)
# =====================================================================================================
@dataclass
class PathHit:
    clause_id: str
    start_label: str
    start_kind: str            # "seed" or "query_entity"
    hops: int
    chain: tuple[str, ...]     # edge types walked, e.g. ("MENTIONS", "MENTIONS")
    via: tuple[str, ...]       # labels of the intermediate nodes (not the start, not the end)
    contribution: float


def _label(graph, node: str) -> str:
    return str(graph.nodes[node].get("label", node))


def trace_expansion(graph, seed_scores: dict[str, float], query_entities: list[str],
                    max_hops: int, hub_fraction: float) -> list[PathHit]:
    total = sum(1 for _, d in graph.nodes(data=True) if d.get("node_type") == CLAUSE)
    starts: list[tuple[str, float, str]] = []
    for cid, score in seed_scores.items():
        node = clause_node(cid)
        if node in graph:
            starts.append((node, score, "seed"))
    for name in query_entities or []:
        node = entity_node(name)
        if node in graph:
            spec = ge._entity_specificity(graph, node, total, hub_fraction)
            if spec > 0:
                starts.append((node, ge.QUERY_ENTITY_SEED_SCORE * spec, "query_entity"))

    hits: list[PathHit] = []
    for start, start_score, kind in starts:
        frontier = {start: [(start_score, (), ())]}
        visited = {start}
        for hop in range(1, max_hops + 1):
            nxt: dict[str, list] = defaultdict(list)
            for node, paths in frontier.items():
                for neighbor, edge_type in ge._neighbors(graph, node):
                    if neighbor in visited:
                        continue
                    weight = ge.EDGE_WEIGHTS[edge_type]
                    if graph.nodes[neighbor].get("node_type") == ENTITY:
                        weight *= ge._entity_specificity(graph, neighbor, total, hub_fraction)
                    if weight <= 0:
                        continue
                    for contrib, chain, via in paths:
                        new_via = via + ((_label(graph, node),) if hop > 1 else ())
                        nxt[neighbor].append((contrib * weight, chain + (edge_type,), new_via))
            visited.update(nxt)
            for node, paths in nxt.items():
                data = graph.nodes[node]
                if data.get("node_type") == CLAUSE:
                    for contrib, chain, via in paths:
                        hits.append(PathHit(data["clause_id"], _label(graph, start), kind, hop,
                                            chain, via, contrib))
            frontier = nxt
    return hits


# =====================================================================================================
# 2. Per-question context (everything the final blend needs)
# =====================================================================================================
@dataclass
class QueryContext:
    qid: str
    qtype: str
    question: str
    gold: list
    relevant: set
    ordered_ids: list
    fused: dict
    max_fused: float
    seeds: list
    amend_flags: list
    graph_raw: dict
    graph_norm: dict
    query_entities: list
    expansion_ids: list              # what expand_from_seeds really returned (before the keep-filter)
    hits: list                       # PathHit list
    timings: dict
    rerank: dict = field(default_factory=dict)
    rerank_per_pair: float = 0.0
    trace_mismatches: int = 0
    trace_mismatch_details: list = field(default_factory=list)   # (clause_id, real score, traced score)


def build_context(retriever, entry: dict, clauses: list, cfg) -> QueryContext:
    query, gold = entry["question"], entry["gold_evidence"]
    relevant = metrics.relevant_clause_ids(clauses, gold)
    timings: dict[str, float] = {}

    # first stage + fusion (same calls as HybridRetriever.retrieve, as_of_year=None)
    started = time.perf_counter()
    rankings: dict[str, list[str]] = {}
    for name, searcher in (("vector", retriever.vector_store), ("bm25", retriever.bm25_index)):
        hits = [h for h in searcher.search(query, cfg.candidate_k) if retriever._allowed(h.clause_id, None)]
        rankings[name] = [h.clause_id for h in hits]
    fused = reciprocal_rank_fusion(rankings, k=cfg.rrf_k)
    timings["first_stage"] = time.perf_counter() - started
    ordered = sorted(fused, key=fused.get, reverse=True)
    max_fused = fused[ordered[0]] if ordered else 1.0
    seeds = ordered[: cfg.graph_seed_k]

    # amendment links
    started = time.perf_counter()
    flags: list[str] = []
    flag_set: set[str] = set()
    added = 0
    for seed_id in seeds:
        for related_id in retriever.amendments.related(seed_id):
            if not retriever._allowed(related_id, None) or related_id in flag_set:
                continue
            if related_id not in seeds and added >= cfg.graph_max_added:
                continue
            flag_set.add(related_id)
            flags.append(related_id)
            added += related_id not in fused
    timings["amendment"] = time.perf_counter() - started

    # graph expansion (the real function)
    started = time.perf_counter()
    query_entities = retriever._query_entities(query)
    seed_scores = {cid: fused[cid] / max_fused for cid in seeds}
    candidates = ge.expand_from_seeds(
        retriever.graph, seed_scores, query_entities, max_hops=cfg.graph_max_hops,
        max_candidates=cfg.graph_max_added * 2, hub_fraction=cfg.graph_hub_fraction)
    graph_raw: dict[str, float] = {}
    kept = 0
    for cand in candidates:
        if not retriever._allowed(cand.clause_id, None):
            continue
        if cand.clause_id not in fused and kept >= cfg.graph_max_added:
            continue
        kept += cand.clause_id not in fused
        graph_raw[cand.clause_id] = cand.score
    top = max(graph_raw.values(), default=0.0)
    graph_norm = {c: s / top for c, s in graph_raw.items()} if top > 0 else dict(graph_raw)
    timings["graph"] = time.perf_counter() - started

    # path trace + consistency check against the real expansion scores
    hits = trace_expansion(retriever.graph, seed_scores, query_entities, cfg.graph_max_hops,
                           cfg.graph_hub_fraction)
    traced: dict[str, float] = defaultdict(float)
    for h in hits:
        traced[h.clause_id] += h.contribution
    mismatch_details = [(c.clause_id, c.score, traced.get(c.clause_id, 0.0)) for c in candidates
                        if abs(traced.get(c.clause_id, 0.0) - c.score) > 1e-9]
    mismatches = len(mismatch_details)

    return QueryContext(
        qid=entry["id"], qtype=entry.get("question_type", ""), question=query, gold=gold,
        relevant=relevant, ordered_ids=ordered, fused=fused, max_fused=max_fused, seeds=seeds,
        amend_flags=flags, graph_raw=graph_raw, graph_norm=graph_norm, query_entities=query_entities,
        expansion_ids=[c.clause_id for c in candidates], hits=hits, timings=timings,
        trace_mismatches=mismatches, trace_mismatch_details=mismatch_details)


# =====================================================================================================
# 3. Scoring variants (fixed in advance; NOT tuned on any single question)
# =====================================================================================================
@dataclass(frozen=True)
class Variant:
    name: str
    use_graph: bool = False
    use_amend: bool = False
    method: str = "blend"          # "blend" | "inject" | "rerank"
    w_graph: float = 0.0
    w_amend: float = 0.0
    graph_scale: str = "max"       # "max": divide by best candidate of the query (current); "abs": min(raw, 1)
    inject_n: int = 2
    description: str = ""


def build_variants(include_rerank: bool) -> list[Variant]:
    v = [
        Variant("hybrid", description="Baseline: RRF only (exp3)"),
        Variant("cur_amend", use_amend=True, w_amend=0.5, description="CURRENT exp4: rrf + 0.5*amend"),
        Variant("cur_graph", use_graph=True, w_graph=0.5, description="CURRENT exp5: rrf + 0.5*graph(max-norm)"),
        Variant("cur_graph_amend", use_graph=True, use_amend=True, w_graph=0.5, w_amend=0.5,
                description="CURRENT exp6: rrf + 0.5*graph + 0.5*amend"),
    ]
    for w in (0.05, 0.10):
        tag = f"w{int(round(w * 100)):02d}"
        v += [
            Variant(f"amend_{tag}", use_amend=True, w_amend=w, description=f"rrf + {w}*amend"),
            Variant(f"graph_max_{tag}", use_graph=True, w_graph=w, description=f"rrf + {w}*graph(max-norm)"),
            Variant(f"graph_abs_{tag}", use_graph=True, w_graph=w, graph_scale="abs",
                    description=f"rrf + {w}*min(raw graph,1)  (no per-query max-normalisation)"),
            Variant(f"graph_abs_amend_{tag}", use_graph=True, use_amend=True, w_graph=w, w_amend=w,
                    graph_scale="abs", description=f"rrf + {w}*min(raw,1) + {w}*amend"),
        ]
    v += [
        Variant("inject_graph", use_graph=True, method="inject",
                description="Keep hybrid ranks 1-3; the 2 best graph candidates fill ranks 4-5"),
        Variant("inject_graph_amend", use_graph=True, use_amend=True, method="inject",
                description="Keep hybrid ranks 1-3; the 2 best graph/amendment candidates fill ranks 4-5"),
    ]
    if include_rerank:
        v += [
            Variant("rerank_base", method="rerank", description="Hybrid + Rerank (no graph, no amendment)"),
            Variant("rerank_amend", use_amend=True, method="rerank", description="Hybrid + Amendment + Rerank"),
            Variant("rerank_graph", use_graph=True, method="rerank", description="Hybrid + Graph + Rerank"),
            Variant("rerank_full", use_graph=True, use_amend=True, method="rerank",
                    description="Full GraphFuse (exp7)"),
        ]
    return v


def pool_ids(ctx: QueryContext, v: Variant) -> list[str]:
    pool = list(ctx.ordered_ids)
    extras = (list(ctx.graph_norm) if v.use_graph else []) + (sorted(ctx.amend_flags) if v.use_amend else [])
    for cid in extras:
        if cid not in pool:
            pool.append(cid)
    return pool


def rank_variant(ctx: QueryContext, v: Variant, top_k: int, k: int) -> list[str]:
    pool = pool_ids(ctx, v)
    if v.method == "rerank":
        return sorted(pool, key=lambda cid: ctx.rerank[cid], reverse=True)[:top_k]
    if v.method == "inject":
        extras: dict[str, float] = {}
        if v.use_graph:
            for cid, g in ctx.graph_norm.items():
                extras[cid] = extras.get(cid, 0.0) + g
        if v.use_amend:
            for cid in ctx.amend_flags:
                extras[cid] = extras.get(cid, 0.0) + 1.0
        base = list(ctx.ordered_ids)
        in_top = set(base[:k])
        chosen = [cid for cid, _ in sorted(extras.items(), key=lambda p: p[1], reverse=True)
                  if cid not in in_top][: v.inject_n]
        final = base[: max(k - len(chosen), 0)]
        final += [c for c in chosen if c not in final]
        final += [c for c in base if c not in final]
        return final[:top_k]
    # blend
    amend = set(ctx.amend_flags)
    scores = {}
    for cid in pool:
        g = 0.0
        if v.use_graph and cid in ctx.graph_norm:
            g = ctx.graph_norm[cid] if v.graph_scale == "max" else min(ctx.graph_raw[cid], 1.0)
        scores[cid] = (ctx.fused.get(cid, 0.0) / ctx.max_fused + v.w_graph * g
                       + (v.w_amend if (v.use_amend and cid in amend) else 0.0))
    return sorted(pool, key=lambda cid: scores[cid], reverse=True)[:top_k]


def estimated_latency(ctx: QueryContext, v: Variant) -> float:
    t = ctx.timings["first_stage"]
    if v.use_amend:
        t += ctx.timings["amendment"]
    if v.use_graph:
        t += ctx.timings["graph"]
    if v.method == "rerank":
        t += ctx.rerank_per_pair * len(pool_ids(ctx, v))
    return t


# =====================================================================================================
# 4. Statistics helpers
# =====================================================================================================
def first_rank(ids: list[str], relevant: set) -> int | None:
    for i, cid in enumerate(ids, start=1):
        if cid in relevant:
            return i
    return None


def paired_row(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str, rng) -> dict:
    row: dict = {"A": name_a, "B": name_b}
    for col in ("recall_at_5", "mrr", "ndcg_at_5"):
        d = a[col].to_numpy(float) - b[col].to_numpy(float)
        idx = rng.integers(0, len(d), size=(2000, len(d)))
        boots = d[idx].mean(axis=1)
        row[f"{col}_diff"] = float(d.mean())
        row[f"{col}_ci_low"], row[f"{col}_ci_high"] = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    d = a["ndcg_at_5"].to_numpy(float) - b["ndcg_at_5"].to_numpy(float)
    row["ndcg_A_better"], row["ndcg_A_worse"], row["ndcg_tied"] = (
        int((d > 1e-12).sum()), int((d < -1e-12).sum()), int((np.abs(d) <= 1e-12).sum()))
    low, high = row["ndcg_at_5_ci_low"], row["ndcg_at_5_ci_high"]
    row["verdict_ndcg"] = ("A better (CI above 0)" if low > 0 else "A worse (CI below 0)" if high < 0
                           else "no clear difference (CI includes 0)")
    return row


def chain_category(chain: tuple[str, ...]) -> str:
    return "shared-entity" if "MENTIONS" in chain else "structural"


# =====================================================================================================
# 5. Reports
# =====================================================================================================
def print_focus(ctx: QueryContext, retriever, clauses_by_id: dict, top_k: int, k: int) -> None:
    ref = lambda cid: clauses_by_id[cid].clause_ref  # noqa: E731
    print("\n" + "=" * 100)
    print(f"FOCUS {ctx.qid}: {ctx.question}")
    print(f"gold clauses: {sorted(ref(c) for c in ctx.relevant)}")
    print(f"query entities: {ctx.query_entities}")
    print("-" * 100)
    print("Hybrid ranking (first 8) -> normalised RRF:")
    for rank, cid in enumerate(ctx.ordered_ids[:8], 1):
        flag = "  <== GOLD" if cid in ctx.relevant else ""
        seed = " [seed]" if cid in ctx.seeds else ""
        print(f"  {rank:2d}. {ref(cid):28s} rrf_norm={ctx.fused[cid] / ctx.max_fused:.3f}{seed}{flag}")
    cur = next(v for v in build_variants(False) if v.name == "cur_graph_amend")
    cur_rank = rank_variant(ctx, cur, 50, k)
    print("-" * 100)
    print("Graph candidates (kept) and where the CURRENT blend (exp6 style) puts them:")
    by_clause: dict[str, list[PathHit]] = defaultdict(list)
    for h in ctx.hits:
        by_clause[h.clause_id].append(h)
    ranked_graph = sorted(ctx.graph_raw, key=ctx.graph_raw.get, reverse=True)
    shown = ranked_graph[:10] + [c for c in ranked_graph[10:] if c in ctx.relevant]   # always show gold ones
    if len(ranked_graph) > len(shown):
        print(f"  (showing {len(shown)} of {len(ranked_graph)} kept graph candidates; all are in graph_traces.json)")
    for cid in shown:
        flag = " <== GOLD" if cid in ctx.relevant else ""
        pos = cur_rank.index(cid) + 1 if cid in cur_rank else None
        hyb = ctx.ordered_ids.index(cid) + 1 if cid in ctx.ordered_ids else None
        print(f"  {ref(cid):28s} raw={ctx.graph_raw[cid]:.3f} norm={ctx.graph_norm[cid]:.3f} "
              f"hybrid_rank={hyb} current_rank={pos}{flag}")
        paths = sorted(by_clause[cid], key=lambda h: h.contribution, reverse=True)
        n_paths = len(paths)
        for h in paths[:3]:
            via = f" via {' > '.join(h.via)}" if h.via else ""
            print(f"        +{h.contribution:.3f}  from {h.start_label} ({h.start_kind}), hops={h.hops}, "
                  f"{' > '.join(h.chain)}{via}")
        if n_paths > 3:
            print(f"        ... {n_paths - 3} more path(s); total from {len({h.start_label for h in paths})} start node(s)")
    print("-" * 100)
    for name in ("hybrid", "cur_graph", "cur_graph_amend", "graph_abs_w10", "inject_graph_amend"):
        v = next((x for x in build_variants(False) if x.name == name), None)
        if v:
            ids = rank_variant(ctx, v, 50, k)
            print(f"  first gold rank under {name:20s}: {first_rank(ids, ctx.relevant)}")
    print("=" * 100)


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose graph/amendment scoring (read-only).")
    parser.add_argument("--focus", default="Q002", help="question id to print in detail (default Q002)")
    parser.add_argument("--no-rerank", action="store_true", help="skip every cross-encoder variant (fast)")
    parser.add_argument("--rerank-check", type=int, default=2,
                        help="how many questions to run through the REAL retriever with a reranker in each of the "
                             "4 rerank configurations to prove pool and ranking match (default 2; 0 = skip, "
                             "which leaves the rerank comparison unverified)")
    parser.add_argument("--strict-freshness", action="store_true",
                        help="stop if the saved graph differs from a fresh in-memory build (default: report FAIL, continue)")
    parser.add_argument("--limit", type=int, default=0, help="only use the first N questions (quick test)")
    args = parser.parse_args()

    try:
        clauses = load_clauses()
        questions, report = load_evaluation_questions(settings.evaluation_questions_path, clauses)
        retriever = create_retriever()
    except (FileNotFoundError, NoVerifiedQuestionsError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    if retriever.graph is None:
        print("[ERROR] Knowledge graph missing. Run scripts/build_knowledge_graph.py first.")
        return 1
    before = snapshot_inputs()
    if not verify_inputs(retriever, clauses, args.strict_freshness):
        print("\n[ERROR] Input check failed - stopping before any measurement. Nothing was changed.")
        return 1
    if args.limit:
        questions = questions[: args.limit]

    cfg = retriever.settings
    k = cfg.metric_k
    top_k = max(cfg.context_top_k, k)           # same list length the experiment runner scores
    clauses_by_id = {c.clause_id: c for c in clauses}
    do_rerank = (not args.no_rerank) and retriever.reranker is not None
    if not args.no_rerank and retriever.reranker is None:
        print("[WARN] No reranker configured: rerank variants are skipped.")
    variants = build_variants(do_rerank)

    print(f"Using {len(questions)} verified questions (of {report.total_entries} entries).")
    print("Warming up models (first call is always slow) ...")
    retriever.retrieve(questions[0]["question"], mode="hybrid", top_k=top_k)
    if do_rerank:
        retriever.reranker.score("warm up", [clauses[0]])

    # ---- build contexts -------------------------------------------------------------------------
    contexts: list[QueryContext] = []
    for i, entry in enumerate(questions, 1):
        ctx = build_context(retriever, entry, clauses, cfg)
        if do_rerank:
            full = next(v for v in variants if v.name == "rerank_full")
            union = pool_ids(ctx, full)
            started = time.perf_counter()
            scores = retriever.reranker.score(ctx.question, [clauses_by_id[c] for c in union])
            elapsed = time.perf_counter() - started
            ctx.rerank = {cid: float(s) for cid, s in zip(union, scores)}
            ctx.rerank_per_pair = elapsed / max(len(union), 1)
        contexts.append(ctx)
        print(f"  [{i:2d}/{len(questions)}] {ctx.qid} done", end="\r")
    print()

    # ---- consistency checks ----------------------------------------------------------------------
    print("\nCHECK 1 - path trace reproduces the real graph expansion scores:")
    bad = sum(c.trace_mismatches for c in contexts)
    print(f"  [{'PASS' if bad == 0 else 'FAIL'}] mismatching candidates: {bad} "
          "(the traced paths add up exactly to expand_from_seeds)")
    if bad:
        print("         Examples (question, clause, real expansion score, traced score):")
        shown = 0
        for ctx in contexts:
            for clause_id, real_score, traced_score in ctx.trace_mismatch_details:
                if shown < 5:
                    print(f"           {ctx.qid}  {clause_id}  real={real_score:.6f}  traced={traced_score:.6f}")
                shown += 1
        print("\n[ERROR] The path trace does not reproduce the real graph scores, so any path explanation would be "
              "unreliable. Stopping now: no trace, focus report or results were produced or saved. "
              "Nothing was changed. Please send me this output.")
        return 4

    print("\nCHECK 2 - my re-implemented ranking vs the REAL retriever.retrieve(), compared over the WHOLE candidate "
          "pool (retrieve() is called with a huge top_k, so pool membership, order and rerank scores are all checked):")
    v_by_name = {v.name: v for v in variants}
    whole_pool = 10_000

    def real_config(v: Variant) -> RetrievalConfig:
        return RetrievalConfig(use_vector=True, use_bm25=True, use_graph=v.use_graph,
                               use_amendment=v.use_amend, use_rerank=(v.method == "rerank"))

    plan = [(label, v_by_name[name], contexts) for label, name in (
        ("hybrid", "hybrid"), ("hybrid + amendment", "cur_amend"), ("hybrid + graph", "cur_graph"),
        ("hybrid + graph + amendment", "cur_graph_amend"))]
    rerank_verified = do_rerank and args.rerank_check > 0
    if rerank_verified:
        plan += [(label, v_by_name[name], contexts[: args.rerank_check]) for label, name in (
            ("rerank only (no graph/amendment)", "rerank_base"), ("rerank + amendment", "rerank_amend"),
            ("rerank + graph", "rerank_graph"), ("rerank + graph + amendment (full)", "rerank_full"))]
    check_rows = []
    for label, v, subset in plan:
        pool_ok = rank_ok = score_ok = non_finite_total = 0
        latencies, notes, diffs = [], [], []
        for ctx in subset:
            started = time.perf_counter()
            real = retriever.retrieve(ctx.question, config=real_config(v), top_k=whole_pool).results
            latencies.append(time.perf_counter() - started)
            result = compare_with_real(real, rank_variant(ctx, v, whole_pool, k),
                                       ctx.rerank if v.method == "rerank" else None)
            pool_ok += result["pool_ok"]
            rank_ok += result["rank_ok"]
            score_ok += result["score_ok"]
            non_finite_total += result["non_finite_count"]
            if result["max_score_diff"] is not None:
                diffs.append(result["max_score_diff"])
            if result["note"]:
                notes.append(f"{ctx.qid}: {result['note']}")
        passed = pool_ok == len(subset) and rank_ok == len(subset) and score_ok == len(subset)
        is_rerank = v.method == "rerank"
        check_rows.append({
            "check": label, "result": "PASS" if passed else "FAIL", "questions": len(subset),
            "same_pool": f"{pool_ok}/{len(subset)}", "same_ranking": f"{rank_ok}/{len(subset)}",
            "scores_within_tol": f"{score_ok}/{len(subset)}" if is_rerank else "-",
            "non_finite_scores": non_finite_total if is_rerank else "-",
            "max_rerank_score_diff": (f"NaN/inf ({non_finite_total})" if non_finite_total
                                      else (f"{max(diffs):.2e}" if diffs else "-")),
            "tolerance": f"{RERANK_SCORE_TOLERANCE:.0e}" if is_rerank else "-",
            "real_latency_s_mean": round(float(np.mean(latencies)), 3), "notes": "; ".join(notes[:3])})
    check_df = pd.DataFrame(check_rows)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", 80):
        print(check_df.to_string(index=False))
    if not rerank_verified:
        print("  [NOT VERIFIED] rerank pool/ranking vs the real retriever was skipped "
              "(--no-rerank or --rerank-check 0).")
    if (check_df["result"] == "FAIL").any():
        print("\n[ERROR] My ranking, pool or rerank scores do not match the real retriever, so the variant "
              "comparison would be unreliable. Stopping. Nothing was changed. Please send me this output.")
        return 3

    # ---- focus question --------------------------------------------------------------------------
    focus = next((c for c in contexts if c.qid == args.focus), None)
    if focus:
        print_focus(focus, retriever, clauses_by_id, top_k, k)
    else:
        print(f"\n[note] focus question {args.focus} is not among the verified questions used.")

    # ---- evaluate all variants -------------------------------------------------------------------
    per_variant: dict[str, pd.DataFrame] = {}
    rank_rows = []
    for v in variants:
        rows = []
        for ctx in contexts:
            ids = rank_variant(ctx, v, top_k, k)
            rows.append({
                "question_id": ctx.qid, "question_type": ctx.qtype,
                "recall_at_5": metrics.recall_at_k(ids, clauses_by_id, ctx.gold, k),
                "mrr": metrics.reciprocal_rank(ids, ctx.relevant),
                "ndcg_at_5": metrics.ndcg_at_k(ids, ctx.relevant, k),
                "retrieval_latency_s": estimated_latency(ctx, v),
            })
            rank_rows.append({"variant": v.name, "question_id": ctx.qid,
                              "first_gold_rank": first_rank(rank_variant(ctx, v, 60, k), ctx.relevant),
                              "top_ids": " | ".join(clauses_by_id[c].clause_ref for c in ids)})
        per_variant[v.name] = pd.DataFrame(rows)

    summary = metrics.summarize(per_variant)
    summary.insert(1, "description", [v_by_name[e].description for e in summary["experiment"]])
    show = ["experiment", "recall_at_5", "mrr", "ndcg_at_5", "retrieval_latency_s"]
    print("\nRESULTS - all verified questions (latency for rerank rows is estimated from measured per-pair cost):")
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.max_colwidth", 70):
        print(summary[show].round(3).to_string(index=False))
        print("\n95% bootstrap CI of nDCG@5:")
        print(summary[["experiment", "ndcg_at_5", "ndcg_at_5_ci_low", "ndcg_at_5_ci_high"]].round(3).to_string(index=False))

    # ---- by question type ------------------------------------------------------------------------
    by_type = pd.concat([f.assign(experiment=name) for name, f in per_variant.items()])
    by_type = (by_type.groupby(["experiment", "question_type"])[["recall_at_5", "mrr", "ndcg_at_5"]]
               .mean().reset_index())
    key = [n for n in ("hybrid", "cur_graph_amend", "graph_abs_w10", "inject_graph_amend",
                       "rerank_base", "rerank_full") if n in per_variant]
    print("\nBY QUESTION TYPE (nDCG@5):")
    pivot = by_type[by_type.experiment.isin(key)].pivot(index="experiment", columns="question_type", values="ndcg_at_5")
    print(pivot.loc[key].round(3).to_string())

    # ---- paired comparisons ----------------------------------------------------------------------
    rng = np.random.default_rng(42)
    pairs = [("cur_amend", "hybrid"), ("cur_graph", "hybrid"), ("cur_graph_amend", "cur_amend"),
             ("graph_abs_w05", "hybrid"), ("graph_abs_w10", "hybrid"), ("graph_abs_amend_w10", "amend_w10"),
             ("inject_graph", "hybrid"), ("inject_graph_amend", "hybrid"),
             ("rerank_base", "hybrid"), ("rerank_amend", "rerank_base"), ("rerank_graph", "rerank_base"),
             ("rerank_full", "rerank_base"), ("rerank_full", "rerank_amend")]
    paired = pd.DataFrame([paired_row(per_variant[a], per_variant[b], a, b, rng)
                           for a, b in pairs if a in per_variant and b in per_variant])
    print("\nPAIRED DIFFERENCES (A minus B, same questions; 95% bootstrap CI):")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(paired[["A", "B", "recall_at_5_diff", "mrr_diff", "ndcg_at_5_diff", "ndcg_at_5_ci_low",
                      "ndcg_at_5_ci_high", "ndcg_A_better", "ndcg_A_worse", "ndcg_tied", "verdict_ndcg"]]
              .round(3).to_string(index=False))

    # ---- does the graph find evidence that first-stage retrieval missed? -----------------------
    recov = []
    for ctx in contexts:
        missed = ctx.relevant - set(ctx.fused)
        recov.append({"question_id": ctx.qid, "question_type": ctx.qtype, "gold_clauses": len(ctx.relevant),
                      "gold_missed_by_first_stage": len(missed),
                      "of_which_found_by_graph": len(missed & set(ctx.graph_raw)),
                      "of_which_found_by_amendment": len(missed & set(ctx.amend_flags)),
                      "gold_in_first_stage_but_below_rank5": len((ctx.relevant & set(ctx.ordered_ids)) - set(ctx.ordered_ids[:k])),
                      "graph_candidates_kept": len(ctx.graph_raw),
                      "graph_candidates_that_are_gold": len(set(ctx.graph_raw) & ctx.relevant),
                      "top1_graph_candidate_is_gold": bool(ctx.graph_raw) and max(ctx.graph_raw, key=ctx.graph_raw.get) in ctx.relevant})
    recov_df = pd.DataFrame(recov)
    tot = recov_df[["gold_clauses", "gold_missed_by_first_stage", "of_which_found_by_graph",
                    "of_which_found_by_amendment", "gold_in_first_stage_but_below_rank5",
                    "graph_candidates_kept", "graph_candidates_that_are_gold"]].sum()
    print("\nWHAT GRAPH/AMENDMENT ADD (counts over all questions; first stage = top-20 of vector and BM25):")
    print(tot.to_string())
    print(f"  questions where the best graph candidate is a gold clause: "
          f"{int(recov_df.top1_graph_candidate_is_gold.sum())}/{len(recov_df)}")

    # ---- which path types carry the graph score? -------------------------------------------------
    rows = []
    for ctx in contexts:
        expanded = set(ctx.expansion_ids)
        for h in ctx.hits:
            if h.clause_id in expanded and h.clause_id not in ctx.seeds:
                rows.append({"chain": " > ".join(h.chain), "category": chain_category(h.chain), "hops": h.hops,
                             "start_kind": h.start_kind, "contribution": h.contribution,
                             "to_gold": h.clause_id in ctx.relevant})
    path_df = pd.DataFrame(rows)
    if not path_df.empty:
        records = []
        for (category, chain), g in path_df.groupby(["category", "chain"]):
            total_c = float(g["contribution"].sum())
            gold_c = float(g.loc[g["to_gold"], "contribution"].sum())
            records.append({"category": category, "chain": chain, "path_hits": len(g),
                            "total_contribution": total_c, "contribution_to_gold": gold_c,
                            "share_of_score_on_gold": gold_c / total_c if total_c else float("nan")})
        grp = pd.DataFrame(records).sort_values("total_contribution", ascending=False)
        print("\nGRAPH SCORE BY PATH TYPE (candidates that expansion returned; share_on_gold = precision of the score):")
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(grp.round(3).to_string(index=False))
    else:
        grp = pd.DataFrame()

    # ---- save everything ---------------------------------------------------------------------------
    folder = settings.evaluation_dir / "diagnostics" / f"graph_scoring_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / "variant_summary.csv", index=False)
    pd.concat([f.assign(experiment=n) for n, f in per_variant.items()]).to_csv(folder / "per_question_variants.csv", index=False)
    by_type.to_csv(folder / "by_question_type.csv", index=False)
    paired.to_csv(folder / "paired_differences.csv", index=False)
    recov_df.to_csv(folder / "graph_contribution_per_question.csv", index=False)
    grp.to_csv(folder / "path_type_summary.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(folder / "variant_rankings.csv", index=False)
    check_df.to_csv(folder / "consistency_checks.csv", index=False)
    traces = {}
    for ctx in contexts:
        traces[ctx.qid] = {
            "question": ctx.question, "query_entities": ctx.query_entities,
            "gold": sorted(clauses_by_id[c].clause_ref for c in ctx.relevant),
            "candidates": [{
                "clause": clauses_by_id[cid].clause_ref, "is_gold": cid in ctx.relevant,
                "raw": ctx.graph_raw[cid], "normalised": ctx.graph_norm[cid],
                "in_first_stage": cid in ctx.fused,
                "top_paths": [{"from": h.start_label, "kind": h.start_kind, "hops": h.hops,
                               "chain": list(h.chain), "via": list(h.via), "contribution": round(h.contribution, 4)}
                              for h in sorted((x for x in ctx.hits if x.clause_id == cid),
                                              key=lambda x: x.contribution, reverse=True)[:5]],
            } for cid in sorted(ctx.graph_raw, key=ctx.graph_raw.get, reverse=True)],
        }
    (folder / "graph_traces.json").write_text(json.dumps(traces, indent=1), encoding="utf-8")
    after = snapshot_inputs()
    print("\nREAD-ONLY CHECK (before vs after this run):")
    for name in ("clauses", "graph", "evaluation questions"):
        print(f"  {name:22s} {'unchanged' if before[name] == after[name] else 'CHANGED  <-- unexpected'}")
    print(f"  vector DB (files, bytes) before {before['vector_db']} / after {after['vector_db']} "
          f"{'- unchanged' if before['vector_db'] == after['vector_db'] else '- ChromaDB can touch its own internal files when opened; no index writes are made by this script'}")
    print(f"\nSaved all tables and traces to: {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
