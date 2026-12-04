"""Graph-based evidence expansion (the "multi-hop" step).

Starting from the clauses that hybrid search already found (the *seeds*), we
walk the knowledge graph for a few hops and collect other clauses that are
structurally connected to them:

* same rule             clause -> rule <- other clause
* cross-referenced rule clause -> rule <- clauses of that rule
* amended rule          amendment clause -> rule <- original clauses (and vice versa)
* shared specific entity clause -> entity <- other clause
* inserted schedule     amendment instruction -> schedule <- the schedule's clauses (INTRODUCES, PART_OF)
* schedule order        schedule -> the schedule it is placed after (INSERTED_AFTER; a schedule-to-schedule
                        hop, so its clauses are reached only with 3 or more hops)

Each step multiplies a weight (see ``EDGE_WEIGHTS``), so closer and more
meaningful connections score higher. A clause connected to several seeds
accumulates score from each of them - that is what makes it a good "bridge"
for questions needing more than one clause.

Entities that appear in a large share of all clauses (e.g. "Producer") are
treated as *hubs* and skipped, otherwise they would connect everything to
everything. The weights and the hub threshold are simple defaults, not tuned.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx

from src.knowledge_graph.graph_builder import (
    CLAUSE, ENTITY, STRUCTURAL_EDGE_TYPES, clause_node, entity_node,
)

# INTRODUCES (0.9): an instruction explicitly inserts a whole schedule - as direct as a cross-reference
#   (REFERS_TO), a little below AMENDS because it ties the instruction to a group of entries, not one rule.
#   instruction -> schedule -> entry therefore scores 0.9 x 0.8 = 0.72, the same as a cross-referenced rule.
# INSERTED_AFTER (0.6): only says where a schedule sits in the sequence, not that its content is related,
#   so it is the weakest structural link. schedule -> schedule -> entry scores 0.6 x 0.8 = 0.48 per hop pair.
EDGE_WEIGHTS = {"AMENDS": 1.0, "REFERS_TO": 0.9, "PART_OF": 0.8, "MENTIONS": 0.8,
                "INTRODUCES": 0.9, "INSERTED_AFTER": 0.6}
_UNWEIGHTED = STRUCTURAL_EDGE_TYPES - EDGE_WEIGHTS.keys()
if _UNWEIGHTED:          # fail loudly at import instead of with a KeyError in the middle of a retrieval
    raise RuntimeError(f"EDGE_WEIGHTS has no weight for structural edge types: {sorted(_UNWEIGHTED)}")
QUERY_ENTITY_SEED_SCORE = 0.5


@dataclass
class ExpansionCandidate:
    clause_id: str
    score: float
    reasons: list[str] = field(default_factory=list)


def _neighbors(graph: nx.MultiDiGraph, node: str):
    """Yield (neighbor, edge_type) over structural edges, ignoring direction."""
    for _, target, key in graph.out_edges(node, keys=True):
        if key in STRUCTURAL_EDGE_TYPES:
            yield target, key
    for source, _, key in graph.in_edges(node, keys=True):
        if key in STRUCTURAL_EDGE_TYPES:
            yield source, key


def _entity_specificity(graph: nx.MultiDiGraph, node: str, total_clauses: int,
                        hub_fraction: float) -> float:
    """1.0 for rare entities, approaching 0 for common ones, 0 for hubs."""
    if total_clauses == 0:
        return 0.0
    mentions = sum(1 for _, _, key in graph.in_edges(node, keys=True) if key == "MENTIONS")
    share = mentions / total_clauses
    return 0.0 if share > hub_fraction else 1.0 - share


def expand_from_seeds(
    graph: nx.MultiDiGraph,
    seed_scores: dict[str, float],
    query_entities: list[str] | None = None,
    max_hops: int = 2,
    max_candidates: int = 8,
    hub_fraction: float = 0.4,
) -> list[ExpansionCandidate]:
    """Return clauses connected to the seeds, best first (seeds themselves excluded).

    Args:
        seed_scores: clause_id -> relevance in [0, 1] of the clauses to expand from.
        query_entities: entity names found in the question; they act as extra seeds.
        max_hops: how many edges to walk (2 reaches siblings, amendments, shared entities).
    """
    total_clauses = sum(1 for _, d in graph.nodes(data=True) if d.get("node_type") == CLAUSE)
    start_nodes: list[tuple[str, float]] = []
    for clause_id, score in seed_scores.items():
        node = clause_node(clause_id)
        if node in graph:
            start_nodes.append((node, score))
    for name in query_entities or []:
        node = entity_node(name)
        if node in graph:
            # Very common entities (hubs) would match everything, so they are not used as seeds.
            specificity = _entity_specificity(graph, node, total_clauses, hub_fraction)
            if specificity > 0:
                start_nodes.append((node, QUERY_ENTITY_SEED_SCORE * specificity))

    scores: dict[str, float] = defaultdict(float)
    reasons: dict[str, list[str]] = defaultdict(list)

    for start, start_score in start_nodes:
        frontier = {start: start_score}
        visited = {start}
        for _ in range(max_hops):
            next_frontier: dict[str, float] = defaultdict(float)
            for node, node_score in frontier.items():
                for neighbor, edge_type in _neighbors(graph, node):
                    if neighbor in visited:
                        continue
                    weight = EDGE_WEIGHTS[edge_type]
                    if graph.nodes[neighbor].get("node_type") == ENTITY:
                        weight *= _entity_specificity(graph, neighbor, total_clauses, hub_fraction)
                    if weight <= 0:
                        continue
                    next_frontier[neighbor] += node_score * weight
            visited.update(next_frontier)
            for node, node_score in next_frontier.items():
                data = graph.nodes[node]
                if data.get("node_type") == CLAUSE:
                    clause_id = data["clause_id"]
                    scores[clause_id] += node_score
                    via = graph.nodes[start].get("label", start)
                    reason = f"connected to {via}"
                    if reason not in reasons[clause_id]:
                        reasons[clause_id].append(reason)
            frontier = next_frontier

    seed_ids = set(seed_scores)
    ranked = sorted(
        ((cid, sc) for cid, sc in scores.items() if cid not in seed_ids),
        key=lambda pair: pair[1], reverse=True,
    )[:max_candidates]
    return [ExpansionCandidate(cid, sc, reasons[cid][:3]) for cid, sc in ranked]