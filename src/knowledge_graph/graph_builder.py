"""Build the regulation knowledge graph with NetworkX.

Node types
    clause:<clause_id>        one retrievable clause (from clauses.json)
    rule:<doc_id>:<number>    a rule or schedule inside one document
    entity:<Name>             a domain entity such as Producer or CPCB
    entry:<doc_id>:<schedule>:<number>
                              one entry (S.No.) of an EXISTING schedule that an amendment inserts or omits,
                              e.g. "entry:ewaste_rules_2022:Schedule II:37". <doc_id> is the document that owns
                              the schedule (not the amending document), so an entry that one amendment inserts
                              and a later one omits is a single node. Entries nobody inserts or omits get no node.

Edge types (edge "key" = relation name)
    PART_OF     clause  -> rule     the clause belongs to this rule
    REFERS_TO   clause  -> rule     the clause text mentions another rule of the same document
    AMENDS      clause  -> rule     an amendment item that modifies this rule
    MENTIONS    clause  -> entity   the clause text mentions this entity
    INTRODUCES  clause  -> rule     an amendment instruction that inserts a whole schedule
                                    (the target is a schedule node, e.g. "Schedule II-A")
    INSERTED_AFTER rule -> rule     an inserted schedule node -> the schedule it is placed after
                                    (an original schedule, or the previous inserted one)
    PART_OF     entry   -> rule     the entry belongs to this (original) schedule
    INSERTS_ENTRY clause -> entry   an amendment instruction that inserts this entry into an existing schedule
    OMITS_ENTRY clause  -> entry    an amendment instruction that omits this entry. The entry node and its
                                    INSERTS_ENTRY edge stay: the graph records history, not the current state.
                                    Both entry edges carry operation, document_date, document_year and doc_id
                                    of the amending notification (its publication date; not an effective date).

A schedule inserted by an amendment is a ``rule`` node with ``is_schedule=True`` and
``inserted_by_amendment=True``; its text records are linked to it with PART_OF. Its entries are never
amendment instructions, so they get no AMENDS edges. Graph expansion walks all of these edge types
(see STRUCTURAL_EDGE_TYPES), including INTRODUCES and INSERTED_AFTER. INSERTS_ENTRY and OMITS_ENTRY are
deliberately NOT structural edge types yet, so graph expansion ignores them; entry nodes are not clauses and
are never returned as evidence.
    <relation>  entity  -> entity   heuristic relation found inside one sentence
                                    (evidence clauses are stored on the edge)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from src.knowledge_graph.entity_extractor import EntityExtractor
from src.schemas import OP_INSERT, OP_OMIT, TARGET_SCHEDULE_ENTRY, Clause

CLAUSE, RULE, ENTITY, SCHEDULE_ENTRY = "clause", "rule", "entity", "schedule_entry"
# Edge type used for each supported schedule-entry operation (see Clause.amendment_operations).
ENTRY_OPERATION_EDGES = {OP_INSERT: "INSERTS_ENTRY", OP_OMIT: "OMITS_ENTRY"}
# Edge types that graph expansion may walk. Every type listed here MUST have a weight in
# graph_expansion.EDGE_WEIGHTS (checked when that module is imported and by the tests).
STRUCTURAL_EDGE_TYPES = {"PART_OF", "REFERS_TO", "AMENDS", "MENTIONS", "INTRODUCES", "INSERTED_AFTER"}


def clause_node(clause_id: str) -> str:
    return f"clause:{clause_id}"


def rule_node(doc_id: str, rule_number: str) -> str:
    return f"rule:{doc_id}:{rule_number}"


def entity_node(name: str) -> str:
    return f"entity:{name}"


def schedule_entry_node(schedule_doc_id: str, schedule: str, number: int) -> str:
    """Id of one entry of an existing schedule, e.g. ``entry:ewaste_rules_2022:Schedule II:37``."""
    return f"entry:{schedule_doc_id}:{schedule}:{number}"


def build_knowledge_graph(clauses: list[Clause],
                          extractor: EntityExtractor | None = None) -> nx.MultiDiGraph:
    """Create the graph from parsed clauses. Pure function: no files are touched."""
    extractor = extractor or EntityExtractor()
    graph = nx.MultiDiGraph()

    # Pass 1: clause and rule nodes (rules come only from non-amendment documents).
    rules_by_number: dict[str, list[str]] = {}   # rule number -> rule node ids (one per doc)
    inserted_schedules: dict[tuple[str, str], str] = {}   # (amendment doc, label) -> schedule node id
    for clause in clauses:
        graph.add_node(
            clause_node(clause.clause_id), node_type=CLAUSE, label=clause.clause_ref,
            clause_id=clause.clause_id, document_name=clause.document_name,
            doc_id=clause.doc_id, is_amendment=clause.is_amendment,
        )
        if not clause.is_amendment and clause.rule_number:
            node = rule_node(clause.doc_id, clause.rule_number)
            if node not in graph:
                graph.add_node(
                    node, node_type=RULE, label=f"{clause.document_name}: {clause.rule_number}",
                    doc_id=clause.doc_id, rule_number=clause.rule_number,
                    heading=clause.rule_heading or "", document_name=clause.document_name,
                    is_schedule=clause.rule_number.startswith("Schedule"),
                )
                rules_by_number.setdefault(clause.rule_number, []).append(node)
            graph.add_edge(clause_node(clause.clause_id), node, key="PART_OF", weight=1.0)
        if clause.is_amendment and clause.schedule:
            node = rule_node(clause.doc_id, clause.schedule)
            if node not in graph:
                graph.add_node(
                    node, node_type=RULE, label=f"{clause.document_name}: {clause.schedule}",
                    doc_id=clause.doc_id, rule_number=clause.schedule, heading="",
                    document_name=clause.document_name, is_schedule=True, inserted_by_amendment=True,
                )
                inserted_schedules[(clause.doc_id, clause.schedule)] = node
            graph.add_edge(clause_node(clause.clause_id), node, key="PART_OF", weight=1.0)

    # Pass 2: cross references, amendments, entities and entity relations.
    unresolved_amendment_targets = 0
    unresolved_schedule_anchors = 0
    unresolved_entry_operations = 0
    for clause in clauses:
        source = clause_node(clause.clause_id)

        if clause.is_amendment:
            for label in clause.introduces_schedules:
                target = inserted_schedules.get((clause.doc_id, label))
                if target:
                    graph.add_edge(source, target, key="INTRODUCES", weight=1.0)
            if clause.schedule and clause.insert_after_schedule:
                node = inserted_schedules[(clause.doc_id, clause.schedule)]
                anchor = clause.insert_after_schedule
                chained = inserted_schedules.get((clause.doc_id, anchor))    # placed after an earlier inserted one
                anchors = [chained] if chained else [
                    t for t in rules_by_number.get(anchor, [])
                    if not clause.amends_document_ids or graph.nodes[t]["doc_id"] in clause.amends_document_ids]
                if not anchors and not any(k == "INSERTED_AFTER" for _, _, k in graph.out_edges(node, keys=True)):
                    unresolved_schedule_anchors += 1
                for target in anchors:
                    if not graph.has_edge(node, target, key="INSERTED_AFTER"):
                        graph.add_edge(node, target, key="INSERTED_AFTER", weight=1.0)
            for number in clause.amends_rules:
                targets = rules_by_number.get(number, [])
                if clause.amends_document_ids:   # restrict to the documents the manifest names
                    targets = [t for t in targets
                               if graph.nodes[t]["doc_id"] in clause.amends_document_ids]
                if not targets:
                    unresolved_amendment_targets += 1
                for target in targets:
                    graph.add_edge(source, target, key="AMENDS", weight=1.0)
            # Insertions / omissions of individual entries of an existing schedule.
            for operation in clause.amendment_operations:
                edge_type = ENTRY_OPERATION_EDGES.get(operation.operation)
                if operation.target_type != TARGET_SCHEDULE_ENTRY or edge_type is None:
                    continue                    # not a schedule-entry INSERT / OMIT: nothing to add or count
                schedules = [t for t in rules_by_number.get(operation.schedule, []) if graph.nodes[t]["is_schedule"]]
                if clause.amends_document_ids:  # the schedule of the document(s) the manifest names, never any other
                    schedules = [t for t in schedules if graph.nodes[t]["doc_id"] in clause.amends_document_ids]
                elif len(schedules) != 1:       # no document named and the name is not unique: do not guess
                    schedules = []
                if not schedules:
                    unresolved_entry_operations += 1
                    continue
                for schedule in schedules:
                    for number in operation.entries:
                        entry = schedule_entry_node(graph.nodes[schedule]["doc_id"], operation.schedule, number)
                        if entry not in graph:  # created once, whoever inserts or omits it first
                            graph.add_node(
                                entry, node_type=SCHEDULE_ENTRY, label=f"{graph.nodes[schedule]['label']} S.No. {number}",
                                doc_id=graph.nodes[schedule]["doc_id"],
                                document_name=graph.nodes[schedule]["document_name"],
                                schedule=operation.schedule, entry_number=number, schedule_node=schedule)
                            graph.add_edge(entry, schedule, key="PART_OF", weight=1.0)
                        graph.add_edge(source, entry, key=edge_type, weight=1.0, operation=operation.operation,
                                       document_date=clause.document_date, document_year=clause.document_year,
                                       doc_id=clause.doc_id)
        else:
            for number in extractor.extract_rule_references(clause.text):
                for target in rules_by_number.get(number, []):
                    same_document = graph.nodes[target]["doc_id"] == clause.doc_id
                    is_own_rule = number == clause.rule_number
                    if same_document and not is_own_rule:
                        graph.add_edge(source, target, key="REFERS_TO", weight=1.0)

        # Entities are extracted from every clause, amendments included.
        for entity in extractor.extract_entities(clause.text):
            node = entity_node(entity)
            if node not in graph:
                graph.add_node(node, node_type=ENTITY, label=entity,
                               entity_type=extractor.entity_type(entity))
            graph.add_edge(source, node, key="MENTIONS", weight=1.0)

        for relation in extractor.extract_relations(clause.text):
            src, dst = entity_node(relation.source), entity_node(relation.target)
            if graph.has_edge(src, dst, key=relation.relation):
                data = graph[src][dst][relation.relation]
                if clause.clause_id not in data["clause_ids"]:
                    data["clause_ids"].append(clause.clause_id)
                data["count"] += 1
            else:
                graph.add_edge(src, dst, key=relation.relation, count=1,
                               clause_ids=[clause.clause_id])

    graph.graph["unresolved_amendment_targets"] = unresolved_amendment_targets
    graph.graph["unresolved_schedule_anchors"] = unresolved_schedule_anchors
    graph.graph["unresolved_entry_operations"] = unresolved_entry_operations
    return graph


def graph_stats(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """Counts shown in the UI and the build script."""
    node_counts: dict[str, int] = {}
    for _, data in graph.nodes(data=True):
        node_counts[data["node_type"]] = node_counts.get(data["node_type"], 0) + 1
    edge_counts: dict[str, int] = {}
    for _, _, key in graph.edges(keys=True):
        edge_counts[key] = edge_counts.get(key, 0) + 1
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "node_types": node_counts,
        "edge_types": edge_counts,
        "unresolved_amendment_targets": graph.graph.get("unresolved_amendment_targets", 0),
    }


def save_graph(graph: nx.MultiDiGraph, path: str | Path) -> None:
    """Write the graph as plain JSON (portable across NetworkX versions)."""
    payload = {
        "meta": dict(graph.graph),
        "nodes": [{"id": node, **data} for node, data in graph.nodes(data=True)],
        "edges": [{"source": u, "target": v, "key": key, **data}
                  for u, v, key, data in graph.edges(keys=True, data=True)],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load_graph(path: str | Path) -> nx.MultiDiGraph:
    """Load a graph written by ``save_graph``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Knowledge graph not found at {path}. Run scripts/build_knowledge_graph.py first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = nx.MultiDiGraph()
    graph.graph.update(payload.get("meta", {}))
    for node in payload["nodes"]:
        node = dict(node)
        graph.add_node(node.pop("id"), **node)
    for edge in payload["edges"]:
        edge = dict(edge)
        graph.add_edge(edge.pop("source"), edge.pop("target"), key=edge.pop("key"), **edge)
    return graph