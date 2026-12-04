"""Interactive knowledge-graph pictures with PyVis.

The full graph has one node per clause, which is far too busy to read. So we
draw one of three *views*:

``entities``        entities only, joined by the relations found in sentences
``entities+rules``  adds rule nodes (linked to the entities they mention),
                    cross-references between rules, and amendment links. Schedule entries that an
                    amendment inserted or omitted (``schedule_entry`` nodes) are drawn as teal diamonds,
                    joined to their schedule (PART_OF) and to the instructions that inserted or omitted
                    them (INSERTS_ENTRY / OMITS_ENTRY)
``evidence``        the neighbourhood of the clauses retrieved for a question
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
from pyvis.network import Network

from src.knowledge_graph.graph_builder import (
    CLAUSE, ENTITY, RULE, SCHEDULE_ENTRY, clause_node,
)

VIEWS = ("entities", "entities+rules", "evidence")

_ENTITY_COLORS = {
    "Actor": "#4C78A8", "Authority": "#F58518", "Instrument": "#54A24B",
    "Concept": "#B279A2",
}
_RULE_COLOR = "#9D9D9D"
_CLAUSE_COLOR = "#E45756"
_AMENDMENT_COLOR = "#B22222"
_HIGHLIGHT_COLOR = "#FFD700"
_ENTRY_COLOR = "#17A2B8"            # schedule entries: teal diamonds (no other node type uses this colour or shape)
_ENTRY_RELATIONS = ("INSERTS_ENTRY", "OMITS_ENTRY")
_OPERATION_ATTRIBUTES = ("operation", "document_date", "document_year", "doc_id")


def _attr(data: dict, key: str, default: str = "") -> str:
    """A node attribute as text; a missing (None) attribute gives ``default`` instead of an error."""
    value = data.get(key)
    return default if value is None else str(value)


def build_view_graph(
    graph: nx.MultiDiGraph,
    view: str = "entities+rules",
    highlight_clause_ids: list[str] | None = None,
    max_nodes: int = 150,
) -> nx.MultiDiGraph:
    """Return a smaller graph to draw. Raises ``ValueError`` for an unknown view."""
    if view not in VIEWS:
        raise ValueError(f"Unknown view '{view}'. Choose one of {VIEWS}.")
    highlight_nodes = {clause_node(c) for c in (highlight_clause_ids or [])
                       if clause_node(c) in graph}
    view_graph = nx.MultiDiGraph()

    def copy_node(node: str) -> None:
        if node not in view_graph:
            view_graph.add_node(node, **graph.nodes[node])

    if view == "evidence":
        for node in highlight_nodes:
            copy_node(node)
            for neighbor in set(graph.successors(node)) | set(graph.predecessors(node)):
                if graph.nodes[neighbor]["node_type"] != CLAUSE:
                    copy_node(neighbor)
        for u, v, key, data in graph.edges(keys=True, data=True):
            if u in view_graph and v in view_graph:
                view_graph.add_edge(u, v, key=key, **data)
    else:
        entity_nodes = [n for n, d in graph.nodes(data=True) if d["node_type"] == ENTITY]
        for node in entity_nodes:
            copy_node(node)
        for u, v, key, data in graph.edges(keys=True, data=True):
            if u in view_graph and v in view_graph and graph.nodes[u]["node_type"] == ENTITY:
                view_graph.add_edge(u, v, key=key, **data)

        if view == "entities+rules":
            # Rule -> entity edges, aggregated from the clauses of each rule.
            entity_counts: dict[tuple[str, str], int] = defaultdict(int)
            clause_rule: dict[str, str] = {}
            for u, v, key in graph.edges(keys=True):
                if key == "PART_OF":
                    clause_rule[u] = v
            for u, v, key in graph.edges(keys=True):
                if key == "MENTIONS" and u in clause_rule:
                    entity_counts[(clause_rule[u], v)] += 1
            for (rule, entity), count in entity_counts.items():
                copy_node(rule)
                view_graph.add_edge(rule, entity, key="MENTIONS", count=count)

            # Rule -> rule links (cross references and amendments), aggregated from clauses.
            link_counts: dict[tuple[str, str, str], int] = defaultdict(int)
            for u, v, key in graph.edges(keys=True):
                if key in ("REFERS_TO", "AMENDS"):
                    origin = clause_rule.get(u, u)
                    link_counts[(origin, v, key)] += 1
            for (origin, target, key), count in link_counts.items():
                copy_node(origin)
                copy_node(target)
                view_graph.add_edge(origin, target, key=key, count=count)

            # Schedule entries inserted or omitted by an amendment: the entry, the schedule it belongs to, and the
            # amendment instruction(s) that inserted or omitted it (with their operation and date for the tooltip).
            for entry, entry_data in graph.nodes(data=True):
                if entry_data.get("node_type") != SCHEDULE_ENTRY:
                    continue
                copy_node(entry)
                for _, schedule, key in graph.out_edges(entry, keys=True):
                    if key == "PART_OF":
                        copy_node(schedule)
                        view_graph.add_edge(entry, schedule, key=key, count=1)
                for instruction, _, key, data in graph.in_edges(entry, keys=True, data=True):
                    if key in _ENTRY_RELATIONS:
                        copy_node(instruction)
                        view_graph.add_edge(instruction, entry, key=key, count=1,
                                            **{k: data[k] for k in _OPERATION_ATTRIBUTES if k in data})

    # Keep the picture readable: drop the least connected nodes if there are too many.
    if view_graph.number_of_nodes() > max_nodes:
        keep = sorted(view_graph.nodes, key=lambda n: view_graph.degree(n), reverse=True)[:max_nodes]
        keep_set = set(keep) | highlight_nodes
        view_graph = view_graph.subgraph(keep_set).copy()
    return view_graph



def render_pyvis_html(
    view_graph: nx.MultiDiGraph,
    highlight_clause_ids: list[str] | None = None,
    height_px: int = 650,
) -> str:
    """Convert a view graph into a self-contained HTML string."""
    highlight_nodes = {
        clause_node(c) for c in (highlight_clause_ids or [])
    }

    network = Network(
        height=f"{height_px}px",
        width="100%",
        directed=True,
        bgcolor="#FFFFFF",
        font_color="#222222",
        cdn_resources="in_line",
    )

    for node, data in view_graph.nodes(data=True):
        node_type = data["node_type"]
        degree = view_graph.degree(node)
        label = _attr(data, "label", node)

        if node_type == SCHEDULE_ENTRY:
            schedule = _attr(data, "schedule")
            number = _attr(data, "entry_number")
            label = f"{schedule} S.No. {number}" if schedule and number else label
            color = _ENTRY_COLOR
            shape = "diamond"
            size = 14 + min(degree, 10)
            document = _attr(data, "document_name")
            title = f"Schedule entry: {label}"
            if document:
                title += f" ({document})"

        elif node_type == ENTITY:
            color = _ENTITY_COLORS.get(
                data.get("entity_type", ""), "#888888"
            )
            shape = "dot"
            size = 12 + min(degree, 30)
            title = f"Entity: {data['label']} ({data.get('entity_type', '')})"

        elif node_type == RULE:
            color = _RULE_COLOR
            shape = "square"
            size = 12 + min(degree, 15)
            title = (
                f"{data['document_name']} - rule "
                f"{data['rule_number']}: {data.get('heading', '')}"
            )

        else:
            color = (
                _AMENDMENT_COLOR
                if data.get("is_amendment")
                else _CLAUSE_COLOR
            )
            shape = "triangle"
            size = 14
            title = f"{data['document_name']} - {data['label']}"

        if node in highlight_nodes:
            color = _HIGHLIGHT_COLOR
            size += 6
            title += " (retrieved evidence)"

        network.add_node(
            node,
            label=label[:40],
            title=title,
            color=color,
            shape=shape,
            size=size,
        )

    for source, target, key, data in view_graph.edges(keys=True, data=True):
        count = data.get("count", 1)
        title = f"{key} (x{count})"

        if key in _ENTRY_RELATIONS:
            details = ", ".join(
                _attr(data, k)
                for k in ("operation", "document_date")
                if _attr(data, k)
            )
            if details:
                title += f" - {details}"

        network.add_edge(
            source,
            target,
            label=key.replace("_", " ").lower(),
            title=title,
            width=1 + min(count, 5) * 0.5,
            arrows="to",
        )

    # Configure physics once, after adding all nodes and edges.
    network.barnes_hut(gravity=-6000, spring_length=140)

    html = network.generate_html(notebook=False)

    # Automatically fit the complete graph in the browser.
    fit_script = """
    <script type="text/javascript">
        window.addEventListener("load", function () {
            setTimeout(function () {
                if (typeof network !== "undefined") {
                    network.fit({
                        animation: {
                            duration: 1000,
                            easingFunction: "easeInOutQuad"
                        }
                    });
                }
            }, 1500);
        });
    </script>
    """

    return html.replace("</body>", fit_script + "</body>")
