"""Step 2: build the knowledge graph from data/processed/clauses.json.

Usage:  python scripts/build_knowledge_graph.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings  # noqa: E402
from src.knowledge_graph.graph_builder import load_graph  # noqa: E402
from src.knowledge_graph.graph_visualizer import build_view_graph, render_pyvis_html  # noqa: E402
from src.pipeline import build_graph_artifacts, load_clauses  # noqa: E402


def main() -> int:
    try:
        clauses = load_clauses()
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1
    stats = build_graph_artifacts(clauses)
    print(f"Graph saved to {settings.graph_path}")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Also write a standalone HTML picture you can open in a browser.
    graph = load_graph(settings.graph_path)
    html = render_pyvis_html(build_view_graph(graph, "entities+rules"))
    settings.graph_html_path.write_text(html, encoding="utf-8")
    print(f"Interactive picture: {settings.graph_html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
