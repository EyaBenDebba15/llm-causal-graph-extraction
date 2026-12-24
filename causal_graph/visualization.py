"""Interactive HTML view of the graph: green links are favourable, red ones are not."""
from pathlib import Path

from pyvis.network import Network


def save_html(relations: list[dict], path: Path) -> None:
    net = Network(height="750px", width="100%", directed=True, cdn_resources="remote")
    for name in sorted({n for r in relations for n in (r["source"], r["target"])}):
        net.add_node(name, label=name)
    for r in relations:
        net.add_edge(r["source"], r["target"], title=r["evidences"][0]["quote"],
                     color="#2e9e5b" if r["sign"] == "+" else "#d1495b")
    path.write_text(net.generate_html(), encoding="utf-8")
