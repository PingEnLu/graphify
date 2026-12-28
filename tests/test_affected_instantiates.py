"""`affected <module>` must reach the modules that instantiate it.

The Verilog/SystemVerilog extractor records the design hierarchy as `instantiates`
edges (`mid` -> `leaf`), and no other edge connects two modules. With the relation
missing from ``DEFAULT_AFFECTED_RELATIONS`` the reverse walk found only the file
that defines the module, so "what breaks if I change this module?" left out every
parent in the design.
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from graphify.affected import affected_nodes, load_graph, resolve_seed
from graphify.extract import extract


def _hierarchy(tmp_path: Path) -> nx.Graph:
    """top -> mid -> leaf, one module per file; `other` instantiates neither."""
    sources = {
        "leaf.sv": "module leaf;\nendmodule\n",
        "mid.sv": "module mid;\n  leaf u_leaf ();\nendmodule\n",
        "top.sv": "module top;\n\n  mid u_mid ();\nendmodule\n",
        "other.sv": "module other;\nendmodule\n",
    }
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    paths = []
    for name, text in sources.items():
        path = rtl / name
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    result = extract(paths, cache_root=tmp_path, root=tmp_path, parallel=False)
    graph_path = tmp_path / "graph.json"
    graph_path.write_text(
        json.dumps({"directed": True, "nodes": result["nodes"], "links": result["edges"]}),
        encoding="utf-8",
    )
    return load_graph(graph_path)


def _hits(graph: nx.Graph, label: str, **kwargs) -> dict[str, tuple[int, str, str | None]]:
    seed = resolve_seed(graph, label)
    assert seed is not None
    return {
        graph.nodes[hit.node_id]["label"]: (hit.depth, hit.via_relation, hit.via_location)
        for hit in affected_nodes(graph, seed, **kwargs)
    }


def test_affected_walks_up_the_instantiation_hierarchy(tmp_path):
    hits = _hits(_hierarchy(tmp_path), "leaf")
    # The reported location is the instantiation site in the parent module.
    assert hits["mid"] == (1, "instantiates", "L2")
    assert hits["top"] == (2, "instantiates", "L3")
    assert "other" not in hits


def test_instantiates_respects_the_depth_limit(tmp_path):
    hits = _hits(_hierarchy(tmp_path), "leaf", depth=1)
    assert "mid" in hits
    assert "top" not in hits


def test_walk_never_goes_down_to_the_instantiated_module(tmp_path):
    """`mid` does not change when `top` does: the edge is followed in reverse only."""
    hits = _hits(_hierarchy(tmp_path), "top")
    assert "mid" not in hits
    assert "leaf" not in hits


def test_relation_filter_still_excludes_instantiates(tmp_path):
    hits = _hits(_hierarchy(tmp_path), "leaf", relations={"calls"})
    assert hits == {}
