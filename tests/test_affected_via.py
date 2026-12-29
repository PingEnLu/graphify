"""`affected` names the node that an indirect hit leads to.

Two steps away from the seed, `calls` is a call of the node in between. Without its
name, `- main() [calls] main.py:L9` reads as if `main()` called the seed there.
"""
from __future__ import annotations

import networkx as nx

from graphify.affected import affected_nodes, format_affected


def _graph(*edges: tuple[str, str, str]) -> nx.DiGraph:
    g = nx.DiGraph()
    for line, (src, tgt, rel) in enumerate(edges, 1):
        for nid in (src, tgt):
            if nid not in g:
                g.add_node(nid, label=f".{nid.partition('.')[2]}()" if "." in nid else nid)
        g.add_edge(src, tgt, relation=rel, source_file=f"{src.partition('.')[0]}.py", source_location=f"L{line}")
    return g


def _lines(g: nx.DiGraph, seed: str, depth: int = 2) -> list[str]:
    return [line for line in format_affected(g, seed, depth=depth).splitlines() if line.startswith("- ")]


def test_an_indirect_hit_names_the_node_in_between():
    g = _graph(("agent", "Config", "references"), ("env", "agent", "calls"), ("test", "env", "inherits"))
    assert _lines(g, "Config", depth=3) == [
        "- agent [references] agent.py:L1",
        "- env [calls agent] env.py:L2",
        "- test [inherits env] test.py:L3",
    ]


def test_a_use_of_a_member_is_a_use_of_the_class():
    g = _graph(("Store", "Store.save", "method"), ("flush", "Store.save", "calls"), ("main", "flush", "calls"))
    assert _lines(g, "Store") == [
        "- flush [calls] flush.py:L2",
        "- main [calls flush] main.py:L3",
    ]


def test_a_node_with_both_ways_is_a_direct_hit():
    g = _graph(("agent", "Config", "references"), ("env", "agent", "calls"), ("env", "Config", "references"))
    assert _lines(g, "Config") == [
        "- agent [references] agent.py:L1",
        "- env [references] env.py:L3",
    ]


def test_the_caller_of_an_overridden_method_calls_that_one():
    g = _graph(
        ("Visitor", "Visitor.head", "method"),
        ("Impl", "Impl.head", "method"),
        ("Impl", "Visitor", "implements"),
        ("walk", "Visitor.head", "calls"),
        ("main", "walk", "calls"),
    )
    assert {h.node_id: h.via_node for h in affected_nodes(g, "Impl.head")} == {"walk": "Visitor.head", "main": "walk"}
