"""An answer of `query` that the budget cuts still has the relations of what was asked for.

The nodes of an answer come first and the edges after them. In a larger graph the nodes
often use up the budget, and the answer was a list of names without one relation.
"""
from __future__ import annotations

import networkx as nx
import pytest

from graphify.serve import _subgraph_to_text


def _graph() -> nx.DiGraph:
    """`load()` with two callers, `Store` with a hundred, and many nodes around."""
    graph = nx.DiGraph()

    def node(nid: str, **attributes) -> None:
        graph.add_node(nid, label=nid, source_file="store.py", source_location="L1", **attributes)

    def edge(source: str, target: str, relation: str) -> None:
        graph.add_edge(source, target, relation=relation, confidence="EXTRACTED",
                       source_file="store.py", source_location="L7")

    for nid in ("Store", "load()", "Base", "main()", "retry()", "store.py", *(f"helper_{n}()" for n in range(300))):
        node(nid)
    graph.add_node("re", label="re")
    edge("store.py", "Store", "contains")
    edge("Store", "load()", "method")
    edge("load()", "re", "imports")
    for n in range(100):
        edge(f"helper_{n}()", "Store", "references")
    edge("Store", "Base", "inherits")
    edge("main()", "load()", "calls")
    edge("retry()", "load()", "calls")
    return graph


def _answer(graph: nx.DiGraph, budget: int, seeds: list[str]) -> list[str]:
    return _subgraph_to_text(graph, set(graph), list(graph.edges), budget, seeds=seeds).splitlines()


def _related(lines: list[str]) -> list[str]:
    return [line.partition(" at=")[0].removeprefix("EDGE ").replace(" [EXTRACTED]", "")
            for line in lines if line.startswith("EDGE ")]


def test_a_cut_answer_has_the_relations_of_what_was_asked_for():
    """They stand after the seeds, the seeds in turn: `Store` with its hundred users
    does not push out who calls `load()`. A base class comes before a mention."""
    lines = _answer(_graph(), 400, ["Store", "load()"])
    assert lines[0].startswith("[!] TRUNCATED")
    kinds = [line.split()[0] for line in lines if line.startswith(("NODE ", "EDGE "))]
    assert kinds[:2] == ["NODE", "NODE"] and kinds[2] == "EDGE" and kinds[-1] == "NODE"
    related = _related(lines)
    assert related[:4] == ["Store --inherits--> Base", "main() --calls--> load()",
                           "helper_0() --references--> Store", "retry() --calls--> load()"]
    assert set(related[4:]) <= {f"helper_{n}() --references--> Store" for n in range(1, 100)}


def test_what_the_answer_leaves_out():
    """A file or a class would fill the room with its own members, and `import re` is
    about another project."""
    lines = _answer(_graph(), 400, ["load()", "store.py"])
    assert _related(lines) == ["main() --calls--> load()", "retry() --calls--> load()"]


def test_importers_of_an_outside_module_are_shown_if_it_was_asked_for():
    assert _related(_answer(_graph(), 400, ["re"])) == ["load() --imports--> re"]


@pytest.mark.parametrize("seeds", [["load()", "re"], ["re", "load()"]])
def test_what_joins_two_matched_nodes_comes_first(seeds):
    """It answers "does load import re", so it must be neither cut nor left out."""
    graph = _graph()
    for n in range(100):
        graph.add_edge(f"helper_{n}()", "re", relation="imports", confidence="EXTRACTED",
                       source_file="store.py", source_location="L7")
    assert _related(_answer(graph, 400, seeds))[0] == "load() --imports--> re"


@pytest.mark.parametrize("budget", [150, 400, 1000, 3000])
def test_the_answer_keeps_to_its_budget_and_counts_right(budget):
    lines = _answer(_graph(), budget, ["Store", "load()"])
    body = [line for line in lines if line.startswith(("NODE ", "EDGE "))]
    assert sum(len(line) + 1 for line in body) <= budget * 3 + 1
    nodes = [line for line in body if line.startswith("NODE ")]
    # A hundred mentions of `Store`, its base class and two calls of `load()`.
    assert f"showing {len(nodes)} of 307 nodes and {len(_related(lines))} of 103 relations of the matched " in lines[0]
    assert f"{307 - len(nodes)} more nodes cut" in lines[-1]
    # Half of the room is for the nodes around the seeds.
    assert sum(len(line) + 1 for line in nodes) > sum(len(line) + 1 for line in body if line not in nodes) * 0.9


def test_seeds_that_fill_the_budget_leave_room_for_nothing_else():
    lines = _answer(_graph(), 20, ["Store", "load()", "main()"])
    assert [line.split()[1] for line in lines if line.startswith("NODE ")] == ["Store", "load()", "main()"]
    assert not _related(lines) and "and 0 of 103 relations" in lines[0]


def test_nodes_without_relations_are_no_reason_to_count_any():
    graph = _graph()
    graph.remove_edges_from(list(graph.edges))
    assert "showing" in (notice := _answer(graph, 400, ["load()"])[0]) and "relations" not in notice


def test_an_answer_that_fits_is_as_before():
    graph = _graph()
    graph.remove_nodes_from([nid for nid in graph if nid.startswith("helper_")])
    lines = _answer(graph, 2000, ["load()"])
    kinds = [line.split()[0] for line in lines]
    assert kinds == ["NODE"] * 7 + ["EDGE"] * 6
