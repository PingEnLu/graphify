"""`other_relations` on an edge holds the sites of the edges that it replaced, since the
build keeps one edge per pair of nodes (#6281). The commands have to read them: a function
that calls the one written inside it is left with `contains`, and one that reads the table
it writes with `writes_to`.
"""
from __future__ import annotations

import io
import json

import pytest

from graphify import terse
from graphify.affected import affected_nodes, format_affected, load_graph
from graphify.build import build_from_json, edge_datas
from graphify.paths import replaced_edges
from graphify.serve import _neighbor_lines
from graphify.watch import _StoredSourcePaths, _rebuild_code


def _site(relation: str, line: int, file: str = "tool.py") -> dict:
    return {"relation": relation, "confidence": "EXTRACTED", "confidence_score": 1.0,
            "source_file": file, "source_location": f"L{line}"}


# main() contains step() and calls it twice, step() calls load(), bump() updates a table.
EDGES = [
    {"source": "tool_main", "target": "tool_step", **_site("contains", 6),
     "other_relations": [_site("calls", 12), _site("calls", 13)]},
    {"source": "tool_main", "target": "tool_unused", **_site("contains", 9)},
    {"source": "tool_step", "target": "tool_load", **_site("calls", 7)},
    {"source": "bump", "target": "counters", **_site("writes_to", 5, "counters.sql"),
     "other_relations": [_site("reads_from", 4, "counters.sql")]},
]
NODES = [
    {"id": nid, "label": label, "file_type": "code", "source_file": file, "source_location": f"L{line}"}
    for nid, label, file, line in [
        ("tool_main", "main()", "tool.py", 5), ("tool_step", "step()", "tool.py", 6),
        ("tool_unused", "unused()", "tool.py", 9), ("tool_load", "load()", "tool.py", 1),
        ("bump", "bump()", "counters.sql", 2), ("counters", "counters", "counters.sql", 1)]
]


@pytest.fixture()
def path(tmp_path):
    out = tmp_path / "graphify-out" / "graph.json"
    out.parent.mkdir()
    out.write_text(json.dumps({"directed": False, "multigraph": False, "graph": {}, "nodes": NODES, "links": EDGES}),
                   encoding="utf-8")
    return out


DAMAGED = (None, 5, True, "calls", {}, ["calls", {"source_location": "L4"}, {"relation": ["calls"]}])


def test_one_edge_for_each_relation():
    calls, reads = replaced_edges({"other_relations": [_site("calls", 12), _site("reads_from", 4), _site("calls", 13)]})
    assert (calls["relation"], calls["source_location"]) == ("calls", "L13")  # the strongest stands last
    assert [site["source_location"] for site in calls["also_seen"]] == ["L12"]
    assert reads == _site("reads_from", 4)
    for damaged in DAMAGED:
        assert replaced_edges({"other_relations": damaged}) == []


def test_the_containing_function_is_a_caller(path, monkeypatch):
    def ask(command: str, *names: str) -> list[str]:
        out = io.StringIO()
        assert terse.dispatch_terse(command, [*names, "--graph", str(path)], out=out, err=out) == terse.EXIT_OK
        return out.getvalue().splitlines()

    monkeypatch.setattr(terse, "_run_rg", lambda *args: [])
    assert ask("callers", "step")[:2] == ["tool.py:12  main()", "tool.py:13  main()"]
    assert ask("callees", "main") == ["tool.py:12  step()", "tool.py:13  step()"]
    assert [line.split("  ")[1] for line in ask("chain", "main", "load")] == ["main() -> step()", "step() -> load()"]


def test_the_containing_function_is_affected(path):
    graph = load_graph(path)

    def affected(seed: str, *relations: str) -> list[tuple]:
        hits = affected_nodes(graph, seed, relations=relations) if relations else affected_nodes(graph, seed)
        return [(graph.nodes[hit.node_id]["label"], hit.via_relation, hit.via_location, hit.depth) for hit in hits]

    assert affected("tool_step") == [("main()", "calls", "L13", 1)]
    assert affected("tool_load") == [("step()", "calls", "L7", 1), ("main()", "calls", "L13", 2)]
    assert affected("tool_unused") == affected("tool_step", "references") == []
    assert affected("counters", "reads_from") == [("bump()", "reads_from", "L4", 1)]
    assert affected("counters", "writes_to") == [("bump()", "writes_to", "L5", 1)]
    assert "- main() [calls] tool.py:L12,L13" in format_affected(graph, "step")


def test_a_function_in_a_table_still_belongs_to_its_file():
    """`HOOKS = [close]` leaves the pair with `indirect_call`."""
    graph = build_from_json({"nodes": [
        {"id": "pool", "label": "pool.py", "file_type": "code", "source_file": "pool.py", "source_location": "L1"},
        {"id": "pool_close", "label": "close()", "file_type": "code", "source_file": "pool.py", "source_location": "L3"},
        {"id": "app_stop", "label": "stop()", "file_type": "code", "source_file": "app.py", "source_location": "L3"},
    ], "edges": [
        {"source": "pool", "target": "pool_close", **_site("indirect_call", 7, "pool.py"),
         "other_relations": [_site("contains", 3, "pool.py")]},
        {"source": "app_stop", "target": "pool_close", **_site("calls", 4, "app.py")},
    ]}, directed=True)
    assert [hit.node_id for hit in affected_nodes(graph, "pool", depth=1)] == ["app_stop"]


def test_both_relations_are_shown(path):
    graph = load_graph(path)
    assert sorted(line.strip() for line in _neighbor_lines(graph, "tool_step")) == [
        "--> load() [calls] [EXTRACTED] at=tool.py:L7",
        "<-- main() [calls] [EXTRACTED] at=tool.py:L13",
        "<-- main() [contains] [EXTRACTED] at=tool.py:L6",
    ]
    assert len(_neighbor_lines(graph, "tool_step", "calls")) == 2


@pytest.mark.parametrize("directed", [False, True])
def test_the_direction_is_that_of_the_edge(directed):
    graph = build_from_json({"nodes": NODES, "edges": EDGES}, directed=directed)
    kept, call = edge_datas(graph, "tool_main", "tool_step")
    assert (kept["relation"], call["relation"]) == ("contains", "calls")
    assert (call["_src"], call["_tgt"]) == ("tool_main", "tool_step")
    assert len(edge_datas(graph, "tool_step", "tool_load")) == 1


def test_the_paths_of_the_sites_follow_a_moved_root(monkeypatch):
    paths = _StoredSourcePaths.__new__(_StoredSourcePaths)
    paths._rebased_cache = {}
    monkeypatch.setattr(paths, "_rebased_uncached", {"old/a.py": "new/a.py"}.get)
    edge = {**_site("contains", 1, "old/a.py"),
            "other_relations": [_site("calls", 5, "old/a.py"), _site("calls", 9, "old/a.py")]}
    paths.rebase_preserved(edge)
    assert [site["source_file"] for site in (edge, *edge["other_relations"])] == ["new/a.py"] * 3
    for damaged in DAMAGED:
        paths.rebase_preserved({**_site("contains", 1, "old/a.py"), "other_relations": damaged})


def test_a_changed_file_takes_its_sites_with_it(tmp_path):
    """The halves of a partial class: the edge is from Two.cs, and the call from One.cs."""
    one, two = tmp_path / "One.cs", tmp_path / "Two.cs"
    one.write_text("partial class Zeta { static int x = Make(); }\n", encoding="utf-8")
    two.write_text("partial class Zeta { static int Make() { return 1; } }\n", encoding="utf-8")
    assert _rebuild_code(tmp_path, no_cluster=True, acquire_lock=False)
    stored = tmp_path / "graphify-out" / "graph.json"
    graph = json.loads(stored.read_text(encoding="utf-8"))
    edge, = (link for link in graph["links"] if link["relation"] == "method")
    assert edge["source_file"] == "Two.cs"
    edge["other_relations"] = [_site("calls", 1, "One.cs"), _site("uses", 1, "Two.cs")]
    stored.write_text(json.dumps(graph), encoding="utf-8")

    one.write_text("partial class Zeta { static int x = 1; }\n", encoding="utf-8")
    assert _rebuild_code(tmp_path, changed_paths=[one], no_cluster=True, acquire_lock=False)
    graph = json.loads(stored.read_text(encoding="utf-8"))
    edge, = (link for link in graph["links"] if link["relation"] == "method")
    assert edge["other_relations"] == [_site("uses", 1, "Two.cs")]
