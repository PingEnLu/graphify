"""Answers name a method with its class: `Widget.run()`, not `.run()`.

Where every class has a `run()`, `.run()` says nothing, and no command accepts it:
`callers run` is ambiguous, `callers Widget.run` is not.
"""
from __future__ import annotations

import io
import json

import networkx as nx
import pytest
from networkx.readwrite import json_graph

from graphify.affected import format_affected
from graphify.build import build_from_json, member_label
from graphify.extract import extract
from graphify.serve import _neighbor_lines, _query_graph_text, _shortest_path_text
from graphify.terse import dispatch_terse

SOURCE = """\
class Engine:
    def start(self): pass

class Car:
    def __init__(self, engine: Engine):
        self.engine = engine

    def start(self):
        self.engine.start()

class Driver:
    def go(self, car: Car):
        car.start()
"""


@pytest.fixture
def graph(tmp_path):
    source = tmp_path / "app.py"
    source.write_text(SOURCE, encoding="utf-8")
    return build_from_json(extract([source], cache_root=tmp_path, parallel=False), directed=True)


def _id(graph, name: str) -> str:
    return next(nid for nid in graph if member_label(graph, nid) == name)


def _terse(graph, tmp_path, command: str, *args: str) -> list[str]:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(json_graph.node_link_data(graph, edges="links")), encoding="utf-8")
    out = io.StringIO()
    assert dispatch_terse(command, [*args, "--graph", str(path)], out=out, err=out) == 0, out.getvalue()
    return [" ".join(line.split()[:4]) for line in out.getvalue().splitlines() if line.startswith("app.py")]


def test_callers_callees_and_chain(graph, tmp_path):
    assert _terse(graph, tmp_path, "callers", "Car.start") == ["app.py:13 Driver.go()"]
    assert _terse(graph, tmp_path, "callees", "Car.start") == ["app.py:9 Engine.start()"]
    assert _terse(graph, tmp_path, "chain", "Driver.go", "Engine.start") == [
        "app.py:13 Driver.go() -> Car.start()", "app.py:9 Car.start() -> Engine.start()"]


def test_affected_path_and_neighbors(graph):
    start = _id(graph, "Engine.start()")
    assert "- Car.start() [calls]" in format_affected(graph, "Engine.start")
    assert "Driver.go() --calls" in _shortest_path_text(graph, {"source": "Driver.go", "target": "Engine.start"})
    assert any(line.startswith("  <-- Driver.go() [calls]") for line in _neighbor_lines(graph, _id(graph, "Car.start()")))


@pytest.mark.parametrize("question", ["who starts the Engine", "who calls Engine.start"])
def test_query(graph, question):
    """The word `calls` leaves only the calls to look at, and not who has which method."""
    text = _query_graph_text(graph, question)
    assert "EDGE Car.start() --calls" in text
    assert "NODE Car.start() [" in text
    assert "--> Engine.start()" in text


@pytest.mark.parametrize("name", ["Npm.#load()", "Npm.$data()", "Npm.$data"])
def test_a_printed_name_is_accepted_in_javascript(tmp_path, name):
    source = tmp_path / "npm.js"
    source.write_text("""\
class Npm {
  #load() { return 1; }
  $data() { return 2; }
  exec() { return this.#load() + this.$data(); }
}
""", encoding="utf-8")
    graph = build_from_json(extract([source], cache_root=tmp_path, parallel=False), directed=True)
    assert f"--> {name.removesuffix('()')}() [calls]" in "\n".join(_neighbor_lines(graph, _id(graph, "Npm.exec()")))
    assert "- Npm.exec() [calls]" in format_affected(graph, name)


@pytest.mark.parametrize("kind", [nx.DiGraph, nx.MultiDiGraph, nx.Graph])
def test_member_label(kind):
    graph = kind()
    graph.add_node("w", label="Widget")
    graph.add_node("g", label="Gadget")
    for nid, label in [("run", ".run()"), ("shared", ".shared()"), ("loose", ".loose()"), ("f", "f()"), (0, 0), ("n", "")]:
        graph.add_node(nid, label=label)
    for source, target in [("w", "run"), ("w", "shared"), ("g", "shared")]:
        graph.add_edge(source, target, relation="method", _src=source, _tgt=target)
    graph.add_edge("f", "run", relation="calls", _src="f", _tgt="run")
    assert [member_label(graph, nid) for nid in ("run", "shared", "loose", "f", "w", 0, "n")] == [
        "Widget.run()", ".shared()", ".loose()", "f()", "Widget", "0", "n"]
