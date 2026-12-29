"""`import "DPI-C"` declares a function that is written in C, and `export "DPI-C"`
lets C call one that is written in SystemVerilog (IEEE 1800-2017, clause 35)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphify.affected import format_affected
from graphify.build import build_from_json
from graphify.extract import extract


@pytest.fixture(autouse=True)
def no_failure(caplog):
    """extract() goes on without these links if the resolution fails."""
    yield
    messages = [record.getMessage() for when in ("setup", "call") for record in caplog.get_records(when)]
    assert not [message for message in messages if "resolution failed" in message]


def _write(root: Path, files: dict[str, str]) -> list[Path]:
    for name, source in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(source, encoding="utf-8")
    return [root / name for name in files]


def _graph(root: Path, files: dict[str, str]):
    result = extract(_write(root, files), root=root, cache_root=root, parallel=False)
    nodes = {node["id"] for node in result["nodes"]}
    links = [edge for edge in result["edges"] if edge.get("context") == "dpi"]
    assert all({edge["source"], edge["target"]} <= nodes for edge in links)
    assert all((edge["confidence"] == "EXTRACTED") == (edge["confidence_score"] == 1) for edge in links)
    return build_from_json(result, directed=True, root=root)


def _calls(root: Path, files: dict[str, str]) -> dict[tuple[str, str], tuple[float, str]]:
    """(caller, callee) -> score and place of the calls from one language to the other,
    in the graph: the build drops calls between two languages that are mere guesses."""
    graph = _graph(root, files)

    def name(nid: str) -> str:
        return f"{graph.nodes[nid]['source_file']}:{graph.nodes[nid]['label'].strip('.()')}"

    return {
        (name(caller), name(callee)): (e["confidence_score"], f"{e['source_file']}:{e['source_location'][1:]}")
        for caller, callee, e in graph.edges(data=True) if e["relation"] == "calls"
        and Path(graph.nodes[caller]["source_file"]).suffix[1] != Path(graph.nodes[callee]["source_file"]).suffix[1]
    }


MODEL = {
    "tb/model_pkg.sv": """\
package model_pkg;
  import "DPI-C" function int model_step(input int unsigned a);
  import "DPI-C" context c_reset = function void model_reset();
  import "DPI" task model_wait(input int cycles);
  import "DPI-C" pure function real sin(input real x);
  export "DPI-C" function sv_log;
  export "DPI-C" c_tick = task sv_tick;
  function void sv_log(int n);
  endfunction
  task sv_tick();
  endtask
  function void not_exported();
  endfunction
endpackage
""",
    "model/model.c": """\
static int state;
int model_step(unsigned int a) { sv_log(a); return state += a; }
void c_reset(void) { state = 0; not_exported(); }
void model_wait(int cycles) {
  while (cycles--)
    c_tick();
}
void model_reset(void) { }
""",
}


def test_both_directions(tmp_path):
    assert _calls(tmp_path, MODEL) == {
        ("tb/model_pkg.sv:model_step", "model/model.c:model_step"): (1.0, "tb/model_pkg.sv:2"),
        ("tb/model_pkg.sv:model_reset", "model/model.c:c_reset"): (1.0, "tb/model_pkg.sv:3"),
        ("tb/model_pkg.sv:model_wait", "model/model.c:model_wait"): (1.0, "tb/model_pkg.sv:4"),
        ("model/model.c:model_step", "tb/model_pkg.sv:sv_log"): (1.0, "model/model.c:2"),
        ("model/model.c:model_wait", "tb/model_pkg.sv:sv_tick"): (1.0, "model/model.c:6"),
    }


IMPORT = 'package p;\n  import "DPI-C" function int step(int a);\nendpackage\n'
BODY = "int step(int a) { return a; }\n"


@pytest.mark.parametrize("files, expected", [
    pytest.param({"a/c/step.c": BODY, "b/step.cc": BODY}, {"a/c/step.c": 0.75}, id="the nearest of two"),
    pytest.param({"b/step.c": BODY, "c/step.cc": BODY}, {}, id="two that are equally near"),
    pytest.param({"a/dpi.h": "int step(int a);\n", "b/step.cc": BODY}, {"b/step.cc": 1.0}, id="a prototype is none"),
    pytest.param({"a/dpi.h": "static inline int step(int a) { return a; }\n"}, {"a/dpi.h": 1.0}, id="body in a header"),
    pytest.param({"a/model.cpp": "struct model { int step(int a) { return a; } };\n"}, {}, id="a method is no C function"),
    pytest.param({"a/step.py": "def step(a):\n    return a\n"}, {}, id="another language"),
])
def test_which_function_an_import_means(tmp_path, files, expected):
    calls = _calls(tmp_path, {"a/tb/p.sv": IMPORT, **files})
    assert {callee.partition(":")[0]: score for (_, callee), (score, _) in calls.items()} == expected


@pytest.mark.parametrize("files, is_call", [
    ({"f.cpp": "void f() { sv_log(1); }\n"}, True),
    ({"f.cpp": "void f(logger *l) { l->sv_log(1); }\n"}, False),
    ({"f.cpp": "void f() { sv_log(1); }\n", "log.cpp": "void sv_log(int n) { }\n"}, False),
    ({"f.py": "def f():\n    sv_log(1)\n"}, False),
])
def test_what_calls_an_exported_function(tmp_path, files, is_call):
    pkg = 'package p;\n  export "DPI-C" function sv_log;\n  function void sv_log(int n); endfunction\nendpackage\n'
    assert _calls(tmp_path, {"p.sv": pkg, **files}) == (
        {("f.cpp:f", "p.sv:sv_log"): (1.0, "f.cpp:1")} if is_call else {})


def test_a_change_in_c_affects_the_testbench(tmp_path):
    graph = _graph(tmp_path, {
        "tb/step.sv": """\
module tb;
  import "DPI-C" function int step(int a);
  function int run(); return step(1); endfunction
endmodule
""",
        "tb/step.c": "static int advance(int a) { return a + 1; }\nint step(int a) { return advance(a); }\n",
    })
    hits = format_affected(graph, "advance()", depth=3).splitlines()
    assert [hit for hit in hits if hit.startswith("- run() [calls") and hit.endswith("] tb/step.sv:L3")]


def _build(root: Path, files: dict[str, str], changed: str | None = None) -> tuple[set, set]:
    """The stored graph, of a full build or after an update."""
    from graphify.watch import _rebuild_code

    _write(root, files)
    if changed and changed not in files:
        (root / changed).unlink()
    assert _rebuild_code(root, changed_paths=[root / changed] if changed else None,
                         no_cluster=True, acquire_lock=False, force=changed is None)
    graph = json.loads((root / "graphify-out" / "graph.json").read_text(encoding="utf-8"))
    return ({(n["id"], n["label"]) for n in graph["nodes"]},
            {(e["source"], e["relation"], e["target"], e["source_file"], e["source_location"]) for e in graph["links"]})


@pytest.mark.parametrize("name", MODEL)
def test_an_update_gives_the_graph_of_a_full_build(tmp_path, name):
    design, without = tmp_path / "design", {other: text for other, text in MODEL.items() if other != name}
    full = _build(design, MODEL)
    assert _build(design, {**MODEL, name: MODEL[name] + "\n"}, name) == full
    assert _build(design, without, name) == _build(tmp_path / "without", without) != full
    assert _build(design, MODEL, name) == full


def test_an_update_after_an_export_is_gone(tmp_path):
    name = "tb/model_pkg.sv"
    without = {**MODEL, name: "".join(line for line in MODEL[name].splitlines(True) if "export" not in line)}
    full = _build(tmp_path / "design", MODEL)
    assert _build(tmp_path / "design", without, name) == _build(tmp_path / "without", without) != full
    assert _build(tmp_path / "design", MODEL, name) == full
