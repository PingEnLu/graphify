"""`Motor::start` is how C++, Rust, PHP and Ruby name a member, and what is copied from the code."""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest
from networkx.readwrite import json_graph

from graphify.affected import resolve_seed
from graphify.build import build_from_json
from graphify.extract import extract
from graphify.serve import _find_node, _resolve_path_endpoint
from graphify.terse import EXIT_NOT_FOUND, EXIT_OK, TerseGraph, dispatch_terse, resolve

FILES = {
    "motor.cpp": """\
class Motor {
public:
    void start() {}
    void stop() {}
};
class Pump {
public:
    void start() {}
};
int main() { Motor m; m.start(); }
template <class T> void run(T &x) { x.start(); }
""",
    "config.rs": """\
pub enum Mode { Fast, Slow }
pub struct Config { port: u16 }
impl Config { pub fn load(&self) -> u16 { self.port } }
pub fn load(path: &str) -> u16 { path.len() as u16 }
""",
    "shop.rb": """\
module Shop
  class Cart
    def add(x) = x
  end
end
class Shop::Order
  def add(x) = x
end
""",
    "tree.py": """\
class Oak:
    class Leaf:
        def fall(self): pass

class Elm:
    class Leaf:
        def fall(self): pass
""",
}


def _graph(root: Path, files: dict[str, str]):
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    return build_from_json(extract([root / name for name in files], root=root, cache_root=root, parallel=False),
                           directed=True, root=root)


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    return _graph(tmp_path_factory.mktemp("project"), FILES)


def _ask(graph, command: str, name: str, folder: Path) -> tuple[int, list[str]]:
    path = folder / "graph.json"
    path.write_text(json.dumps({**json_graph.node_link_data(graph, edges="links"), "graph": {}}), encoding="utf-8")
    out = io.StringIO()
    code = dispatch_terse(command, [name, "--graph", str(path)], out=out, err=io.StringIO())
    return code, out.getvalue().splitlines()


def _def(graph, name: str, folder: Path) -> tuple[int, list[str]]:
    code, lines = _ask(graph, "def", name, folder)
    return code, [line.split()[0] for line in lines]


@pytest.mark.parametrize("name, places", [
    ("Motor::start", ["motor.cpp:3"]),
    ("Motor::start()", ["motor.cpp:3"]),
    ("Motor.start", ["motor.cpp:3"]),
    ("motor.cpp:Motor::start", ["motor.cpp:3"]),
    ("Oak.Leaf.fall", ["tree.py:3"]),
    ("Elm::Leaf::fall", ["tree.py:7"]),
    ("Elm.Leaf", ["tree.py:6"]),
    ("Leaf.fall", ["tree.py:3", "tree.py:7"]),
    ("Mode::Fast", ["config.rs:1"]),
    ("Config::load", ["config.rs:3"]),
    ("Shop::Cart::add", ["shop.rb:3"]),
    ("Shop::Order::add", ["shop.rb:7"]),
])
def test_the_terse_commands_find(graph, tmp_path, name, places):
    assert _def(graph, name, tmp_path) == (EXIT_OK, places)


@pytest.mark.parametrize("name", [
    "Motor::nothing", "Nothing::start", "Pump::stop", "Nothing.Leaf.fall", "Oak.Twig.fall", "tree.py:Motor::start",
    "config::load", "py.Oak",
])
def test_a_qualifier_that_does_not_fit_finds_nothing(graph, tmp_path, name):
    assert _def(graph, name, tmp_path) == (EXIT_NOT_FOUND, [])


def test_a_method_goes_before_keys_and_headings(tmp_path):
    """These are nested like the members of a class."""
    graph = _graph(tmp_path, {
        "motor.cpp": FILES["motor.cpp"], "limits.yml": "Motor:\n  start: 1\n  speed: 2\n",
        "api.md": "# API\n\n## Motor\n\n### start\n\nText.\n\n### brake\n\nText.\n"})
    assert _def(graph, "Motor.start", tmp_path) == (EXIT_OK, ["motor.cpp:3"])
    assert _def(graph, "Motor.speed", tmp_path) == (EXIT_OK, ["limits.yml:3"])
    assert _def(graph, "Motor.brake", tmp_path) == (EXIT_NOT_FOUND, [])


@pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")
def test_callers_searches_the_text_for_the_member(graph, tmp_path):
    (tmp_path / "motor.cpp").write_text(FILES["motor.cpp"], encoding="utf-8")
    code, lines = _ask(graph, "callers", "Motor::start", tmp_path)
    assert (code, lines) == _ask(graph, "callers", "Motor.start", tmp_path)
    assert "  motor.cpp:11  template <class T> void run(T &x) { x.start(); }" in lines


def test_the_other_commands_find_a_member_too(graph):
    start = next(n for n, d in graph.nodes(data=True) if d["label"] == ".start()" and "motor_motor" in n)
    assert _find_node(graph, "Motor::start") == [start]
    assert resolve_seed(graph, "Motor::start") == start
    assert _resolve_path_endpoint(graph, "Motor::start")[0] == start
    for name in ("Motor::nothing", "config::load"):  # the function of the module, and not Config.load()
        assert _find_node(graph, name) == []
        assert "found" in (_resolve_path_endpoint(graph, name)[2] or "")


@pytest.mark.parametrize("name", ["main.step", "main::step"])
def test_a_function_inside_a_function_is_a_member_too(tmp_path, name):
    graph = _graph(tmp_path, {"tool.py": "def main():\n    def step(): pass\n    step()\n"})
    assert _def(graph, name, tmp_path) == (EXIT_OK, ["tool.py:2"])
    assert [graph.nodes[nid]["label"] for nid in _find_node(graph, name)] == ["step()"]


def test_a_label_that_has_the_colons_itself_is_found_as_it_is():
    nodes = [{"id": "a", "label": "net::connect()", "source_file": "a.rs", "source_location": "L1"},
             {"id": "b", "label": "connect()", "source_file": "b.rs", "source_location": "L1"}]
    graph = TerseGraph({"nodes": nodes, "links": []}, Path("."))
    assert [node["id"] for node in resolve(graph, "net::connect")] == ["a"]
