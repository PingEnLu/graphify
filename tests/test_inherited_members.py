"""`Worker.run` names a method that `Worker` inherits, too.

The reader of `worker.run()` does not know that a base class declares `run()`, and
"not found" says that there is no such method.
"""
from __future__ import annotations

import io

import networkx as nx
import pytest

from graphify.affected import affected_nodes, resolve_seed
from graphify.build import build_from_json
from graphify.export import to_json
from graphify.extract import extract
from graphify.serve import _find_node, _no_member_match_message
from graphify.terse import EXIT_AMBIGUOUS, EXIT_NOT_FOUND, EXIT_OK, dispatch_terse

FILES = {
    "base.py": """\
class Base:
    def run(self):
        self.step()

    def step(self):
        pass


class Mixin:
    def stop(self):
        pass


class OtherMixin:
    def stop(self):
        pass
""",
    "jobs.py": """\
from base import Base, Mixin, OtherMixin


class Worker(Base):
    pass


class Timed(Worker):
    def step(self):
        wait()


class Late(Timed):
    pass


class Both(Mixin, OtherMixin):
    pass


def wait():
    pass
""",
    "Shape.java": "class Shape { void draw() { } }\nclass Circle extends Shape { }\n",
    "shapes.ts": "class Item { paint() { } }\nclass Box extends Item { }\n",
    "Panel.cs": "class Panel { public void Show() { } }\nclass Dialog : Panel { }\n",
    # Reader.close() runs, the interface next to it only declares it.
    "Reader.java": """\
interface Closer { void close(); }
class Source { void close() { } }
class Pipe extends Source { }
class Reader extends Pipe implements Closer { }
class Empty implements Closer { }
""",
    # Python takes C.go() for D and not the nearer or the first one, and for E it is A.go().
    "order.py": """\
class A:
    def go(self): pass

class B(A): pass

class C(A):
    def go(self): pass

class D(B, C): pass

class Other:
    def go(self): pass

class E(B, Other): pass
""",
    "dog.rb": """\
module Barks
  def bark = "woof"
end
class Animal
  def bark = ""
  def eat = 1
end
class Dog < Animal
  include Barks
end
class Toy
  include Barks
end
""",
    # Two classes of one name
    "web.py": "class WebBase:\n    def handle(self): pass\n\nclass Handler(WebBase): pass\n",
    "queue_.py": """\
class QueueRoot:
    def handle(self): pass

class QueueBase(QueueRoot): pass

class Handler(QueueBase): pass
""",
}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    for name, text in FILES.items():
        (root / name).write_text(text, encoding="utf-8")
    graph = build_from_json(extract([root / name for name in FILES], cache_root=root, parallel=False))
    (root / "graphify-out").mkdir(exist_ok=True)
    to_json(graph, {}, str(root / "graphify-out" / "graph.json"))
    return root, graph


def _ask(project, *command: str) -> tuple[int, list[str], list[str]]:
    out, err = io.StringIO(), io.StringIO()
    graph = str(project[0] / "graphify-out" / "graph.json")
    code = dispatch_terse(command[0], [*command[1:], "--graph", graph], out=out, err=err)
    return code, out.getvalue().splitlines(), err.getvalue().splitlines()


@pytest.mark.parametrize("name, place, note", [
    ("Worker.run", "base.py:2", "note: Worker inherits run() from Base"),
    ("Late.run()", "base.py:2", "note: Late inherits run() from Base"),
    # The nearest class that declares it, not the first of all.
    ("Late.step", "jobs.py:9", "note: Late inherits step() from Timed"),
    # The file is the one of the class that was asked for.
    ("jobs.py:Worker.step", "base.py:5", "note: Worker inherits step() from Base"),
    ("Circle.draw", "Shape.java:1", "note: Circle inherits draw() from Shape"),
    ("Box.paint", "shapes.ts:1", "note: Box inherits paint() from Item"),
    ("Dialog.Show", "Panel.cs:1", "note: Dialog inherits Show() from Panel"),
    ("Reader.close", "Reader.java:2", "note: Reader inherits close() from Source"),
    ("Empty.close", "Reader.java:1", "note: Empty inherits close() from Closer"),
    ("D.go", "order.py:7", "note: D inherits go() from C"),
    ("Dog.eat", "dog.rb:6", "note: Dog inherits eat() from Animal"),
    ("Toy.bark", "dog.rb:2", "note: Toy inherits bark() from Barks"),
    ("queue_.py:Handler.handle", "queue_.py:2", "note: Handler inherits handle() from QueueRoot"),
])
def test_an_inherited_method_is_found(project, name, place, note):
    code, out, err = _ask(project, "def", name)
    assert (code, [line.split("  ")[0] for line in out], err) == (EXIT_OK, [place], [note])


@pytest.mark.parametrize("name, place", [("Timed.step", "jobs.py:9"), ("Base.run", "base.py:2")])
def test_a_method_of_its_own_comes_first(project, name, place):
    code, out, err = _ask(project, "def", name)
    assert (code, [line.split("  ")[0] for line in out], err) == (EXIT_OK, [place], [])


def test_the_other_commands_go_on_from_there(project):
    code, out, err = _ask(project, "callees", "Worker.run")
    assert (code, [line.split("  ")[0] for line in out]) == (EXIT_OK, ["base.py:3"])
    assert err == ["note: Worker inherits run() from Base"]
    code, out, err = _ask(project, "chain", "Worker.run", "Worker.step")
    assert (code, len(out)) == (EXIT_OK, 1)
    assert err == ["note: Worker inherits run() from Base", "note: Worker inherits step() from Base"]


@pytest.mark.parametrize("name, places, bases", [
    ("Both.stop", ["base.py:10", "base.py:15"], ["Mixin", "OtherMixin"]),
    ("E.go", ["order.py:2", "order.py:12"], ["A", "Other"]),
    ("Dog.bark", ["dog.rb:2", "dog.rb:5"], ["Animal", "Barks"]),
    ("Handler.handle", ["queue_.py:2", "web.py:2"], ["QueueRoot", "WebBase"]),
])
def test_without_a_single_answer_all_are_named(project, name, places, bases):
    code, out, err = _ask(project, "def", name)
    cls, member = name.split(".")
    assert (code, [line.split("  ")[0] for line in out]) == (EXIT_OK, places)
    assert err == [f"note: {cls} inherits {member}() from {base}" for base in bases]
    assert _ask(project, "callers", name)[0] == EXIT_AMBIGUOUS


@pytest.mark.parametrize("name", ["Worker.stop", "Nobody.run", "base.py:Worker.run"])
def test_what_no_base_class_declares_is_not_found(project, name):
    code, out, err = _ask(project, "def", name)
    assert (code, out) == (EXIT_NOT_FOUND, []) and err[0].startswith("not found")


@pytest.mark.parametrize("directed", [False, True])
def test_the_name_lookup_of_the_graph_knows_them_too(project, directed):
    graph = project[1].to_directed() if directed else project[1]

    def places(name: str) -> list[tuple]:
        return [(graph.nodes[nid]["label"], graph.nodes[nid]["source_location"]) for nid in _find_node(graph, name)]

    assert places("Worker.run") == [(".run()", "L2")]
    assert places("Dialog.Show") == [("Panel.Show()", "L1")]  # the label has the class
    assert places("Late.step") == [(".step()", "L9")]
    assert sorted(places("Both.stop")) == [(".stop()", "L10"), (".stop()", "L15")]
    assert places("Reader.close") == [(".close()", "L2")]
    assert places("Toy.bark") == [(".bark()", "L2")]
    assert sorted(places("Handler.handle")) == [(".handle()", "L2"), (".handle()", "L2")]
    assert "No node matching 'Timed.stop' found" in (_no_member_match_message(graph, "Timed.stop") or "")


def test_affected_takes_an_inherited_method(project):
    seed = resolve_seed(project[1], "Worker.step") or ""
    assert project[1].nodes[seed]["source_file"] == "base.py"
    assert affected_nodes(project[1], seed)


def test_classes_that_derive_from_each_other_do_not_hang():
    graph = nx.DiGraph()
    for name in ("A", "B"):
        graph.add_node(name, label=name, source_file="x.py")
    graph.add_node("run", label=".run()", source_file="y.py")
    graph.add_edge("A", "B", relation="inherits")
    graph.add_edge("B", "A", relation="inherits")
    assert _find_node(graph, "A.run") == []
