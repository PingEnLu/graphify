"""The rg cross-check of `callers` reports a line only if the graph lacks the call.

An agent is told to trust it ("so do not grep again"), so a line that is no miss,
or an "rg agrees" over a miss, is a wrong answer.
"""
from __future__ import annotations

import io
import shutil
from pathlib import Path

import pytest

from graphify.build import build_from_json
from graphify.export import to_json
from graphify.extract import extract
from graphify.terse import EXIT_OK, TerseGraph, cmd_callers, dispatch_terse

needs_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")


def _callers(root: Path, name: str, files: dict[str, str], out_dir: str = "graphify-out") -> list[str]:
    """What `graphify callers NAME` prints for a project of these files."""
    for path, text in files.items():
        (root / path).write_text(text, encoding="utf-8")
    result = extract([root / path for path in files], cache_root=root, parallel=False)
    graph = root / out_dir / "graph.json"
    graph.parent.mkdir(exist_ok=True)
    to_json(build_from_json(result, directed=True), {}, str(graph))
    if out_dir != "graphify-out":
        (graph.parent / ".graphify_root").write_text(str(root), encoding="utf-8")
    return _ask(graph, name)


def _ask(graph: Path, name: str) -> list[str]:
    out, err = io.StringIO(), io.StringIO()
    assert dispatch_terse("callers", [name, "--graph", str(graph)], out=out, err=err) == EXIT_OK, err.getvalue()
    return out.getvalue().splitlines()


@needs_rg
@pytest.mark.parametrize("out_dir", ["graphify-out", "out-feature"])
def test_the_graph_is_no_caller(tmp_path, out_dir):
    """A shell function has the label `build_all()`, and a call of it no parentheses:
    the only text that looked like a call was graph.json itself."""
    lines = _callers(tmp_path, "build_all", {
        "run.sh": "build_all() {\n  echo building\n}\nmain() {\n  build_all\n}\n",
    }, out_dir)
    assert lines == ["run.sh:5  main()", "rg agrees"]


@needs_rg
def test_a_call_of_another_class_is_no_miss(tmp_path):
    lines = _callers(tmp_path, "Reader.close", {"app.py": """\
class Reader:
    def close(self): pass

class Writer:
    def close(self): pass

def close(): pass

def load(reader: Reader):
    reader.close()

def store(writer: Writer, other):
    writer.close()
    other.close()

def dump(writer: Writer):
    writer.close()
    close()
"""})
    assert lines == [
        "app.py:10  load()",
        "note: 3 more call line(s) lead to another close: Writer.close (2), app.py:close (1)",
        "rg found 1 call line(s) the graph has no edge for (graph-miss):",
        "  app.py:14  other.close()",
    ]


@needs_rg
def test_the_others_are_named_in_a_fixed_order(tmp_path):
    """Those with most calls first; rg finds the files in any order."""
    names = "HGFEDCBA"
    classes = "".join(f"class {n}:\n    def close(self): pass\n" for n in names)
    calls = "".join(f"def f{n}(x: {n}):\n    x.close()\n" for n in names[1:] + "A")
    lines = _callers(tmp_path, "H.close", {"app.py": classes + calls.replace("def fA", "def gA", 1)})
    assert lines == ["note: 8 more call line(s) lead to another close: "
                     "A.close (2), B.close (1), C.close (1), D.close (1), E.close (1) and 2 more", "rg agrees"]


@needs_rg
@pytest.mark.parametrize("asked, ext, text, other", [
    ("a.py:Log", "py", "class Log:\n    def __init__(self, x): pass\n\ndef load():\n    return Log(1)\n",
     "Log: b.py:Log (1)"),
    # a class and its constructor, with an edge to each
    ("a.cs:Log", "cs", "class Log {\n  public Log(int x) {}\n}\nclass App {\n  Log Load() { return new Log(1); }\n}\n",
     "Log: b.cs:Log (1)"),
    ("Log.__init__", "py", "class Base:\n    def __init__(self): pass\n\nclass Log(Base):\n"
     "    def __init__(self):\n        super().__init__()\n", "__init__: Base.__init__ (1)"),
])
def test_another_constructor_is_named_as_it_was_asked_for(tmp_path, asked, ext, text, other):
    files = {f"a.{ext}": text} if asked.startswith("Log") else {f"{name}.{ext}": text for name in "ab"}
    assert f"note: 1 more call line(s) lead to another {other}" in _callers(tmp_path, asked, files)


@needs_rg
@pytest.mark.parametrize("line, is_miss", [
    ("writer.close(); other.close()", True),  # only the first one has an edge
    ("other.close(writer.close())", True),
    ("pool.submit(close, other.close())", True),  # a callback is no call here
    ("writer.close(); table.close()", False),  # two edges, to two other classes
    ("writer.close(); reader.close()", False),  # listed as a caller already
    ("def shut(): (writer.close(), other.close())", True),  # an edge of main() and one of shut()
])
def test_two_calls_on_one_line(tmp_path, line, is_miss):
    lines = _callers(tmp_path, "Reader.close", {"app.py": f"""\
class Reader:
    def close(self): pass

class Writer:
    def close(self): pass

class Table:
    def close(self): pass

def close(): pass

def main(reader: Reader, writer: Writer, table: Table, other, pool):
    {line}
"""})
    assert lines[-1] == (f"  app.py:13  {line}" if is_miss else "rg agrees")


@needs_rg
def test_a_declaration_is_no_miss(tmp_path):
    """A declaration is known by its node, whatever stands in front of the name.
    What else is on its line is not."""
    lines = _callers(tmp_path, "Door.shut", {"App.java": """\
class Door {
    void shut() {}
}
class Gate {
    synchronized void shut() {}
}
class Vault extends Gate {
    @Override
    protected void shut() {}
}
class Hatch {
    void shut() { unknown().shut(); }
}
class App {
    void leave(Door door) {
        door.shut();
    }
}
"""})
    assert lines[0].startswith("App.java:16  ")
    assert lines[1:] == ["rg found 1 call line(s) the graph has no edge for (graph-miss):",
                         "  App.java:12  void shut() { unknown().shut(); }"]
    # The line of the one that was asked for is no exception.
    lines = _ask(tmp_path / "graphify-out" / "graph.json", "Hatch.shut")
    assert lines[-1] == "  App.java:12  void shut() { unknown().shut(); }"


@needs_rg
def test_a_method_defined_outside_its_class_is_no_miss(tmp_path):
    lines = _callers(tmp_path, "Reader.close", {
        "reader.h": "class Reader {\npublic:\n  void close();\n};\n",
        "reader.cpp": '#include "reader.h"\n\nvoid Reader::close() {}\n',
        "solo.cpp": "#include <solo.h>\n\nvoid Solo::close() {}\nvoid stop(Solo* s) { s->close(); }\n",
    })
    assert lines == ["rg found 1 call line(s) the graph has no edge for (graph-miss):",
                     "  solo.cpp:4  void stop(Solo* s) { s->close(); }"]


@needs_rg
@pytest.mark.parametrize("name", ["Dict.lookup", "Pairs.lookup"])
def test_an_overload_is_no_miss(tmp_path, name):
    lines = _callers(tmp_path, name, {"dict.ts": """\
export class Dict {
  lookup(key: string): string;
  lookup(key: number): number;
  lookup(key: any): any { return key; }
}
export class Pairs {
  lookup(key: any): any { return [key]; }
}
"""})
    assert lines == ["rg agrees"]


@needs_rg
def test_an_anonymous_class_is_not_another_one(tmp_path):
    """Java's `new Reader("z") {...}` makes a node `Reader`, and the calls of the file lead to it."""
    lines = _callers(tmp_path, "Reader.java:Reader", {"Reader.java": "public class Reader {}\n", "App.java": """\
class App {
  Reader load() { return new Reader(); }
  Reader fake() {
    return new Reader() { };
  }
}
"""})
    assert lines == ["rg found 2 call line(s) the graph has no edge for (graph-miss):",
                     "  App.java:2  Reader load() { return new Reader(); }", "  App.java:4  return new Reader() { };"]


@needs_rg
def test_a_construction_with_two_edges_is_one_call(tmp_path):
    """C# ties `new Reader(1)` to the class and to its constructor."""
    reader = "namespace {0} {{ public class Reader {{\n    public Reader(int x) {{ }}\n}} }}\n"
    lines = _callers(tmp_path, "A.cs:Reader.Reader", {
        "A.cs": reader.format("A"), "B.cs": reader.format("B"), "App.cs": """\
class App {
    object One() { return new B.Reader(1); }
    object Two() {
        var r = new B.Reader(1); return Unknown().Reader(2);
    }
}
"""})
    assert lines == ["note: 1 more call line(s) lead to another Reader: B.cs:Reader (1)",
                     "rg found 1 call line(s) the graph has no edge for (graph-miss):",
                     "  App.cs:4  var r = new B.Reader(1); return Unknown().Reader(2);"]


@needs_rg
@pytest.mark.parametrize("ext, text", [
    ("py", "class Point(tuple): pass\n\ndef origin():\n    return Point()\n"),
    ("kt", "data class Point(val x: Int)\nfun origin(): Point {\n    return Point(0)\n}\n"),
])
def test_the_header_of_another_class_is_no_miss(tmp_path, ext, text):
    lines = _callers(tmp_path, f"a.{ext}:Point", {f"a.{ext}": text, f"b.{ext}": text.replace("origin", "zero")})
    assert lines[0].endswith("  origin()")
    assert lines[1:] == [f"note: 1 more call line(s) lead to another Point: b.{ext}:Point (1)", "rg agrees"]


@needs_rg
@pytest.mark.parametrize("line", ["const trim = text().trim();", "class Name extends trim(Base) {}"])
def test_a_line_that_declares_something_else_may_have_a_call(tmp_path, line):
    lines = _callers(tmp_path, "Text.trim", {"text.ts": "export class Text {\n  trim() {}\n}\n",
                                             "name.ts": f"import {{ text, Base }} from './lib';\n{line}\n"})
    assert lines[-1] == f"  name.ts:2  {line}"


@needs_rg
def test_a_mutual_call_is_no_miss(tmp_path):
    """The graph keeps one edge for two functions that call each other."""
    lines = _callers(tmp_path, "Reader.step", {"app.py": """\
class Reader:
    def step(self): pass

class Writer:
    def step(self): turn(self)

def turn(writer: Writer):
    writer.step()
"""})
    assert lines == ["note: 1 more call line(s) lead to another step: Writer.step (1)", "rg agrees"]


@needs_rg
def test_a_call_that_begins_like_a_declaration_is_a_miss(tmp_path):
    """`defer` is no `def`, and `privateKey` not `private`."""
    lines = _callers(tmp_path, "Reader.Close", {"app.go": """\
package app

type Reader struct{}

func (r *Reader) Close() {}

func load(pool *Pool) {
	r := pool.First()
	defer r.Close()
	privateKey.Close()
}

func shut(pool *Pool) { pool.First().Close() }
"""})
    assert lines == ["rg found 3 call line(s) the graph has no edge for (graph-miss):",
                     "  app.go:9  defer r.Close()", "  app.go:10  privateKey.Close()",
                     "  app.go:13  func shut(pool *Pool) { pool.First().Close() }"]


@needs_rg
def test_the_declaration_of_the_caller_is_not_that_of_the_callee(tmp_path):
    lines = _callers(tmp_path, "halt", {"halt.lua": "local H = {}\nfunction H.halt(r) end\nreturn H\n",
                                        "shut.lua": "function finish(r) halt(r) end\n"})
    assert lines[-1] == "  shut.lua:1  function finish(r) halt(r) end"


@needs_rg
def test_a_call_that_the_graph_could_not_tie_to_a_definition_is_a_miss(tmp_path):
    """Two files declare `encode`, and the graph has a placeholder for the one that
    c.py means. It may well be this one."""
    for name, text in {"a.py": "def encode(): pass\n", "b.py": "def encode(): pass\n",
                       "c.py": "def main():\n    encode()\n"}.items():
        (tmp_path / name).write_text(text)
    def node(nid: str, label: str, source_file: str) -> dict:
        return {"id": nid, "label": label, "source_file": source_file, "source_location": "L1", "file_type": "code"}
    graph = TerseGraph({
        "nodes": [node("a", "encode()", "a.py"), node("b", "encode()", "b.py"), node("c", "main()", "c.py"),
                  node("encode", "encode()", "")],
        "links": [{"source": "c", "target": "encode", "relation": "calls", "source_file": "c.py",
                   "source_location": "L2"}],
    }, tmp_path)
    out = io.StringIO()

    assert cmd_callers(graph, "a.py:encode", 1, out, io.StringIO()) == EXIT_OK
    assert "c.py:2  encode()" in out.getvalue()
    assert "rg agrees" not in out.getvalue()
