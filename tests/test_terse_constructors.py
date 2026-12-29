"""A class name stands for its constructor too: `Reader("x")` is a call of `Reader.__init__`.

The edge ends on the constructor, so `callers Reader` reported every such line as a
call that the graph has no edge for. In Java, C# and C++, where both have one name,
the commands refused it as ambiguous.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pytest

from graphify import terse
from graphify.build import build_from_json
from graphify.export import to_json
from graphify.extract import _CONSTRUCTION_CTOR_NAME_BY_SUFFIX, extract


def _terse(root: Path, files: dict[str, str], *command: str) -> tuple[int, list[str]]:
    for path, text in files.items():
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    result = extract([root / path for path in files], cache_root=root, parallel=False)
    graph = root / "graphify-out" / "graph.json"
    graph.parent.mkdir(exist_ok=True)
    to_json(build_from_json(result, directed=True), {}, str(graph))
    out, err = io.StringIO(), io.StringIO()
    code = terse.dispatch_terse(command[0], [*command[1:], "--graph", str(graph)], out=out, err=err)
    text = re.sub(r"\w+(?=\.\w+\(\))", "", out.getvalue() or err.getvalue())  # App.load() -> .load()
    return code, text.splitlines()


@pytest.mark.parametrize("name, text, caller", [
    ("app.py", "class Reader:\n    def __init__(self, path): pass\n\ndef load():\n    return Reader('x')\n", "load()"),
    ("app.ts", "class Reader {\n  constructor(path: string) {}\n}\nfunction load() {\n  return new Reader('x');\n}\n",
     "load()"),
    ("app.php", "<?php class Reader {\n  function __construct($path) {}\n}\nfunction load() {\n"
                "  return new Reader('x');\n}\n", "load()"),
    ("App.java", "class Reader {\n  Reader(String path) {}\n}\nclass App {\n"
                 "  Reader load() { return new Reader(\"x\"); }\n}\n", ".load()"),
    ("App.cs", "class Reader {\n  public Reader(string path) {}\n}\nclass App {\n"
               "  Reader Load() { return new Reader(\"x\"); }\n}\n", ".Load()"),
    ("app.cpp", "class Reader {\n  public: Reader(const char *path) {}\n};\nvoid load() {\n  auto r = Reader(\"x\");\n}\n",
     "load()"),
], ids=["python", "typescript", "php", "java", "csharp", "cpp"])
def test_callers_of_a_class_are_those_of_its_constructor(tmp_path, monkeypatch, name, text, caller):
    monkeypatch.setattr(terse, "_run_rg", lambda *_: [(name, 5, text.splitlines()[4].strip())])
    assert _terse(tmp_path, {name: text}, "callers", "Reader") == (
        terse.EXIT_OK, [f"{name}:5  {caller}", "rg agrees"])


def test_the_other_commands_take_a_class_for_its_constructor_too(tmp_path):
    files = {"lib.py": """\
class Reader:
    def __init__(self, path): check(path)

def check(path): pass

def load(): return Reader("x")
""", "tests/test_lib.py": "from lib import Reader\n\ndef test_reader(): Reader('x')\n"}
    assert _terse(tmp_path, files, "callees", "Reader") == (0, ["lib.py:2  check()"])
    assert _terse(tmp_path, files, "chain", "load", "Reader") == (
        0, ['lib.py:6  load() -> .__init__()  def load(): return Reader("x")'])
    assert _terse(tmp_path, files, "chain", "Reader", "check") == (
        0, ["lib.py:2  .__init__() -> check()  def __init__(self, path): check(path)"])


def test_a_java_class_with_a_constructor_is_not_ambiguous(tmp_path):
    files = {"test/ReaderTest.java": """\
class Reader {
  Reader(String path) {}
  void close() {}
}
class ReaderTest {
  void opens() { new Reader("x"); }
}
"""}
    assert _terse(tmp_path, files, "tests", "Reader") == (0, ["test/ReaderTest.java:6  .opens()"])


def test_two_classes_of_one_name_are_still_refused(tmp_path):
    files = {"a/Reader.java": "package a;\nclass Reader {\n  Reader(String path) {}\n}\n",
             "b/Reader.java": "package b;\nclass Reader {\n  Reader(String path) {}\n}\n"}
    code, lines = _terse(tmp_path, files, "callers", "Reader")
    assert code == terse.EXIT_AMBIGUOUS and len(lines) == 5
    # Nor does a function belong to the class whose name it has.
    files = {"a.py": "class Reader:\n    def __init__(self): pass\n", "b.py": "def Reader(): pass\n"}
    assert _terse(tmp_path, files, "callers", "Reader")[0] == terse.EXIT_AMBIGUOUS


@pytest.mark.parametrize("name, text", [
    ("errs.go", "package errs\ntype Error struct{ Msg string }\nfunc (e *Error) Error() string { return e.Msg }\n"),
    ("mock.py", "class patch:\n    def __init__(self): pass\n    def patch(self): pass\n"),
])
def test_an_ordinary_method_with_the_name_of_its_type_is_no_constructor(tmp_path, name, text):
    assert _terse(tmp_path, {name: text}, "callers", "Error" if name == "errs.go" else "patch")[0] == (
        terse.EXIT_AMBIGUOUS)


def test_a_caller_is_listed_once_if_the_constructor_leads_back_to_it(tmp_path, monkeypatch):
    monkeypatch.setattr(terse, "_run_rg", lambda *_: [])
    files = {"app.py": """\
class Reader:
    def __init__(self, depth=0): self.sub = make(depth)

def make(depth): return Reader(depth - 1)
"""}
    assert _terse(tmp_path, files, "callers", "Reader", "--depth", "4") == (
        0, ["app.py:4  make()", "  app.py:2  .__init__()", "rg agrees"])


def test_the_names_of_constructors_are_those_of_the_extraction():
    assert terse._CONSTRUCTOR_BY_SUFFIX.items() <= _CONSTRUCTION_CTOR_NAME_BY_SUFFIX.items()
