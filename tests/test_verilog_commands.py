"""The commands on a hardware design and its UVM testbench.

A module is used by placing it and a UVM class by asking the factory for it, not
by calling anything, and the tests of a design are not in a folder ``tests``.
"""
from __future__ import annotations

import io
import json
import re
import shutil

import pytest

import graphify.__main__ as mainmod
from graphify import terse
from graphify.affected import format_affected
from graphify.build import build_from_json
from graphify.export import to_json
from graphify.extract import extract
from graphify.serve import _find_node, _query_graph_text
from graphify.terse import _is_test_file, _sv_uses, dispatch_terse

needs_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")

FILES = {
    "rtl/bus_pkg.sv": """\
package bus_pkg;
  typedef logic [7:0] byte_t;
  function automatic byte_t next(byte_t x);
    return x + 1;
  endfunction
  property p_next(clk, a, b); @(posedge clk) a |=> b; endproperty
  property p_unused(clk, a, b); @(posedge clk) a |-> b; endproperty
endpackage
""",
    "rtl/fifo.sv": """\
module fifo import bus_pkg::*; #(parameter W = 8) (input clk, input byte_t d);
  assign q = next(d);
endmodule
""",
    "rtl/chip.sv": """\
module chip import bus_pkg::*; (input clk);
  fifo #(.W(16)) u_rx (.clk), u_tx (.clk);
endmodule
""",
    "dv/checks.sv": "module checks (input clk);\nendmodule\nbind fifo checks u_checks (.clk);\n",
    "dv/rules.sv": """\
module rules import bus_pkg::*; (input clk, a, b);
  assert property (p_next(clk, a, b)) else $error("p_unused");
endmodule
""",
    "dv/fifo_tb.sv": "module fifo_tb;\n  fifo dut (.clk(1'b0));\nendmodule\n",
    "dv/env_pkg.sv": """\
package env_pkg;
  import uvm_pkg::*;
  import bus_pkg::*;
  class item extends uvm_sequence_item; rand int len; constraint c_short { len < 4; } extern function void post_randomize();
    function new(string name = "");
      super.new(name);
    endfunction
  endclass
  class base_driver extends uvm_driver #(item);
    extern virtual task run_phase(uvm_phase phase);
    virtual task drive(item tr); endtask
  endclass
  task base_driver::run_phase(uvm_phase phase);
    item tr = new("tr");
    void'(tr.randomize()); drive(tr);
  endtask
  class rx_driver extends base_driver;
    virtual task drive(item tr);
      super.drive(tr);
    endtask
  endclass
  class env extends uvm_env;
    base_driver driver;
    function void build_phase(uvm_phase phase);
      driver = base_driver::type_id::create("driver", this);
    endfunction
  endclass
  class rx_test extends uvm_test;
    env m_env;
    function void build_phase(uvm_phase phase);
      base_driver::type_id::set_type_override(rx_driver::get_type());
      m_env = env::type_id::create("m_env", this);
    endfunction
  endclass
  class tx_driver extends base_driver;
    virtual task drive(item tr);
    endtask
  endclass
endpackage
""",
}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """The folder of the design, and its graph."""
    root = tmp_path_factory.mktemp("design")
    for name, text in FILES.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    graph = build_from_json(extract([root / name for name in FILES], cache_root=root, parallel=False), directed=True)
    (root / "graphify-out").mkdir(exist_ok=True)
    to_json(graph, {}, str(root / "graphify-out" / "graph.json"))
    return root, graph


def _ask(project, command: str, name: str) -> list[str]:
    out = io.StringIO()
    assert dispatch_terse(command, [name, "--graph", str(project[0] / "graphify-out" / "graph.json")],
                          out=out, err=out) == 0, out.getvalue()
    return out.getvalue().splitlines()


def _affected(project, name: str) -> set[str]:
    lines = format_affected(project[1], name).splitlines()
    return {re.sub(r" \[(\w+).*", r" [\1]", line) for line in lines if line[:2] == "- "}


def _class_agrees(name: str) -> str:
    return (f'rg agrees (on `{name}::type_id::create` and "{name}" in SystemVerilog files; '
            "`x = new()` names no class)")


@needs_rg
@pytest.mark.parametrize("name, callers, cross_check", [
    ("fifo", ["dv/fifo_tb.sv:2  fifo_tb  as dut", "rtl/chip.sv:2  chip  as u_rx, u_tx"], "rg agrees"),
    ("next", ["rtl/fifo.sv:2  fifo"], "rg agrees"),
    ("p_next", ["dv/rules.sv:2  rules"], "rg agrees"),
    ("p_unused", [], "rg agrees"),
    ("item.post_randomize", ["dv/env_pkg.sv:15  base_driver.run_phase()", "note: `randomize()` runs it, also as part "
                             "of an object with a `rand` field of the class"], "rg agrees"),
    # The factory creates it for a method. That the component is the env's is in
    # the same line of the source, and no second caller.
    ("env", ["dv/env_pkg.sv:32  rx_test.build_phase()  as m_env"], _class_agrees("env")),
    ("item", ["dv/env_pkg.sv:14  base_driver.run_phase()"], _class_agrees("item")),
    ("item.new", ["dv/env_pkg.sv:14  base_driver.run_phase()"], _class_agrees("item")),
    ("base_driver.drive", ["dv/env_pkg.sv:15  base_driver.run_phase()", "dv/env_pkg.sv:19  rx_driver.drive()"],
     "rg agrees"),
    ("rx_driver.drive", ["dv/env_pkg.sv:15  base_driver.run_phase()  (as base_driver.drive())"], "rg agrees"),
    # The prototype and the body are declarations: `extern virtual task`, `task base_driver::`.
    ("base_driver.run_phase", ["note: UVM calls it, a phase of a component; `callers base_driver` "
                               "shows who creates that"], "rg agrees"),
])
def test_callers(project, name, callers, cross_check):
    assert _ask(project, "callers", name) == [*callers, cross_check]


@needs_rg
def test_a_use_that_the_graph_lacks_is_found_by_its_syntax(project):
    """`callers` also searches the text, here a file that is newer than the graph.
    A comment is no use, and neither is a bracket after another word."""
    more = project[0] / "dv" / "later.svh"
    more.write_text("x = env :: type_id::create(\"x\", this);\n// y = env::type_id::create(\"y\", this);\n"
                    "  next (1);\nenv z (1);\n  tr.c_short.constraint_mode(0);\n// c_short.constraint_mode(1);\n"
                    "`CHECK(p_next)\n// `CHECK(p_next)\n")
    try:
        assert _ask(project, "callers", "env")[1:] == [
            "rg found 1 call line(s) the graph has no edge for (graph-miss):",
            "  dv/later.svh:1  x = env :: type_id::create(\"x\", this);"]
        assert _ask(project, "callers", "next")[-1] == "  dv/later.svh:3  next (1);"
        assert _ask(project, "callers", "item.c_short")[-1] == "  dv/later.svh:5  tr.c_short.constraint_mode(0);"
        assert _ask(project, "callers", "p_next")[2:] == ["  dv/later.svh:7  `CHECK(p_next)"]
    finally:
        more.unlink()


def test_importers_of_a_package(project):
    """Its name says nothing about the file: `importers env_pkg` is about the package."""
    assert _ask(project, "importers", "bus_pkg") == [
        "dv/env_pkg.sv:3", "dv/rules.sv:1", "rtl/chip.sv:1", "rtl/fifo.sv:1"]


def test_the_tests_of_a_design_are_its_testbench(project):
    assert _ask(project, "tests", "fifo") == ["dv/fifo_tb.sv:2  fifo_tb  as dut"]
    assert _ask(project, "tests", "chip") == ["no tests found exercising chip"]


@pytest.mark.parametrize("path, expected", [
    ("tb/top.sv", True), ("ip/uart/dv/env/uart_env.sv", True), ("verif/a.svh", True), ("rtl/tb_top.sv", True),
    ("rtl/fifo_tb.v", True), ("rtl/tb.sv", True), ("sim\\testbench\\top.sv", True), ("rtl/fifo_testbench.pkg.sv", True),
    ("rtl/fifo.sv", False), ("rtl/tbuf.sv", False), ("rtl/advance.sv", False), ("rtl/dvi/phy.sv", False),
    ("dv/model.py", False), ("tb/dpi.cpp", False),
])
def test_what_is_a_testbench(path, expected):
    assert _is_test_file(path) is expected


def test_affected_of_a_method_that_overrides_another(project):
    """run_phase() calls drive() of the base class and may get this one. The
    `super.drive()` in it, or in another derived class, never does."""
    assert _affected(project, "rx_driver.drive") == {"- base_driver.run_phase() [calls]"}
    assert _affected(project, "tx_driver.drive") == {"- base_driver.run_phase() [calls]"}
    assert _affected(project, "base_driver.drive") == {
        "- base_driver.run_phase() [calls]", "- rx_driver.drive() [calls]"}


def test_affected_of_a_class_that_a_base_class_does_not_know(tmp_path):
    """`one = new()` makes an object of the class that `one` is declared with."""
    graph = _build(tmp_path, {"cfg.sv": """\
class base_cfg;
  static base_cfg one;
  function new(); endfunction
  static function base_cfg get(); one = new(); return one; endfunction
endclass
class uart_cfg extends base_cfg; function new(); super.new(); endfunction endclass
class env; function void build(); uart_cfg cfg = new(); endfunction endclass
"""})
    assert _affected((tmp_path, graph), "uart_cfg") == _affected((tmp_path, graph), "uart_cfg.new") == {
        "- env.build() [calls]"}


def test_affected_of_a_class_and_a_checker(project):
    assert "- rx_test.build_phase() [overrides]" in _affected(project, "base_driver")
    assert _affected(project, "checks") == {
        "- fifo [instantiates]", "- chip [instantiates]", "- fifo_tb [instantiates]"}


def test_explain_shows_the_hierarchy_first(project, monkeypatch, capsys):
    monkeypatch.setattr(mainmod, "_check_skill_version", lambda _: None)
    monkeypatch.setattr(mainmod.sys, "argv", [
        "graphify", "explain", "fifo", "--graph", str(project[0] / "graphify-out" / "graph.json")])
    mainmod.main()
    lines = capsys.readouterr().out.splitlines()
    assert "  Type:      code (module)" in lines
    first = next(i for i, line in enumerate(lines, 1) if line.startswith("Connections ("))
    assert sorted(lines[first:first + 3]) == [
        "  --> checks [instantiates] [EXTRACTED] dv/checks.sv:L3 as u_checks by bind",
        "  <-- chip [instantiates] [EXTRACTED] rtl/chip.sv:L2 as u_rx, u_tx",
        "  <-- fifo_tb [instantiates] [EXTRACTED] dv/fifo_tb.sv:L2 as dut",
    ]


def test_the_commands_cross_the_border_to_c(tmp_path, monkeypatch):
    monkeypatch.setattr(terse, "_run_rg", lambda *args: [])
    files = {
        "tb/step.sv": """\
module tb;
  import "DPI-C" function int step(int a);
  initial void'(run());
  function int run(); return step(1); endfunction
endmodule
""",
        "tb/model.c": "static int advance(int a) { return a + 1; }\nint step(int a) { return advance(a); }\n",
        "old/other.c": "int step(int a) { return a; }\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    result = extract([tmp_path / name for name in files], cache_root=tmp_path, parallel=False)
    path = tmp_path / "graph.json"
    to_json(build_from_json(result, directed=True), {}, str(path))

    def ask(command: str, *args: str) -> list[str]:
        out = io.StringIO()
        assert dispatch_terse(command, [*args, "--graph", str(path)], out=out, err=out) == 0
        return [line.strip() for line in out.getvalue().splitlines()]

    assert [line.split()[0] for line in ask("def", "step")] == ["old/other.c:1", "tb/model.c:2", "tb/step.sv:2"]
    assert ask("callers", "model.c:step", "--depth", "2")[:2] == [
        "tb/step.sv:2  step()  [INFERRED 0.75]", "tb/step.sv:4  run()"]  # the nearer one of two
    assert [line.split("  ")[1] for line in ask("chain", "run", "advance")] == [
        "run() -> step()", "step() -> step()", "step() -> advance()"]


@needs_rg
def test_c_code_that_the_graph_lacks_is_searched_for_calls(tmp_path):
    """`export "DPI-C"` lets C call a function, and may give it another name there."""
    _build(tmp_path, {"p.sv": """\
package p;
  export "DPI-C" c_log = function sv_log;
  function void sv_log(int n); endfunction
  function void own(int n); endfunction
endpackage
""", "model.c": "void step(void) { c_log(1); }\n"})
    (tmp_path / "late.cc").write_text("""\
extern void c_log(int n);
const char *c_log(int n);
DLL_API unsigned long c_log(int n) {
void late() { c_log(2); sv_log(3); }
int x = own(1);
return c_log(3);
*value = c_log(4);
 * c_log() is what this comment is about
extern int
c_log(int n);
return
c_log(5);
""", encoding="utf-8")
    assert _ask((tmp_path,), "callers", "sv_log") == [
        "model.c:1  step()", "rg found 4 call line(s) the graph has no edge for (graph-miss):",
        "  late.cc:4  void late() { c_log(2); sv_log(3); }", "  late.cc:6  return c_log(3);",
        "  late.cc:7  *value = c_log(4);", "  late.cc:12  c_log(5);"]
    assert _ask((tmp_path,), "callers", "own") == ["rg agrees"]


@needs_rg
@pytest.mark.parametrize("is_older", [False, True])
def test_c_calls_only_what_is_exported(tmp_path, is_older):
    """The graph of an older version has no metadata that tells."""
    _build(tmp_path, {"p.sv": """\
module adder; endmodule
package p;
  export "DPI-C" function log;
  // export "DPI-C" function max;
  function void log(); endfunction
  function int max(); endfunction
endpackage
""", "own.c": "static int log(void) { return 0; }\n"})
    path = tmp_path / "graphify-out" / "graph.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    for node in graph["nodes"] if is_older else ():
        node.pop("metadata", None)
    path.write_text(json.dumps(graph), encoding="utf-8")
    (tmp_path / "own.c").write_text("static int log(void) { return 0; }\nint a = log();\n", encoding="utf-8")
    (tmp_path / "late.cc").write_text("int b = adder(1);\nint c = std::max(1);\nint d = log();\n", encoding="utf-8")
    assert [_ask((tmp_path,), "callers", name) for name in ("adder", "max")] == [["rg agrees"], ["rg agrees"]]
    assert _ask((tmp_path,), "callers", "p.sv:log") == [
        "rg found 1 call line(s) the graph has no edge for (graph-miss):", "  late.cc:3  int d = log();"]


@needs_rg
def test_a_call_from_c_that_may_mean_another_export_is_told(tmp_path):
    module = 'module {0};\n  export "DPI-C" function same;\n  function int same(); endfunction\nendmodule\n'
    _build(tmp_path, {"dv/a.sv": module.format("a"), "rtl/b.sv": module.format("b"),
                      "dv/model.c": "int f(void) { return same(); }\n"})
    assert _ask((tmp_path,), "callers", "a.sv:same") == ["dv/model.c:1  f()  [INFERRED 0.75]", "rg agrees"]
    assert _ask((tmp_path,), "callers", "b.sv:same") == [
        "note: 1 more call line(s) lead to another same: a.sv:same (1)", "rg agrees"]


@needs_rg
def test_an_import_and_its_c_function_in_files_of_one_name(tmp_path):
    """The function may stand on the line after `function`, and is not a call of itself there."""
    _build(tmp_path, {"env.svh": 'import "DPI-C" function  // reads\n  int c_read(input chandle h);\n',
                      "env.cc": 'extern "C" int c_read(void *h) { return 1; }\nint only_here() { return 2; }\n'})
    assert _ask((tmp_path,), "def", "env.cc:c_read") == ['env.cc:1  extern "C" int c_read(void *h) { return 1; }']
    assert _ask((tmp_path,), "callers", "env.svh:c_read") == ["rg agrees"]
    assert _ask((tmp_path,), "def", "env.h:only_here") == ["env.cc:2  int only_here() { return 2; }"]


def _build(root, files: dict[str, str]):
    for name, text in files.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    graph = build_from_json(extract([root / name for name in files], cache_root=root, parallel=False), directed=True)
    (root / "graphify-out").mkdir(exist_ok=True)
    to_json(graph, {}, str(root / "graphify-out" / "graph.json"))
    return graph


def test_a_guess_is_marked(tmp_path, monkeypatch):
    """Of two modules of one name the nearest is taken. A short answer says so too."""
    _build(tmp_path, {
        "generic/ram.sv": "module ram; endmodule\n",
        "generic/bank.sv": "module bank;\n  ram u_mem ();\n  counter u_count ();\nendmodule\n",
        "generic/counter.sv": "module counter; endmodule\n",
        "fpga/bram.sv": "module ram; endmodule\n",
    })
    monkeypatch.setattr(terse, "_run_rg", lambda *args: [])
    assert _ask((tmp_path,), "callees", "bank") == [
        "generic/bank.sv:2  ram  as u_mem  [INFERRED 0.75]", "generic/bank.sv:3  counter  as u_count"]
    assert _ask((tmp_path,), "callers", "ram.sv:ram")[0] == (
        "generic/bank.sv:2  bank  as u_mem  [INFERRED 0.75]")
    out = io.StringIO()
    assert dispatch_terse("chain", ["bank", "ram.sv:ram", "--graph",
                                    str(tmp_path / "graphify-out" / "graph.json")], out=out, err=out) == 0
    assert out.getvalue() == "generic/bank.sv:2  bank -> ram  as u_mem  [INFERRED 0.75]  ram u_mem ();\n"


def test_super_and_an_ordinary_call_in_one_method(tmp_path, monkeypatch):
    """The graph has one edge for both, but only `next.load()` may run an override."""
    _build(tmp_path, {"load.sv": """\
class base; virtual function void load(); endfunction endclass
class chained extends base;
  base next;
  virtual function void load();
    super.load();
    next.load();
  endfunction
endclass
class last extends base; virtual function void load(); endfunction endclass
"""})
    monkeypatch.setattr(terse, "_run_rg", lambda *args: [])
    assert _ask((tmp_path,), "callers", "last.load")[:-1] == ["load.sv:6  chained.load()  (as base.load())"]


@needs_rg
@pytest.mark.parametrize("name", ["a.sv:fifo", "b.sv:fifo", "rules_a.p_ack", "rules_b.p_ack", "a.sv:bus_if", "cov_b.cg"])
def test_a_declaration_of_the_same_name_is_no_use(tmp_path, name):
    rules = "  property p_ack(x, y); @(posedge clk) x |-> y; endproperty\nendpackage\n"
    checks = "  assert property (p_ack(a, b));\nendmodule\n"
    covers = "  covergroup cg (string name);\n    coverpoint name.len();\n  endgroup\n  function new(); cg = new(\"x\"); endfunction\nendclass\n"
    _build(tmp_path, {
        f"{x}.sv": f"module fifo (input logic clk);\nendmodule\ninterface bus_if (input logic clk);\nendinterface\n"
                   f"package rules_{x};\n{rules}module chk_{x} import rules_{x}::*; (input logic clk, a, b);\n{checks}"
                   f"class cov_{x};\n{covers}" for x in "ab"})
    assert _ask((tmp_path,), "callers", name)[-1] == "rg agrees"


@pytest.mark.parametrize("name, place", [
    ("drv_pkg::drv", "drv.svh:2"), ("drv_pkg::drv::drive", "drv.svh:3"), ("drv_pkg.drv.size_t", "drv.svh:4"),
    ("drv_pkg::fast_drv", "fast.svh:1"), ("drv_pkg::fast_drv::drive", "drv.svh:3"), ("other_pkg::drv", None),
])
def test_a_package_has_what_the_files_declare_that_it_includes(tmp_path, name, place):
    """As `uvm_pkg::uvm_component` stands in a file of its own."""
    graph = _build(tmp_path, {
        "drv_pkg.sv": 'package drv_pkg;\n  `include "all.svh"\nendpackage\n',
        "all.svh": '`include "drv.svh"\n`include "fast.svh"\n',
        "drv.svh": '`include "all.svh"\nclass drv;\n  virtual task drive(); endtask\n  typedef int size_t;\nendclass\n',
        "fast.svh": "class fast_drv extends drv; endclass\n",
        "other_pkg.sv": "package other_pkg;\n  import drv_pkg::*;\nendpackage\n",
    })
    out = io.StringIO()
    code = dispatch_terse("def", [name, "--graph", str(tmp_path / "graphify-out" / "graph.json")], out=out, err=io.StringIO())
    assert (code, [line.split()[0] for line in out.getvalue().splitlines()]) == ((0, [place]) if place else (4, []))
    assert ["{source_file}:{source_location}".format(**graph.nodes[nid]).replace(":L", ":")
            for nid in _find_node(graph, name) if "::" in name] == [place] * bool(place and "::" in name)


@needs_rg
def test_a_method_on_one_line_may_call_another_of_its_name(tmp_path):
    _build(tmp_path, {"send.sv": """\
class board;
  vendor_port ap;
  function void send(item t); ap.send(t); endfunction
  function void done(); endfunction
endclass
class queue;
  function void send(item t); endfunction
endclass
"""})
    assert _ask((tmp_path,), "callers", "queue.send")[-1] == "  send.sv:3  function void send(item t); ap.send(t); endfunction"


@needs_rg
@pytest.mark.parametrize("call", ['$display("task %0d is in %s", id, state_name(s));',
                                  '$display("the function is in %s",\n    state_name(s));'])
def test_a_message_about_a_task_declares_nothing(tmp_path, call):
    _build(tmp_path, {"p.sv": "package p;\n  function string state_name(int s); return \"\"; endfunction\nendpackage\n"})
    (tmp_path / "late.sv").write_text(f"module late;\n  initial {call}\nendmodule\n", encoding="utf-8")
    assert _ask((tmp_path,), "callers", "state_name")[0].startswith("rg found 1 call line(s)")


@needs_rg
def test_a_module_of_a_vendor_is_searched_for_like_any_other(tmp_path):
    """No file of the scan declares it."""
    _build(tmp_path, {"top.sv": "// VENDOR_RAM (32 kB)\nmodule top;\n  VENDOR_RAM u_ram ();\nendmodule\n"})
    (tmp_path / "new.sv").write_text("module later;\n  VENDOR_RAM u_more ();\nendmodule\n", encoding="utf-8")
    assert _ask((tmp_path,), "callers", "VENDOR_RAM") == [
        "top.sv:3  top  as u_ram", "rg found 1 call line(s) the graph has no edge for (graph-miss):",
        "  new.sv:2  VENDOR_RAM u_more ();"]


@pytest.mark.parametrize("line, is_use", [
    ("bus_if u_bus (.clk);", True), ("bus_if #(8) u_bus (.clk);", True), ("bus_if", True), ("/* rx */ bus_if bus (.clk);", True),
    ("interface bus_if #(int W = 8) ();", False), ("interface automatic bus_if ();", False),
    ("virtual bus_if #(8) vif;", False), ("db#(virtual interface bus_if #(8))::get(this);", False),
    ("class narrow extends bus_if #(8);", False), ("typedef bus_if #(8) narrow_if;", False),
    ("typedef my_pkg::bus_if #(8) narrow_if;", False), ("class c implements my_pkg::bus_if #(8);", False),
    ('$display("the bus_if (%0d)", n);', False), ("* of the bus_if (see below)", False), ("// bus_if u_bus (.clk);", False),
])
def test_what_is_an_instance_in_a_line(line, is_use):
    assert bool(_sv_uses("interface", "bus_if", line)) is is_use


@needs_rg
@pytest.mark.parametrize("name", ["kind_e", "item_t", "vendor_t", "other.show"])
def test_what_a_function_returns_is_no_call(tmp_path, name):
    """`function kind_e get();` looks like an instance of kind_e that is called `get`."""
    _build(tmp_path, {"p.sv": """\
package p;
  typedef enum {A, B} kind_e;
  class item;
    /* local */ extern virtual function void show();
  endclass
  typedef item item_t;
  function kind_e get(); return A; endfunction
  function item_t last(); return null; endfunction
  function vendor_t made(); return null; endfunction
  class other;
    virtual function void show(); endfunction
  endclass
endpackage
function void p::item::show(); endfunction
"""})
    (answer,) = _ask((tmp_path,), "callers", name)
    assert answer.startswith("rg agrees")


def test_a_graph_may_have_a_text_as_metadata(tmp_path):
    """The model that reads the documents may write one."""
    code = {"id": "a_load", "label": "load()", "file_type": "code", "source_file": "a.py", "source_location": "L1"}
    guide = {"id": "a_md", "label": "Guide", "file_type": "document", "source_file": "a.md", "metadata": "a text"}
    out, err = io.StringIO(), io.StringIO()
    graph = terse.TerseGraph({"nodes": [code, guide], "links": []}, tmp_path)
    assert terse.cmd_def(graph, "config_db none", out, err) == terse.cmd_def(graph, "nosuch", out, err) == terse.EXIT_NOT_FOUND
    assert terse.cmd_callers(graph, "load", 1, out, err) == terse.EXIT_OK


def test_a_name_of_many_parts_takes_few_lookups(tmp_path, monkeypatch):
    lookups, resolve = [], terse.resolve
    monkeypatch.setattr(terse, "resolve", lambda *args, **kwargs: lookups.append(args) or resolve(*args, **kwargs))
    assert terse.resolve(terse.TerseGraph({"nodes": [], "links": []}, tmp_path), "a::b::c::d::e::f::g") == []
    assert len(lookups) < 50


def test_a_constraint_is_a_member_like_a_method(tmp_path):
    """A model in Python often has the names of the SystemVerilog class."""
    _build(tmp_path, {"item.sv": "class item;\n  rand int len;\n  constraint short_c { len < 4; }\nendclass\n",
                      "item.py": "class item:\n    def short_c(self): pass\n"})
    assert [line.split()[0] for line in _ask((tmp_path,), "def", "item.short_c")] == ["item.py:2", "item.sv:3"]


def test_a_question_about_modules_keeps_the_instances(project):
    """The word "module" makes a question one about imports. In a hardware language
    that means what is placed in a module as well."""
    answer = _query_graph_text(project[1].copy(), "which modules use the fifo")
    assert "EDGE chip --instantiates" in answer and "as u_rx, u_tx" in answer
