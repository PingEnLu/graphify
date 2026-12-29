"""What one Verilog / SystemVerilog file declares, and what it refers to."""
from __future__ import annotations

from pathlib import Path

import pytest

from graphify.extract import extract, extract_verilog


def _extract(tmp_path: Path, source: str, name: str = "t.sv") -> dict:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return extract_verilog(path)


def _extract_all(root: Path, files: dict[str, str]) -> dict:
    for name, source in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(source, encoding="utf-8")
    return extract([root / name for name in files], root=root, cache_root=root, parallel=False)


def _edges(result: dict, relation: str, context: str | None = None) -> set[tuple[str, str]]:
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    return {
        (labels[e["source"]], labels.get(e["target"], "?")) for e in result["edges"]
        if e["relation"] == relation and context in (None, e.get("context"))
    }


def _kinds(result: dict) -> dict[str, str]:
    return {n["label"]: n["metadata"]["kind"] for n in result["nodes"] if n.get("source_file") and "metadata" in n}


def _lines(result: dict) -> dict[str, str]:
    return {n["label"]: n["source_location"] for n in result["nodes"]}


def _stubs(result: dict) -> set[str]:
    return {n["label"] for n in result["nodes"] if not n["source_file"]}


# -- declarations --------------------------------------------------------------

def test_every_kind_of_design_unit_gets_a_node(tmp_path):
    r = _extract(tmp_path, """\
package cfg_pkg; endpackage
interface bus_if (input logic clk); endinterface
module core (input logic clk); endmodule
program stimulus; endprogram
checker handshake (logic req); endchecker
primitive mux2 (output y, input a, b, s);
  table 0 ? 0 : 0; endtable
endprimitive
""")
    assert _kinds(r) == {
        "cfg_pkg": "package", "bus_if": "interface", "core": "module",
        "stimulus": "program", "handshake": "checker", "mux2": "primitive",
    }
    assert _edges(r, "contains") == {("t.sv", label) for label in _kinds(r)}


def test_members_belong_to_the_scope_they_are_written_in(tmp_path):
    r = _extract(tmp_path, """\
package cfg_pkg;
  typedef struct packed { logic [3:0] len; } hdr_t;
  function automatic int width(int n); return $clog2(n); endfunction
  class cfg;
    task load(); endtask
  endclass
endpackage
interface bus_if;
  task drive(); endtask
endinterface
""")
    assert _edges(r, "contains") == {
        ("t.sv", "cfg_pkg"), ("t.sv", "bus_if"),
        ("cfg_pkg", "hdr_t"), ("cfg_pkg", "width()"), ("cfg_pkg", "cfg"), ("bus_if", "drive()"),
    }
    assert _edges(r, "method") == {("cfg", ".load()")}


def test_verification_items_are_members_of_their_scope(tmp_path):
    r = _extract(tmp_path, """\
class packet;
  rand int len;
  constraint short_c { len < 64; }
  covergroup len_cg; coverpoint len; endgroup
endclass
interface bus_if (input logic clk, req, ack);
  sequence acked; ##[1:4] ack; endsequence
  property req_ack; @(posedge clk) req |-> acked; endproperty
endinterface
""")
    kinds = _kinds(r)
    assert (kinds["short_c"], kinds["len_cg"]) == ("constraint", "covergroup")
    assert (kinds["acked"], kinds["req_ack"]) == ("sequence", "property")
    assert {("packet", "short_c"), ("packet", "len_cg"), ("bus_if", "acked"), ("bus_if", "req_ack")} \
        <= _edges(r, "contains")


def test_forward_typedef_does_not_take_the_class_that_follows(tmp_path):
    """`typedef class scoreboard;` announces a name. It used to be read as the
    class, with every method up to the next `endclass`."""
    r = _extract(tmp_path, """\
typedef class scoreboard;  typedef class elsewhere;
class monitor;
  scoreboard sb;
  function void sample(); endfunction
endclass
class scoreboard;
  function void check(); endfunction
endclass
""")
    assert _edges(r, "method") == {("monitor", ".sample()"), ("scoreboard", ".check()")}
    assert ("monitor", "scoreboard") in _edges(r, "references", "field")
    assert _lines(r)["scoreboard"] == "L6" and "elsewhere" not in _lines(r)


def test_line_numbers_are_those_of_the_file(tmp_path):
    r = _extract(tmp_path, """\
// one
/* two
   three */

class packet;
  // six
  function new(); endfunction
endclass
""")
    assert _lines(r)["packet"] == "L5"
    assert _lines(r)[".new()"] == "L7"


def test_extern_method_is_one_node_at_its_body(tmp_path):
    r = _extract(tmp_path, """\
class driver;
  extern virtual task run(packet p);
endclass

task driver::run(packet p);
endtask
""")
    assert [e["source_location"] for e in r["edges"] if e["relation"] == "method"] == ["L2"]
    assert _edges(r, "method") == {("driver", ".run()")} and _stubs(r) == {"packet"}
    assert _lines(r)[".run()"] == "L5"
    assert (".run()", "packet") in _edges(r, "references", "parameter_type")


def test_a_prototype_without_a_return_type_is_a_method(tmp_path):
    """The standard wants a type or `void`. Tools do not insist."""
    r = _extract(tmp_path, """\
class driver;
  extern function build();
  extern function new(string name);
  function void after(); endfunction
endclass
""")
    assert _edges(r, "method") == {("driver", ".build()"), ("driver", ".new()"), ("driver", ".after()")}


def test_a_module_can_be_announced_and_nested(tmp_path):
    r = _extract(tmp_path, """\
extern module later (input a);
module later (.*);
endmodule
(* keep_hierarchy = "yes" *)
module old (a, b);
  input a; output b;
  module inner; leaf u_leaf (); endmodule
  inner u_inner ();
endmodule
""")
    assert _lines(r) | {"leaf": ""} == {"t.sv": "L1", "later": "L2", "old": "L5", "inner": "L7", "leaf": ""}
    assert _edges(r, "contains") == {("t.sv", "later"), ("t.sv", "old"), ("old", "inner")}
    assert _edges(r, "instantiates") == {("inner", "leaf"), ("old", "inner")}


def test_ids_depend_on_the_file_and_not_on_the_folder_of_the_project(tmp_path):
    files = {"rtl/top.sv": "module top; Fifo a (); fifo b (); endmodule\nmodule Fifo; endmodule\nmodule fifo; endmodule\n"
                           "class c; int _x; function void F(); endfunction function void f(); endfunction endclass\n"}
    here, there = (_extract_all(tmp_path / place, files) for place in ("here", "elsewhere/deeper"))
    assert {n["id"] for n in here["nodes"]} == {n["id"] for n in there["nodes"]}
    assert len(here["nodes"]) == len({n["id"] for n in here["nodes"]}) == 7


def test_dpi_import_declares_the_function(tmp_path):
    r = _extract(tmp_path, """\
package p;
  import "DPI-C" function int model_step(input int n);
  export "DPI-C" function in_an_included_file;
endpackage
""")
    assert _edges(r, "contains") == {("t.sv", "p"), ("p", "model_step()")}


def test_names_that_differ_in_case_only_stay_apart(tmp_path):
    r = _extract(tmp_path, "module Fifo; endmodule\nmodule fifo; endmodule\nmodule top; Fifo a(); fifo b(); endmodule\n")
    assert len({n["id"] for n in r["nodes"] if n["label"].lower() == "fifo"}) == 2
    assert _edges(r, "instantiates") == {("top", "Fifo"), ("top", "fifo")}


def test_a_package_may_have_the_name_of_a_module(tmp_path):
    r = _extract(tmp_path, """\
package fifo; localparam DEPTH = 4; endpackage
module fifo import fifo::*; (); endmodule
module top; localparam DEPTH = fifo::DEPTH; fifo u_fifo (); endmodule
""")
    kinds = {n["id"]: n["metadata"]["kind"] for n in r["nodes"] if n["label"] == "fifo"}
    assert {(e["relation"], kinds[e["target"]]) for e in r["edges"] if e["target"] in kinds} == {
        ("contains", "package"), ("contains", "module"),
        ("imports_from", "package"), ("references", "package"), ("instantiates", "module"),
    }


def test_a_class_keeps_its_id_in_a_package(tmp_path):
    """The id of a node must not change without need: what people save refers to it."""
    r = _extract(tmp_path, "package p; class c; class inner; endclass endclass typedef int t; endpackage\n")
    ids = {n["label"]: n["id"] for n in r["nodes"]}
    stem = ids["p"].removesuffix("_p")
    assert ids == {"t.sv": f"{stem}_sv", "p": f"{stem}_p", "c": f"{stem}_c", "inner": f"{stem}_c_inner", "t": f"{stem}_p_t"}


def test_a_placeholder_says_what_is_missing(tmp_path):
    r = _extract(tmp_path, """\
`include "defines.vh"
module top import bus_pkg::*; ();
  leaf u_leaf ();
  state_e state;
  assign x = cfg_pkg::WIDTH;
  assign y = hdr_pkg::hdr_t'(z);
endmodule
""")
    assert {(n["label"], n["metadata"]["kind"], n["source_location"]) for n in r["nodes"] if not n["source_file"]} == {
        ("defines.vh", "file", ""), ("bus_pkg", "package", ""), ("leaf", "module", ""), ("state_e", "type", ""),
        ("cfg_pkg", "package", ""), ("hdr_pkg::hdr_t", "type", ""),
    }
    assert not [e for e in r["edges"] if None in e.values() or "" in e.values()]


def test_names_bind_as_far_as_one_file_tells(tmp_path):
    """The package that q imports may declare a `cfg`, which goes before the one of this file."""
    r = _extract(tmp_path, """\
package p; class base; endclass endpackage
class cfg; endclass
class known extends p::base; endclass
package q; import vendor_pkg::*; class unknown extends cfg; endclass endpackage
module core; import p::*; endmodule
bind core checks u_checks ();
""")
    assert _edges(r, "inherits") == {("known", "base"), ("unknown", "cfg")}
    assert _stubs(r) == {"vendor_pkg", "cfg", "checks"}


# -- types ---------------------------------------------------------------------

def test_base_classes(tmp_path):
    """The package of `extends lib_pkg::base_driver` was taken for the base."""
    r = _extract(tmp_path, """\
class axi_driver #(type REQ = axi_item) extends lib_pkg::base_driver #(REQ, axi_rsp) implements lib_pkg::reusable;
  REQ current;
endclass
""")
    assert _edges(r, "inherits") == {("axi_driver", "lib_pkg::base_driver")}
    assert _edges(r, "implements") == {("axi_driver", "lib_pkg::reusable")}
    # REQ is a placeholder, and what it stands for by default is a type.
    assert _edges(r, "references") == {("axi_driver", "axi_rsp"), ("axi_driver", "axi_item")}


def test_base_that_is_a_type_parameter_is_its_default_for_all_we_know(tmp_path):
    r = _extract(tmp_path, "class mixin #(type BASE = component) extends BASE; endclass\n")
    (edge,) = [e for e in r["edges"] if e["relation"] == "inherits"]
    assert _edges(r, "inherits") == {("mixin", "component")}
    assert (edge["confidence"], edge["confidence_score"]) == ("INFERRED", 0.85)
    assert not _edges(_extract(tmp_path, "class mixin #(type BASE) extends BASE; endclass\n"), "inherits")


def test_an_interface_class_extends_others(tmp_path):
    r = _extract(tmp_path, """\
interface class both extends readable, writable; endclass
class log_file implements both; endclass
""")
    assert _edges(r, "inherits") == {("both", "readable"), ("both", "writable")}
    assert _edges(r, "implements") == {("log_file", "both")}


def test_field_types(tmp_path):
    r = _extract(tmp_path, """\
class env;
  virtual bus_if.master vif;
  cfg cfg;  // a name for both
  agent a, b;
  packet sent[$];
  cfg_pkg::mode_t mode;
  local static registry #(monitor) reg_h;
  int unsigned count;
  mailbox #(packet) box;
endclass
""")
    assert _edges(r, "references", "field") == {
        ("env", "bus_if"), ("env", "cfg"), ("env", "agent"), ("env", "packet"), ("env", "cfg_pkg::mode_t"),
        ("env", "registry"),
    }
    assert _edges(r, "references", "generic_arg") == {("env", "monitor"), ("env", "packet")}


def test_every_use_of_a_type_is_one_edge(tmp_path):
    """The number of its sites is what makes a class a central one."""
    r = _extract(tmp_path, """\
typedef enum bits_t { A, B } state_e;
typedef lib_pkg::list #(item)::node_t [3:0] nodes_t;
typedef fifo #(item) fifo_t;
class node;
  node next;
  function new(string name, node parent); endfunction
  function packet get(packet first, second, input item third);
    return cfg_pkg::MIN + cfg_pkg::MAX + node::DEPTH;  // the last one is its own
  endfunction
endclass
""")
    labels = {n["id"]: n["label"] for n in r["nodes"]}
    assert sorted((labels[e["source"]], e["context"], labels[e["target"]]) for e in r["edges"]
                  if e["relation"] == "references") == [
        (".get()", "parameter_type", "item"), (".get()", "parameter_type", "packet"), (".get()", "return_type", "packet"),
        (".get()", "value", "cfg_pkg"), (".new()", "parameter_type", "node"),
        ("fifo_t", "generic_arg", "item"), ("fifo_t", "type", "fifo"),
        ("nodes_t", "generic_arg", "item"), ("nodes_t", "type", "lib_pkg::list::node_t"), ("state_e", "type", "bits_t"),
    ]


def test_what_is_no_type_of_the_design_makes_no_node(tmp_path):
    """Built-in classes, type parameters, constants, macros in the place of a
    type, and the items of a covergroup that a macro opens."""
    r = _extract(tmp_path, """\
class holder #(N = 8, type T = int);
  fifo_c #(N) sized; fifo_c #(8) fixed; T content; mailbox #(T) box; process p;
  parameter type U = packet;
  U inner;
  `COVER_BEGIN(both)
    cp_both: cross cp_read, cp_write;
  `COVER_END
endclass
module top #(type REQ = `REQ_T(Cfg), int SIZE);
  localparam W = 8;
  semaphore s;
  queue_c #(W) q;
  leaf #(W, IMPORTED) u_leaf (.d(cfg_pkg::MAX), .s(process::RUNNING));
endmodule
""")
    assert _stubs(r) == {"fifo_c", "queue_c", "packet", "leaf", "cfg_pkg"}
    assert _edges(r, "references", "value") == {("top", "cfg_pkg")}


def test_typedefs_refer_to_what_they_are_made_of(tmp_path):
    r = _extract(tmp_path, """\
typedef enum { IDLE, BUSY } state_e;
typedef struct { state_e state; hdr_t hdr; } status_t;
typedef fifo #(status_t) status_fifo_t;
""")
    assert _kinds(r) == {"state_e": "typedef", "status_t": "typedef", "status_fifo_t": "typedef"}
    assert _edges(r, "references", "field") == {("status_t", "state_e"), ("status_t", "hdr_t")}
    assert _edges(r, "references", "type") == {("status_fifo_t", "fifo")}
    assert _edges(r, "references", "generic_arg") == {("status_fifo_t", "status_t")}


def test_port_types_and_interface_ports(tmp_path):
    r = _extract(tmp_path, """\
module core (input logic clk, bus_if.slave bus, input cfg_pkg::cfg_t cfg, output state_e state);
endmodule
""")
    assert _edges(r, "references", "parameter_type") == {
        ("core", "bus_if"), ("core", "cfg_pkg::cfg_t"), ("core", "state_e"),
    }


def test_types_of_nets_and_of_arguments_in_the_old_style(tmp_path):
    """A variable of a task is no part of what the task looks like from outside."""
    r = _extract(tmp_path, """\
module core;
  wire bus_t bus;
  req_t req;
  task send; input packet p; output int n; state_e state; endtask
endmodule
""")
    assert _edges(r, "references", "field") == {("core", "bus_t"), ("core", "req_t")}
    assert _edges(r, "references", "parameter_type") == {("send()", "packet")} and "state_e" not in _stubs(r)


# -- instances, imports, includes ------------------------------------------------

def test_every_form_of_instance(tmp_path):
    r = _extract(tmp_path, """\
module top;
  leaf_a u_plain ();
  leaf_b #(.WIDTH(8), .T(cfg_pkg::t)) u_params (.*);
  leaf_c u_one (), u_two ();
  leaf_d u_array [3:0] ();
  (* keep_hierarchy *) leaf_e u_attribute ();
  if (1) begin : gen_if
    leaf_f u_generated ();
  end
  for (genvar i = 0; i < 4; i++) begin : gen_for
    leaf_g u_loop ();
  end
`ifdef FPGA
  leaf_h u_mem ();
`else
  leaf_i u_mem ();
`endif
  and (y, a, b);
endmodule
bind core leaf_j u_bound (.*);
""")
    assert _edges(r, "instantiates") == {("top", f"leaf_{x}") for x in "abcdefghi"} | {("core", "leaf_j")}
    assert ("top", "cfg_pkg::t") in _edges(r, "references", "generic_arg")


def test_every_instance_has_its_name_and_line(tmp_path):
    r = _extract(tmp_path, """\
module top;
  leaf
    #(.W(8))
    u_a (),
    u_b ();
  mux2 (y, a, b);  // a primitive needs no name
  always @(posedge clk) begin
    checks u_checks (d);
  end
endmodule
""")
    assert [(e["source_location"], e.get("instance")) for e in r["edges"] if e["relation"] == "instantiates"] == [
        ("L2", "u_a"), ("L5", "u_b"), ("L6", None), ("L8", "u_checks")]


def test_a_macro_in_the_place_of_a_module_name(tmp_path):
    """What it stands for is not known. The instances after it are."""
    r = _extract(tmp_path, """\
module top;
  `ICG_CELL u_gate (.clk(clk));
  `CELL(AND2, X4) u_and (.a(a)), u_nand [3:0] (.a(b));
  `FIFO #(.W(8)) u_fifo (.clk(clk));
  leaf u_leaf (.clk(clk));
endmodule
bind `CORE checker_a u_chk (.*);
bind `BANK(1) checker_b u_chk (.*);
bind `DUT.u_core checker_c #(.W(3)) u_chk (.*);
bind top.u_core checker_d u_chk (.*);
bind core checker_e u_chk (.*);
""")
    bound = {("t.sv", f"checker_{x}") for x in "abcd"} | {("core", "checker_e")}
    assert _edges(r, "instantiates") == {("top", "leaf"), *bound} and _edges(r, "instantiates", "bind") == bound
    assert "parse_errors" not in r


def test_a_call_is_no_instance(tmp_path):
    """`fill (mem);` was read as an instance of a module `fill`."""
    r = _extract(tmp_path, """\
module top;
  function void fill(ref logic [7:0] m []); endfunction
  task automatic step (int n); fill (mem); endtask
  initial begin fill (mem); step (3); end
endmodule
""")
    assert _edges(r, "instantiates") == set()


def test_a_cross_is_no_instance(tmp_path):
    """After a macro that the parser cannot read, it was one of a module `op_cp`."""
    r = _extract(tmp_path, """\
class env_cov;
  covergroup insn_cg;
    op_cp: coverpoint op { `DEF_BIN(load, 1); illegal_bins other = default; }
    `DEF_SEEN_CP(top_cp, addr == 32'd31)
    align_cross: cross op_cp, top_cp iff (addr < 8);
  endgroup
endclass
""")
    assert _edges(r, "instantiates") == set()


def test_ports_changed_by_ifdef_do_not_hide_the_module(tmp_path):
    """One header with variants, unlike the two headers of the next test."""
    r = _extract(tmp_path, """\
module core (
  input clk,
`ifdef SCAN
  input scan_en,
`endif
  output q
);
  leaf u_leaf (
`ifdef SCAN
    .se(scan_en),
`endif
    .clk(clk)
  );
endmodule
module chip (
  input clk
`ifdef DEBUG  // with its comma in front
  , output state
`endif
);
  core u_core (
    .clk(clk)
`ifdef DEBUG
    , .state(state)
`endif
  );
endmodule
""")
    assert _edges(r, "instantiates") == {("core", "leaf"), ("chip", "core")}


def test_two_headers_for_one_body_are_not_nested_modules(tmp_path):
    """The parser sees the second header inside the first, which has no
    `endmodule` of its own, and so everything after it as well."""
    r = _extract(tmp_path, """\
`ifdef FPGA
module core (input clk);
`else
module core (input clk, input rst_n);
`endif
  leaf u_leaf ();
endmodule
function int last(); return 1; endfunction
module other; endmodule
""")
    assert _edges(r, "instantiates") == {("core", "leaf")}
    assert _edges(r, "contains") == {("t.sv", "core"), ("t.sv", "last()"), ("t.sv", "other")}


def test_imports_name_the_importing_scope(tmp_path):
    r = _extract(tmp_path, "module core import cfg_pkg::*, math_pkg::clog2; (input clk);\nendmodule\n")
    assert _edges(r, "imports_from") == {("core", "cfg_pkg"), ("core", "math_pkg")}
    assert [n["source_file"] for n in r["nodes"] if n["label"] == "cfg_pkg"] == [""]


def test_includes_lead_to_the_file(tmp_path):
    """A class file is part of the package that includes it."""
    r = _extract_all(tmp_path, {
        "tb/env_pkg.sv": """\
`include "macros.svh"
`include `LOCAL_DEFINES
package env_pkg;
  `include "driver.svh"
  `include <vendor.svh>
endpackage
""",
        "tb/driver.svh": "class driver; endclass\n",
        "inc/macros.svh": "`define W 8\n",
    })
    assert _edges(r, "imports") == {("env_pkg.sv", "macros.svh"), ("env_pkg", "driver.svh"), ("env_pkg", "<vendor.svh>")}


def test_an_include_in_a_list_does_not_end_the_module(tmp_path):
    r = _extract(tmp_path, """\
module core (
  input clk,
  `include "ports_a.svh" // these end with a comma
  `include "ports_b.svh"
);
  leaf #(
    .W(8),
    `include "params.svh"
    .D(2)
  ) u_leaf (
    .clk(clk),
    `include "pins.svh"
  );
endmodule
module short (
  `include "ports_a.svh"
);
endmodule
module after; endmodule
""")
    assert _edges(r, "contains") == {("t.sv", "core"), ("t.sv", "short"), ("t.sv", "after")}
    assert _edges(r, "instantiates") == {("core", "leaf")}
    assert _edges(r, "imports") == {
        ("core", "ports_a.svh"), ("core", "ports_b.svh"), ("core", "params.svh"), ("core", "pins.svh"),
        ("short", "ports_a.svh")}
    assert [e["source_location"] for e in r["edges"] if e["relation"] == "imports"] == ["L3", "L4", "L8", "L12", "L16"]
    assert "parse_errors" not in r


def test_names_bind_across_files(tmp_path):
    r = _extract_all(tmp_path, {
        "rtl/top.sv": "module top import cfg_pkg::*; ();\n  leaf u_leaf ();\nendmodule\n",
        "rtl/leaf.sv": "module leaf; endmodule\n",
        "rtl/cfg_pkg.sv": "package cfg_pkg; endpackage\n",
        "tb/base.svh": "class base_test; endclass\n",
        "tb/smoke.svh": "class smoke_test extends base_test;\n  virtual bus_if vif;\nendclass\n",
        "tb/bus_if.sv": "interface bus_if; endinterface\n",
    })
    assert _edges(r, "instantiates") == {("top", "leaf")}
    assert _edges(r, "imports_from") == {("top", "cfg_pkg")}
    assert _edges(r, "inherits") == {("smoke_test", "base_test")}
    assert _edges(r, "references") == {("smoke_test", "bus_if")}
    assert all(n.get("source_file") for n in r["nodes"]), "a stub was left behind"


# -- text the parser cannot follow -----------------------------------------------

def test_syntax_error_is_reported_and_costs_only_its_surroundings(tmp_path):
    r = _extract(tmp_path, """\
class intact; function void f(); endfunction endclass
class damaged;
  function void g(); if (; endfunction
  function void h(); endfunction
endclass
class after extends damaged; function void i(); endfunction endclass
""")
    assert r["parse_errors"] == {"multiline_error": False, "first_error_line": 3}
    assert {("intact", ".f()"), ("damaged", ".g()"), ("damaged", ".h()"), ("after", ".i()")} <= _edges(r, "method")
    assert ("after", "damaged") in _edges(r, "inherits")


@pytest.mark.parametrize("source, relation, edge", [
    ("module m (input a);\n  leaf u_leaf ();\n  assign x = (;\n  `FOO(\n", "instantiates", ("m", "leaf")),
    ("class c extends b;\n  function void f(); endfunction\n  `FOO(\n", "method", ("c", ".f()")),
    # The class above lost its end, and does not swallow the next one.
    ("class c;\n  function void f(); endfunction\nclass d;\n  function void g(); endfunction\nendclass\n",
     "contains", ("t.sv", "d")),
    ("module m ( `PORTS input logic clk );\n  leaf u_leaf ();\nendmodule\n", "instantiates", ("m", "leaf")),
    ("module m (a, , b); input a, b; endmodule\nmodule n ({a, b}); input a, b; leaf u_leaf (); endmodule\n",
     "instantiates", ("n", "leaf")),
    ("module m (a[3:0], b); input a, b;\n  module inner; endmodule\n  leaf u_leaf ();\nendmodule\n",
     "instantiates", ("m", "leaf")),
    ("module m (a, , b); input a, b; endmodule\nmodule n ({a, b}); input a, b; endmodule\n", "contains", ("t.sv", "n")),
    ("module m ({a, b}, c); input a, b, c; endmodule\nendmodule\nmodule n ({a, b}); input a, b; endmodule\n",
     "contains", ("t.sv", "n")),  # one end too many
    ("typedef struct packed {\n  logic a;\n  `FIELDS\n} s_t;\nclass c; s_t s; endclass\n", "references", ("c", "s_t")),
    # The parser ends the declaration too early.
    ("module m;\n  `at_clk(1) begin\n    a <= 1;\n  end\n  class c; endclass\nendmodule\n", "contains", ("m", "c")),
    ("interface class i;\n  int n;\n  task t; endtask\nendclass\n", "method", ("i", ".t()")),
])
def test_a_damaged_declaration_keeps_its_members(tmp_path, source, relation, edge):
    assert edge in _edges(_extract(tmp_path, source), relation)


def test_only_a_lost_declaration_makes_an_extraction_partial(tmp_path):
    """Macros without a semicolon make syntax errors that cost nothing."""
    harmless = _extract(tmp_path, "module m;\n  `UNKNOWN_BLOCK(x)\n    a <= b;\n  end\nendmodule\n")
    assert harmless["parse_errors"]["multiline_error"] is False
    lost = _extract(tmp_path, "class a; endclass\n)) ;; ((\nfunction\n ) f (;\nendclass\n)) ((\ntask\n ) g (;\n")
    assert lost["parse_errors"] == {"multiline_error": True, "first_error_line": 3}


@pytest.mark.parametrize("source", [
    "clk, rst_n,\ndata\n",  # to include in a list of ports
    "covergroup cg;\n  [class;\n",
    'hier_block -module "a"\nhier_block -module "b"\n',  # a file of settings for Verilator
    # `ifdef and `else both open the struct, and then the `}` of an expression seems to close one.
    'typedef struct packed {\ntypedef struct{\n} cfg_t;\n end\n str = {str, $sformatf("%2x", data[i])};\n return str;\n',
])
def test_text_without_a_declaration(tmp_path, source):
    assert [n["label"] for n in _extract(tmp_path, source)["nodes"]] == ["t.sv"]


@pytest.mark.parametrize("text", [
    "constraint c { if (cfg.wide) { a[9:8] == cfg.map[r.part][cfg.sub.id]; } else { a[1:0] == cfg.map[r.part][cfg.sub.id]; } }",
    "function void h(); void'(randomize(x) with { x == limit[cfg.a.b][cfg.c.d]; }); endfunction",
    "`ASSERT(Ack_A, req |-> ##[1:3] ack)",
    "`ASSERT(Seq_A, a ##1 b |=> ##2 c, clk, !rst_n)",
    "`ASSERT(Past_A, $past(req, (2)) |-> ack)",
    "`COVER_ITEMS(cp_a: coverpoint x { bins lo = {0}; }, \"a(b\", 1)",
    "`COVER(modes, coverpoint mode { bins low = {0}; })",
    "function new(); mem = new(.path(`STR(`CORE.`RAM)), .depth($size(`CORE.`RAM))); endfunction",
    "`include `LOCAL_DEFINES",
    "function void last(int a, int b, /* none */ ); endfunction",
])
def test_text_that_tools_accept_and_the_grammar_does_not(tmp_path, text):
    """What follows is still a method of the class, and at its line."""
    r = _extract(tmp_path, f"class txn;\n  {text}\n  function void after(); endfunction\nendclass\nclass next; endclass\n")
    assert ("txn", ".after()") in _edges(r, "method")
    assert (_lines(r)[".after()"], _lines(r)["next"]) == ("L3", "L5")
    assert not _stubs(r) and "parse_errors" not in r


def test_macros_do_not_hide_what_is_around_them(tmp_path):
    r = _extract(tmp_path, """\
class driver extends base_driver #(`ITEM);
  `component_utils(driver)
  function void build();
    `info("BUILD", $sformatf("%0d", n))
    `check(ok, "message")
  endfunction
  task run(); endtask
endclass
module top;
  `ASSERT(Known_A, !$isunknown(q))
  `ASSERT(Idle_A, done |-> ##1 state == state_pkg::IDLE)
  leaf #(.W(`WIDTH)) u_leaf (.a(8'h`RESET));
endmodule
""")
    assert _edges(r, "references", "value") == {("top", "state_pkg")}
    assert _edges(r, "method") == {("driver", ".build()"), ("driver", ".run()")}
    assert _edges(r, "inherits") == {("driver", "base_driver")}
    assert _edges(r, "instantiates") == {("top", "leaf")}


def test_long_expression_does_not_exhaust_the_stack(tmp_path):
    r = _extract(tmp_path, f"module top;\n  assign y = {' | '.join(['a'] * 20000)};\n  leaf u_leaf ();\nendmodule\n")
    assert _edges(r, "instantiates") == {("top", "leaf")}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_escaped_names_and_strings_at_the_end_of_a_line(tmp_path, newline):
    r = _extract(tmp_path, newline.join((
        "module \\core+1", "(a); endmodule", "module \\probe[tb.a.b] ;", "endmodule",
        "module top; string s = \"it goes \\", "on\";",
        "\\core+1 u (); \\probe[tb.a.b] v (); \\plain w (); plain x (); endmodule", "")))
    assert _edges(r, "instantiates") == {("top", "core+1"), ("top", "probe[tb.a.b]"), ("top", "plain")}
    assert _stubs(r) == {"plain"} and "parse_errors" not in r
