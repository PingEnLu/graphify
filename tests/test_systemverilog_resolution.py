"""What a SystemVerilog name means depends on its class, package and imports."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphify.extract import extract
from graphify.extractors.verilog import extract_verilog
from graphify.systemverilog_resolution import split_arguments


@pytest.fixture(autouse=True)
def no_failure(caplog):
    """extract() goes on without the links between files if the resolution fails."""
    yield
    messages = [record.getMessage() for when in ("setup", "call") for record in caplog.get_records(when)]
    assert not [message for message in messages if "resolution failed" in message]


def _extract(root: Path, files: dict[str, str]) -> dict:
    for name, source in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(source, encoding="utf-8")
    return extract([root / name for name in files], root=root, cache_root=root, parallel=False)


def _names(result: dict) -> dict[str, str]:
    """Node id -> `owner.name` for a member, `name` for the rest."""
    nodes = {n["id"]: n for n in result["nodes"]}
    names = {nid: n["label"].strip(".()") for nid, n in nodes.items()}
    owners = {
        e["target"]: e["source"] for e in result["edges"]
        if e["relation"] in ("contains", "method") and "metadata" in nodes[e["source"]]
    }
    return {
        nid: f"{names[owners[nid]]}.{name}" if nid in owners else name if nodes[nid]["source_file"] else f"?{name}"
        for nid, name in names.items()
    }


def _edges(result: dict, relation: str, context: str | None = None) -> dict[tuple[str, str], float]:
    names = _names(result)
    return {
        (names[e["source"]], names[e["target"]]): e["confidence_score"] for e in result["edges"]
        if e["relation"] == relation and context in (None, e.get("context"))
    }


# -- packages and files ----------------------------------------------------------

def test_same_name_in_two_packages_follows_the_import(tmp_path):
    r = _extract(tmp_path, {
        "a_pkg.sv": "package a_pkg; class cfg; endclass class only_a; endclass endpackage\n",
        "b_pkg.sv": "package b_pkg; class cfg; endclass endpackage\n",
        "all_pkg.sv": "package all_pkg; import a_pkg::*; export a_pkg::*; endpackage\n",
        "every_pkg.sv": "package every_pkg; import a_pkg::*; export *::*; endpackage\n",
        "one_pkg.sv": "package one_pkg; import a_pkg::*; import c_pkg::*; export c_pkg::*; endpackage\n",
        "c_pkg.sv": "package c_pkg; class only_c; endclass endpackage\n",
        "none_pkg.sv": "package none_pkg; import a_pkg::*; endpackage\n",
        "m.sv": """\
module everything; import a_pkg::*; cfg c; endmodule
module qualified; import a_pkg::*; b_pkg::cfg c; endmodule
module explicit; import a_pkg::*; import b_pkg::cfg; cfg c; endmodule
module local_type; import a_pkg::*; typedef int cfg; cfg c; endmodule
module only_the_name; import a_pkg::only_a; cfg c; endmodule
module two_names; import a_pkg::only_a; import a_pkg::cfg; cfg c; only_a x; endmodule
module exported; import all_pkg::*; only_a x; endmodule
module all_exported; import every_pkg::*; only_a x; endmodule
module not_exported; import none_pkg::*; only_a x; endmodule
module one_exported; import one_pkg::*; only_a x; only_c y; endmodule
""",
        "unit.sv": "import a_pkg::*;\nimport b_pkg::cfg;\nmodule around; cfg c; only_a x; endmodule\n",
    })
    assert _edges(r, "references") == dict.fromkeys([
        ("everything", "a_pkg.cfg"), ("qualified", "b_pkg.cfg"), ("explicit", "b_pkg.cfg"),
        ("local_type", "local_type.cfg"), ("only_the_name", "?cfg"),
        ("two_names", "a_pkg.cfg"), ("two_names", "a_pkg.only_a"),
        ("exported", "a_pkg.only_a"), ("all_exported", "a_pkg.only_a"), ("not_exported", "?only_a"),
        ("one_exported", "?only_a"), ("one_exported", "c_pkg.only_c"),
        ("around", "b_pkg.cfg"), ("around", "a_pkg.only_a"),
    ], 1.0)


def test_a_package_exports_no_name_that_it_declares_itself(tmp_path):
    """Nor does the export change what the name means inside: there, `import p::name;`
    goes before `import p::*;`."""
    r = _extract(tmp_path, {
        "a_pkg.sv": "package a_pkg; class cfg; endclass class env; endclass class only_a; endclass endpackage\n",
        "b_pkg.sv": "package b_pkg; class env; endclass endpackage\n",
        "c_pkg.sv": """\
package c_pkg;
  import a_pkg::*; export a_pkg::*;
  import b_pkg::env;
  `include "cfg.svh"
  class member; cfg c; env e; only_a o; endclass
endpackage
""",
        "cfg.svh": "class cfg; endclass\n",
        "m.sv": "module outside; import c_pkg::*; cfg c; only_a o; endmodule\n",
    })
    assert _edges(r, "references") == dict.fromkeys([
        ("c_pkg.member", "cfg"), ("c_pkg.member", "b_pkg.env"), ("c_pkg.member", "a_pkg.only_a"),
        ("outside", "cfg"), ("outside", "a_pkg.only_a"),
    ], 1.0)


def test_what_a_plain_module_says_is_in_the_graph(tmp_path):
    """Only what other files need besides the graph is kept for them, and most of a design needs nothing."""
    (tmp_path / "m.sv").write_text("""\
module core #(parameter WIDTH = 8, NAME = "core") (input logic clk, bus_if.slave bus);
  leaf #(WIDTH) u_leaf (.clk(clk));
  int count = 0;
endmodule
""", encoding="utf-8")
    assert not [n for n in extract_verilog(tmp_path / "m.sv")["nodes"] if "_sv" in n]


def test_an_included_file_is_where_the_path_leads(tmp_path):
    source = """\
`include "defs.svh"
`include "inc/defs.svh"
`include "../common/defs.svh"
`include "./sub/../inc/more.svh"
`include "tree/deep.svh"
`include "alone.svh"
`include "twice.svh"
`include "model.h"
`include "nowhere.svh"
`include "../common/far.svh"
module top; endmodule
"""
    r = _extract(tmp_path, {
        "ip/rtl/top.sv": source,
        "ip/rtl/defs.svh": "`define A 1\n", "ip/rtl/inc/defs.svh": "`define A 2\n", "ip/common/defs.svh": "`define A 3\n",
        "ip/rtl/inc/more.svh": "`define B\n",
        # Not next to the file: one that some include directory leads to.
        "lib/tree/deep.svh": "`define C\n", "lib/deep.svh": "`define C\n", "lib/alone.svh": "`define D\n",
        "ip/tb/twice.svh": "`define E 1\n", "other/tb/twice.svh": "`define E 2\n",
        "c/model.h": "int step(int n);\n",
        "lib/common/far.svh": "`define F\n", "lib/far.svh": "`define F\n",
    })
    nodes = {n["id"]: n for n in r["nodes"]}
    found = {(e["source_location"], nodes[e["target"]]["source_file"], e["confidence_score"])
             for e in r["edges"] if e["relation"] == "imports"}
    assert found == {
        ("L1", "ip/rtl/defs.svh", 1.0), ("L2", "ip/rtl/inc/defs.svh", 1.0), ("L3", "ip/common/defs.svh", 1.0),
        ("L4", "ip/rtl/inc/more.svh", 1.0), ("L5", "lib/tree/deep.svh", 1.0), ("L6", "lib/alone.svh", 1.0),
        ("L7", "ip/tb/twice.svh", 0.75), ("L8", "c/model.h", 1.0), ("L9", "", 1.0),
        ("L10", "lib/common/far.svh", 1.0),
    }


def test_the_file_that_includes_a_class_is_its_scope(tmp_path):
    """Two packages include the driver, and each has a `cfg` of its own. A class
    in a file that nothing includes is found too, but that is no more than likely."""
    r = _extract(tmp_path, {
        "x/x_pkg.sv": "package x_pkg;\n  class cfg; endclass\n  class only_x; endclass\n  `include \"drv.svh\"\nendpackage\n",
        "y/y_pkg.sv": "package y_pkg;\n  class cfg; endclass\n  `include \"drv.svh\"\nendpackage\n",
        "x/drv.svh": "class drv; cfg c; only_x o; alone a; endclass\n",
        "z/alone.svh": "class alone; endclass\n",
    })
    assert _edges(r, "references") == {
        ("drv", "x_pkg.cfg"): 0.75, ("drv", "x_pkg.only_x"): 1.0, ("drv", "alone"): 0.85,
    }


def test_the_body_of_a_method_belongs_to_the_class_around_it(tmp_path):
    """Two packages declare a `drv`, and have the bodies of its methods in a file of their own."""
    r = _extract(tmp_path, {name: text.replace("NAME", package) for package in ("x", "y") for name, text in {
        f"{package}_pkg.sv": 'package NAME_pkg;\n  `include "NAME_drv.svh"\n  `include "NAME_body.svh"\nendpackage\n',
        f"{package}_drv.svh": "class drv; extern function void f(); endclass\n",
        f"{package}_body.svh": "function void drv::f(); endfunction\n",
    }.items()})
    files = {n["id"]: n["source_file"] for n in r["nodes"]}
    assert sorted((files[e["source"]], files[e["target"]], e["confidence_score"]) for e in r["edges"]
                  if e["relation"] == "method") == [("x_drv.svh", "x_body.svh", 1.0), ("y_drv.svh", "y_body.svh", 1.0)]


def test_a_class_has_the_methods_of_the_files_that_its_body_includes(tmp_path):
    r = _extract(tmp_path, {
        "base_vseq.svh": 'class base_vseq;\n  `include "base_vseq__errors.svh"\n  task body(); endtask\nendclass\n',
        "base_vseq__errors.svh": '`include "checks.svh"\nvirtual task run_errors(); endtask\ntypedef int count_t;\n',
        "checks.svh": "virtual function bit is_ok(); endfunction\n",
        "other.svh": 'class other;\n  `include "checks.svh"\nendclass\n',
        "p.sv": 'package p;\n  `include "tasks.svh"\nendpackage\n',
        "tasks.svh": "task run(); endtask\n",
    })
    labels = {n["id"]: n["label"] for n in r["nodes"]}
    assert {(labels[e["source"]], labels[e["target"]], e["source_file"], e["source_location"])
            for e in r["edges"] if e["relation"] == "method"} == {
        ("base_vseq", ".body()", "base_vseq.svh", "L3"), ("base_vseq", ".run_errors()", "base_vseq__errors.svh", "L2"),
        ("base_vseq", ".is_ok()", "checks.svh", "L1"), ("other", ".is_ok()", "checks.svh", "L1")}
    assert {"run()", "count_t"} < {*labels.values()}


def test_nearest_of_several_definitions_is_a_guess(tmp_path):
    files = {f"{ip}/rtl/{name}.sv": f"module {name}; {body} endmodule\n"
             for ip in ("uart", "spi") for name, body in (("sync", ""), (f"{ip}_top", "sync u_sync ();"))}
    r = _extract(tmp_path, {**files, "tb/tb.sv": "module tb; sync u_sync (); endmodule\n"})
    files = {n["id"]: n["source_file"] for n in r["nodes"]}
    targets = {e["source"]: (files[e["target"]], e["confidence"], e["confidence_score"])
               for e in r["edges"] if e["relation"] == "instantiates"}
    assert targets == {
        "uart_rtl_uart_top_uart_top": ("uart/rtl/sync.sv", "INFERRED", 0.75),
        "spi_rtl_spi_top_spi_top": ("spi/rtl/sync.sv", "INFERRED", 0.75),
        "tb_tb_tb": ("", "EXTRACTED", 1.0),  # both are as near: the stub
    }


def test_what_comes_from_the_nearest_of_several_packages_is_a_guess(tmp_path):
    package = "package cfg_pkg; class cfg; endclass endpackage\n"
    r = _extract(tmp_path, {
        "a/cfg_pkg.sv": package, "b/cfg_pkg.sv": package, "one_pkg.sv": "package one_pkg; class one; endclass endpackage\n",
        "a/m.sv": "module m; import cfg_pkg::*; import one_pkg::*; cfg c; one o; endmodule\n",
    })
    files = {n["id"]: n["source_file"] for n in r["nodes"]}
    assert {files[e["target"]]: e["confidence_score"] for e in r["edges"] if e["relation"] == "references"} \
        == {"a/cfg_pkg.sv": 0.85, "one_pkg.sv": 1.0}


def test_a_class_in_a_file_that_nothing_includes_is_the_one_nearby(tmp_path):
    items = {f"{ip}/item.svh": "class item; endclass\n" for ip in "ab"}
    r = _extract(tmp_path, items | {
        f"{ip}/burst.svh": "class burst extends item; item last; endclass\n" for ip in "abc"})
    files = {n["id"]: n["source_file"] for n in r["nodes"]}
    links = {(e["relation"], files[e["source"]], files[e["target"]], e["confidence_score"]) for e in r["edges"]}
    assert {link for link in links if link[0] != "contains"} == {
        *((relation, f"{ip}/burst.svh", f"{ip}/item.svh", 0.75) for relation in ("inherits", "references") for ip in "ab"),
        # Both are as near: the stub.
        ("inherits", "c/burst.svh", "", 1.0), ("references", "c/burst.svh", "", 1.0),
    }


# -- types -------------------------------------------------------------------------

def test_type_that_is_out_of_reach_stays_unbound(tmp_path):
    """A macro declares `req_t` in every module that uses it. The only written
    `req_t` of the scan belongs to another module, and none of them means it."""
    r = _extract(tmp_path, {
        "bus.sv": "module bus;\n  `TYPEDEF_REQ(req_t)\n  req_t req;\nendmodule\n",
        "detail.sv": "module detail;\n  typedef struct packed { logic valid; } req_t;\n  req_t req;\nendmodule\n",
    })
    assert _edges(r, "references") == {("bus", "?req_t"): 1.0, ("detail", "detail.req_t"): 1.0}


def test_a_name_that_is_no_type_binds_to_none(tmp_path):
    """The parser cannot tell the arguments in `queue_c #(item, DEPTH)` apart."""
    r = _extract(tmp_path, {
        "other.sv": "function int depth(); endfunction\nmodule leaf; endmodule\n",
        "c_pkg.sv": "package c_pkg; class item; endclass parameter int DEPTH = 8; "
                    "function int size(); endfunction endpackage\n",
        "user.sv": """\
class user;
  import c_pkg::*;
  queue_c #(item, DEPTH) q;
  queue_c #(depth, leaf) r;
  queue_c #(c_pkg::DEPTH, vendor_pkg::MAX) s;
  queue_c #(vendor_item, c_pkg::item) t;
  queue_c #(size, known_pkg::MAX) u;
endclass
class other;
  import known_pkg::*;
  known_pkg::cfg c;
endclass
""",
    })
    assert _edges(r, "references", "generic_arg").keys() == {
        ("user", "c_pkg.item"), ("user", "?depth"), ("user", "?leaf"), ("user", "?size"),
        # Constants are not in the graph. What depends on one depends on its package,
        # if that is known at all.
        ("user", "c_pkg"), ("user", "?known_pkg"), ("user", "?vendor_item"),
    }
    assert ("other", "?known_pkg::cfg") in _edges(r, "references", "field")


def test_a_constant_leads_to_what_holds_it(tmp_path):
    r = _extract(tmp_path, {
        "c_pkg.sv": """\
package c_pkg;
  parameter int XLEN = 32;
  typedef enum { IDLE, BUSY } state_e;
  class limits; localparam int MAX = 2; endclass
endpackage
""",
        "m.sv": """\
module by_package; localparam int A = c_pkg::XLEN; endmodule
module by_class; import c_pkg::*; localparam int A = limits::MAX; endmodule
module casts; assign y = c_pkg::state_e'(x), z = c_pkg::XLEN'(x); endmodule
module elsewhere; localparam int A = vendor_pkg::MIN; endmodule
""",
    })
    assert _edges(r, "references", "value") == dict.fromkeys([
        ("by_package", "c_pkg"), ("by_class", "c_pkg.limits"),
        ("casts", "c_pkg.state_e"), ("casts", "c_pkg"), ("elsewhere", "?vendor_pkg"),
    ], 1.0)


def test_a_type_parameter_is_what_the_user_of_the_class_says(tmp_path):
    r = _extract(tmp_path, {
        "b_pkg.sv": """\
package b_pkg;
  class item; endclass
  class base #(type REQ = item, type RSP = REQ, int N = 1); typedef REQ req_t; endclass
endpackage
""",
        "d_pkg.sv": """\
package d_pkg;
  import b_pkg::*;
  class my_item extends item; endclass
  class by_place extends base #(my_item); RSP r; endclass
  class by_name extends base #(.N(2), .RSP(my_item)); RSP r; REQ q; endclass
  class by_default extends base; REQ r; endclass
  class handed_on #(type T = int) extends base #(T); REQ r; endclass
  class by_two extends handed_on #(my_item); REQ r; endclass
endpackage
""",
    })
    assert _edges(r, "references", "field") == dict.fromkeys([
        ("d_pkg.by_place", "d_pkg.my_item"),
        ("d_pkg.by_name", "d_pkg.my_item"), ("d_pkg.by_name", "b_pkg.item"),
        ("d_pkg.by_default", "b_pkg.item"),
        ("d_pkg.by_two", "d_pkg.my_item"),
        # `int` is nothing to refer to.
    ], 1.0)
    assert not any(n["label"] in ("REQ", "RSP", "T") for n in r["nodes"])


def test_a_type_parameter_with_its_class_in_front(tmp_path):
    """Inside of ``box``, ``box::T`` is what the user of the class says. The default is a guess."""
    r = _extract(tmp_path, {"p.sv": """\
package p;
  class item; endclass
  class box #(type T = item); extern function void put(box::T one); endclass
  function void box::put(box::T one); endfunction
endpackage
"""})
    assert _edges(r, "references", "parameter_type") == {("box.put", "p.item"): 0.85}


def test_a_class_that_extends_a_typedef_inherits_from_the_class_behind_it(tmp_path):
    r = _extract(tmp_path, {
        "d_pkg.sv": "package d_pkg;\n  class driver #(type T = int); T req; endclass\nendpackage\n",
        "p.sv": """\
package p;
  class item; endclass
  typedef d_pkg::driver #(item) item_driver;
  typedef item_driver any_driver;
  typedef vendor_driver #(item) vendor_t;
  class fast extends any_driver; T last; endclass
  class slow extends vendor_t; endclass
  class none extends lost_t; endclass
endpackage
""",
    })
    assert _edges(r, "inherits") == dict.fromkeys(
        [("p.fast", "d_pkg.driver"), ("p.slow", "?vendor_driver"), ("p.none", "?lost_t")], 1.0)
    assert {("p.fast", "p.any_driver"), ("p.slow", "p.vendor_t")} <= {*_edges(r, "references", "type")}
    assert _edges(r, "references", "field") == {("p.fast", "p.item"): 1.0}  # what the typedef gives for T


def test_a_name_is_looked_up_around_a_class_for_its_base_and_in_it_for_its_fields(tmp_path):
    r = _extract(tmp_path, {
        "p.sv": 'package p;\n  `include "item.svh"\n  `include "node.svh"\nendpackage\n',
        "item.svh": "class item; endclass\nclass other; endclass\nclass box; class part; endclass endclass\n",
        "node.svh": """\
class node extends item;
  typedef other item;
  p::node next; node last;
  item x;
  box::part y;
endclass
class big_box extends box; part z; endclass
""",
    })
    assert _edges(r, "inherits") == {("node", "item"): 1.0, ("big_box", "box"): 1.0}
    assert _edges(r, "references", "field") == dict.fromkeys(
        [("node", "node.item"), ("node", "box.part"), ("big_box", "box.part")], 1.0)


def test_an_interface_can_be_named_from_anywhere(tmp_path):
    r = _extract(tmp_path, {
        "bus_if.sv": "interface bus_if; modport master (); endinterface\n",
        "m.sv": """\
module m import vendor_pkg::*; (bus_if.master bus);
  class c; virtual bus_if vif; endclass
endmodule
""",
    })
    assert _edges(r, "references") == {("m", "bus_if"): 1.0, ("m.c", "bus_if"): 1.0}


def test_a_checker_bound_in_a_file_of_its_own(tmp_path):
    r = _extract(tmp_path, {
        "core.sv": "module core; endmodule\n", "chk.sv": "module chk; endmodule\n", "bind.sv": "bind core chk u_chk (.*);\n",
        "m.sv": "module m; Fifo a (); fifo b (); endmodule\n", "Fifo.sv": "module Fifo; endmodule\n",
    })
    assert _edges(r, "instantiates") == dict.fromkeys([("core", "chk"), ("m", "Fifo"), ("m", "?fifo")], 1.0)
    assert not any(n["label"] in ("core", "chk", "Fifo") for n in r["nodes"] if not n["source_file"])


def test_names_of_other_languages_do_not_bind_to_a_design(tmp_path):
    r = _extract(tmp_path, {
        "rtl/uart.sv": "module uart; endmodule\n", "rtl/top.sv": "module top; uart u (); hmac h (); endmodule\n",
        "rtl/hmac.sv": "module hmac; endmodule\n",
        "rtl/tb.sv": "class tb; Config c; endclass\n",
        "app/Model.java": "public class Model extends uart { }\n", "app/D.cs": "class D : uart { }\nclass Config { }\n",
        "app/m.py": "import hmac\nfrom hw import uart\n\nclass M(uart):\n    key = hmac.new()\n",
        "app/config.go": "package app\n\ntype Config interface{ Size() int }\n",
        "app/main.c": '#include "uart.h"\nint main(void) { return uart(); }\n',
    })
    rtl = {n["id"] for n in r["nodes"] if n["source_file"].endswith(".sv")}
    others = {n["id"] for n in r["nodes"] if n["source_file"]} - rtl
    assert [e for e in r["edges"] if {e["source"], e["target"]} & rtl and {e["source"], e["target"]} & others] == []
    assert _edges({**r, "edges": [e for e in r["edges"] if e["source"] in rtl]}, "instantiates") == {
        ("top", "uart"): 1.0, ("top", "hmac"): 1.0}


# -- incremental runs --------------------------------------------------------------

DESIGN = {
    "TOP.V": "module top; leaf u_leaf (); Fifo u_fifo (); endmodule\n",
    "leaf.sv": 'module leaf import cfg_pkg::*; ();\n  `include "regs.h"\n  state_e state;\nendmodule\n',
    "Fifo.sv": "module Fifo; endmodule\n",
    "checks.sv": "module checks; endmodule\n",
    "bind.sv": "bind leaf checks u_checks ();\n",
    "formal/bind.sv": "// The same for another tool.\nbind leaf checks u_checks ();\n",
    "cfg_pkg.sv": "package cfg_pkg; typedef enum { IDLE, BUSY } state_e; endpackage\n",
    # The model and a script know the names too.
    "regs.h": "#define SIZE 8\nint leaf(void);\n",
    "leaf.c": '#include "regs.h"\nint leaf(void) { return SIZE; }\n',
    "leaf.py": "class Fifo:\n    pass\n\ndef leaf():\n    return Fifo()\n",
    "uart/env_pkg.sv": """\
package env_pkg;
  `include "driver.svh"
  `include "driver_body.svh"
  `include "smoke.svh"
endpackage
""",
    "uart/driver.svh": "class driver;\n  extern task run();\nendclass\n",
    "uart/driver_body.svh": "task driver::run(); endtask\n",
    "uart/smoke.svh": 'class smoke extends driver;\n  driver other;\n  `include "smoke__checks.svh"\nendclass\n',
    "uart/smoke__checks.svh": "task check(); run(); endtask\n",
    "spi/driver.svh": "class driver; endclass\n",
}


def _build(root: Path, files: dict[str, str], changed: list[str] | None = None) -> tuple[dict, set]:
    """The graph that `graphify update` saves for ``files``, after a full build or
    for the ``changed`` ones."""
    from graphify.watch import _rebuild_code

    for name in files if changed is None else changed:
        if name in files:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(files[name], encoding="utf-8")
        else:
            (root / name).unlink()
    assert _rebuild_code(root, changed_paths=None if changed is None else [root / name for name in changed],
                         no_cluster=True, acquire_lock=False, force=changed is None)
    graph = json.loads((root / "graphify-out" / "graph.json").read_text(encoding="utf-8"))
    nodes = {n["id"]: (n["label"], n.get("source_file"), n.get("source_location")) for n in graph["nodes"]}
    return nodes, {(e["source"], e["relation"], e["target"], e.get("confidence_score"), e["source_location"])
                   for e in graph["links"]}


@pytest.mark.parametrize("name", DESIGN)
def test_an_update_gives_the_graph_of_a_full_build(tmp_path, name):
    """What the rest of the design refers to changes with the file."""
    design, without = tmp_path / "design", {other: text for other, text in DESIGN.items() if other != name}
    full = _build(design, DESIGN)
    assert _build(design, {**DESIGN, name: DESIGN[name] + "\n"}, [name]) == full
    assert _build(design, without, [name]) == _build(tmp_path / "without", without) != full
    assert _build(design, DESIGN, [name]) == full


def test_an_update_knows_where_the_unchanged_files_are(tmp_path):
    design = {
        "uart/tb/env.svh": '`include "timing.h"\n',
        "uart/model/timing.h": "#define BAUD 9600\n", "spi/model/timing.h": "#define BAUD 1000\n",
    }
    full = _build(tmp_path, design)
    assert {(source, target) for source, relation, target, score, _ in full[1] if (relation, score) == ("imports", 0.75)} \
        == {("uart_tb_env", "uart_model_timing")}
    assert _build(tmp_path, {**design, "uart/tb/env.svh": design["uart/tb/env.svh"] + "\n"}, ["uart/tb/env.svh"]) == full


def test_a_file_that_moves_away_is_followed(tmp_path):
    moved = {**DESIGN, "lib/cells/Fifo.sv": DESIGN["Fifo.sv"], "uart/seq/smoke.svh": DESIGN["uart/smoke.svh"]}
    del moved["Fifo.sv"], moved["uart/smoke.svh"]
    _build(tmp_path / "design", DESIGN)
    updated = _build(tmp_path / "design", moved, ["Fifo.sv", "lib/cells/Fifo.sv", "uart/smoke.svh", "uart/seq/smoke.svh"])
    assert updated == _build(tmp_path / "moved", moved)
    assert {label for label, source_file, _ in updated[0].values() if not source_file} == set()


@pytest.mark.parametrize("text, arguments", [
    ("()", {}),
    ("(a,f(b,c),{d,e[1,2]})", {"0": "a", "1": "f(b,c)", "2": "{d,e[1,2]}"}),
    ("(this,.cntxt(f(null)),.empty())", {"0": "this", "cntxt": "f(null)", "empty": ""}),
    # A bracket, a comma or a quote may be a part of a string.
    (r'("a,b)","(",c)', {"0": '"a,b)"', "1": '"("', "2": "c"}),
    (r'("say \"a,b\"",c)', {"0": r'"say \"a,b\""', "1": "c"}),
    (r'("c:\\",d)', {"0": r'"c:\\"', "1": "d"}),
])
def test_arguments_are_cut_at_the_commas_between_them(text, arguments):
    assert split_arguments(text) == arguments
