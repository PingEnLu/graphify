"""Which function, task or class a SystemVerilog call reaches."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphify.extract import extract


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


def _calls(result: dict) -> dict[tuple[str, str], float]:
    return _edges(result, "calls")


# A testbench in the usual layout: every class in a file that its package includes.
TESTBENCH = {
    "lib/base_pkg.sv": """\
package base_pkg;
  `include "component.svh"
endpackage
""",
    "lib/component.svh": """\
class component;
  function new(string name, component parent); endfunction
  function string get_name(); endfunction
  virtual task run(); endtask
  function void log(string s); endfunction
endclass
""",
    "tb/env_pkg.sv": """\
package env_pkg;
  import base_pkg::*;
  function automatic int max_len(); return 64; endfunction
  `include "cfg.svh"
  `include "driver.svh"
  `include "env.svh"
endpackage
""",
    "tb/cfg.svh": """\
class cfg;
  virtual bus_if vif;
  static function cfg get_default(); endfunction
  function int size(); endfunction
endclass
""",
    "tb/driver.svh": """\
class driver extends component;
  cfg m_cfg;
  int sent[$];
  extern task run();
  function void report();
    log(get_name());
    if (sent.size() > max_len()) return;
  endfunction
endclass

task driver::run();
  super.run();
  m_cfg.vif.wait_clks(m_cfg.size());
  report();
endtask
""",
    "tb/env.svh": """\
class env extends component;
  driver agents[4];
  cfg m_cfg;
  function void build();
    m_cfg = new;
    m_cfg = cfg::get_default();
    foreach (agents[i]) agents[i] = new("d", this);
  endfunction
  task run();
    foreach (agents[i]) agents[i].run();
  endtask
endclass
""",
    "tb/bus_if.sv": """\
interface bus_if (input logic clk);
  task wait_clks(int n); endtask
endinterface
""",
}


def test_calls_in_a_testbench(tmp_path):
    r = _extract(tmp_path, TESTBENCH)
    assert _calls(r) == dict.fromkeys([
        # inherited from a class of an imported package
        ("driver.report", "component.log"), ("driver.report", "component.get_name"),
        # a function of the package that includes the class
        ("driver.report", "env_pkg.max_len"),
        ("driver.run", "component.run"), ("driver.run", "driver.report"),
        # through the types of the fields
        ("driver.run", "bus_if.wait_clks"), ("env.build", "cfg.get_default"),
        # construction, of classes without a constructor of their own
        ("env.build", "cfg"), ("env.build", "driver"),
    ], 1.0) | dict.fromkeys([
        # the object may be of a derived class
        ("driver.run", "cfg.size"), ("env.run", "driver.run"),
    ], 0.85)
    # `sent` is a queue, not a cfg: size() is its own.
    assert ("driver.report", "cfg.size") not in _calls(r)


def test_every_call_site_keeps_its_line(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  function void note(int n); endfunction
  function void run();
    note(1);
    note(2); note(3);
  endfunction
endpackage
"""})
    assert [e["source_location"] for e in result["edges"] if e["relation"] == "calls"] == ["L4", "L5"]


def test_construction_reaches_the_constructor(tmp_path):
    r = _extract(tmp_path, {"t.sv": """\
class item; function new(int n); endfunction endclass
class sub extends item; function new(); super.new(3); endfunction endclass
module tb;
  item a = new(1);
  task fill(); item b; b = new(2); b = sub::new(); endtask
  function item make(); make = new(3); endfunction  // the variable that holds the result
endmodule
class pool; item kids[2]; function void fill(sub kids[2]); this.kids[0] = new(4); endfunction endclass
"""})
    names = _names(r)
    assert sorted((names[e["source"]], names[e["target"]], e["source_location"], e["confidence_score"])
                  for e in r["edges"] if e["relation"] == "calls") == [
        ("pool.fill", "item.new", "L8", 1.0), ("sub.new", "item.new", "L2", 1.0), ("tb", "item.new", "L4", 1.0),
        ("tb.fill", "item.new", "L5", 1.0), ("tb.fill", "sub.new", "L5", 1.0), ("tb.make", "item.new", "L6", 1.0),
    ]


def test_every_creation_keeps_its_line(tmp_path):
    r = _extract(tmp_path, {"t.sv": """\
class item; function new(int n); endfunction endclass
class plain; endclass
class chain;
  chain next;
  extern function new(int length);
endclass
function chain::new(int length);
  if (length > 1) next = new(length - 1);
endfunction
module tb;
  item a, b; plain c, d; chain e;
  initial begin
    a = new(1); c = new;
    b = new(2); d = new;
    e = new(3);
  end
endmodule
"""})
    names = _names(r)
    assert sorted((names[e["source"]], names[e["target"]], e["source_location"])
                  for e in r["edges"] if e["relation"] == "calls") == [
        ("chain.new", "chain", "L8"), ("tb", "chain.new", "L15"), ("tb", "item.new", "L13"),
        ("tb", "item.new", "L14"), ("tb", "plain", "L13"), ("tb", "plain", "L14"),
    ]


def test_the_arguments_of_a_class_in_a_call_are_types(tmp_path):
    r = _extract(tmp_path, {"p.sv": """\
package p;
  class item; endclass
  class packet; endclass
  class frame; endclass
  class box #(type T = int); static function box make(); endfunction endclass
  class user;
    function void f();
      box #(item)::make();
      box #(packet)::type_id::create("b");
      b = box #(frame)::type_id::create("b");
    endfunction
  endclass
endpackage
"""})
    assert _edges(r, "references", "generic_arg") == {
        ("user.f", "p.item"): 1.0, ("user.f", "p.packet"): 1.0, ("user.f", "p.frame"): 1.0}


def test_method_name_alone_binds_nothing(tmp_path):
    """One class of the scan declares `get_name`. That says nothing about a call
    on an object whose type is unknown."""
    r = _extract(tmp_path, {
        "a.sv": "class named; function string get_name(); endfunction endclass\n",
        "b.sv": """\
class user;
  vendor_class h;
  function void f(other_class o); h.get_name(); o.get_name(); get_name(); $display("x"); endfunction
endclass
""",
    })
    assert _calls(r) == {}


def test_inner_variable_hides_the_outer_one(tmp_path):
    r = _extract(tmp_path, {"t.sv": """\
class a; task go(); endtask endclass
class b; task go(); endtask endclass
class user;
  a h;
  task field(); h.go(); endtask
  task argument(b h); h.go(); endtask
  task arguments(b first, h); h.go(); endtask
  task old_style; input b h; h.go(); endtask
  task blocks(); begin b h; h.go(); end endtask
  task after(); begin b h; end h.go(); endtask
endclass
"""})
    assert set(_calls(r)) == {
        ("user.field", "a.go"), ("user.argument", "b.go"), ("user.arguments", "b.go"), ("user.old_style", "b.go"),
        ("user.blocks", "b.go"), ("user.after", "a.go"),
    }


def test_a_typedef_of_a_typedef_of_a_type_parameter(tmp_path):
    r = _extract(tmp_path, {"p.sv": """\
package p;
  class any; function void go(); endfunction endclass
  class pkt; function void go(); endfunction endclass
  class fifo #(type T = any); typedef T item_t; typedef item_t entry_t; entry_t first; endclass
  class pkt_fifo extends fifo #(pkt); function void f(); first.go(); endfunction endclass
endpackage
"""})
    assert _calls(r) == {("pkt_fifo.f", "pkt.go"): 0.85}


def test_a_typedef_stands_for_its_class(tmp_path):
    r = _extract(tmp_path, {"p.sv": """\
package p;
  class registry #(type T = int); static function registry get(); endfunction function void set(); endfunction endclass
  class drv;
    typedef registry #(drv) proxy;
    typedef drv this_type;
    this_type next;
    function void f(); proxy::get(); drv::proxy::get(); next.g(); endfunction
    function void g(); endfunction
  endclass
endpackage
"""})
    assert _calls(r) == {("drv.f", "registry.get"): 1.0, ("drv.f", "drv.g"): 0.85}


# -- one call at a time --------------------------------------------------------

LIBRARY = {
    "p.sv": """\
package p;
  function void helper(); endfunction
  `include "cfg.svh"
  `include "base.svh"
  `include "drv.svh"
endpackage
""",
    "cfg.svh": """\
class cfg;
  function new(); endfunction
  function void load(); endfunction
  static function cfg get(); endfunction
endclass
class box #(type T = cfg, int N = 8);
  T content;
  function void sample(); endfunction
endclass
class named; virtual function string get_type_name(); endfunction endclass
class made extends named; `uvm_object_utils(made) endclass
class made_generic #(type T = int) extends named; `uvm_object_param_utils(made_generic #(T)) endclass
class listed extends named; `uvm_type_name_decl("listed") endclass
class unmade extends named; `uvm_field_utils_begin(unmade) `uvm_field_utils_end `my_macro(unmade) endclass
class counted extends vendor_class; covergroup cg; endgroup endclass
class outer #(type T = int); class inner #(type U = int); T t; U u; endclass endclass
""",
    "base.svh": """\
class base #(type T = cfg);
  typedef cfg cfg_t;
  typedef cfg cfgs_t[4];
  cfg m_cfg; base kids[2]; base next; made m_made; made_generic m_generic; listed m_listed; unmade m_unmade; counted m_count; outer #(cfg)::inner #(box #(cfg)) both;
  box #(cfg) cfgs; box #(base) bases; box #(.T(box #(base)), .N(2)) nested; box #(cfg) queue[$];
  covergroup cg; endgroup
  covergroup args with function sample(int n); endgroup
  function void step(); endfunction
endclass
""",
}


@pytest.mark.parametrize("statement, reached", [
    # a method of the object itself, and whoever overrides it is a class of its own
    ("step();", {"base.step": 1.0}),
    ("this.step();", {"base.step": 1.0}),
    ("super.step();", {"base.step": 1.0}),
    ("run();", {}),  # itself
    # an object, which may be of a derived class that overrides the method
    ("m_cfg.load();", {"cfg.load": 0.85}),
    ("this.m_cfg.load();", {"cfg.load": 0.85}),
    ("super.m_cfg.load();", {"cfg.load": 0.85}),
    ("kids[0].m_cfg.load();", {"cfg.load": 0.85}),
    ("kids[0].kids[1].step();", {"base.step": 0.85}),
    ("next.next.step();", {"base.step": 0.85}),  # a field, though arrays have a method next()
    ("kids.first().step();", {}),
    ("m_cfg.vendor_method();", {}),
    ("vendor_object.load();", {}),
    # the array itself has methods too
    ("kids.step();", {}),
    ("queue.sample();", {}),
    ("queue[0].sample();", {"box.sample": 0.85}),
    ("begin cfgs_t all; all.load(); end", {}),
    # a type parameter stands for another class in every use
    ("begin cfgs.content.load(); bases.content.step(); end", {"cfg.load": 0.85, "base.step": 0.85}),
    ("nested.content.content.step();", {"base.step": 0.85}),
    ("begin box #(box #(cfg)) b; b.content.content.load(); end", {"cfg.load": 0.85}),
    ("begin both.t.load(); both.u.sample(); end", {"cfg.load": 0.85, "box.sample": 0.85}),
    ("T::get();", {"cfg.get": 0.85}),  # its default, for all that shows here
    ("begin T t = new; t.load(); end", {"cfg.new": 0.85, "cfg.load": 0.85}),
    # packages and static methods
    ("helper();", {"p.helper": 1.0}),
    ("p::helper();", {"p.helper": 1.0}),
    ("p::missing();", {}),
    ("cfg::get();", {"cfg.get": 1.0}),
    ("p::cfg::get();", {"cfg.get": 1.0}),
    ("cfg_t::get();", {"cfg.get": 1.0}),
    # construction
    ("m_cfg = new;", {"cfg.new": 1.0}),
    ("begin cfg c = new m_cfg; m_cfg = new c; end", {}),  # a copy runs no constructor
    ("this.m_cfg = new();", {"cfg.new": 1.0}),
    ("begin automatic cfg c; c = new(); end", {"cfg.new": 1.0}),
    ("begin cfg_t c = new; c.load(); end", {"cfg.new": 1.0, "cfg.load": 0.85}),
    ("kids[0] = new;", {"base": 1.0}),
    ("begin vendor_class v = new; end", {}),
    # what a macro declares, and so hides the method of the base class
    ("m_made.get_type_name();", {}),
    ("made::get_type_name();", {"made": "references"}),
    ("m_listed.get_type_name();", {}),
    ("m_generic.get_type_name();", {"named.get_type_name": 0.85}),  # what has parameters has no name
    ("m_unmade.get_type_name();", {"named.get_type_name": 0.85}),
    # and what stands in the arguments of a macro
    ("`check(\"id\", $sformatf(\"%p\", helper()))", {"p.helper": 1.0}),
    # covergroups
    ("cg.sample();", {"base.cg": 1.0}),
    ("args.sample(3);", {"base.args": 1.0}),
    ("cg.get_coverage();", {}),
    ("cfgs.sample();", {"box.sample": 0.85}),  # a method of that name
    ("m_count.sample();", {}),
    ("m_count.cg.sample();", {"counted.cg": 1.0}),
    ("$cast(m_cfg, kids[0].m_cfg);", {}),
])
def test_what_a_call_reaches(tmp_path, statement, reached):
    result = _extract(tmp_path, {**LIBRARY, "drv.svh": f"""\
class drv #(type T = cfg) extends base;
  function void run();
    {statement}
  endfunction
endclass
"""})
    names = _names(result)
    assert {
        names[e["target"]]: e["confidence_score"] if e["relation"] == "calls" else e["relation"]
        for e in result["edges"] if names[e["source"]] == "drv.run"
        and (e["relation"] == "calls" or e.get("context") == "type")
    } == reached


@pytest.mark.parametrize("statement, reached", [
    ("cfg::get().load();", {"cfg.get": 1.0, "cfg.load": 0.85}),
    ("p::cfg::get().load();", {"cfg.get": 1.0, "cfg.load": 0.85}),
    ("late::get().load();", {"cfg.get": 1.0, "cfg.load": 0.85}),  # inherited
    ("hub::get().load();", {"hub.get": 1.0, "cfg.load": 0.85}),  # it returns another class,
    ("hub::get().route();", {"hub.get": 1.0}),  # which has no route()
    ("only #(cfg)::get().load();", {"only.get": 1.0, "cfg.load": 0.85}),
    ("vendor::get().load();", {}),
    ("hub::get_type().create_part(3);", {"hub.get_type": 1.0}),  # not what the UVM macros declare
])
def test_what_a_getter_returns(tmp_path, statement, reached):
    result = _extract(tmp_path, {**LIBRARY, "drv.svh": f"""\
class late extends cfg; endclass
class hub;
  static function cfg get(); endfunction
  static function cfg get_type(); endfunction
  function void route(); endfunction
endclass
class only #(type T = int); static function T get(); endfunction endclass
class drv;
  function void run();
    {statement}
  endfunction
endclass
"""})
    names = _names(result)
    assert {names[e["target"]]: e["confidence_score"] for e in result["edges"]
            if names[e["source"]] == "drv.run" and e["relation"] == "calls"} == reached


HIDING = """\
class pkt; function bit ok(); endfunction endclass
class raw; function bit ok(); endfunction endclass
class store; pkt in_store[$]; endclass
class base; pkt item, queue[$], named[string]; endclass
class derived extends base;
  raw item, queue[$], named[string]; store m_store;
  function void run();
    pkt found[$];
    STATEMENT
  endfunction
endclass
"""


@pytest.mark.parametrize("statement, reached", [
    ("item.ok(); this.queue[0].ok();", {"raw.ok"}),
    # the fields of the base class that this one hides
    ("super.item.ok();", {"pkt.ok"}),
    ("super.queue[0].ok();", {"pkt.ok"}),
    ("super.named[\"a\"].ok();", {"pkt.ok"}),
    ("foreach (super.queue[i]) super.queue[i].ok();", {"pkt.ok"}),
    # `item`, or the name in parentheses, is what the array has
    ("found = found.find with (item.ok());", {"pkt.ok"}),
    ("found = found.find(one) with (one.ok());", {"pkt.ok"}),
    ("found = found.find(one) with (one.ok() == item.ok());", {"pkt.ok", "raw.ok"}),
    ("found = super.queue.find with (item.ok());", {"pkt.ok"}),
    ("found = m_store.in_store.find_first with (!item.ok());", {"pkt.ok"}),
    ("queue.sort with (item.ok());", {"raw.ok"}),
    # variables of the method that hide a field
    ("foreach (named[item]) item.ok();", {}),
    ("randsequence (main) main : { pkt item; item.ok(); }; endsequence item.ok();", {"pkt.ok", "raw.ok"}),
    ("\n`ifdef DEBUG\n int n;\n`endif\n pkt item = found[0]; item.ok();", {"pkt.ok"}),
    # and one of a package, which does not
    ("vars_pkg::queue[0].ok(); vars_pkg::item = new;", {}),
])
def test_what_a_name_stands_for_in_a_call(tmp_path, statement, reached):
    result = _extract(tmp_path, {"t.sv": HIDING.replace("STATEMENT", statement)})
    assert _calls(result) == dict.fromkeys((("derived.run", name) for name in reached), 0.85)


def test_the_calls_in_a_file_that_a_class_includes_in_its_body(tmp_path):
    """The methods in that file know the fields of the class, and the class those in the file."""
    r = _extract(tmp_path, {
        "p.sv": """\
package p;
  class cfg; function void load(); endfunction endclass
  class big_cfg extends cfg; function void load(); endfunction endclass
  class base; cfg m_cfg; endclass
  class vseq extends base;
    cfg cfgs[string];
    `include "vseq__errors.svh"
    task body(); m_cfg.load(); m_other.load(); run_errors(); endtask
  endclass
endpackage
""",
        "vseq__errors.svh": """\
big_cfg m_cfg; cfg m_other;
task run_errors(); cfgs["a"].load(); this.m_cfg.load(); super.m_cfg.load(); nothing.load(); body(); endtask
""",
        "unit.sv": "p::cfg one[4];\nfunction void alone(); m_cfg.load(); one[0].load(); endfunction\n",
    })
    assert _calls(r) == dict.fromkeys([
        ("vseq.body", "big_cfg.load"), ("vseq.body", "cfg.load"),
        ("vseq.run_errors", "big_cfg.load"), ("vseq.run_errors", "cfg.load"),
        ("alone", "cfg.load"),
    ], 0.85) | {("vseq.body", "vseq.run_errors"): 1.0, ("vseq.run_errors", "vseq.body"): 1.0}


def test_a_field_of_an_interface_has_the_type_that_the_interface_imports(tmp_path):
    r = _extract(tmp_path, {"p.sv": """\
package a_pkg; class cfg; function void load(); endfunction endclass endpackage
package b_pkg; class cfg; function void load(); endfunction endclass endpackage
import a_pkg::*;
interface bus_if; import b_pkg::*; cfg m_cfg; endinterface
class user; virtual bus_if vif; task go(); vif.m_cfg.load(); endtask endclass
"""})
    names = _names(r)
    owners = {e["target"]: e["source"] for e in r["edges"] if e["relation"] in ("contains", "method")}
    assert [names[owners[owners[e["target"]]]] for e in r["edges"] if e["relation"] == "calls"] == ["b_pkg"]


def test_a_call_past_the_overrides_is_marked(tmp_path):
    """`super.f()` runs the f() of the base class, never that of a derived class.
    An edge has one context, so this has to hold for every call between the two."""
    result = _extract(tmp_path, {"t.sv": """\
class part; function void load(); endfunction endclass
class base; part m_part; function void f(); endfunction function void g(); endfunction endclass
class derived extends base;
  function void f(); super.f(); super.f(); endfunction
  function void h(); super.g(); g(); super.m_part.load(); endfunction
endclass
"""})
    names = _names(result)
    assert {(names[e["source"]], names[e["target"]], e["context"]) for e in result["edges"] if e["relation"] == "calls"} \
        == {("derived.f", "base.f", "super_call"), ("derived.h", "base.g", "call"), ("derived.h", "part.load", "call")}


def test_calls_on_ports_and_instances(tmp_path):
    r = _extract(tmp_path, {
        "bus_if.sv": """\
interface bus_if;
  task go(); endtask
  function int free(); endfunction
endinterface
""",
        "m.sv": """\
module m (bus_if port);
  bus_if inst ();
  virtual bus_if vif;
  property idle; @(posedge clk) port.free() == 0; endproperty
  property quiet(a); @(posedge clk) !a; endproperty
  assert property (quiet(x));
  function int next(int n); return next(n - 1); endfunction
  assign y = next(3);
  initial port.go();
  final $display(inst.free());
  always @(posedge clk) vif.go();
endmodule
""",
    })
    # An interface has no derived ones.
    assert _calls(r) == {("m", "bus_if.go"): 1.0, ("m", "bus_if.free"): 1.0, ("m.idle", "bus_if.free"): 1.0,
                         ("m", "m.next"): 1.0, ("m", "m.quiet"): 1.0}


def test_the_names_in_an_assertion(tmp_path):
    """A property, a sequence, a function without arguments and a signal are all
    just a name there, and with arguments the first three look the same."""
    result = _extract(tmp_path, {
        "p.sv": """\
package p;
  function bit ready(); return 1; endfunction
  function bit even(int n); return !(n % 2); endfunction
  property p_even(n); even(n); endproperty
endpackage
""",
        "m.sv": """\
module m (input clk, a, b, late);
  function bit ready(); return 0; endfunction
  function bit odd(int n); return n % 2; endfunction
  sequence s_req; a ##1 b; endsequence
  sequence s_ack(x); x ##[1:3] b; endsequence
  property p_ack; @(posedge clk) s_req |-> s_ack(a); endproperty
  property p_dead; @(posedge clk) a |-> b; endproperty
  a_ack: assert property (p_ack);
  c_req: cover sequence (@(posedge clk) s_req);
  a_odd: assume property (@(posedge clk) disable iff (b) a |-> odd(a));
  a_even: assert property (@(posedge clk) not p::p_even(a));
  a_ready: assert property (@(posedge clk) a |-> p::ready);
  a_late: assert property (@(posedge clk) late);
endmodule
module n (input clk);
  property late; @(posedge clk) 1; endproperty
endmodule
module o import p::*; (input clk, ready);
  a_ready: assert property (@(posedge clk) ready);
endmodule
""",
    })
    assert _calls(result) == {
        ("p.p_even", "p.even"): 1.0, ("m.p_ack", "m.s_req"): 1.0, ("m.p_ack", "m.s_ack"): 1.0, ("m", "m.p_ack"): 1.0,
        ("m", "m.s_req"): 1.0, ("m", "m.odd"): 1.0, ("m", "p.p_even"): 1.0, ("m", "p.ready"): 1.0}


@pytest.mark.parametrize("statement, reached", [
    ("void'(tr.randomize() with { len < 3; });", {"item.pre_randomize", "item.post_randomize"}),
    ("assert (longs[0].randomize(len));", {"item.pre_randomize", "long_item.post_randomize"}),
    ("void'(this.randomize());", {"env.post_randomize"}),
    ("if (!randomize()) return;", {"env.post_randomize"}),
    ("void'(std::randomize(n));", set()),
    ("void'(std::randomize());", set()),
    ("void'(vendor.randomize());", set()),
])
def test_randomize_runs_two_methods_of_the_object(tmp_path, statement, reached):
    result = _extract(tmp_path, {"p.sv": f"""\
package p;
  class item; rand int len; function void pre_randomize(); endfunction function void post_randomize(); endfunction endclass
  class long_item extends item; function void post_randomize(); endfunction endclass
  class env;
    item tr; long_item longs[2]; vendor_item vendor; int n;
    function void post_randomize(); endfunction
    function void run(); {statement} endfunction
  endclass
endpackage
"""})
    assert _calls(result) == {("env.run", method): 0.85 for method in reached}


def test_a_method_whose_body_is_in_another_file(tmp_path):
    result = _extract(tmp_path, {
        "p.sv": 'package p;\n  `include "drv.svh"\n  `include "drv_body.svh"\nendpackage\n',
        "drv.svh": "class drv;\n  extern function void f();\n  extern function void g();\n  extern function void lost();\n"
                   "endclass\n",
        "drv_body.svh": "function void drv::f(); g(); lost(); endfunction\nfunction void drv::g(); endfunction\n",
    })
    assert _calls(result) == {("drv.f", "drv.g"): 1.0, ("drv.f", "drv.lost"): 1.0}
    # One node for each, at the body if the scan has it, and declared by its class.
    assert [(e["source_file"], e["source_location"], e["confidence_score"]) for e in result["edges"]
            if e["relation"] == "method"] == [("drv.svh", "L2", 1.0), ("drv.svh", "L3", 1.0), ("drv.svh", "L4", 1.0)]
    names = _names(result)
    assert sorted((names[n["id"]], n["source_file"], n["source_location"]) for n in result["nodes"]
                  if names[n["id"]].startswith("drv.")) == [
        ("drv.f", "drv_body.svh", "L1"), ("drv.g", "drv_body.svh", "L2"), ("drv.lost", "drv.svh", "L4"),
        ("drv.svh", "drv.svh", "L1"),
    ]


# -- how sure a link is ----------------------------------------------------------

def test_base_class_outside_the_scan_leaves_a_doubt(tmp_path):
    """The library's base class may declare a `helper` that hides the package's."""
    r = _extract(tmp_path, {"p.sv": """\
package p;
  function void helper(); endfunction
  class known; function void f(); helper(); endfunction endclass
  class test extends uvm_test;
    function void own(); endfunction
    function void g(); own(); helper(); endfunction
  endclass
endpackage
"""})
    assert _calls(r) == {("known.f", "p.helper"): 1.0, ("test.g", "test.own"): 1.0, ("test.g", "p.helper"): 0.85}


@pytest.mark.parametrize("base", ["`BASE", "BASE"])
def test_base_chosen_by_the_user_of_the_class(tmp_path, base):
    r = _extract(tmp_path, {"p.sv": f"""\
package p;
  function void helper(); endfunction
  class component; function void log(); endfunction endclass
  class mixin #(type BASE = component) extends {base};
    function void f(); helper(); log(); endfunction
  endclass
endpackage
"""})
    logged = {("mixin.f", "component.log"): 0.85} if base == "BASE" else {}
    assert _calls(r) == {("mixin.f", "p.helper"): 0.85, **logged}


def test_a_value_parameter_is_no_type(tmp_path):
    """It hides a class of the same name, though."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class item; function void show(); endfunction endclass
  class width; function void show(); endfunction endclass
  class fifo #(int W = 1); function void push(); endfunction endclass
  class base_driver #(type REQ_T = item, int width = 8);
    fifo #(width) f;
    task go(); f.push(); width::show(); endtask
  endclass
  class driver extends base_driver #(item);
    fifo #(width) g;
    task run(); g.push(); f.push(); width::show(); endtask
  endclass
  class wide_driver extends base_driver #(item, 32); task run(); f.push(); endtask endclass
endpackage
"""})
    assert _calls(result) == dict.fromkeys([
        ("base_driver.go", "fifo.push"), ("driver.run", "fifo.push"), ("wide_driver.run", "fifo.push")], 0.85)


def test_a_type_parameter_hides_a_class_of_the_same_name(tmp_path):
    """Without a default nothing says what it stands for."""
    result = _extract(tmp_path, {
        "box.sv": """\
package box_pkg;
  class base #(type T); T item; endclass
  class box #(type T) extends base #(T); T other; task run(); item.go(); other.go(); endtask endclass
endpackage
""",
        "lib/types.sv": "class T; task go(); endtask endclass\n"})
    assert _calls(result) == {}


def test_doubts_about_a_name(tmp_path):
    r = _extract(tmp_path, {
        # No file includes these, so whatever does may have other classes of the same names.
        "a/base.svh": """\
class base; static function void make(); endfunction function void own(); endfunction endclass
class cover_c; covergroup cg; endgroup cover_c other; endclass
""",
        "b/user.svh": """\
class user extends base;
  cover_c c;
  function void f(); own(); base::make(); user::make(); report(); endfunction
  function void g(); c.cg.sample(); endfunction
  function void h(); c.other.cg.sample(); endfunction
endclass
""",
        # A package outside the scan may have a function of that name.
        "m.sv": """\
function void report(); endfunction
module m; import vendor_pkg::*; initial report(); endmodule
module n; import vendor_pkg::other; initial report(); endmodule
module o; import q::*; initial report(); endmodule
""",
        # Nor is it known what this class extends, though one of its methods is here.
        "v.sv": """\
function void vendor::own(); endfunction
function void helper(); endfunction
class strange extends vendor; function void f(); helper(); own(); endfunction endclass
""",
        # The first of two doubts counts: the base of `mid` is a guess.
        "q.sv": """\
package q;
  class low extends vendor_class; function void deep(); endfunction endclass
  class mid #(type B = low) extends B; function void near(); endfunction endclass
  class top extends mid; function void f(); near(); deep(); endfunction endclass
endpackage
""",
    })
    assert _calls(r) == {
        ("user.f", "base.own"): 0.85, ("user.f", "base.make"): 0.85,
        ("user.g", "cover_c.cg"): 0.85, ("user.h", "cover_c.cg"): 0.85,
        ("m", "report"): 0.85, ("n", "report"): 1.0, ("o", "report"): 1.0,
        ("strange.f", "helper"): 0.85, ("strange.f", "vendor.own"): 0.85,
        ("top.f", "mid.near"): 1.0, ("top.f", "low.deep"): 0.85,
    }
    assert _edges(r, "inherits")["user", "base"] == 0.85


def test_a_doubt_goes_with_the_name(tmp_path):
    """In `p`, drv may be a class of the vendor's package, whatever leads to it. So may the typedef."""
    names = """\
  typedef drv drv_t;
  class kid extends drv_t; function void f(); go(); endfunction endclass
  class holder #(type T = drv); endclass
  class held extends holder; function void f(); T::get(); endfunction endclass
  class user; function void f(); drv_t::get(); endfunction function void g(); file_t::get(); endfunction endclass
"""
    r = _extract(tmp_path, {"p.sv": f"""\
class drv; static function drv get(); endfunction function void go(); endfunction endclass
typedef drv file_t;
package p; import vendor_pkg::*;
{names}endpackage
package q;
{names.replace("class ", "class q_").replace("extends ho", "extends q_ho")}
  class wrap #(type B = drv) extends B; endclass
  class wrapped; function void f(); wrap::get(); endfunction endclass
endpackage
"""})
    assert _calls(r) == {
        **{(caller, called): score for package, score in (("", 0.85), ("q_", 1.0)) for caller, called in [
            (f"{package}kid.f", "drv.go"), (f"{package}held.f", "drv.get"),
            (f"{package}user.f", "drv.get"), (f"{package}user.g", "drv.get")]},
        ("wrapped.f", "drv.get"): 0.85,  # each user of `wrap` chooses its base
    }


def test_a_name_with_two_meanings_has_none(tmp_path):
    """Both branches of an `ifdef are in the graph, and they do not agree."""
    r = _extract(tmp_path, {"p.sv": """\
package p;
  function void helper(); endfunction
  class a; function void go(); endfunction endclass
  class b; function void go(); endfunction endclass
`ifdef FAST
  typedef a cfg_t;
`else
  typedef b cfg_t;
`endif
  class user; cfg_t c; function void f(); c.go(); endfunction endclass
  class derived extends cfg_t; function void f(); go(); helper(); endfunction endclass
endpackage
"""})
    assert _calls(r) == {("derived.f", "p.helper"): 0.85}


def test_what_goes_round_in_circles_ends(tmp_path):
    r = _extract(tmp_path, {
        "a.svh": """\
`include "b.svh"
class a extends b; function void f(); g(); missing(); endfunction endclass
function void outside(); this.missing(); super.missing(); endfunction
""",
        "b.svh": '`include "a.svh"\nclass b extends a; function void g(); f(); endfunction endclass\n',
        "c.sv": """\
typedef x_t y_t;
typedef y_t x_t;
typedef item::part item;
class node extends node::part; class part; endclass endclass
class user extends y_t;
  y_t y; item i; node n;
  function void f(); y.go(); i.go(); n.go(); go(); endfunction
endclass
""",
    })
    assert set(_calls(r)) == {("a.f", "b.g"), ("b.g", "a.f")}


def test_calls_of_other_languages_are_none_of_these(tmp_path):
    """A graph has the calls of the C model and of the scripts next to the testbench too."""
    others = {
        "model/model.h": "int step(int n);\n",
        "model/model.c": '#include "model.h"\nint step(int n) { return n; }\nint run(void) { return step(1); }\n',
        "scripts/run.py": "import helper\n\ndef main():\n    helper()\n\ndef helper():\n    pass\n",
        "scripts/run.sh": "helper() { echo; }\nhelper\n",
    }
    def calls(result: dict) -> set[tuple[str, str]]:
        names = _names(result)
        return {(names[e["source"]], names[e["target"]]) for e in result["edges"] if e["relation"] == "calls"}

    alone = calls(_extract(tmp_path / "alone", others))
    assert {("run", "step"), ("main", "helper")} <= alone
    r = _extract(tmp_path / "all", {**others, "t.sv": """\
module t;
  function int step(int n); endfunction
  function void report(); endfunction
  initial begin report(); helper(); void'(step(1)); end
endmodule
"""})
    assert calls(r) == alone | {("t", "t.report"), ("t", "t.step")}


def test_incremental_rebuild_keeps_the_calls(tmp_path):
    """Whichever file changes, the calls are those of a full build."""
    from graphify.watch import _rebuild_code

    def calls() -> set[tuple]:
        graph = json.loads((tmp_path / "graphify-out" / "graph.json").read_text(encoding="utf-8"))
        return {(e["source"], e["target"], e["confidence_score"], e["source_location"], e.get("context"))
                for e in graph["links"] if e["relation"] == "calls"}

    for name, source in TESTBENCH.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(source, encoding="utf-8")
    assert _rebuild_code(tmp_path, no_cluster=True, acquire_lock=False, force=True)
    full = calls()
    assert len(full) == 11
    for name, source in TESTBENCH.items():
        (tmp_path / name).write_text(source + "// touched\n", encoding="utf-8")
        assert _rebuild_code(tmp_path, changed_paths=[tmp_path / name], no_cluster=True, acquire_lock=False)
        assert calls() == full, name
