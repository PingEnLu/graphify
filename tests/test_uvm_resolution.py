"""The links of a UVM testbench that only a call into the library makes."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from graphify.build import build_from_json, edge_evidence
from graphify.extract import extract
from graphify.uvm_resolution import _is_numbered, is_made_by

# Any other relation of the code is none of these links.
_OTHERS = {"contains", "method", "imports", "imports_from", "inherits", "references"}


@pytest.fixture(autouse=True)
def no_failure(caplog):
    """extract() goes on without these links if the resolution fails."""
    yield
    messages = [record.getMessage() for when in ("setup", "call") for record in caplog.get_records(when)]
    assert not [message for message in messages if "resolution failed" in message]


def _extract(root: Path, files: dict[str, str]) -> dict:
    for name, source in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(source, encoding="utf-8")
    result = extract([root / name for name in files], root=root, cache_root=root, parallel=False)
    assert {end for e in result["edges"] for end in (e["source"], e["target"])} <= {n["id"] for n in result["nodes"]}
    return result


def _links(result: dict) -> dict[tuple[str, str, str], float]:
    """(source, relation, target) -> score. A method is `class.name`, and a class
    that the scan does not declare `?name`."""
    nodes = {n["id"]: n for n in result["nodes"]}
    names = {nid: n["label"].strip(".()") for nid, n in nodes.items()}
    owners = {e["target"]: e["source"] for e in result["edges"] if e["relation"] == "method"}

    def name(nid: str) -> str:
        if nid in owners:
            return f"{names[owners[nid]]}.{names[nid]}"
        is_known = nodes[nid]["source_file"] or nodes[nid]["metadata"]["kind"] == "config_db"
        return nodes[nid]["label"] if nid not in names or " " in nodes[nid]["label"] else \
            names[nid] if is_known else f"?{names[nid]}"

    return {(name(e["source"]), e["relation"], name(e["target"])): e.get("confidence_score", 1.0)
            for e in result["edges"] if e["relation"] not in _OTHERS}


def _parts(result: dict) -> dict[tuple[str, str, str | None], float]:
    """(class, class of a part, instance name of the part) -> score."""
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    return {(labels[e["source"]], labels[e["target"]], e.get("instance")): e["confidence_score"]
            for e in result["edges"] if e["relation"] == "instantiates"}


# -- a testbench -------------------------------------------------------------------

TESTBENCH = {
    "tb.sv": """\
module tb;
  import uvm_pkg::*;
  import bus_pkg::*;
  logic clk;
  bus_if bus (.clk(clk));
  dut u_dut (.valid(bus.valid));
  initial begin
    uvm_config_db#(virtual bus_if)::set(null, "uvm_test_top.*", "vif", bus);
    run_test("smoke_test");
  end
endmodule
""",
    "bus_if.sv": "interface bus_if (input logic clk);\n  logic valid;\nendinterface\n",
    "bus_pkg.sv": """\
package bus_pkg;
  import uvm_pkg::*;
  `include "uvm_macros.svh"
  `uvm_analysis_imp_decl(_in)
  typedef virtual bus_if bus_vif;
  `include "items.svh"
  `include "agent.svh"
  `include "env.svh"
  `include "tests.svh"
endpackage
""",
    "items.svh": """\
class item extends uvm_sequence_item;
  `uvm_object_utils(item)
  function new(string name = "item"); super.new(name); endfunction
endclass

class bad_item extends item;
  `uvm_object_utils(bad_item)
endclass

class cfg extends uvm_object;
  `uvm_object_utils(cfg)
  bit is_active = 1;
endclass
""",
    # Which classes the agent is made of is said by the class derived from it.
    "agent.svh": """\
class base_agent #(type CFG_T = uvm_object, type DRV_T = uvm_driver, type MON_T = uvm_monitor) extends uvm_agent;
  CFG_T m_cfg;
  DRV_T drv;
  MON_T mon;
  uvm_sequencer #(item) sqr;
  uvm_analysis_port #(item) ap;
  function void build_phase(uvm_phase phase);
    if (!uvm_config_db #(CFG_T)::get(this, "", "cfg", m_cfg)) `uvm_fatal("CFG", "none")
    mon = MON_T::type_id::create("mon", this);
    drv = DRV_T::type_id::create("drv", this);
    sqr = uvm_sequencer#(item)::type_id::create("sqr", this);
    ap = new("ap", this);
  endfunction
  function void connect_phase(uvm_phase phase);
    drv.seq_item_port.connect(sqr.seq_item_export);
    mon.ap.connect(ap);
  endfunction
endclass

class driver extends uvm_driver #(item);
  `uvm_component_utils(driver)
  bus_vif vif;
  function void build_phase(uvm_phase phase);
    void'(uvm_config_db#(bus_vif)::get(this, "", "vif", vif));
  endfunction
endclass

class slow_driver extends driver;
  `uvm_component_utils(slow_driver)
endclass

class monitor extends uvm_monitor;
  `uvm_component_utils(monitor)
  uvm_analysis_port #(item) ap;
  task run_phase(uvm_phase phase);
    item seen = item::type_id::create("seen");
    ap.write(seen);
  endtask
endclass

class agent extends base_agent #(.CFG_T(cfg), .DRV_T(driver), .MON_T(monitor));
  `uvm_component_utils(agent)
endclass
""",
    "env.svh": """\
class scoreboard extends uvm_scoreboard;
  `uvm_component_utils(scoreboard)
  uvm_analysis_imp_in #(item, scoreboard) in_imp;
  uvm_tlm_analysis_fifo #(item) out_fifo;
  function void build_phase(uvm_phase phase);
    in_imp = new("in_imp", this);
    out_fifo = new("out_fifo", this);
  endfunction
  function void write_in(item t); endfunction
endclass

class coverage extends uvm_subscriber #(item);
  `uvm_component_utils(coverage)
  function void write(item t); endfunction
endclass

class env extends uvm_env;
  `uvm_component_utils(env)
  agent agents[2];
  agent out_agent;
  scoreboard scb;
  coverage cov;
  function void build_phase(uvm_phase phase);
    foreach (agents[i]) agents[i] = agent::type_id::create($sformatf("agent_%0d", i), this);
    out_agent = agent::type_id::create(.name("out_agent"), .parent(this));
    scb = scoreboard::type_id::create("scb", this);
    cov = new("cov", this);
  endfunction
  function void connect_phase(uvm_phase phase);
    agents[0].ap.connect(scb.in_imp);
    agents[0].ap.connect(cov.analysis_export);
    out_agent.mon.ap.connect(scb.out_fifo.analysis_export);
  endfunction
endclass
""",
    "tests.svh": """\
class base_seq extends uvm_sequence #(item);
  `uvm_object_utils(base_seq)
  task body(); `uvm_do(req) endtask
endclass

class burst_seq extends base_seq;
  `uvm_object_utils(burst_seq)
endclass

class base_test extends uvm_test;
  `uvm_component_utils(base_test)
  env m_env;
  cfg m_cfg;
  function void build_phase(uvm_phase phase);
    m_cfg = cfg::type_id::create("m_cfg", this);
    uvm_config_db#(cfg)::set(this, "m_env.agent_*", "cfg", m_cfg);
    m_env = env::type_id::create("m_env", this);
  endfunction
endclass

class smoke_test extends base_test;
  `uvm_component_utils(smoke_test)
  task run_phase(uvm_phase phase);
    burst_seq seq = burst_seq::type_id::create("seq");
    seq.start(m_env.out_agent.sqr);
  endtask
endclass

class error_test extends smoke_test;
  `uvm_component_utils(error_test)
  function void build_phase(uvm_phase phase);
    driver::type_id::set_type_override(slow_driver::get_type());
    set_inst_override_by_type("m_env.agent_0.mon.*", item::get_type(), bad_item::get_type());
    super.build_phase(phase);
  endfunction
endclass
""",
}

# As much of the library as the testbench gets by with.
LIBRARY = {"uvm/uvm_pkg.sv": """\
package uvm_pkg;
  class uvm_object; function new(string name = ""); endfunction endclass
  class uvm_phase extends uvm_object; endclass
  class uvm_component extends uvm_object;
    function new(string name, uvm_component parent); endfunction
    virtual function void build_phase(uvm_phase phase); endfunction
    virtual function void connect_phase(uvm_phase phase); endfunction
    function void set_inst_override_by_type(string path, uvm_object a, uvm_object b); endfunction
  endclass
  class uvm_analysis_port #(type T = int) extends uvm_object;
    function void connect(uvm_object provider); endfunction
    function void write(T t); endfunction
  endclass
  class uvm_analysis_imp #(type T = int, type IMP = int) extends uvm_object; endclass
  class uvm_tlm_analysis_fifo #(type T = int) extends uvm_component; uvm_analysis_imp #(T, T) analysis_export; endclass
  class uvm_seq_item_pull_port #(type REQ = int, type RSP = REQ) extends uvm_object;
    function void connect(uvm_object provider); endfunction
  endclass
  class uvm_sequence_item extends uvm_object; endclass
  class uvm_sequencer #(type REQ = uvm_sequence_item, type RSP = REQ) extends uvm_component;
    uvm_seq_item_pull_port #(REQ, RSP) seq_item_export;
  endclass
  class uvm_sequence #(type REQ = uvm_sequence_item, type RSP = REQ) extends uvm_sequence_item;
    REQ req;
    task start(uvm_component sequencer); body(); endtask
    virtual task body(); endtask
  endclass
  class uvm_driver #(type REQ = uvm_sequence_item, type RSP = REQ) extends uvm_component;
    uvm_seq_item_pull_port #(REQ, RSP) seq_item_port;
    REQ req;
  endclass
  class uvm_monitor extends uvm_component; endclass
  class uvm_agent extends uvm_component; endclass
  class uvm_scoreboard extends uvm_component; endclass
  class uvm_subscriber #(type T = int) extends uvm_component; uvm_analysis_imp #(T, uvm_subscriber #(T)) analysis_export; endclass
  class uvm_env extends uvm_component; endclass
  class uvm_test extends uvm_component; endclass
endpackage
"""}


@pytest.fixture(scope="module", params=[{}, LIBRARY], ids=["library elsewhere", "library in the scan"])
def testbench(request, tmp_path_factory) -> dict:
    return _extract(tmp_path_factory.mktemp("tb"), TESTBENCH | request.param)


def _own(result: dict, relation: str) -> dict[tuple[str, str], float]:
    """The links between classes of the testbench, not those to the library's.
    Of several between two classes, the most certain."""
    result = {**result, "edges": sorted(result["edges"], key=lambda e: e["confidence_score"])}
    return {(source, target): score for (source, its_relation, target), score in _links(result).items()
            if its_relation == relation and "uvm_" not in f"{source} {target}"}


def test_the_factory_builds_the_component_tree(testbench):
    assert _own(testbench, "instantiates") == {
        ("tb", "bus_if"): 1.0, ("tb", "?dut"): 1.0,
        ("tb", "smoke_test"): 0.95,  # a string names the class
        ("base_test", "env"): 1.0,
        ("env", "agent"): 1.0, ("env", "scoreboard"): 1.0, ("env", "coverage"): 1.0,
        # base_agent creates them. That they are a driver and a monitor is said by `agent`.
        ("agent", "driver"): 1.0, ("agent", "monitor"): 1.0,
        ("agent", "slow_driver"): 0.75,  # in error_test
    }


def test_an_instance_keeps_the_name_that_the_simulator_shows(testbench):
    labels = {n["id"]: n["label"] for n in testbench["nodes"]}
    assert {(labels[e["source"]], e["instance"], labels[e["target"]]) for e in testbench["edges"]
            if e["relation"] == "instantiates" and labels[e["source"]] in ("tb", "env", "agent")} == {
        ("tb", "bus", "bus_if"), ("tb", "u_dut", "dut"), ("tb", "uvm_test_top", "smoke_test"),
        ("env", "agent_%0d", "agent"), ("env", "out_agent", "agent"), ("env", "scb", "scoreboard"), ("env", "cov", "coverage"),
        ("agent", "drv", "driver"), ("agent", "mon", "monitor"), ("agent", "drv", "slow_driver"),
    }


def test_ports_connect_the_classes_that_have_them(testbench):
    assert _own(testbench, "connects_to") == {
        ("driver", "agent"): 1.0,  # the sequencer is the library's, so its port is one of the agent
        ("monitor", "agent"): 1.0,
        ("agent", "scoreboard"): 1.0, ("agent", "coverage"): 1.0,
        ("monitor", "scoreboard"): 1.0,  # by way of the fifo in it
        ("monitor", "coverage"): 0.95,  # by way of the port of the agent
    }


def test_the_configuration_joins_those_who_write_and_read_an_entry(testbench):
    assert _own(testbench, "writes_to") == {
        ("tb", "config_db vif (virtual bus_if)"): 1.0, ("base_test.build_phase", "config_db cfg (cfg)"): 1.0,
    }
    assert _own(testbench, "reads_from") == {
        ("driver.build_phase", "config_db vif (virtual bus_if)"): 1.0, ("agent", "config_db cfg (cfg)"): 1.0,
    }


def test_factory_overrides(testbench):
    assert _own(testbench, "overrides") == {
        ("error_test.build_phase", "driver"): 1.0, ("error_test.build_phase", "item"): 1.0,
    }


def test_calls_that_the_library_makes(testbench):
    calls = _own(testbench, "calls")
    has_library = any(n["label"] == "uvm_pkg" and n["source_file"] for n in testbench["nodes"])
    assert {pair: calls.get(pair) for pair in [
        ("smoke_test.run_phase", "base_seq.body"),  # start() of a sequence that inherits its body()
        ("monitor.run_phase", "scoreboard.write_in"), ("monitor.run_phase", "coverage.write"),
        ("base_seq.body", "item.new"),  # `uvm_do(req), and the library declares `req`
        ("base_seq.body", "bad_item"), ("monitor.run_phase", "bad_item"),  # in error_test
    ]} == {
        ("smoke_test.run_phase", "base_seq.body"): 0.95,
        ("monitor.run_phase", "scoreboard.write_in"): 0.85, ("monitor.run_phase", "coverage.write"): 0.85,
        ("base_seq.body", "item.new"): 0.95 if has_library else 0.85,
        ("base_seq.body", "bad_item"): 0.75, ("monitor.run_phase", "bad_item"): 0.75,
    }
    # `m_cfg` is made with a parent too, but it is an object, and no part of the test.
    assert calls["base_test.build_phase", "cfg"] == 1.0


def test_what_a_sequence_reaches_through_its_sequencer(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class cfg extends uvm_object; function int size(); endfunction endclass
  class bus_sqr extends uvm_sequencer; endclass
  class top_sqr extends uvm_sequencer; bus_sqr m_bus; cfg m_cfg; function void note(); endfunction endclass
  class bus_seq extends uvm_sequence; task body(); endtask endclass
  class top_seq extends uvm_sequence;
    `uvm_object_utils(top_seq)
    `uvm_declare_p_sequencer(top_sqr)
    bus_seq m_seq;
    task body();
      p_sequencer.note();
      if (p_sequencer.m_cfg.size() > 2) m_seq.start(p_sequencer.m_bus);
      `uvm_do_on(m_seq, p_sequencer.m_bus)
    endtask
  endclass
endpackage
"""})
    assert _links(result) == {
        ("top_seq.body", "calls", "top_sqr.note"): 0.85, ("top_seq.body", "calls", "cfg.size"): 0.85,
        ("top_seq.body", "calls", "bus_seq"): 0.95, ("top_seq.body", "calls", "bus_seq.body"): 0.95}
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    assert ("top_seq", "top_sqr", "field") in {
        (labels[e["source"]], labels[e["target"]], e.get("context")) for e in result["edges"]}


def test_every_link_says_once_what_it_is_and_how_sure(testbench):
    edges = [e for e in testbench["edges"] if e["relation"] not in _OTHERS]
    sites = [(e["source"], e["relation"], e["target"], e["source_location"], e["source_file"], e.get("instance"))
             for e in edges]
    assert len(sites) == len(set(sites))
    assert {(e["confidence"], e["confidence_score"]) for e in edges} == {
        ("EXTRACTED", 1.0), ("INFERRED", 0.95), ("INFERRED", 0.85), ("INFERRED", 0.75)}
    labels = {n["id"]: n["label"] for n in testbench["nodes"]}
    assert {(labels[e["source"]], labels[e["target"]]) for e in testbench["edges"]
            if e["relation"] == "references" and labels[e["source"]].startswith("config_db ")} >= {
        ("config_db vif (virtual bus_if)", "bus_if"), ("config_db cfg (cfg)", "cfg")}


# -- one call at a time --------------------------------------------------------------

PARTS = """\
package p;
  class item extends uvm_sequence_item; endclass
  class bad_item extends item; endclass
  class cfg extends uvm_object; endclass
  class drv extends uvm_driver #(item); endclass
  class slow_drv extends drv; endclass
  class sqr extends uvm_sequencer #(item); endclass
  class seq extends uvm_sequence #(item); task body(); endtask endclass
  class own_seq extends seq; task start(sqr s); endtask endclass
  class cbs extends uvm_callback; function void pre_send(drv d, item i); endfunction endclass
  class socket;
    function void connect(sqr s); endfunction
    static function socket create(string name, env parent); endfunction
  endclass
  class agt extends uvm_agent; sqr m_sqr; drv m_drv; uvm_analysis_port #(item) ap; endclass
  class cust_agent extends vendor_agent; agt m_agt; endclass
  typedef virtual bus_if bus_vif;
  typedef virtual vendor_if vendor_vif;
  typedef uvm_config_db#(virtual bus_if) bus_db;
  class block extends uvm_reg_block; uvm_reg_map jtag_map; endclass
  class table_c #(type T = int); static function void set(string name); endfunction endclass
  class env extends uvm_env;
    drv m_drv; agt m_agt; cfg m_cfg; seq m_seq; own_seq m_own; item m_item; block ral; socket sock;
    uvm_factory factory; virtual bus_if vif; vendor_agent vip; cust_agent cust; vendor_reg vreg; uvm_reg one_reg;
    function void pre_send(drv d, item i); endfunction  // not what a callback macro calls
    task f(uvm_phase phase);
      STATEMENT
    endtask
  endclass
endpackage
interface bus_if; endinterface
"""


@pytest.mark.parametrize("statement, expected", [
    # components
    ('m_drv = drv::type_id::create("m_drv", this);',
     {("env", "instantiates", "drv"): 1.0, ("env.f", "calls", "drv"): 1.0}),
    ('m_drv = new("m_drv", this);', {("env", "instantiates", "drv"): 1.0, ("env.f", "calls", "drv"): 1.0}),
    ('$cast(m_drv, create_component("drv", "m_drv"));', {("env", "instantiates", "drv"): 0.95}),
    ('$cast(m_drv, factory.create_component_by_name("drv", get_full_name(), "m_drv", this));',
     {("env", "instantiates", "drv"): 0.95}),
    ('$cast(m_drv, factory.create_component_by_type(drv::get_type(), get_full_name(), "m_drv", this));',
     {("env", "instantiates", "drv"): 1.0}),
    ('begin uvm_object_wrapper w; $cast(m_drv, factory.create_component_by_type(w, "", "m_drv", this)); end', {}),
    ('$cast(m_drv, factory.create_component_by_type(drv::get_type(), "", "m_drv", m_agt));',
     {("agt", "instantiates", "drv"): 1.0}),
    ('$cast(m_drv, factory.create_component_by_type(.requested_type(drv::get_type()), .name("m_drv"), .parent(m_agt)));',
     {("agt", "instantiates", "drv"): 1.0}),
    ('$cast(m_drv, factory.create_component_by_name(.requested_type_name("drv"), .name("m_drv"), .parent(this)));',
     {("env", "instantiates", "drv"): 0.95}),
    # A component from outside the scan: all that shows is its parent.
    ('vip = vendor_agent::type_id::create("vip", this);', {("env", "instantiates", "?vendor_agent"): 0.85}),
    ('$cast(vip, create_component("vendor_agent", "vip"));', {("env", "instantiates", "?vendor_agent"): 0.85}),
    ('$cast(vip, create_component("no_such_class", "vip"));', {}),
    ('$cast(vip, create_component("bus_if", "vip"));', {}),
    ('x = no_such_class::type_id::create("x", this);', {}),
    ('x = socket::create("x", this);', {("env.f", "calls", "socket.create"): 1.0}),
    # objects
    ('m_item = item::type_id::create("m_item");', {("env.f", "calls", "item"): 1.0}),
    ('$cast(m_item, item::get_type().create_object("m_item"));', {("env.f", "calls", "item"): 1.0}),
    ('$cast(m_item, create_object("item", "m_item"));', {("env.f", "calls", "item"): 0.95}),
    ('$cast(m_item, factory.create_object_by_type(item::get_type(), "", "m_item"));', {("env.f", "calls", "item"): 1.0}),
    ('begin uvm_object_wrapper w; $cast(m_item, factory.create_object_by_type(w)); end', {}),
    ('x = vendor_reg::type_id::create("x");', {}),
    ('x = create_object("vendor_reg", "x");', {}),
    ('$cast(m_item, create_object(item::get_type().get_type_name(), "m_item"));', {}),
    # overrides
    ("drv::type_id::set_type_override(slow_drv::get_type());", {("env.f", "overrides", "drv"): 1.0}),
    ('drv::type_id::set_inst_override(slow_drv::type_id::get(), "m_agt.*", this);', {("env.f", "overrides", "drv"): 1.0}),
    ("set_type_override_by_type(drv::get_type(), slow_drv::get_type());", {("env.f", "overrides", "drv"): 1.0}),
    ('factory.set_inst_override_by_type(drv::get_type(), slow_drv::get_type(), "*");', {("env.f", "overrides", "drv"): 1.0}),
    ("uvm_factory::get().set_type_override_by_type(drv::get_type(), slow_drv::get_type());",
     {("env.f", "overrides", "drv"): 1.0}),
    ("set_type_override_by_type(m_drv.get_type(), slow_drv::get_type());", {("env.f", "overrides", "drv"): 1.0}),
    ('factory.set_type_override_by_name("drv", "slow_drv");', {("env.f", "overrides", "drv"): 0.95}),
    ('set_type_override("drv", "slow_drv");', {("env.f", "overrides", "drv"): 0.95}),
    # A path goes first here, and may look like the name of a class.
    ('set_inst_override("env", "drv", "slow_drv");', {("env.f", "overrides", "drv"): 0.95}),
    ('set_inst_override(.original_type_name("drv"), .override_type_name("slow_drv"), .relative_inst_path("env"));',
     {("env.f", "overrides", "drv"): 0.95}),
    ('set_inst_override("env", .override_type_name("slow_drv"), .original_type_name("drv"));',
     {("env.f", "overrides", "drv"): 0.95}),
    ('set_inst_override_by_type("env", drv::get_type(), slow_drv::get_type());', {("env.f", "overrides", "drv"): 1.0}),
    ("drv::type_id::set_type_override(.replace(1), .override_type(slow_drv::get_type()));",
     {("env.f", "overrides", "drv"): 1.0}),
    ("set_type_override_by_type(.override_type(slow_drv::get_type()), .original_type(drv::get_type()));",
     {("env.f", "overrides", "drv"): 1.0}),
    ("set_type_override_by_type(no_such_class::get_type(), slow_drv::get_type());", {}),
    # Any class may be behind these.
    ("begin uvm_object_wrapper a, b; factory.set_type_override_by_type(a, b); end", {}),
    ('factory.set_type_override_by_name("no_such_class", "slow_drv");', {}),
    # connections
    ("m_drv.seq_item_port.connect(m_agt.m_sqr.seq_item_export);", {("drv", "connects_to", "sqr"): 1.0}),
    ("sock.connect(m_agt.m_sqr);", {("env.f", "calls", "socket.connect"): 0.85}),
    ("begin agt a = m_agt; sqr s; a.ap.connect(s.imp); end", {("agt", "connects_to", "sqr"): 1.0}),
    ("m_drv.seq_item_port.connect(pick(2));", {}),
    ("typo.ap.connect(m_agt.ap);", {}),
    ("typo.mon.ap.connect(m_agt.ap);", {}),
    # The parts of a class outside the scan are not known, but they are parts of it.
    ("vip.master[0].monitor.port.connect(m_agt.ap);", {("?vendor_agent", "connects_to", "agt"): 0.85}),
    ("m_agt.ap.connect(cust.scoreboard.imp);", {("agt", "connects_to", "cust_agent"): 0.85}),
    ("cust.m_agt.ap.connect(m_agt.m_sqr.imp);", {("agt", "connects_to", "sqr"): 1.0}),
    ("ral.default_map.set_sequencer(m_agt.m_sqr, adapter);", {("block", "connects_to", "agt"): 1.0}),
    ("ral.jtag_map.set_sequencer(.sequencer(m_agt.m_sqr), .adapter(adapter));", {("block", "connects_to", "agt"): 1.0}),
    ("m_seq.set_sequencer(m_agt.m_sqr);", {}),
    ("typo.set_sequencer(m_agt.m_sqr);", {}),
    # the configuration database, and those that came before it
    ('uvm_config_db#(cfg)::set(this, "*", "cfg", m_cfg);', {("env.f", "writes_to", "config_db cfg (cfg)"): 1.0}),
    ('uvm_config_db#(virtual bus_if)::get(this, "", "vif", vif);',
     {("env.f", "reads_from", "config_db vif (virtual bus_if)"): 1.0}),
    ('uvm_config_db#(bit [3:0])::set(.cntxt(this), .inst_name("*"), .field_name("n"), .value(3));',
     {("env.f", "writes_to", "config_db n (bit[3:0])"): 1.0}),
    ('uvm_config_db#(int)::set(this, "*", $sformatf("n%0d", 1), 3);', {("env.f", "writes_to", "config_db n%0d (int)"): 1.0}),
    ('uvm_config_db#(bus_vif)::set(this, "*", "vif", vif);',
     {("env.f", "writes_to", "config_db vif (virtual bus_if)"): 1.0}),
    ('uvm_config_db#(virtual interface bus_if)::set(this, "*", "vif", vif);',
     {("env.f", "writes_to", "config_db vif (virtual bus_if)"): 1.0}),
    *((f'uvm_config_db#({kind})::set(this, "*", "vif", vif);',
       {("env.f", "writes_to", "config_db vif (virtual vendor_if)"): 1.0}) for kind in ("virtual vendor_if", "vendor_vif")),
    *((f'{database}::set(this, "*", "vif", vif);', {("env.f", "writes_to", "config_db vif (virtual bus_if)"): 1.0})
      for database in ("bus_db", "p::bus_db")),
    ('uvm_config_db#(p::cfg)::set(this, "*", "cfg", m_cfg);', {("env.f", "writes_to", "config_db cfg (cfg)"): 1.0}),
    ('uvm_config_db#(seq)::set(this, "*", "first", m_seq);', {("env.f", "writes_to", "config_db first (seq)"): 1.0}),
    ('uvm_config_db#(uvm_object_wrapper)::set(this, "x", "default_sequence", vendor_seq::get_type());',
     {("env.f", "writes_to", "config_db default_sequence (uvm_object_wrapper)"): 1.0}),
    ('uvm_config_db#(uvm_object_wrapper)::get(null, "x", "default_sequence", m_seq);',
     {("env.f", "reads_from", "config_db default_sequence (uvm_object_wrapper)"): 1.0}),
    ('uvm_config_db#(int)::set(this, "*", name, 3);', {}),
    ('uvm_config_db#(int)::set(this, "*", is_main ? "n" : {"n_", names[p::ID ? 1 : 0]}, 3);',
     {("env.f", "writes_to", f"config_db {name} (int)"): 0.85 for name in ("n", "n_%s")}),
    ('uvm_config_db::set(this, "*", "n", 3);', {}),
    ('table_c#(int)::set(.name("n"));', {("env.f", "calls", "table_c.set"): 1.0}),
    ('uvm_config_int::set(this, "*", "n", 3);', {("env.f", "writes_to", "config_db n (uvm_bitstream_t)"): 1.0}),
    ('set_config_int("*", "n", 3);', {("env.f", "writes_to", "config_db n (uvm_bitstream_t)"): 1.0}),
    ('void\'(get_config_object("cfg", tmp, 0));', {("env.f", "reads_from", "config_db cfg (uvm_object)"): 1.0}),
    ('uvm_resource_db#(cfg)::set("top", "cfg", m_cfg, this);', {("env.f", "writes_to", "config_db cfg (cfg)"): 1.0}),
    ('uvm_resource_db#(cfg)::read_by_name("top", "cfg", m_cfg, this);', {("env.f", "reads_from", "config_db cfg (cfg)"): 1.0}),
    # sequences
    ("m_seq.start(m_agt.m_sqr);", {("env.f", "calls", "seq.body"): 0.95}),
    ("m_own.start(m_agt.m_sqr);", {("env.f", "calls", "own_seq.start"): 0.85}),  # what that does is in its code
    ("`uvm_do(m_seq)", {("env.f", "calls", "seq"): 0.95, ("env.f", "calls", "seq.body"): 0.95}),
    ("`uvm_do_on_with(m_seq, m_agt.m_sqr, {n == 1;})", {("env.f", "calls", "seq"): 0.95, ("env.f", "calls", "seq.body"): 0.95}),
    ("`uvm_do_with(m_item, {n == 1;})", {("env.f", "calls", "item"): 0.95}),
    ("`uvm_create(m_seq)", {("env.f", "calls", "seq"): 0.95}),
    ("`uvm_send(m_seq)", {("env.f", "calls", "seq.body"): 0.95}),
    ("`uvm_do_callbacks(drv, cbs, pre_send(this, m_item))", {("env.f", "calls", "cbs.pre_send"): 0.85}),
    ("`uvm_do_callbacks_exit_on(drv, cbs, pre_send(this, m_item), 1)", {("env.f", "calls", "cbs.pre_send"): 0.85}),
    ("`uvm_do_obj_callbacks_exit_on(drv, cbs, this, pre_send(this, m_item), 1)",
     {("env.f", "calls", "cbs.pre_send"): 0.85}),
    ("`uvm_do_callbacks(drv, vendor_reg, pre_send(this, m_item))", {}),
    ("`uvm_do(typo)", {}),
    ("`vendor_send(m_seq)", {}),
    ("vreg.write(status, 1);", {}),
    ("one_reg.write(status, 1);", {}),
    *((f'uvm_config_db#({kind})::set(this, "m_agt.m_sqr.main_phase", "default_sequence", {value});',
       {("env.f", "calls", "seq.body"): 0.95})
      for kind, value in [("uvm_object_wrapper", "seq::type_id::get()"), ("uvm_object_wrapper", "seq::get_type()"),
                          ("uvm_sequence_base", "m_seq")]),
])
def test_what_a_call_stands_for(tmp_path, statement, expected):
    result = _extract(tmp_path, {"p.sv": PARTS.replace("STATEMENT", statement)})
    assert _links(result) == expected


# -- registers -------------------------------------------------------------------------

REGISTERS = """\
package ral_pkg;
  class mode_field extends uvm_reg_field; endclass
  class ctrl_reg extends uvm_reg; rand uvm_reg_field en; rand mode_field mode; endclass
  class status_reg extends uvm_reg; uvm_reg_field busy; endclass
  class slot_reg extends uvm_vreg; uvm_vreg_field count; endclass
  class uart_block extends uvm_reg_block;
    rand ctrl_reg ctrl;
    rand status_reg status[2];
    slot_reg slots;
    uvm_mem fifo;
    uvm_reg any;
    uvm_reg_field en, busy[2], other, either;
    virtual function void build();
      en = ctrl.en;
      foreach (busy[i]) this.busy[i] = this.status[i].busy;
      other = made();
      other = ctrl.en;
      either = ctrl.en;
      either = this.status[0].busy;
    endfunction
  endclass
  class wide_block extends uart_block; endclass
endpackage
package seq_pkg;
  import ral_pkg::*;
  class queue; function void write(int v); endfunction endclass
  class vseq #(type RAL_T = uvm_reg_block) extends uvm_sequence; RAL_T ral; endclass
  class uart_vseq extends vseq #(.RAL_T(uart_block));
    queue q;
    task body(); STATEMENT endtask
  endclass
endpackage
"""


def test_a_register_block_holds_its_registers(tmp_path):
    """UVM names a register by the blocks around it: `uart_block.rx.lane[2]`."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class ctrl_reg extends uvm_reg;
    uvm_reg_field en;
    function new(string name = "ctrl_reg"); super.new(name, 32, UVM_NO_COVERAGE); endfunction
    virtual function void build(); en = uvm_reg_field::type_id::create("en"); endfunction
  endclass
  class lane_regs extends uvm_reg_file;
    ctrl_reg lane[4];
    virtual function void build(); foreach (lane[i]) lane[i] = new($sformatf("lane[%0d]", i)); endfunction
  endclass
  class uart_block extends uvm_reg_block;
    ctrl_reg ctrl, shadow;
    lane_regs rx;
    virtual function void build();
      ctrl = ctrl_reg::type_id::create("ctrl", , get_full_name());
      shadow = new("shadow");
      rx = lane_regs::type_id::create("rx", , get_full_name());
    endfunction
  endclass
  class uart_cfg extends uvm_object;
    uart_block ral;
    function void build_ral(); ral = uart_block::type_id::create("ral"); endfunction  // the top of a model
  endclass
endpackage
"""})
    assert _parts(result) == {
        ("uart_block", "ctrl_reg", "ctrl"): 1.0, ("uart_block", "ctrl_reg", "shadow"): 1.0,
        ("uart_block", "lane_regs", "rx"): 1.0, ("lane_regs", "ctrl_reg", "lane[%0d]"): 1.0}


def test_a_register_class_does_not_access_itself(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class ctrl_reg extends uvm_reg;
    uvm_reg_field en;
    function void enable(); en.set(1); endfunction
  endclass
endpackage
"""})
    assert _links(result) == {}


@pytest.mark.parametrize("statement, relation, target", [
    ("ral.ctrl.write(status, 1);", "writes_to", "ctrl_reg"),
    ("ral.status[1].read(status, data);", "reads_from", "status_reg"),
    ("ral.ctrl.en.set(1);", "writes_to", "ctrl_reg"),  # every field has the same class
    ("ral.ctrl.mode.set(1);", "writes_to", "ctrl_reg"),  # and one of the project's own is hardly better
    ("if (ral.status[i].busy.get_mirrored_value()) return;", "reads_from", "status_reg"),
    ("ral.slots.count.poke(3, status, 1);", "writes_to", "slot_reg"),
    ("ral.fifo.write(status, 0, 1);", "writes_to", "uart_block"),  # and so has every memory
    ("ral.en.set(1);", "writes_to", "ctrl_reg"),  # `en = ctrl.en;` in the block
    ("ral.busy[1].read(status, data);", "reads_from", "status_reg"),
    ("ral.other.set(1);", "writes_to", "uart_block"),  # nothing says which field made() returns
    ("ral.either.set(1);", "writes_to", "uart_block"),
    ("begin wide_block wide; wide.en.set(1); end", "writes_to", "ctrl_reg"),
    ("begin ctrl_reg r = ral.ctrl; r.mirror(status); end", "reads_from", "ctrl_reg"),
    ("begin uvm_reg r = ral.ctrl; r.write(status, 1); end", None, None),  # could be any register
    ("begin mode_field f = ral.ctrl.mode; f.set(1); end", None, None),
    ("q.write(1);", "calls", "queue.write"),
])
def test_register_accesses_tell_the_registers_apart(tmp_path, statement, relation, target):
    result = _extract(tmp_path, {"p.sv": REGISTERS.replace("STATEMENT", statement)})
    assert [link[1:] for link in _links(result) if link[0] == "uart_vseq.body"] == ([(relation, target)] if target else [])


@pytest.mark.parametrize("statement, target, task", [
    ("csr_wr(ral.ctrl, 1);", "ctrl_reg", "csr_wr"),
    ("csr_wr(.value(1), .ptr(this.ral.ctrl.en));", "ctrl_reg", "csr_wr"),
    ("csr_pkg::csr_rd(ral.status[i], data);", "status_reg", "csr_pkg::csr_rd"),
    ("csr_wr(ral.en, 1);", "ctrl_reg", "csr_wr"),
    ("uvm_callbacks#(uvm_reg, cb)::add(ral.ctrl, c);", "ctrl_reg", "uvm_callbacks#(uvm_reg,cb)::add"),
    ("q.put(ral.slots.count);", "slot_reg", "put"),
    ("begin uvm_reg regs[$]; regs.push_back(ral.ctrl); end", "ctrl_reg", "push_back"),
    ("all.insert(0, ral.ctrl);", "ctrl_reg", "insert"),  # a field of this class, or of one that it extends
    ("mem_wr(ral.fifo, 0, data);", "uart_block", "mem_wr"),
    ("if (`GET(ral.status[0].busy)) return;", "status_reg", "`GET"),
    ("begin uart_block regs = ral; csr_wr(regs.ctrl, 1); end", "ctrl_reg", "csr_wr"),
    ("check(is_on(ral.ctrl), 1);", "ctrl_reg", "is_on"),  # check() gets the result
    ("csr_wr((ral.ctrl), 1);", "ctrl_reg", "csr_wr"),
    ("csr_wr(uvm_reg'(ral.ctrl), 1);", "ctrl_reg", "csr_wr"),
    ("begin uart_block regs[2]; csr_wr(regs[0].ctrl, 1); end", "ctrl_reg", "csr_wr"),
    # Arrays have methods of these names, the library has some of the others.
    ("if (seen.exists(ral.ctrl)) return;", "ctrl_reg", "exists"),
    ("found = seen.find(ral.ctrl);", "ctrl_reg", "find"),
    ("csr_util::set(ral.ctrl, 1);", "ctrl_reg", "csr_util::set"),
    ("q.start(ral.ctrl);", "ctrl_reg", "start"),
    ("begin queue other; other = new(ral.ctrl); end", "ctrl_reg", "new"),
    ('uvm_config_db#(uvm_reg)::set(null, "", "r", ral.ctrl);', "ctrl_reg", "uvm_config_db#(uvm_reg)::set"),
    ("check(ral.ctrl.get_offset(), {ral.ctrl, ral.ctrl}, ral.size);", None, None),
    ("begin ctrl_reg r = ral.ctrl; csr_wr(r, 1); end", None, None),  # most plain names are data
    ('`uvm_info("SEQ", ral.ctrl, UVM_LOW)', None, None),
])
def test_a_register_that_a_task_gets(tmp_path, statement, target, task):
    """The task may do anything with it. Its name is what the code says."""
    result = _extract(tmp_path, {"p.sv": REGISTERS.replace("STATEMENT", statement)})
    labels = {n["id"]: n["label"].strip(".()") for n in result["nodes"]}
    assert [(labels[e["source"]], e["relation"], labels[e["target"]], e["argument_of"], e["confidence"])
            for e in result["edges"] if e.get("context") == "argument"] == (
        [("body", "references", target, task, "EXTRACTED")] if target else [])


@pytest.mark.parametrize("statement, handed", [
    ("csr_wr(ral.ctrl, 1); csr_rd(ral.ctrl, data);", {("ctrl_reg", "csr_wr"), ("ctrl_reg", "csr_rd")}),
    ("csr_wr(ral.ctrl, value_of(ral.ctrl));", {("ctrl_reg", "csr_wr"), ("ctrl_reg", "value_of")}),
    ("csr_wr(late ? ral.ctrl : ral.status[0], 1);", {("ctrl_reg", "csr_wr"), ("status_reg", "csr_wr")}),
    ("csr_wr(a ? ral.ctrl : (b ? ral.status[0] : ral.slots), 1);",
     {("ctrl_reg", "csr_wr"), ("status_reg", "csr_wr"), ("slot_reg", "csr_wr")}),
    ("csr_wr(ral.ctrl.en.get() ? data : 0, 1);", set()),
])
def test_the_registers_that_one_line_hands_on(tmp_path, statement, handed):
    result = _extract(tmp_path, {"p.sv": REGISTERS.replace("STATEMENT", statement)})
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    assert {(labels[e["target"]], e["argument_of"]) for e in result["edges"] if "argument_of" in e} == handed


def test_which_of_two_things_with_a_name_is_handed_on(tmp_path):
    """`this.ral` is the field, whatever a method calls its arguments, and what a
    class declares hides the field of its base class."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class a_reg extends uvm_reg; endclass
  class b_reg extends uvm_reg; endclass
  class a_block extends uvm_reg_block; a_reg ctrl; endclass
  class b_block extends uvm_reg_block; b_reg ctrl; endclass
  class base_cfg extends uvm_object; a_reg ctrl; a_reg other; endclass
  class cfg extends base_cfg; int ctrl; endclass
  class seq extends uvm_sequence;
    a_block ral;
    a_block rals[2];
    cfg m_cfg;
    function void compare(b_block ral); one(this.ral.ctrl); two(ral.ctrl); endfunction
    function void loop(b_block rals[]); one(this.rals[0].ctrl); two(rals[0].ctrl); endfunction
    function void hidden(); one(m_cfg.other); two(m_cfg.ctrl); endfunction
  endclass
endpackage
"""})
    labels = {n["id"]: n["label"].strip(".()") for n in result["nodes"]}
    assert {(labels[e["source"]], e["argument_of"], labels[e["target"]])
            for e in result["edges"] if "argument_of" in e} == {
        ("compare", "one", "a_reg"), ("compare", "two", "b_reg"), ("loop", "one", "a_reg"), ("loop", "two", "b_reg"),
        ("hidden", "one", "a_reg")}


@pytest.mark.parametrize("statement, places", [
    ("csr_wr(ral.ctrl, 1);\nral.ctrl.en.set(1);\ncsr_update(ral.ctrl);\n", [(0, "csr_wr"), (1, ""), (2, "csr_update")]),
    ("ral.ctrl.en.set(1); csr_update(ral.ctrl);", [(0, ""), (0, "csr_update")]),
    ("csr_update(ral.ctrl); ral.ctrl.en.set(1);", [(0, ""), (0, "csr_update")]),
])
def test_a_register_that_a_method_sets_and_hands_on(tmp_path, statement, places):
    """The build keeps one link between the two, and that has both places."""
    result = _extract(tmp_path, {"p.sv": REGISTERS.replace("STATEMENT", statement)})
    graph = build_from_json(result, directed=True)
    line = REGISTERS[:REGISTERS.index("STATEMENT")].count("\n") + 1
    assert [(d["relation"], sorted((int(seen["source_location"][1:]) - line, seen.get("argument_of", ""))
                                   for seen in edge_evidence(d)))
            for source, target, d in graph.edges(data=True)
            if (graph.nodes[source]["label"], graph.nodes[target]["label"]) == (".body()", "ctrl_reg")] == [
        ("writes_to", places)]
    assert not any("context" in d for *_, d in graph.edges(data=True) if d["relation"] == "writes_to")


def test_a_register_that_a_method_gets_and_sets(tmp_path):
    """The link says that it is written, and no longer that it is a parameter."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class ctrl_reg extends uvm_reg; endclass
  class vseq extends uvm_sequence;
    task set_up(ctrl_reg csr); csr.write(status, 1); endtask
  endclass
endpackage
"""})
    graph = build_from_json(result, directed=True)
    assert [(d["relation"], d.get("context")) for _, target, d in graph.edges(data=True)
            if graph.nodes[target]["label"] == "ctrl_reg" and d["relation"] != "contains"] == [("writes_to", None)]


def test_the_register_that_a_base_class_hands_on(tmp_path):
    """Only the derived class says which model that is."""
    text = REGISTERS.replace("RAL_T ral; endclass", "RAL_T ral;\n    task init(); csr_wr(ral.ctrl, 1); endtask\n"
                                                    "    task check(); csr_rd(ral.ctrl, data); endtask\n  endclass")
    result = _extract(tmp_path, {"p.sv": text.replace("STATEMENT", "")})
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    line = f"L{text[:text.index('class uart_vseq')].count(chr(10)) + 1}"
    assert {(labels[e["source"]], labels[e["target"]], e["argument_of"], e["source_location"])
            for e in result["edges"] if "argument_of" in e} == {
        ("uart_vseq", "ctrl_reg", "csr_wr", line), ("uart_vseq", "ctrl_reg", "csr_rd", line)}


def test_components_and_registers_of_the_library(tmp_path):
    """What a class is follows from the class of the library that it derives from."""
    components = """
        component agent algorithmic_comparator driver env in_order_built_in_comparator in_order_class_comparator
        in_order_comparator monitor push_driver push_sequencer random_stimulus reg_predictor scoreboard sequencer
        sequencer_base sequencer_param_base subscriber test tlm_analysis_fifo tlm_fifo tlm_fifo_base
        tlm_req_rsp_channel tlm_transport_channel""".split()
    registers = "mem reg reg_block reg_fifo reg_file reg_indirect_data vreg".split()
    names = [*components, *registers, "object", "sequence", "reg_adapter"]
    classes = "".join(f"  class my_{name} extends uvm_{name}; endclass\n" for name in names)
    fields = "".join(f"    my_{name} a_{name};\n" for name in names)
    calls = "".join(f'      a_{name} = my_{name}::type_id::create("{name}", this);\n      a_{name}.mirror(status);\n' for name in names)
    result = _extract(tmp_path, {"p.sv": f"""\
package p;
{classes}  class top extends uvm_component;
{fields}    task run_phase(uvm_phase phase);
{calls}    endtask
  endclass
endpackage
"""})
    links = _links(result)
    assert {part for _, relation, part in links if relation == "instantiates"} == {f"my_{name}" for name in components}
    assert {part for _, relation, part in links if relation == "reads_from"} == {f"my_{name}" for name in registers}


# -- what a derived class decides ----------------------------------------------------------

def test_a_class_that_chooses_the_parts_of_its_base_has_them(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class drv extends uvm_driver; endclass
  class fast_drv extends uvm_driver; endclass
  class base_agent #(type DRV_T = drv) extends uvm_agent;
    DRV_T m_drv;
    function void build_phase(uvm_phase phase); m_drv = DRV_T::type_id::create("m_drv", this); endfunction
  endclass
  class a_agent extends base_agent; endclass
  class b_agent extends base_agent #(fast_drv); endclass
  class c_agent extends b_agent; endclass
endpackage
"""})
    assert {link: score for link, score in _links(result).items() if link[1] == "instantiates"} == {
        ("base_agent", "instantiates", "drv"): 0.85,  # by default
        ("b_agent", "instantiates", "fast_drv"): 1.0,
        # a_agent and c_agent have the parts of the class that they extend.
    }


def test_a_class_that_chooses_what_its_base_creates_and_runs(tmp_path):
    """`callers sub_seq.body` has to find my_vseq, which is the reason why it runs."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class item extends uvm_sequence_item; endclass
  class sub_seq extends uvm_sequence; task body(); endtask endclass
  class base_vseq #(type REQ_T = uvm_sequence_item, type SEQ_T = uvm_sequence) extends uvm_sequence;
    task body();
      REQ_T r = REQ_T::type_id::create("r");
      SEQ_T s = SEQ_T::type_id::create("s");
      s.start(m_sequencer);
    endtask
  endclass
  class my_vseq extends base_vseq #(item, sub_seq);
  endclass
endpackage
"""})
    assert _links(result) == {
        ("my_vseq", "calls", "item"): 1.0, ("my_vseq", "calls", "sub_seq"): 1.0, ("my_vseq", "calls", "sub_seq.body"): 0.95}
    assert {e["source_location"] for e in result["edges"] if e["relation"] == "calls"} == {"L11"}


def test_connections_through_other_ports_are_followed_to_both_ends(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class mon extends uvm_monitor; uvm_analysis_port #(int) ap; endclass
  class agt extends uvm_agent;
    mon m_mon; uvm_analysis_port #(int) ap;
    function void connect_phase(uvm_phase phase); m_mon.ap.connect(ap); endfunction
  endclass
  class filter extends uvm_component; uvm_analysis_port #(int) ap; endclass
  class side extends uvm_env;
    agt m_agt; filter m_filter; uvm_analysis_port #(int) out[2];
    function void connect_phase(uvm_phase phase); m_agt.ap.connect(out[0]); m_filter.ap.connect(out[1]); endfunction
  endclass
  class scb extends uvm_scoreboard; uvm_analysis_imp #(int, scb) imp; endclass
  class loop extends uvm_component; uvm_analysis_port #(int) a, b; endclass
  class env extends uvm_env;
    side m_side; scb m_scb; loop m_loop;
    function void connect_phase(uvm_phase phase);
      m_side.out[0].connect(m_scb.imp);
      m_loop.a.connect(m_loop.b);
      m_loop.b.connect(m_loop.a);
    endfunction
  endclass
endpackage
"""})
    names = {n["id"]: n["label"] for n in result["nodes"]}
    assert {(names[e["source"]], names[e["target"]], e["confidence_score"], e["source_location"])
            for e in result["edges"] if e["relation"] == "connects_to"} == {
        ("mon", "agt", 1.0, "L5"), ("agt", "side", 1.0, "L10"), ("side", "scb", 1.0, "L17"), ("mon", "scb", 0.95, "L17"),
        ("filter", "side", 1.0, "L10"), ("filter", "scb", 0.95, "L17"),
    }


@pytest.mark.parametrize(("handed_on", "is_known"), [
    ("ap = monitor.ap;", True),
    ("this.ap = this.monitor.ap;", True),
    ("if (is_active) ap = monitor .ap;", True),
    ("aps[1] = monitors[0].ap; aps[1].connect(m_scb.imp);", True),
    ("begin monitor_t m = monitor; ap = m.ap; end", True),
    ("monitor.ap = ap;", False),  # the other way round
    ("ap = new(\"ap\", this);", False),
    ("ap = get_port();", False),
    ("ap = null;", False),
    ("total = monitor.total;", False),
])
def test_a_port_handed_on_by_an_assignment(tmp_path, handed_on, is_known):
    result = _extract(tmp_path, {"p.sv": f"""\
package p;
  class monitor_t extends uvm_monitor;
    uvm_pkg::uvm_analysis_port #(int) ap; int total;
    task run_phase(uvm_phase phase); ap.write(1); endtask
  endclass
  class scb extends uvm_scoreboard; uvm_analysis_imp #(int, scb) imp; function void write(int t); endfunction endclass
  class agt extends uvm_agent;
    monitor_t monitor, monitors[2]; scb m_scb; int total;
    uvm_pkg::uvm_analysis_port #(int) ap, aps[2];
    function void connect_phase(uvm_phase phase);
      {handed_on}
      ap.connect(m_scb.imp);
    endfunction
  endclass
endpackage
"""})
    links = _links(result)
    assert links.pop(("agt", "connects_to", "scb")) == 1.0
    assert links == {**({
        ("monitor_t", "connects_to", "agt"): 1.0, ("monitor_t", "connects_to", "scb"): 0.95,
        ("monitor_t.run_phase", "calls", "scb.write"): 0.85} if is_known else {})}


def test_a_connection_is_no_more_certain_than_the_class_of_the_port(tmp_path):
    """Nothing includes the file of the monitor. That the environment means this one is likely, no more."""
    result = _extract(tmp_path, {
        "p.sv": """\
package p;
  class scb extends uvm_scoreboard; uvm_analysis_imp #(item, scb) imp; endclass
  class env extends uvm_env;
    mon m_mon; scb m_scb;
    function void connect_phase(uvm_phase phase); m_mon.ap.connect(m_scb.imp); endfunction
  endclass
endpackage
""",
        "mon.svh": "class mon extends uvm_monitor; uvm_analysis_port #(item) ap; endclass\n",
    })
    assert _links(result) == {("mon", "connects_to", "scb"): 0.85}


def test_a_port_handed_on_is_no_call(tmp_path):
    result = _extract(tmp_path, {"uvm.sv": """\
package uvm_pkg;
  class uvm_analysis_port #(type T = int); function void connect(uvm_analysis_port #(T) port); endfunction endclass
endpackage
""", "p.sv": """\
package p;
  import uvm_pkg::*;
  class monitor_t; uvm_analysis_port #(int) ap; endclass
  class agt;
    monitor_t monitor; uvm_analysis_port #(int) ap;
    function void connect_phase(); ap = monitor.ap; endfunction
  endclass
endpackage
"""})
    assert _links(result) == {("monitor_t", "connects_to", "agt"): 1.0}


def test_a_connection_says_which_side_asks_for_the_data(tmp_path):
    """A monitor sends what it saw. A driver asks for the next item, and so do the
    registers in a way: the sequencer runs what they want."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class drv extends uvm_driver #(bus_seq_item); uvm_blocking_get_port #(bus_seq_item) next; endclass
  class mon extends uvm_monitor; uvm_analysis_port #(bus_seq_item) ap; endclass
  class sqr extends uvm_sequencer #(bus_seq_item); uvm_blocking_get_export #(bus_seq_item) out; endclass
  class scb extends uvm_scoreboard; uvm_analysis_imp #(bus_seq_item, scb) imp; endclass
  class block extends uvm_reg_block; endclass
  class agt extends uvm_agent;
    drv m_drv, m_old; mon m_mon; sqr m_sqr; scb m_scb; block ral;
    function void connect_phase(uvm_phase phase);
      m_drv.next.connect(m_sqr.out);
      m_mon.ap.connect(m_scb.imp);
      ral.default_map.set_sequencer(m_sqr, adapter);
    endfunction
  endclass
  class old_agt extends uvm_agent;
    drv m_drv; scb m_scb;
    function void connect_phase(uvm_phase phase); m_drv.seq_item_port.connect(m_scb.seq_item_export); endfunction
  endclass
endpackage
"""})
    names = {n["id"]: n["label"] for n in result["nodes"]}
    assert {(names[e["source"]], names[e["target"]], e.get("context"))
            for e in result["edges"] if e["relation"] == "connects_to"} == {
        ("drv", "sqr", "pull"), ("mon", "scb", None), ("block", "agt", "pull"), ("drv", "scb", "pull")}


def test_start_runs_what_the_sequence_does_before_and_after_its_body(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class base_seq extends uvm_sequence; task pre_start(); endtask endclass
  class seq extends base_seq;
    task pre_body(); endtask
    task body(); endtask
    task post_body(); endtask
    task post_start(); endtask
    function void post_randomize(); endfunction
  endclass
  class test extends uvm_test;
    seq s;
    task run_phase(uvm_phase phase); s.start(null); endtask
    task main_phase(uvm_phase phase); s.start(null, null, -1, 0); endtask
    task reset_phase(uvm_phase phase); s.start(.sequencer(null), .call_pre_post(1'b0)); endtask
    function void build_phase(uvm_phase phase);
      uvm_config_db#(uvm_object_wrapper)::set(this, "*", "default_sequence", seq::get_type());
    endfunction
  endclass
  class vseq extends uvm_sequence; seq s; task body(); `uvm_do(s) endtask endclass
  class vseq2 extends uvm_sequence; seq s; task body(); `uvm_rand_send_with(s, {n == 1;}) endtask endclass
  class vseq3 extends uvm_sequence; seq s; task body(); `uvm_send(s) endtask endclass
endpackage
"""})
    started: dict[str, set[str]] = {}
    for (source, _, target), score in _links(result).items():
        if target != "seq":
            started.setdefault(source, set()).add(target)
            assert score == 0.95
    as_a_part = {"base_seq.pre_start", "seq.body", "seq.post_start"}
    alone = as_a_part | {"seq.pre_body", "seq.post_body"}
    random = {"seq.post_randomize"}
    assert started == {"test.run_phase": alone, "test.build_phase": alone | random, "test.main_phase": as_a_part,
                       "test.reset_phase": as_a_part, "vseq.body": as_a_part | random,
                       "vseq2.body": as_a_part | random, "vseq3.body": as_a_part}


def test_an_item_that_is_sent_is_not_started(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class item extends uvm_sequence_item; function void post_randomize(); endfunction endclass
  class seq extends uvm_sequence; endclass
  class vseq extends uvm_sequence;
    item it; seq s;
    task send(); `uvm_create(it) `uvm_send(it) endtask
    task again(); `uvm_rand_send(it) endtask
    task other(); `uvm_send(s) endtask
  endclass
endpackage
"""})
    assert _links(result) == {("vseq.send", "calls", "item"): 0.95, ("vseq.again", "calls", "item.post_randomize"): 0.95,
                              ("vseq.other", "calls", "seq"): 0.95}
    assert [e["source_location"] for e in result["edges"] if e.get("context") == "start"] == ["L8"]


def test_a_sequence_or_an_item_of_an_unknown_base_class(tmp_path):
    """Only a sequence has start(). What a macro is given may be either: a body() tells."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class layer #(type BASE = uvm_sequence_item) extends BASE; endclass
  class item extends vendor_transaction; endclass
  class layered_item extends layer #(); endclass
  class base_seq extends layer #(uvm_sequence); task body(); endtask endclass
  class seq extends base_seq; endclass
  class vendor_seq extends vendor_base_seq; endclass
  class vseq extends uvm_sequence;
    item it; layered_item it2; seq s; vendor_seq v;
    task send_items(); `uvm_send(it) `uvm_send(it2) endtask
    task send_sequence(); `uvm_send(s) endtask
    task start_both(); s.start(null); v.start(null); endtask
  endclass
endpackage
"""})
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    assert {(labels[e["source"]], labels[e["target"]]) for e in result["edges"] if e.get("context") == "start"} == {
        (".send_sequence()", "seq"), (".start_both()", "seq"), (".start_both()", "vendor_seq")}


def test_a_component_whose_base_class_only_its_name_calls_uvm(tmp_path):
    """The macro for the factory tells a component from an object."""
    assert _links(_extract(tmp_path, {"p.sv": """\
package p;
  class vip_drv extends uvm_vendor_driver; `uvm_component_utils(vip_drv) endclass
  class vip_mon #(int W = 8) extends uvm_vendor_monitor; `uvm_component_param_utils_begin(vip_mon#(W)) `uvm_component_utils_end endclass
  class my_drv extends vip_drv; endclass
  class cfg extends uvm_vendor_cfg; `uvm_object_utils(cfg) endclass
  class env extends uvm_env;
    function void build_phase(uvm_phase phase);
      d = my_drv::type_id::create("d", this);
      m = vip_mon#(4)::type_id::create("m", this);
      c = cfg::type_id::create("c", this);
    endfunction
  endclass
endpackage
"""})) == {("env", "instantiates", "my_drv"): 1.0, ("env", "instantiates", "vip_mon"): 1.0,
           ("env.build_phase", "calls", "my_drv"): 1.0, ("env.build_phase", "calls", "vip_mon"): 1.0,
           ("env.build_phase", "calls", "cfg"): 1.0}


def test_methods_in_a_file_that_the_class_includes_in_its_body(tmp_path):
    result = _extract(tmp_path, {
        "p.sv": """\
package p;
  class drv extends uvm_driver; endclass
  class base_seq extends uvm_sequence; task body(); endtask endclass
  class seq extends base_seq;
    `include "seq__body.svh"
  endclass
  class env extends uvm_env;
    drv m_drv;
    `include "env__phases.svh"
  endclass
  class test extends uvm_test;
    base_seq any; seq mine;
    task run_phase(uvm_phase phase); any.start(null); mine.start(null); endtask
  endclass
endpackage
""",
        "seq__body.svh": "task body(); endtask\n",
        "env__phases.svh": """\
function void build_phase(uvm_phase phase); m_drv = drv::type_id::create("m_drv", this); endfunction
""",
    })
    assert _parts(result) == {("env", "drv", "m_drv"): 1.0}
    assert {link: score for link, score in _links(result).items() if link[1] == "calls"} == {
        ("env.build_phase", "calls", "drv"): 1.0,
        ("test.run_phase", "calls", "base_seq.body"): 0.85,  # an object of the class `seq` runs its own
        ("test.run_phase", "calls", "seq.body"): 0.95}


def test_an_item_reaches_the_subscribers_through_ports_on_the_way(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class item extends uvm_sequence_item; endclass
  class mon extends uvm_monitor;
    uvm_analysis_port #(item) ap, errors;
    task run_phase(uvm_phase phase); item i; ap.write(i); endtask
  endclass
  class fast_mon extends mon;
  endclass
  class cov extends uvm_subscriber #(item); function void write(item t); endfunction endclass
  class log extends uvm_subscriber #(item); function void write(item t); endfunction endclass
  class other_mon extends uvm_monitor; uvm_analysis_port #(item) ap; endclass
  class agt extends uvm_agent;
    fast_mon m_mon; uvm_analysis_port #(item) ap;
    function void connect_phase(uvm_phase phase); m_mon.ap.connect(ap); endfunction
  endclass
  class env extends uvm_env;
    agt m_agt; cov m_cov; log m_log; other_mon m_other;
    function void connect_phase(uvm_phase phase);
      m_agt.ap.connect(m_cov.analysis_export);
      m_other.ap.connect(m_log.analysis_export);
      m_agt.m_mon.errors.connect(m_log.analysis_export);
    endfunction
  endclass
endpackage
"""})
    assert {link for link in _links(result) if link[1] == "calls"} == {("mon.run_phase", "calls", "cov.write")}


def test_a_class_with_an_unknown_base_is_a_component_if_it_has_a_parent(tmp_path):
    """The base classes of the verification IP are not in the scan."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class cust_cfg extends vip_cfg; endclass
  class cust_agent extends vip_agent; endclass
  class env extends uvm_env;
    cust_cfg c; cust_agent a;
    function void build_phase(uvm_phase phase);
      c = cust_cfg::type_id::create("c");
      a = cust_agent::type_id::create("a", this);
    endfunction
  endclass
endpackage
"""})
    assert {link: score for link, score in _links(result).items() if link[1] == "instantiates"} == {
        ("env", "instantiates", "cust_agent"): 0.85}


def test_a_class_without_a_base_is_no_component(tmp_path):
    """Its arguments only look like a name and a parent."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class helper; function new(string name, env e); endfunction endclass
  class env extends uvm_env;
    helper h;
    function void build_phase(uvm_phase phase); h = new("h", this); endfunction
  endclass
endpackage
"""})
    assert _links(result) == {("env.build_phase", "calls", "helper.new"): 1.0}


def test_the_projects_own_functions_get_no_such_links(tmp_path):
    """The names are no proof: this `set`, `start` and `get_config_int` are not UVM's."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  function int get_config_int(string name); endfunction
  class timer; task start(int n); endtask function void body(); endfunction endclass
  class table_c; static function void set(int a, string b, string c); endfunction endclass
  class user extends uvm_object;
    timer t;
    function void set_config_string(string name, string value); endfunction
    task run();
      t.start(3);
      table_c::set(1, "a", "b");
      set_config_string("mode", get_config_int("depth") ? "fast" : "slow");
    endtask
  endclass
endpackage
"""})
    assert _links(result) == {
        ("user.run", "calls", "timer.start"): 0.85, ("user.run", "calls", "table_c.set"): 1.0,
        ("user.run", "calls", "user.set_config_string"): 1.0, ("user.run", "calls", "get_config_int"): 0.85}


def test_a_design_without_uvm_gets_no_such_links(tmp_path):
    """Its library is outside the scan, but has another name."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  import vendor_pkg::*;
  class source; vendor_socket out; endclass
  class sink; vendor_socket in; endclass
  class blinker extends vendor_block; task body(); endtask endclass
  class board extends vendor_block;  // no uvm_component
    `board_utils(board)
    source a; sink b; blinker c;
    task run();
      a.out.connect(b.in);
      c = new("c", this);
      c.start(10);
    endtask
  endclass
endpackage
"""})
    assert _links(result) == {("board.run", "calls", "blinker"): 1.0}


def test_a_macro_alone_shows_that_a_design_uses_uvm(tmp_path):
    """A folder of sequences whose base classes are elsewhere."""
    result = _extract(tmp_path, {"seqs.svh": """\
class write_seq extends bus_base_seq; task body(); endtask endclass
class cfg_vseq extends chip_base_vseq;
  `uvm_declare_p_sequencer(chip_vsqr)
  task body();
    write_seq seq = new("seq");
    seq.start(p_sequencer.bus_sqr);
  endtask
endclass
"""})
    assert _links(result) == {("cfg_vseq.body", "calls", "write_seq"): 1.0,
                              ("cfg_vseq.body", "calls", "write_seq.body"): 0.95}


@pytest.mark.parametrize("statement, name", [
    ('m_drv = drv::type_id::create("drv", this);', "drv"),
    ('m_drv = drv::type_id::create(/* name */ "drv", /* parent */ this);', "drv"),
    ('m_drv = drv::type_id::create($sformatf("drv[%0d]", i), this);', "drv[%0d]"),
    # `%s` for what the text does not say
    ('m_drv = drv::type_id::create({"drv_", i, ".", $sformatf("%0d", j)}, this);', "drv_%s.%0d"),
    ('begin string n = {bus, "_drv"}; m_drv = drv::type_id::create(.name(n), .parent(this)); end', "%s_drv"),
    ('m_drv = drv::type_id::create({bus, i}, this);', None),
    ('m_drv = drv::type_id::create(name, this);', None),
    ('m_drv = new($sformatf("drv%0d", i), this);', "drv%0d"),
    ('m_drv = new(name, this);', None),
    ('m_drv = new("drv");', "drv"),  # its constructor may have a default for the parent
    ('begin string n = "a"; m_drv = drv::type_id::create(n, this); end', "a"),
    ('begin string n = "a"; string n = "b"; m_drv = drv::type_id::create(n, this); end', None),
    ('begin string n = "a"; n = {n, "b"}; m_drv = drv::type_id::create(n, this); end', None),
    ('begin string m = "a"; m_drv = drv::type_id::create(n, this); end', None),
])
def test_the_name_of_a_component(tmp_path, statement, name):
    result = _extract(tmp_path, {"p.sv": PARTS.replace("STATEMENT", statement)})
    assert [e.get("instance") for e in result["edges"] if e["relation"] == "instantiates"] == [name]


def test_a_name_that_is_not_known_gives_no_instance_name(tmp_path):
    result = _extract(tmp_path, {"p.sv": PARTS.replace("STATEMENT", """\
      m_drv = drv::type_id::create(name, this);
      m_agt = agt::type_id::create({"a", "gt"}, this);
      $cast(vip, create_component("vendor_agent", "vip"));
      $cast(m_drv, create_component("slow_drv", name));
      $cast(cust, factory.create_component_by_name("cust_agent", "", "cust", this));
      $cast(m_sqr, factory.create_component_by_type(sqr::get_type(), "", "m_sqr", this));
""")})
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    assert {labels[e["target"]]: e.get("instance") for e in result["edges"] if e["relation"] == "instantiates"} == {
        "drv": None, "agt": "agt", "vendor_agent": "vip", "slow_drv": None, "cust_agent": "cust", "sqr": "m_sqr"}


def test_the_replacement_is_named_as_well(tmp_path):
    result = _extract(tmp_path, {"p.sv": PARTS.replace("STATEMENT", """\
      factory.set_type_override_by_name("drv", "slow_drv");
      factory.set_type_override_by_name("item", "no_such_class");
""")})
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    assert {(e["relation"], labels[e["target"]]) for e in result["edges"] if labels[e["source"]] == ".f()"
            and e["relation"] != "references" or labels.get(e["target"]) == "slow_drv" and e["relation"] == "references"} \
        == {("overrides", "drv"), ("overrides", "item"), ("references", "slow_drv")}


def test_the_default_of_a_type_parameter_is_a_guess(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class seq extends uvm_sequence; task body(); endtask endclass
  class long_seq extends seq; endclass
  class test #(type SEQ_T = seq, type LONG_T = long_seq) extends uvm_test;
    LONG_T other;
    task run_phase(uvm_phase phase); SEQ_T s = new; s.start(null); endtask
    task main_phase(uvm_phase phase); other.start(null); endtask
  endclass
endpackage
"""})
    assert _links(result) == {
        ("test.run_phase", "calls", "seq"): 0.85, ("test.run_phase", "calls", "seq.body"): 0.85,
        ("test.main_phase", "calls", "long_seq"): 0.85, ("test.main_phase", "calls", "seq.body"): 0.85}


def test_a_typedef_with_two_meanings_can_be_overridden(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
`ifdef VENDOR
  typedef vendor_pkg::vendor_map map_base;
`else
  typedef uvm_pkg::uvm_reg_map map_base;
`endif
  class my_map extends map_base; endclass
  class block extends uvm_reg_block;
    function void f(uvm_factory factory);
      factory.set_type_override_by_type(map_base::get_type(), my_map::get_type());
      uvm_config_db#(map_base)::set(null, "*", "map", default_map);
    endfunction
  endclass
endpackage
"""})
    assert _links(result) == {("block.f", "overrides", "map_base"): 1.0,
                              ("block.f", "writes_to", "config_db map (map_base)"): 1.0}


def test_a_type_parameter_without_a_default_is_no_class(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class part extends uvm_component; endclass
  class holder #(type T) extends uvm_component;
    T x;
    function void build_phase(uvm_phase phase);
      x = T::type_id::create("x", this);
      uvm_config_db#(T)::set(this, "*", "x", x);
    endfunction
  endclass
  class user extends holder #(part); endclass
endpackage
"""})
    assert _links(result) == {("user", "instantiates", "part"): 1.0, ("user", "writes_to", "config_db x (part)"): 1.0}


def test_a_type_parameter_that_stands_for_an_interface(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
interface bus_if; endinterface
package p;
  class base_drv #(type VIF = int) extends uvm_driver;
    VIF vif;
    function void build_phase(uvm_phase phase); void'(uvm_config_db#(VIF)::get(this, "", "vif", vif)); endfunction
  endclass
  class drv extends base_drv #(virtual bus_if); endclass
endpackage
"""})
    assert _links(result) == {("drv", "reads_from", "config_db vif (virtual bus_if)"): 1.0}


def test_a_package_outside_the_scan_declares_no_int(tmp_path):
    result = _extract(tmp_path, {"tb.sv": """\
module tb;
  import uvm_pkg::*;
  initial uvm_config_db#(int)::set(null, "*", "n", 3);
endmodule
"""})
    assert _links(result) == {("tb", "writes_to", "config_db n (int)"): 1.0}


def test_type_parameters_that_the_library_declares(tmp_path):
    """`req` and RSP are found without the source of the library."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class item extends uvm_sequence_item; function void f(); endfunction endclass
  class drv extends uvm_driver #(item); RSP last; task run_phase(uvm_phase phase); req.f(); endtask endclass
endpackage
"""})
    assert _links(result) == {("drv.run_phase", "calls", "item.f"): 0.85}
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    assert [(labels[e["source"]], labels[e["target"]]) for e in result["edges"] if e.get("context") == "field"] \
        == [("drv", "item")]


@pytest.mark.parametrize("statement, reached", [
    ('c = item::type_id::create("c");', ("calls", "item.new")),
    ('m = made::type_id::create("m");', ("calls", "made")),  # has no constructor of its own
    ("p = cfg::type_id::get();", ("references", "cfg")),  # not cfg::get()
])
def test_the_factory_runs_the_constructor(tmp_path, statement, reached):
    result = _extract(tmp_path, {"p.sv": f"""\
package p;
  class item extends uvm_object; function new(string name = ""); endfunction endclass
  class made extends uvm_object; `uvm_object_utils(made) endclass
  class cfg; static function cfg get(); endfunction endclass
  class user; function void f(); {statement} endfunction endclass
endpackage
"""})
    names = {n["id"]: n["label"].strip(".()") for n in result["nodes"]}
    names |= {e["target"]: f"{names[e['source']]}.{names[e['target']]}" for e in result["edges"] if e["relation"] == "method"}
    assert [(e["relation"], names[e["target"]], e["confidence_score"]) for e in result["edges"]
            if names[e["source"]] == "user.f"] == [(*reached, 1.0)]


def test_every_creation_keeps_its_line(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class cfg extends uvm_object; function new(string name = ""); super.new(name); endfunction endclass
  class item extends uvm_sequence_item; function new(string name = ""); super.new(name); endfunction endclass
  class seq extends uvm_sequence #(item);
    cfg a, b;
    task body();
      a = cfg::type_id::create("a");
      b = cfg::type_id::create("b");
      `uvm_do(req)
      `uvm_do(req)
    endtask
  endclass
endpackage
"""})
    names = {n["id"]: n["label"].strip(".()") for n in result["nodes"]}
    classes = {e["target"]: names[e["source"]] for e in result["edges"] if e["relation"] == "method"}
    assert [(classes[e["target"]], names[e["target"]], e["source_location"]) for e in result["edges"]
            if e["relation"] == "calls" and names[e["source"]] == "body"] == [
        ("cfg", "new", "L7"), ("cfg", "new", "L8"), ("item", "new", "L9"), ("item", "new", "L10")]


def test_calls_on_what_the_library_declares(tmp_path):
    """What its classes have for all testbenches says nothing about this one."""
    result = _extract(tmp_path, {"uvm/uvm_pkg.sv": """\
package uvm_pkg;
  class uvm_object_wrapper; endclass
  class uvm_sequence_base;
    virtual task pre_start(); endtask
    virtual task body(); endtask
  endclass
  class uvm_sequence extends uvm_sequence_base; endclass
  class uvm_reset_seq extends uvm_sequence; task body(); endtask endclass
endpackage
""", "p.sv": """\
package p;
  import uvm_pkg::*;
  class test extends uvm_test;
    uvm_sequence any; uvm_reset_seq reset;
    function void swap(uvm_object_wrapper a, uvm_object_wrapper b);
      factory.set_type_override_by_type(a, b);
    endfunction
    task run_phase(uvm_phase phase); any.start(null); reset.start(null); endtask
  endclass
endpackage
"""})
    assert _links(result) == {("test.run_phase", "calls", "uvm_sequence_base.body"): 0.85,
                              ("test.run_phase", "calls", "uvm_reset_seq.body"): 0.95}


def test_files_that_include_each_other(tmp_path):
    result = _extract(tmp_path, {
        "a.svh": '`include "b.svh"\nclass seq extends uvm_sequence; task body(); endtask endclass\n',
        "b.svh": """\
`include "a.svh"
class test extends uvm_test;
  seq s;
  task run_phase(uvm_phase phase); s.start(null); uvm_config_db#(int)::set(this, "*", UNKNOWN, 1); endtask
endclass
"""})
    assert _links(result) == {("test.run_phase", "calls", "seq.body"): 0.95}


def test_a_scan_with_another_language(tmp_path):
    result = _extract(tmp_path, {
        "p.sv": PARTS.replace("STATEMENT", "m_seq.start(null);"),
        "write.c": "static int put(int a) { return a; }\nint start(int a) { return put(a) + write(1, &a, 4); }\n"})
    assert _links(result) == {("env.f", "calls", "seq.body"): 0.95, ("start", "calls", "put"): 1.0}


def test_entries_of_the_same_name_for_two_types_stay_apart(tmp_path):
    result = _extract(tmp_path, {
        f"{p}.sv": f"""\
package {p};
  class cfg extends uvm_object; endclass
  class env extends uvm_env;
    cfg c; {kind} n;
    function void build_phase(uvm_phase phase);
      uvm_config_db#(cfg)::set(this, "*", "cfg0", c);
      void'(uvm_config_db#(cfg)::get(this, "", $sformatf("cfg%0d", i), c));
      uvm_config_db#({kind})::set(this, "*", "n0", n);
      void'(uvm_config_db#({kind})::get(this, "", $sformatf("n%0d", i), n));
    endfunction
  endclass
endpackage
""" for p, kind in (("a", "int"), ("b", "string"))})
    entries = {n["id"]: n["label"] for n in result["nodes"] if n["label"].startswith("config_db")}
    assert sorted(entries.values()) == sorted(f"config_db {name} ({kind})" for name, kind in [
        ("cfg0", "cfg"), ("cfg%0d", "cfg"), ("n0", "int"), ("n%0d", "int"),
        ("cfg0", "cfg"), ("cfg%0d", "cfg"), ("n0", "string"), ("n%0d", "string")])
    users = {(e["target"], e["source_file"]) for e in result["edges"] if e["target"] in entries}
    assert len(users) == len(entries)


def test_a_type_that_two_packages_declare_differently(tmp_path):
    """Both include the class that uses it."""
    result = _extract(tmp_path, {
        **{f"{p}_pkg.sv": f'package {p}_pkg;\n  class {p}; endclass\n  typedef {p} cfg_t;\n  `include "env.svh"\nendpackage\n'
           for p in ("a", "b")},
        "env.svh": """\
class env extends uvm_env;
  cfg_t c;
  function void build_phase(uvm_phase phase); void'(uvm_config_db#(cfg_t)::get(this, "", "cfg", c)); endfunction
endclass
"""})
    assert _links(result) == {("env.build_phase", "reads_from", "config_db cfg (cfg_t)"): 0.75}


def test_the_ports_of_a_base_class_are_those_of_the_derived_one(tmp_path):
    """The monitor that writes is a fast_mon. The connection says `mon`. An export
    passes the item on, and so does an agent that is connected to another."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class item extends uvm_sequence_item; endclass
  class mon extends uvm_monitor; uvm_analysis_port #(item) ap; endclass
  class fast_mon extends mon;
    task run_phase(uvm_phase phase); item i; ap.write(i); endtask
  endclass
  class cov extends uvm_subscriber #(item); function void write(item t); endfunction endclass
  class scb extends uvm_scoreboard;
    uvm_analysis_export #(item) analysis_export;
    uvm_tlm_analysis_fifo #(item) fifo;
    cov m_cov;
    function void write(item t); endfunction
    function void connect_phase(uvm_phase phase); analysis_export.connect(m_cov.analysis_export); endfunction
  endclass
  class agt extends uvm_agent;
    mon m_mon; uvm_analysis_port #(item) ap;
    function void connect_phase(uvm_phase phase); m_mon.ap.connect(ap); endfunction
  endclass
  class env extends uvm_env;
    agt first, second; scb m_scb;
    function void connect_phase(uvm_phase phase);
      first.ap.connect(second.ap);
      second.ap.connect(m_scb.analysis_export);
      second.ap.connect(m_scb.fifo.analysis_export);
    endfunction
  endclass
endpackage
"""})
    assert {link for link in _links(result) if link[1] == "calls"} == {("fast_mon.run_phase", "calls", "cov.write")}


def test_a_local_variable_in_a_parameterised_base_class(tmp_path):
    """The place of the base class in the lineage of `my_env` says nothing about `a`."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class mon extends uvm_monitor; uvm_analysis_port #(int) ap; endclass
  class base_agt extends uvm_agent; endclass
  class agt extends base_agt; mon m_mon; endclass
  class base_env #(type SCB_T = uvm_scoreboard) extends uvm_env;
    SCB_T scb;
    function void connect_phase(uvm_phase phase);
      agt a = pick();
      a.m_mon.ap.connect(scb.imp);
    endfunction
  endclass
  class my_scb extends uvm_scoreboard; uvm_analysis_imp #(int, my_scb) imp; endclass
  class my_env extends base_env #(my_scb);
    agt scb;  // not the one that the method of base_env means
  endclass
endpackage
"""})
    # A port of a part from the library, as uvm_scoreboard is, is one of the class around it.
    assert _links(result) == {("mon", "connects_to", "my_scb"): 1.0, ("mon", "connects_to", "base_env"): 1.0}


@pytest.mark.parametrize("agent, monitor", [("a_agent", "z_monitor"), ("z_agent", "a_monitor")])
@pytest.mark.parametrize("connection", ["mon.ap.connect(ap);", "requests.connect(mon.imp);",
                                        "mon.items.connect(sqr.seq_item_export);"])
def test_the_graph_keeps_who_creates_a_component(tmp_path, agent, monitor, connection):
    """It has one edge per pair, and an agent is often connected to the monitor in it."""
    result = _extract(tmp_path, {"p.sv": f"""\
package p;
  class {monitor} extends uvm_monitor;
    uvm_analysis_port #(int) ap; uvm_analysis_imp #(int, {monitor}) imp; uvm_seq_item_pull_port #(int) items;
  endclass
  class {agent} extends uvm_agent;
    {monitor} mon; uvm_analysis_port #(int) ap, requests; uvm_sequencer #(int) sqr;
    function void build_phase(uvm_phase phase); mon = {monitor}::type_id::create("mon", this); endfunction
    function void connect_phase(uvm_phase phase); {connection} endfunction
  endclass
endpackage
"""})
    assert {e["relation"] for e in result["edges"]} >= {"instantiates", "connects_to"}
    graph = build_from_json(result)
    ids = {data["label"]: nid for nid, data in graph.nodes(data=True)}
    edge = graph.edges[ids[agent], ids[monitor]]
    assert (edge["relation"], edge["instance"], edge["_src"]) == ("instantiates", "mon", ids[agent])
    assert "context" not in edge


@pytest.mark.parametrize("items, answers", [(8, 9), (9, 8)])
def test_a_driver_that_also_sends_still_asks_for_the_items(tmp_path, items, answers):
    """Two connections of one pair are one edge in the graph."""
    lines = ["package p;", "class drv extends uvm_driver #(int); endclass", "class sqr extends uvm_sequencer #(int); endclass",
             "class agt extends uvm_agent; drv m_drv; sqr m_sqr;", "function void connect_phase(uvm_phase phase);", "", "",
             "", "", "endfunction", "endclass", "endpackage"]
    lines[items - 1] = "m_drv.seq_item_port.connect(m_sqr.seq_item_export);"
    lines[answers - 1] = "m_drv.rsp_port.connect(m_sqr.rsp_export);"
    graph = build_from_json(_extract(tmp_path, {"p.sv": "\n".join(lines)}), directed=True)
    edges = [data for _, _, data in graph.edges(data=True) if data["relation"] == "connects_to"]
    assert [(edge["source_location"], edge["context"]) for edge in edges] == [("L9", "pull")]


def test_a_derived_class_chooses_who_sends(tmp_path):
    """The port belongs to the monitor, not to the environment that connects it.
    What a derived class does not choose has the default for good."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class fast_mon extends uvm_monitor; uvm_analysis_port #(int) ap; endclass
  class slow_mon extends uvm_monitor; uvm_analysis_port #(int) ap; endclass
  class scb extends uvm_subscriber #(int); function void write(int t); endfunction endclass
  class base_env #(type MON = fast_mon, type SCB = scb) extends uvm_env;
    MON mon; SCB m_scb; uvm_analysis_port #(int) ap;
    function void connect_phase(uvm_phase phase);
      mon.ap.connect(m_scb.analysis_export);
      ap.connect(m_scb.analysis_export);
    endfunction
  endclass
  class slow_env extends base_env #(slow_mon); endclass
endpackage
"""})
    assert _links(result) == {("fast_mon", "connects_to", "scb"): 0.85, ("slow_mon", "connects_to", "scb"): 1.0,
                              ("base_env", "connects_to", "scb"): 0.85}


def test_the_nearer_of_two_classes_with_the_name_is_a_guess(tmp_path):
    test = "package {0}_pkg; class smoke_test extends uvm_test; endclass endpackage\n"
    result = _extract(tmp_path, {
        "a/test.sv": test.format("a"), "b/test.sv": test.format("b"),
        "b/tb.sv": 'module tb; initial run_test("smoke_test"); endmodule\n',
    })
    files = {n["id"]: n["source_file"] for n in result["nodes"]}
    assert [(Path(files[e["target"]]).parent.name, e["confidence_score"]) for e in result["edges"]
            if e["relation"] == "instantiates"] == [("b", 0.75)]


def test_a_test_is_one_that_the_module_imports(tmp_path):
    """An old copy may be nearer."""
    test = "package {0}; class smoke_test extends uvm_test; endclass endpackage\n"
    result = _extract(tmp_path, {
        "tb/old/old_pkg.sv": test.format("old_pkg"), "tests/test_pkg.sv": test.format("test_pkg"),
        "tb/tb.sv": 'module tb; import test_pkg::*; initial run_test("smoke_test"); endmodule\n',
    })
    files = {n["id"]: n["source_file"] for n in result["nodes"]}
    assert [(Path(files[e["target"]]).name, e["confidence_score"], e["instance"]) for e in result["edges"]
            if e["relation"] == "instantiates"] == [("test_pkg.sv", 0.95, "uvm_test_top")]


def test_of_classes_that_are_equally_near_only_the_name_is_known(tmp_path):
    classes = """\
class scb extends uvm_scoreboard; uvm_analysis_imp #(int, scb) imp; endclass
class cfg extends uvm_object; endclass
"""
    result = _extract(tmp_path, {"a/parts.svh": classes, "b/parts.svh": classes, "c/env.svh": """\
class env extends uvm_env;
  scb m_scb; cfg m_cfg; uvm_analysis_port #(int) ap;
  function void build_phase(uvm_phase phase);
    m_scb = scb::type_id::create("m_scb", this);
    uvm_config_db#(cfg)::set(this, "*", "cfg", m_cfg);
    ap.connect(m_scb.imp);
  endfunction
endclass
"""})
    assert _links(result) == {
        ("env", "instantiates", "?scb"): 0.75, ("env", "connects_to", "?scb"): 0.75,
        ("env.build_phase", "writes_to", "config_db cfg (cfg)"): 0.75}


@pytest.mark.parametrize("tests, replacements", [(10, 10), (11, 0)])
def test_a_regression_that_overrides_a_class_in_every_test(tmp_path, tests, replacements):
    """Who creates an item then says little about its replacements, and N tests
    with N sequences would make N times N edges."""
    classes = "".join(f"""\
  class item_{n} extends item; endclass
  class test_{n} extends uvm_test;
    function void build_phase(uvm_phase phase);
      set_type_override_by_type(item::get_type(), item_{n}::get_type());
      set_type_override_by_type(item::get_type(), item_{n}::get_type(), 1);
    endfunction
  endclass
  class seq_{n} extends uvm_sequence #(item); task body(); req = item::type_id::create("req"); endtask endclass
""" for n in range(tests))
    result = _extract(tmp_path, {"p.sv": f"package p;\n  class item extends uvm_sequence_item; endclass\n{classes}endpackage\n"})
    links = _links(result)
    assert sum(relation == "overrides" for _, relation, _ in links) == tests
    created = [link for link in links if link[1] == "calls" and link[2] != "item"]
    assert len(created) == tests * replacements
    edges = [e for e in result["edges"] if e["relation"] == "calls"]
    assert len(edges) == tests + len(created)  # one for each pair, whoever overrides the class again


def test_the_names_of_entries_may_be_constants(tmp_path):
    get = "    void'(uvm_config_db#(int)::get(this, \"\", {0}, n));\n"
    names = ["names_pkg::A", "B", "C", "D", "E", "F", "G", "field", "WIDTH", "nothing", "names_pkg::nothing"]
    result = _extract(tmp_path, {
        "base_pkg.sv": 'package base_pkg; localparam string A = "hidden", C = "c"; endpackage\n',
        "names_pkg.sv": """\
package names_pkg;
  import base_pkg::*; export base_pkg::*;
  parameter string A = "a";
  localparam B = "b", WIDTH = 4;
  `include "more_names.svh"
endpackage
""",
        "more_names.svh": 'const string D = "d";\n',
        "p.sv": """\
package p;
  import names_pkg::*;
  class base_agt extends uvm_agent;
    static const string E = "e"; localparam string F = "f"; static string G = "g";
  endclass
  class agt extends base_agt;
    int n; string field = "h";  // no constants, both of them
    function void build_phase(uvm_phase phase);
""" + "".join(map(get.format, names)) + """\
    endfunction
  endclass
endpackage
module tb;
  import names_pkg::A;
  initial uvm_config_db#(int)::set(null, "*", /* entry */ A, 3);
  initial uvm_config_db#(int)::set(null, "*", p::base_agt::E, 3);
endmodule
module harness #(parameter string NAME = "vif", OTHER = "vif", localparam string FIXED = "fixed");
  parameter string BODY = "body";
  initial begin
    uvm_config_db#(int)::set(null, "*", NAME, 3);  // `harness #(.NAME("left")) u_left ();`
    uvm_config_db#(int)::set(null, "*", OTHER, 3);
    uvm_config_db#(int)::set(null, "*", FIXED, 3);
    uvm_config_db#(int)::set(null, "*", BODY, 3);
  end
endmodule
module bench;
  parameter string OPEN = "open";  // `bench #(.OPEN("left")) u_left ();` too, as there is no `#(...)` above
  localparam string SHUT = "shut";
  initial begin uvm_config_db#(int)::set(null, "*", OPEN, 3); uvm_config_db#(int)::set(null, "*", SHUT, 3); end
endmodule
"""})
    assert _links(result) == {
        **{("agt.build_phase", "reads_from", f"config_db {name} (int)"): 1.0 for name in "abcdef"},
        **{("tb", "writes_to", f"config_db {name} (int)"): 1.0 for name in "ae"},
        **{("harness", "writes_to", f"config_db {name} (int)"): 1.0 for name in ("fixed", "body")},
        ("bench", "writes_to", "config_db shut (int)"): 1.0}


def test_a_name_that_may_be_another_one_is_not_used(tmp_path):
    """Neither the first text of a variable nor a constant that an argument hides."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  const string name = "outer";
  class drv extends uvm_driver; endclass
  class agt extends uvm_agent;
    function void build_phase(uvm_phase phase);
      string changed = "a", kept = "kept";
      changed = "b";
      uvm_config_db#(int)::set(this, "*", changed, 3);
      uvm_config_db#(int)::set(this, "*", kept, 3);
      uvm_config_db#(int)::set(this, "*", name, 3);
    endfunction
    function void add(string name);
      drv d = drv::type_id::create(name, this);
      uvm_config_db#(int)::set(this, "*", name, 4);
    endfunction
  endclass
endpackage
"""})
    assert _links(result) == {("agt", "instantiates", "drv"): 1.0, ("agt.add", "calls", "drv"): 1.0,
                              **{("agt.build_phase", "writes_to", f"config_db {name} (int)"): 1.0
                                 for name in ("kept", "outer")}}
    assert not [e for e in result["edges"] if "instance" in e]


def _names(result: dict) -> dict[str, str | None]:
    """class of a part -> its instance name"""
    labels = {n["id"]: n["label"] for n in result["nodes"]}
    return {labels[e["target"]]: e.get("instance") for e in result["edges"] if e["relation"] == "instantiates"}


def test_a_name_means_what_is_declared_nearest_to_it(tmp_path):
    result = _extract(tmp_path, {
        "names.sv": 'package names; localparam string NAME = "right", F = "outer", MADE = "outer"; endpackage\n'
                    'package more; localparam string NAME = "wrong"; localparam int other = 1; endpackage\n'
                    'package all; localparam string NAME = "wrong"; endpackage\n',
        "p.sv": "package p;\n  import more::other; import all::*; import names::*; import names::NAME;\n"
        + "".join(f"  class part_{n} extends uvm_driver; endclass\n" for n in range(10)) + """\
  class env #(string HEAD = "a") extends uvm_env;
    localparam string HEAD2 = "head2", MADE = {"in", "ner"};
    string F;
    const static string S = "s";
    function void build_phase(uvm_phase phase);
      string n = "block";
      foreach (parts[i]) begin
        string n = $sformatf("part_%0d", i);
        if (i > 0) begin parts[i] = part_0::type_id::create(n, this); end
      end
      if (1) begin p = part_1::type_id::create(n, this); end
      p = part_2::type_id::create(NAME, this);
      p = part_3::type_id::create(F, this);
      p = part_4::type_id::create(HEAD, this);
      p = part_5::type_id::create(HEAD2, this);
      p = part_6::type_id::create(S, this);
      p = part_9::type_id::create(MADE, this);
    endfunction
    function void add(string NAME, int i);
      if (i) begin p = part_7::type_id::create(NAME, this); end
    endfunction
    function void add_old;
      input string NAME;
      p = part_8::type_id::create(NAME, this);
    endfunction
  endclass
endpackage
"""})
    assert _names(result) == {"part_0": "part_%0d", "part_1": "block", "part_2": "right", "part_3": None,
                              "part_4": None, "part_5": "head2", "part_6": "s", "part_7": None, "part_8": None,
                              "part_9": "inner"}


@pytest.mark.parametrize("name, expected", [
    ("is_main ? a::NAME : b::NAME", {"in_a", "in_b"}),
    ("is_main ? NAME : b::NAME", {"own", "in_b"}),
    ('is_main ? "main" : local_name', {"main", "part_%0d"}),
    ('is_main ? argument : "main"', {"main"}),
])
def test_an_entry_may_have_either_of_two_names(tmp_path, name, expected):
    result = _extract(tmp_path, {
        "names.sv": 'package a; localparam string NAME = "in_a"; endpackage\n'
                    'package b; localparam string NAME = "in_b"; endpackage\n',
        "p.sv": """\
interface bus_if; endinterface
package p;
  localparam string NAME = "own", local_name = "outer", argument = "outer";
  class env extends uvm_env;
    function void find(string argument, int i);
      if (i) begin
        string local_name = $sformatf("part_%0d", i);
        void'(uvm_config_db#(virtual bus_if)::get(this, "", EITHER, vif));
      end
    endfunction
  endclass
endpackage
""".replace("EITHER", name)})
    assert _links(result) == {("env.find", "reads_from", f"config_db {found} (virtual bus_if)"): 0.85
                              for found in expected}
    assert {e["confidence_score"] for e in result["edges"] if e["relation"] == "references"
            and e["source"].startswith("config_db")} == {1.0}  # of its type there is no doubt


def test_a_name_in_a_typedef_means_what_it_means_there(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package a;
  class cfg extends uvm_object; endclass
  typedef uvm_config_db#(cfg) cfg_db;
  class rd extends uvm_component;
    function void build_phase(uvm_phase phase); void'(cfg_db::get(this, "", "c", c)); endfunction
  endclass
endpackage
package b;
  class cfg extends uvm_object; endclass
  class wr extends uvm_component;
    function void build_phase(uvm_phase phase); a::cfg_db::set(this, "*", "c", null); endfunction
  endclass
endpackage
"""})
    assert _links(result) == {("rd.build_phase", "reads_from", "config_db c (cfg)"): 1.0,
                              ("wr.build_phase", "writes_to", "config_db c (cfg)"): 1.0}
    assert len({e["target"] for e in result["edges"] if e["relation"] in ("reads_from", "writes_to")}) == 1


def test_the_names_of_entries_may_be_made_at_run_time(tmp_path):
    """One side often spells out what the other one makes in a loop. A name that
    is put together from strings may be any."""
    get = "void'(uvm_config_db#(virtual bus_if)::get(this, \"\", {0}, vif));"
    result = _extract(tmp_path, {
        "bus_if.sv": "interface bus_if; endinterface\n",
        "p.sv": f"""\
package p;
  class agt extends uvm_agent;
    virtual bus_if vif;
    function void build_phase(uvm_phase phase); {get.format('$sformatf("vif%0d", i)')} endfunction
  endclass
  class same_agt extends uvm_agent;
    virtual bus_if vif;
    function void build_phase(uvm_phase phase); {get.format('{"vif", id}')} endfunction
  endclass
  class new_agt extends uvm_agent;
    virtual bus_if vif;
    function void build_phase(uvm_phase phase); {get.format('$sformatf("%s", id)')} endfunction
  endclass
  class other_agt extends uvm_agent;
    virtual bus_if vif;
    function void build_phase(uvm_phase phase); {get.format('"VIF1"')} endfunction
  endclass
endpackage
""",
        "tb.sv": "module tb;\n  initial begin\n" + "".join(
            f'    uvm_config_db#({kind})::set(null, "*", "{name}", x);\n' for kind, name in
            [("virtual bus_if", "vif0"), ("virtual bus_if", "vif1"), ("virtual bus_if", "vif_x"), ("int", "vif2")])
        + "  end\nendmodule\n"})
    entry = "config_db {} (virtual bus_if)".format
    assert _links(result) == {
        **{("tb", "writes_to", entry(name)): 1.0 for name in ("vif0", "vif1", "vif_x")},
        ("tb", "writes_to", "config_db vif2 (int)"): 1.0,
        ("other_agt.build_phase", "reads_from", entry("VIF1")): 1.0,
        **{("agt.build_phase", "reads_from", entry(name)): score
           for name, score in {"vif%0d": 1.0, "vif0": 0.85, "vif1": 0.85}.items()},
        ("same_agt.build_phase", "reads_from", entry("vif%0d")): 1.0}


@pytest.mark.parametrize("name, step, is_one", [
    ("agent_%0d", "agent_12", True), ("agent_%0d", "agent_", False), ("%0s_agent", "rx_agent", True),
    ("%0s_agent", "scoreboard", False), ("%-4s_%3.1f_%0H", "a_1_ff", True), ("agent", "agent_1", False),
    ("agent_%0d", "agent_tx", False), ("lane%02d_drv", "lane07_drv", True), ("a.b_%0d", "aXb_1", False),
    ("%0d%0d", "7", False), ("%s_%0d.%s", "a_b_1.c_2", True),
    ("%s_" * 12 + "x", "a_" * 40, False),  # hours for one regular expression
])
def test_a_name_made_at_run_time(name, step, is_one):
    assert is_made_by(name, step) is is_one


@pytest.mark.parametrize("name, are_numbers", [
    ("agent_%0d", True), ("a%0b_%2o_%H", True), ("%0s_agent", False), ("%s_%0d", False), ("agent", False),
])
def test_names_that_differ_by_numbers(name, are_numbers):
    assert _is_numbered(name) is are_numbers


def test_two_testbenches_with_an_interface_of_the_same_name(tmp_path):
    """No package keeps interfaces apart. The entry that an environment reads is that
    of the testbench beside it."""
    result = _extract(tmp_path, {f"{top}/{name}": source for top in ("a", "b") for name, source in {
        "bus_if.sv": "interface bus_if; endinterface\n",
        "tb.sv": 'module tb; bus_if b(); initial uvm_config_db#(virtual bus_if)::set(null, "*", "vif", b); endmodule\n',
        "env_pkg.sv": f"""\
package {top}_env_pkg;
  typedef virtual bus_if bus_vif;
  class env extends uvm_env;
    bus_vif v;
    function void build_phase(uvm_phase phase); void'(uvm_config_db#(bus_vif)::get(this, "", "vif", v)); endfunction
  endclass
endpackage
"""}.items()})
    entry = "config_db vif (virtual bus_if)"
    assert _links(result) == {("tb", "instantiates", "bus_if"): 0.75, ("tb", "writes_to", entry): 0.75,
                              ("env.build_phase", "reads_from", entry): 0.75}
    users: dict[str, set[str]] = {}
    for edge in result["edges"]:
        if edge["relation"] in ("writes_to", "reads_from"):
            users.setdefault(edge["target"], set()).add(edge["source_file"])
    assert sorted(map(sorted, users.values())) == [["a/env_pkg.sv", "a/tb.sv"], ["b/env_pkg.sv", "b/tb.sv"]]


def test_a_component_that_another_one_is_the_parent_of(tmp_path):
    """Its path is `env.m_agt.theirs`. A parent that could be any component says nothing."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class cfg extends uvm_component; endclass
  class agt extends uvm_agent; endclass
  class env extends uvm_env;
    agt m_agt; cfg own, theirs, other; uvm_component parent;
    function void build_phase(uvm_phase phase);
      m_agt = agt::type_id::create("m_agt", this);
      own = cfg::type_id::create("own", this);
      theirs = cfg::type_id::create("theirs", m_agt);
      other = cfg::type_id::create("other", parent);
      other = cfg::type_id::create("another", nothing);
    endfunction
  endclass
endpackage
"""})
    assert _parts(result) == {("env", "agt", "m_agt"): 1.0, ("agt", "cfg", "theirs"): 1.0,
                              **{("env", "cfg", name): 1.0 for name in ("own", "other", "another")}}


def test_a_project_may_call_its_classes_uvm_too(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class uvm_apb_monitor extends uvm_monitor;
    uvm_analysis_port #(int) ap;
    task run_phase(uvm_phase phase); ap.write(1); endtask
  endclass
  class scb extends uvm_scoreboard; uvm_analysis_imp #(int, scb) imp; function void write(int t); endfunction endclass
  class env extends uvm_env;
    uvm_apb_monitor mon; scb m_scb;
    function void connect_phase(uvm_phase phase); mon.ap.connect(m_scb.imp); endfunction
  endclass
endpackage
"""})
    assert _links(result) == {
        ("uvm_apb_monitor", "connects_to", "scb"): 1.0, ("uvm_apb_monitor.run_phase", "calls", "scb.write"): 0.85}


def test_functions_of_the_project_that_have_a_name_of_the_library(tmp_path):
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class smoke extends uvm_test; endclass
  class shape; endclass
  class shop;
    function shape create_object(string name); endfunction
    function void set_type_override(string from, string to); endfunction
    function void f(); create_object("smoke"); set_type_override("smoke", "shape"); endfunction
  endclass
  class registry;
    static function void set_type_override(string from, string to); endfunction
    static function shape create_component(string name); endfunction
  endclass
endpackage
module tb;
  import p::*;
  shop s;
  task run_test(string name); endtask
  initial begin
    run_test("smoke");
    void'(s.create_object("smoke"));
    registry::set_type_override("smoke", "shape");
    void'(registry::create_component("smoke"));
  end
endmodule
"""})
    assert _links(result) == {
        ("shop.f", "calls", "shop.create_object"): 1.0, ("shop.f", "calls", "shop.set_type_override"): 1.0,
        ("tb", "calls", "run_test"): 1.0, ("tb", "calls", "shop.create_object"): 0.85,
        ("tb", "calls", "registry.set_type_override"): 1.0, ("tb", "calls", "registry.create_component"): 1.0}


def _run(tmp_path: Path, source: str, *relations: str) -> dict[tuple[str, str, str], float]:
    links = _links(_extract(tmp_path, {"p.sv": f"package p;\n{source}endpackage\n"}))
    return {link: score for link, score in links.items() if link[1] in relations}


DRIVERS = """\
  class drv extends uvm_driver; endclass
  class drv2 extends drv; endclass
  class drv3 extends drv2; endclass
"""


def test_an_override_of_a_replacement(tmp_path):
    """The factory looks for an override of the class that an override names."""
    assert _run(tmp_path, DRIVERS + """\
  class agt extends uvm_agent;
    drv a, b;
    function void build_phase(uvm_phase phase);
      a = drv::type_id::create("a", this);
    endfunction
  endclass
  class other_agt extends uvm_agent;
    drv d;
    function void build_phase(uvm_phase phase); d = new("d", this); endfunction  // does not ask the factory
  endclass
  class old_drv extends uvm_driver; endclass
  class old_agt extends uvm_agent;
    function void build_phase(uvm_phase phase); void'(old_drv::type_id::create("d", this)); endfunction
  endclass
  class test extends uvm_test;
    function void build_phase(uvm_phase phase);
      drv::type_id::set_type_override(drv2::get_type());
      drv2::type_id::set_type_override(drv3::get_type());
      drv3::type_id::set_type_override(drv::get_type());
      old_drv::type_id::set_type_override(drv::get_type());
    endfunction
  endclass
""", "instantiates") == {("agt", "instantiates", "drv"): 1.0, ("other_agt", "instantiates", "drv"): 1.0,
                         ("old_agt", "instantiates", "old_drv"): 1.0,
                         **{("agt", "instantiates", part): 0.75 for part in ("drv2", "drv3")},
                         **{("old_agt", "instantiates", part): 0.75 for part in ("drv", "drv2", "drv3")}}


@pytest.mark.parametrize("override", [
    'drv::type_id::set_inst_override(drv2::get_type(), "env.*PATH", this);',
    'set_inst_override_by_type("env.*PATH", drv::get_type(), drv2::get_type());',
    'factory.set_inst_override_by_type(drv::get_type(), drv2::get_type(), {get_full_name(), ".env.*PATH"});',
    'set_inst_override("env.*PATH", "drv", "drv2");',
    'factory.set_inst_override_by_name("drv", "drv2", "env.*PATH");',
])
def test_an_override_for_some_instances(tmp_path, override):
    """Of the path, only the last name is compared."""
    source = DRIVERS + f"""\
  class rx_agt extends uvm_agent;
    drv d[2];
    function void build_phase(uvm_phase phase);
      foreach (d[i]) d[i] = drv::type_id::create($sformatf("rx%0d", i), this);
    endfunction
  endclass
  class tx_agt extends uvm_agent;
    drv d;
    function void build_phase(uvm_phase phase); d = drv::type_id::create("tx_drv", this); endfunction
  endclass
  class any_agt extends uvm_agent;
    function void add(string name); drv d = drv::type_id::create(name, this); endfunction
  endclass
  class test extends uvm_test;
    function void build_phase(uvm_phase phase); {override} endfunction
  endclass
"""
    # A name that is made at run time may be the one.
    for path, replaced in {".tx_*": {"rx", "tx", "any"}, ".other": {"rx", "any"}, "": {"rx", "tx", "any"}}.items():
        links = _run(tmp_path, source.replace("PATH", path), "instantiates")
        assert {holder for (holder, _, part), score in links.items() if (part, score) == ("drv2", 0.75)} == {
            f"{name}_agt" for name in replaced}


@pytest.mark.parametrize("path, is_replaced", [
    ("*.env.agent1*", True), ("*.env.agent_2*", True), ("*.env.agent1.d*", True), ("*.env.agent1.x*", False),
    ("*.env.agent3*", False), ("*agent_2*", True), ("*agent3*", False), ("uvm_test_top*", True)])
def test_an_override_for_all_that_is_below_a_component(tmp_path, path, is_replaced):
    links = _run(tmp_path, DRIVERS + f"""\
  class agt extends uvm_agent;
    drv d;
    function void build_phase(uvm_phase phase); d = drv::type_id::create("d", this); endfunction
  endclass
  class env extends uvm_env;
    agt one, more[4];
    function void build_phase(uvm_phase phase);
      one = agt::type_id::create("agent1", this);
      foreach (more[i]) more[i] = agt::type_id::create($sformatf("agent_%0d", i), this);
    endfunction
  endclass
  class test extends uvm_test;
    function void build_phase(uvm_phase phase);
      factory.set_inst_override_by_type(drv::get_type(), drv2::get_type(), "{path}");
    endfunction
  endclass
""", "instantiates")
    assert links == {("agt", "instantiates", "drv"): 1.0, ("env", "instantiates", "agt"): 1.0,
                     **({("agt", "instantiates", "drv2"): 0.75} if is_replaced else {})}


def test_an_override_may_name_its_classes_and_its_path_with_constants(tmp_path):
    source = DRIVERS + """\
  localparam string OLD = "drv", NEW = "drv2", PATH = "env.PLACE";
  class env extends uvm_env;
    drv d;
    function void build_phase(uvm_phase phase); d = drv::type_id::create("d", this); endfunction
  endclass
  class test extends uvm_test;
    function void build_phase(uvm_phase phase); factory.set_inst_override_by_name(OLD, NEW, PATH); endfunction
  endclass
"""
    for place, is_replaced in {"d": True, "x": False}.items():
        assert (("env", "instantiates", "drv2") in _run(tmp_path, source.replace("PLACE", place), "instantiates")) is is_replaced


def test_what_a_replaced_sequence_runs(tmp_path):
    """Nobody but the factory leads from the test to the body of a replacement."""
    links = _run(tmp_path, """\
  class base_seq extends uvm_sequence; endclass
  class wr_seq extends base_seq; task body(); endtask endclass
  class err_seq extends wr_seq; task body(); endtask endclass
  class same_seq extends wr_seq; endclass
  class vseq extends uvm_sequence;
    wr_seq wr;
    task body(); wr = wr_seq::type_id::create("wr"); wr.start(null); endtask
    task run_any(); base_seq s = base_seq::type_id::create("s"); s.start(null); endtask
  endclass
  class test extends uvm_test;
    function void build_phase(uvm_phase phase);
      wr_seq::type_id::set_type_override(err_seq::get_type());
      base_seq::type_id::set_type_override(wr_seq::get_type());
    endfunction
  endclass
  class other_test extends uvm_test;
    function void build_phase(uvm_phase phase); wr_seq::type_id::set_type_override(same_seq::get_type()); endfunction
  endclass
""", "calls")
    # wr_seq.body() at 0.85, because an object of a derived class would run another one.
    assert {link: score for link, score in links.items() if ".body" in link[2]} == {
        ("vseq.body", "calls", "wr_seq.body"): 0.85, ("vseq.body", "calls", "err_seq.body"): 0.75,
        ("vseq.run_any", "calls", "wr_seq.body"): 0.75, ("vseq.run_any", "calls", "err_seq.body"): 0.75}


def test_a_test_that_overrides_what_its_base_class_creates(tmp_path):
    """The other tests with this base class do not get the replacement."""
    source = """\
  class wr_seq extends uvm_sequence; task body(); endtask endclass
  class rd_seq extends wr_seq; task body(); endtask endclass
  class env extends uvm_env; endclass
  class big_env extends env; endclass
  class base_test extends uvm_test;
    env m_env;
    function void build_phase(uvm_phase phase); m_env = env::type_id::create("m_env", this); endfunction
    task run_phase(uvm_phase phase); wr_seq seq = wr_seq::type_id::create("seq"); seq.start(null); endtask
  endclass
  class smoke_test extends base_test; endclass
  class long_test extends base_test; endclass
  class big_test extends long_test;
    function void build_phase(uvm_phase phase);
      env::type_id::set_type_override(big_env::get_type());
      wr_seq::type_id::set_type_override(rd_seq::get_type());
      super.build_phase(phase);
    endfunction
  endclass
"""
    package = {"p.sv": f"package p;\n{source}endpackage\n"}
    of_the_test = {("big_test", "instantiates", "big_env"), ("big_test", "calls", "rd_seq"),
                   ("big_test", "calls", "rd_seq.body")}
    assert {link for link, score in _links(_extract(tmp_path, package)).items() if score == 0.75} == of_the_test
    # Outside of the tests it holds for all of them.
    links = _links(_extract(tmp_path, {**package, "tb.sv": """\
module tb;
  import p::*;
  initial begin env::type_id::set_type_override(big_env::get_type()); run_test("smoke_test"); end
endmodule
"""}))
    assert {link for link, score in links.items() if score == 0.75} == {
        *of_the_test, ("base_test", "instantiates", "big_env")}


def test_each_test_with_an_environment_of_its_own(tmp_path):
    """However many tests replace a class, each of them has its own replacement."""
    names = [f"test_{n}" for n in range(12)]
    links = _run(tmp_path, """\
  class env extends uvm_env; endclass
  class base_test extends uvm_test;
    function void build_phase(uvm_phase phase); env m_env = env::type_id::create("m_env", this); endfunction
  endclass
""" + "".join(f"""\
  class {name}_env extends env; endclass
  class {name} extends base_test;
    function void build_phase(uvm_phase phase);
      env::type_id::set_type_override({name}_env::get_type());
      super.build_phase(phase);
    endfunction
  endclass
""" for name in names), "instantiates")
    assert links == {("base_test", "instantiates", "env"): 1.0,
                     **{(name, "instantiates", f"{name}_env"): 0.75 for name in names}}


def test_a_sequence_that_inherits_its_body(tmp_path):
    """Many share the body() of their base class. Who starts this one is told by a
    link to the class, which has a constructor but is not created here."""
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class base_seq extends uvm_sequence; task body(); endtask endclass
  class long_seq extends base_seq; function new(string name = "long_seq"); super.new(name); endfunction endclass
  class again_seq extends base_seq; task run_twice(); super.start(m_sequencer); endtask endclass
  class outer_seq extends uvm_sequence; again_seq part; endclass
  class part_seq extends outer_seq; task run_part(); super.part.start(m_sequencer); endtask endclass
  class start_reg extends uvm_reg;
    rand uvm_reg_field start;
    function void build(); this.start.configure(this, 1, 0, "RW", 0, 0, 1, 1, 0); endfunction
  endclass
  class test extends uvm_test;
    long_seq first; vendor_seq other; uvm_heartbeat heartbeat;
    task run_phase(uvm_phase phase); first.start(null); other.start(null); heartbeat.start(null); endtask
  endclass
endpackage
"""})
    assert _links(result) == {
        ("long_seq.new", "calls", "base_seq"): 1.0,
        ("test.run_phase", "calls", "base_seq.body"): 0.95, ("test.run_phase", "calls", "long_seq"): 0.95,
        ("again_seq.run_twice", "calls", "base_seq.body"): 0.95, ("again_seq.run_twice", "calls", "again_seq"): 0.95,
        ("part_seq.run_part", "calls", "base_seq.body"): 0.95, ("part_seq.run_part", "calls", "again_seq"): 0.95}
    assert {e["context"] for e in result["edges"] if e["confidence_score"] == 0.95} == {"call", "start"}


def test_a_method_that_a_derived_class_replaces(tmp_path):
    """The parts of the base class are those of `own_env` only as far as its own
    build_phase() calls that of the base."""
    new = "function new(string name = \"env\", uvm_component parent = null); {0}endfunction "
    build = "function void build_phase(uvm_phase phase); {0}endfunction"
    envs = {
        "env": "",
        "more_env": new.format("super.new(name, parent); ") + build.format("super.build_phase(phase); "),
        "own_env": new.format("") + build.format(""),
        "wrap_env": build.format("inner.build_phase(phase); "),
    }
    result = _extract(tmp_path, {"p.sv": """\
package p;
  class base_env #(type SCB = uvm_scoreboard) extends uvm_env;
    SCB scb, spare; uvm_component inner;
    function new(string name = "env", uvm_component parent = null); spare = new("spare", this); endfunction
    function void build_phase(uvm_phase phase); scb = SCB::type_id::create("scb", this); endfunction
  endclass
""" + "".join(f"""\
  class {name}_scb extends uvm_scoreboard; endclass
  class {name} extends base_env #({name}_scb); {members} endclass
""" for name, members in envs.items()) + "endpackage\n"})
    assert _parts(result) == {
        **{("base_env", "uvm_scoreboard", name): 0.85 for name in ("scb", "spare")},
        **{(env, f"{env}_scb", "scb"): 1.0 for env in ("env", "more_env")},
        **{(env, f"{env}_scb", "spare"): 1.0 for env in envs}}  # a constructor always runs


def _saved(root: Path) -> list[list[str]]:
    graph = json.loads((root / "graphify-out" / "graph.json").read_text(encoding="utf-8"))
    return [sorted(json.dumps(entry, sort_keys=True) for entry in graph[key]) for key in ("nodes", "links")]


def test_an_update_gives_the_testbench_of_a_full_build(tmp_path):
    from graphify.watch import _rebuild_code

    def update(root: Path, *changed: str) -> list[list[str]]:
        assert _rebuild_code(root, changed_paths=[root / name for name in changed] or None,
                             no_cluster=True, acquire_lock=False, force=not changed)
        return _saved(root)

    def write(root: Path, files: dict[str, str]) -> None:
        for name, source in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(source, encoding="utf-8")

    design = tmp_path / "design"
    write(design, TESTBENCH)
    full = update(design)
    for name, source in TESTBENCH.items():
        write(design, {name: source + "// touched\n"})
        assert update(design, name) == full, name
    # What the test overrides is seen in the links of other files.
    changed = {"tests.svh": TESTBENCH["tests.svh"].replace("driver::type_id::set_type_override", "factory.print")}
    write(design, changed)
    write(tmp_path / "other", TESTBENCH | changed)
    assert update(design, "tests.svh") == update(tmp_path / "other") != full
    write(design, TESTBENCH)
    assert update(design, "tests.svh") == full


def test_the_command_line_knows_the_unchanged_files(tmp_path):
    def run() -> list[list[str]]:
        subprocess.run([sys.executable, "-m", "graphify", "extract", ".", "--code-only"], cwd=tmp_path,
                       check=True, capture_output=True)
        return _saved(tmp_path)

    for name, source in TESTBENCH.items():
        (tmp_path / name).write_text(source, encoding="utf-8")
    full = run()
    (tmp_path / "tests.svh").write_text(TESTBENCH["tests.svh"] + "// touched\n", encoding="utf-8")
    assert run() == full


def test_a_failure_here_leaves_the_names_and_calls(tmp_path, monkeypatch, caplog):
    def fail(*args):
        raise KeyError("some rule")

    monkeypatch.setattr("graphify.uvm_resolution._Testbench.ends", fail)
    result = _extract(tmp_path, TESTBENCH)
    assert [r.getMessage() for r in caplog.records if "failed" in r.getMessage()] == [
        "UVM resolution failed, skipping: 'some rule'"]
    caplog.clear()
    links = _links(result)
    assert links["env.build_phase", "calls", "agent"] == links["tb", "instantiates", "?dut"] == 1.0
    assert {relation for _, relation, _ in links} == {"calls", "instantiates"}
    nodes = {n["id"] for n in result["nodes"]}
    assert all({e["source"], e["target"]} <= nodes for e in result["edges"])
