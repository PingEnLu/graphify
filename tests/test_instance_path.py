"""Instances keep their names, and the hierarchical name of one can be looked up.

A log says `uvm_test_top.env.rx_agent.driver`, a waveform `tb.dut.u_rx.u_ram`.
"""
from __future__ import annotations

import pytest

from graphify.affected import resolve_seed_outcome
from graphify.build import build_from_json, edge_instances
from graphify.extract import extract
from graphify.serve import (
    _find_node,
    _instances_called,
    _neighbor_lines,
    _query_graph_text,
    _resolve_single_node,
    _type_and_kind,
)

RTL = """\
module ram (input clk); endmodule
module checks (input clk); endmodule
module fifo #(parameter W = 8) (input clk);
  if (W > 8) begin : gen_wide
    ram u_ram (.clk);
  end
endmodule
module chip (input clk);
  fifo #(.W(16))
    u_rx (.clk),
    u_tx (.clk);
  fifo u_lane [3:0] (.clk);
endmodule
bind fifo checks u_checks (.clk);
module tb;
  chip dut (.clk(1'b0));
endmodule
"""

TESTBENCH = """\
package env_pkg;
  import uvm_pkg::*;
  class base_driver extends uvm_driver; endclass
  class rx_driver extends base_driver; endclass
  class base_agent extends uvm_agent;
    base_driver driver;
    function void build_phase(uvm_phase phase);
      driver = base_driver::type_id::create("driver", this);
    endfunction
  endclass
  class plain_agent extends base_agent; endclass
  class rx_agent extends base_agent;
    rx_driver fast;
    function void build_phase(uvm_phase phase);
      fast = rx_driver::type_id::create("driver", this);
    endfunction
  endclass
  class base_env extends uvm_env;
    function void build_phase(uvm_phase phase); one = plain_agent::type_id::create(name, this); endfunction
  endclass
  class sub_env extends base_env;
    function void build_phase(uvm_phase phase);
      two = rx_agent::type_id::create(name, this);
      three = rx_agent::type_id::create("rx", this);
    endfunction
  endclass
  class env extends uvm_env;
    rx_agent rx;
    plain_agent lanes[4];
    function void build_phase(uvm_phase phase);
      rx = rx_agent::type_id::create("rx", this);
      foreach (lanes[i]) lanes[i] = plain_agent::type_id::create($sformatf("lane_%0d", i), this);
      spare = plain_agent::type_id::create({"spare_", suffix, "_agent"}, this);
      sub = sub_env::type_id::create("sub", this);
    endfunction
  endclass
  class test extends uvm_test;
    env m_env;
    function void build_phase(uvm_phase phase);
      m_env = env::type_id::create("env", this);
    endfunction
  endclass
endpackage
"""


REGISTERS = """\
package ral_pkg;
  import uvm_pkg::*;
  class ctrl_reg extends uvm_reg; endclass
  class status_reg extends uvm_reg; endclass
  class uart_block extends uvm_reg_block;
    ctrl_reg ctrl;
    status_reg status[2];
    function void build();
      ctrl = ctrl_reg::type_id::create("ctrl");
      foreach (status[i]) status[i] = new($sformatf("status[%0d]", i));
    endfunction
  endclass
  class uart_block_ext extends uart_block; endclass
  class soc_block extends uvm_reg_block;
    uart_block_ext uart;
    function void build(); uart = new("uart"); endfunction
  endclass
endpackage
"""


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    root = tmp_path_factory.mktemp("design")
    paths = []
    for name, text in (("rtl.sv", RTL), ("env_pkg.sv", TESTBENCH), ("ral_pkg.sv", REGISTERS)):
        paths.append(root / name)
        paths[-1].write_text(text, encoding="utf-8")
    return build_from_json(extract(paths, cache_root=root, parallel=False), directed=True)


def _node(graph, label: str) -> str:
    return next(nid for nid, data in graph.nodes(data=True) if data["label"] == label)


@pytest.mark.parametrize("holder, held, instances", [
    ("chip", "fifo", {"u_rx": "L9", "u_tx": "L11", "u_lane": "L12"}),
    ("fifo", "ram", {"u_ram": "L5"}),
    ("fifo", "checks", {"u_checks": "L14"}),
    ("tb", "chip", {"dut": "L16"}),
    ("env", "plain_agent", {"lane_%0d": "L32", "spare_%s_agent": "L33"}),
])
def test_an_edge_keeps_the_name_and_line_of_every_instance(graph, holder, held, instances):
    edge = graph.edges[_node(graph, holder), _node(graph, held)]
    assert edge["relation"] == "instantiates"
    # In the order of the lines.
    assert list(edge_instances(edge).items()) == [(name, [line]) for name, line in instances.items()]


@pytest.mark.parametrize("path, label", [
    ("tb.dut", "chip"),
    ("tb.dut.u_rx", "fifo"),
    ("tb.dut.u_lane[2]", "fifo"),
    ("tb.dut.u_rx.gen_wide.u_ram", "ram"),
    ("tb.dut.u_tx.u_checks", "checks"),
    ("chip.u_rx.u_ram", "ram"),
    ("other_tb.dut.u_rx", "fifo"),
    ("uvm_test_top.env", "env"),
    ("uvm_test_top.env.rx", "rx_agent"),
    ("uvm_test_top.env.rx.driver", "rx_driver"),
    ("uvm_test_top.env.lane_3", "plain_agent"),
    ("uvm_test_top.env.lane_3.driver", "base_driver"),
    ("uvm_test_top.env.spare_tx_agent.driver", "base_driver"),
    ("rx_agent.driver", "rx_driver"),
    ("uvm_test_top.env.sub.rx.driver", "rx_driver"),
    # `get_full_name()` of a register
    ("uart_block.ctrl", "ctrl_reg"),
    ("soc_block.uart.status[1]", "status_reg"),
    # A sequence and its item, as a message names them.
    ("uvm_test_top.env.rx.driver@@main_seq.item", "rx_driver"),
    # No path, but the name of one thing only.
    ("u_ram", "ram"),
    ("u_lane[2]", "fifo"),
    ("rx", "rx_agent"),
    ("ctrl", "ctrl_reg"),
])
def test_an_instance_is_found_by_its_path(graph, path, label):
    assert [graph.nodes[nid]["label"] for nid in _find_node(graph, path)] == [label]


def test_a_single_name_may_stand_for_several_things(graph):
    """A declaration of that name comes first: `env` is a class, and an instance of it."""
    drivers = [_node(graph, "base_driver"), _node(graph, "rx_driver")]
    assert sorted(_find_node(graph, "driver")) == drivers
    assert _find_node(graph, "env")[0] == _node(graph, "env")
    # Both are listed, though they stand in one file. The names tell which one is meant.
    node, refusal = _resolve_single_node(graph, "driver")
    assert node is None and refusal and refusal.startswith("Ambiguous: instances of 2 definitions are called 'driver'.")
    assert all(f"  {graph.nodes[nid]['label']}  env_pkg.sv\n    id: {nid}" in refusal for nid in drivers)
    assert resolve_seed_outcome(graph, "driver") == (None, drivers)
    # But a word that is the name of no node remains a search, where it is not said to be a name.
    assert "NODE rx_driver" in _query_graph_text(graph.copy(), "driver")
    assert _query_graph_text(graph.copy(), "how is it reset", seeds=["driver"]) == refusal
    assert _query_graph_text(graph.copy(), "uvm_test_top.env.sub.tx.driver").startswith("Ambiguous: ")


def test_the_case_of_a_name_tells_a_register_from_a_module(tmp_path):
    (tmp_path / "design.sv").write_text("""\
module ctrl; endmodule
class blk__ctrl_reg extends uvm_reg; endclass
class blk extends uvm_reg_block;
  function void build(); CTRL = new("CTRL"); endfunction
  blk__ctrl_reg CTRL;
endclass
""", encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "design.sv"], cache_root=tmp_path, parallel=False), directed=True)
    for name, label in (("CTRL", "blk__ctrl_reg"), ("ctrl", "ctrl"), ("Ctrl", "ctrl")):
        assert _resolve_single_node(graph, name) == (_node(graph, label), None)
        assert resolve_seed_outcome(graph, name) == (_node(graph, label), [])


def test_two_registers_of_one_name(tmp_path):
    """`CTRL` is a `ctrl` in one block and a `tx_ctrl` in the other. That a class has the name, in
    another case, does not make it the one."""
    (tmp_path / "design.sv").write_text("""\
class ctrl extends uvm_reg; endclass
class tx_ctrl extends uvm_reg; endclass
class rx extends uvm_reg_block;
  ctrl CTRL;
  function void build(); CTRL = ctrl::type_id::create("CTRL"); endfunction
endclass
class tx extends uvm_reg_block;
  tx_ctrl CTRL;
  function void build(); CTRL = tx_ctrl::type_id::create("CTRL"); endfunction
endclass
""", encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "design.sv"], cache_root=tmp_path, parallel=False), directed=True)
    assert resolve_seed_outcome(graph, "CTRL") == (None, [_node(graph, "ctrl"), _node(graph, "tx_ctrl")])
    _node_id, refusal = _resolve_single_node(graph, "CTRL")
    assert refusal and "instances of 2 definitions are called 'CTRL'" in refusal
    assert "NODE ctrl" in _query_graph_text(graph.copy(), "CTRL")
    assert _resolve_single_node(graph, "rx.CTRL") == _resolve_single_node(graph, "ctrl") == (_node(graph, "ctrl"), None)


def test_a_single_name_that_the_code_puts_together(tmp_path):
    """`agent_%0d` makes `agent_0`. `m_%s` makes about anything, which is no reason to answer."""
    (tmp_path / "env.sv").write_text("""\
class port_agent extends uvm_agent; endclass
class host_agent extends uvm_agent; endclass
class env extends uvm_env;
  function void build_phase(uvm_phase phase);
    foreach (ports[i]) ports[i] = port_agent::type_id::create($sformatf("agent_%0d", i), this);
    foreach (hosts[s]) hosts[s] = host_agent::type_id::create({"m_", s}, this);
  endfunction
endclass
module ram; endmodule
module a; ram u_mem (); vendor_ram u_vendor (); endmodule
""", encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "env.sv"], cache_root=tmp_path, parallel=False), directed=True)
    assert _find_node(graph, "agent_0") == _find_node(graph, "env.agent_12") == [_node(graph, "port_agent")]
    assert _find_node(graph, "agent_x") == _find_node(graph, "m_size") == []
    assert _find_node(graph, "env.m_size") == [_node(graph, "host_agent")]


def test_a_placeholder_is_no_second_module_of_its_name(tmp_path):
    """Which of the two rams the cache has is not known. That does not make them three."""
    for name, text in {"a/ram.sv": "module ram; endmodule\n", "b/ram.sv": "module ram; endmodule\n",
                       "a/bank.sv": "module bank; ram u_mem (); endmodule\n",
                       "b/bank2.sv": "module bank2; ram u_mem (); endmodule\n",
                       "cache.sv": "module cache; ram u_mem (); vendor_ram u_far (); endmodule\n",
                       "far.sv": "module far; rom u_far (); endmodule\nmodule rom; endmodule\n"}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    graph = build_from_json(extract(sorted(tmp_path.rglob("*.sv")), cache_root=tmp_path, parallel=False), directed=True)
    assert {graph.nodes[nid].get("source_file") for nid in _instances_called(graph, "u_mem")} >= {
        "a/ram.sv", "b/ram.sv"}
    assert all(graph.nodes[nid].get("source_file") for nid in _instances_called(graph, "u_mem"))
    # Nobody scanned the one of the vendor, but it is not the rom.
    assert {graph.nodes[nid]["label"] for nid in _instances_called(graph, "u_far")} == {"rom", "vendor_ram"}


def test_a_component_whose_name_the_code_does_not_tell_may_have_any(graph):
    """Unless another one has it. The base class may have created it as well."""
    found = _find_node(graph, "uvm_test_top.env.sub.tx.driver")
    assert {graph.nodes[nid]["label"] for nid in found} == {"base_driver", "rx_driver"}


def test_the_top_of_a_testbench_is_a_test(graph):
    assert [graph.nodes[nid]["label"] for nid in _find_node(graph, "uvm_test_top")] == ["test"]


@pytest.mark.parametrize("path", [
    "tb.dut.u_ram",  # u_ram is in the fifo, not in the chip
    "tb.u_rx",
    "uvm_test_top.driver",
    "uvm_test_top.env.other_agent.driver",  # a component that the graph does not know
    "uvm_test_top.env.spare_tx.driver",  # neither: the name ends in _agent
    "soc_block.ctrl",
    "os.dut",  # one known name is a coincidence
    "nothing.at_all",
    "u_nothing",
])
def test_a_path_that_does_not_fit_finds_nothing(graph, path):
    assert _find_node(graph, path) == []


LIBRARY = """\
package uvm_pkg;
  virtual class uvm_component; endclass
  virtual class uvm_agent extends uvm_component; endclass
  virtual class uvm_test extends uvm_component; endclass
endpackage
"""

TESTS = """\
package tests_pkg;
  import uvm_pkg::*;
  class %(drv)s; endclass
  class any_test #(type BASE = uvm_component) extends BASE;
    drv part;
    function void build_phase(uvm_phase phase); part = drv::type_id::create("part", this); endfunction
  endclass
  class agent extends uvm_agent;
    drv part;
    function void build_phase(uvm_phase phase); part = drv::type_id::create("inner", this); endfunction
  endclass
  class far_test extends missing_test;
    drv part;
    function void build_phase(uvm_phase phase); part = drv::type_id::create("far", this); endfunction
  endclass
  class agent_as_test extends uvm_agent;
    drv part;
    function void build_phase(uvm_phase phase); part = drv::type_id::create("named", this); endfunction
  endclass
endpackage
module top; import uvm_pkg::*; initial run_test("agent_as_test"); endmodule
"""


@pytest.mark.parametrize("name, found", [
    ("part", True),  # derived from any component: may be a test
    ("inner", False),  # an agent is none ...
    ("named", True),  # ... unless run_test() says so
    ("far", True),  # derived from something that the graph lacks
])
def test_what_uvm_test_top_may_be(tmp_path, name, found):
    (tmp_path / "uvm_pkg.sv").write_text(LIBRARY, encoding="utf-8")
    (tmp_path / "tests.sv").write_text(TESTS % {"drv": "drv extends uvm_component"}, encoding="utf-8")
    files = [tmp_path / "uvm_pkg.sv", tmp_path / "tests.sv"]
    built = build_from_json(extract(files, cache_root=tmp_path, parallel=False), directed=True)
    assert [built.nodes[nid]["label"] for nid in _find_node(built, f"uvm_test_top.{name}")] == ["drv"] * found


LIB = """\
package lib_pkg;
  import uvm_pkg::*;
  class base_sb extends uvm_scoreboard; endclass
  class base_env #(type SB = base_sb) extends uvm_env;
    SB sb;
    function void build_phase(uvm_phase phase); sb = SB::type_id::create("sb", this); endfunction
  endclass
  class base_test #(type ENV = base_env) extends uvm_test;
    ENV env;
    function void build_phase(uvm_phase phase); env = ENV::type_id::create("env", this); endfunction
  endclass
endpackage
"""

IP = """\
package ip_pkg;
  import uvm_pkg::*;
  import lib_pkg::*;
  class ip_sb extends base_sb; endclass
  class ip_env extends base_env #(.SB(ip_sb)); endclass
  class ip_test extends base_test #(.ENV(ip_env)); endclass
  class smoke_test extends ip_test; typedef int count_t; endclass
endpackage
"""


def test_classes_that_derive_from_each_other(tmp_path):
    """Not legal, but a scan may hold it."""
    (tmp_path / "a.sv").write_text("class a_test extends b_test; endclass\nclass b_test extends a_test; endclass\n"
                                   "module tb; bus u_bus (); endmodule\n", encoding="utf-8")
    built = build_from_json(extract([tmp_path / "a.sv"], cache_root=tmp_path, parallel=False), directed=True)
    assert _find_node(built, "uvm_test_top.env") == _find_node(built, "a_test.u_bus") == []


@pytest.mark.parametrize("sources, tests, found", [
    ([LIB, IP], {"ip_test", "smoke_test"}, {"ip_sb"}),
    # One that runs what the base class has by default.
    ([LIB, IP, "package p; import lib_pkg::*; class plain_test extends base_test; endclass endpackage\n"],
     {"ip_test", "smoke_test", "plain_test"}, {"ip_sb", "base_sb"}),
    # Without the tests, the base class is all there is to go by.
    ([LIB], {"base_test"}, {"base_sb"}),
])
def test_a_class_with_parameters_is_the_base_of_a_test(tmp_path, sources, tests, found):
    """run_test() creates a test by its name, and `base_test #(my_env)` has none."""
    files = [tmp_path / f"f{n}.sv" for n in range(len(sources))]
    for file, source in zip(files, sources):
        file.write_text(source, encoding="utf-8")
    built = build_from_json(extract(files, cache_root=tmp_path, parallel=False), directed=True)

    def labels(path: str) -> list[str]:
        return sorted(built.nodes[nid]["label"] for nid in _find_node(built, path))

    assert labels("uvm_test_top") == sorted(tests)
    assert labels("uvm_test_top.env.sb") == sorted(found)


def test_answers_name_the_instances(graph):
    """And where each of them is, since the edge has the line of one."""
    names = " as u_rx (L9), u_tx (L11), u_lane (L12)"
    assert any(line.endswith(names) for line in _neighbor_lines(graph, _node(graph, "chip")))
    assert names in _query_graph_text(graph.copy(), "which chip has the fifo")


@pytest.mark.parametrize("node, shown", [
    ({"file_type": "code", "metadata": {"kind": "module"}}, "code (module)"),
    ({"file_type": "code", "metadata": {"kind": "code"}}, "code"),  # of a shell script
    ({"file_type": "document"}, "document"),
])
def test_the_type_of_a_node_says_what_it_declares(node, shown):
    assert _type_and_kind(node) == shown


def test_the_places_of_an_instance(tmp_path):
    """One name in both branches of an `ifdef`, and others by `bind`, each in a file of its own."""
    files = {"fifo.sv": "module ram; endmodule\nmodule fifo;\n`ifdef SMALL\n  ram u_ram ();\n`else\n  ram u_ram ();\n"
                        "`endif\n  ram u_buf ();\nendmodule\n",
             "chip.sv": "module checks; endmodule\nmodule chip; checks u_own (); endmodule\n",
             "a.sv": "\nbind chip checks u_a ();\n", "b.sv": "bind chip checks u_b ();\n"}
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    graph = build_from_json(extract([tmp_path / name for name in files], cache_root=tmp_path, parallel=False), directed=True)

    def places(holder: str, held: str) -> str:
        line = next(line for line in _neighbor_lines(graph, _node(graph, holder)) if f"--> {held} " in line)
        return line.partition(" as ")[2]

    assert places("fifo", "ram") == "u_ram (L4,L6), u_buf (L8)"
    # The edge has the place of one of the three, and says `bind` of that one alone.
    at_a = "u_a (L2), u_b (b.sv:L1), u_own (chip.sv:L2), at least one by bind"
    at_b = "u_b (L1), u_a (a.sv:L2), u_own (chip.sv:L2), at least one by bind"
    at_own = "u_own (L2), u_a (a.sv:L2), u_b (b.sv:L1)"
    assert places("chip", "checks") in {at_a, at_b, at_own}
