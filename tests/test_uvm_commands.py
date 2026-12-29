"""What the commands answer about a UVM testbench.

Its classes are tied together by the library: that calls the phases of a component
and the body of a sequence, and it hands the interfaces around. An answer that ends
at ``build_phase()``, or in the library, leads nowhere.
"""
from __future__ import annotations

import io
import shutil

import pytest

import graphify.__main__ as mainmod
from graphify.affected import format_affected, load_graph
from graphify.build import build_from_json
from graphify.export import to_json
from graphify.extract import extract
from graphify.serve import _find_node, _query_graph_text
from graphify.terse import EXIT_AMBIGUOUS, EXIT_OK, _sv_uses, dispatch_terse

needs_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")

FILES = {
    # As much of the library as the design uses.
    "uvm/uvm_pkg.sv": """\
package uvm_pkg;
  class uvm_component;
    virtual task run_phase(uvm_phase phase); endtask
  endclass
  class uvm_run_phase;
    task exec_task(uvm_component comp); comp.run_phase(this); endtask
  endclass
  class uvm_test extends uvm_component; endclass
  class uvm_env extends uvm_component; endclass
  class uvm_agent extends uvm_component; endclass
  class uvm_driver #(type REQ = int) extends uvm_component; endclass
  class uvm_sequence_base;
    virtual task body(); endtask
    task start(); body(); endtask
  endclass
  class uvm_sequence #(type REQ = int) extends uvm_sequence_base; endclass
endpackage
""",
    "dv/env_pkg.sv": """\
package env_pkg;
  import uvm_pkg::*;
  class drv extends uvm_driver;
    virtual bus_if vif;
    virtual clk_if clk;
    function void build_phase(uvm_phase phase);
      uvm_config_db#(virtual bus_if)::get(this, "", "vif", vif);
      uvm_config_db#(virtual clk_if)::get(this, "", "clk[0]", clk);
    endfunction
    task run_phase(uvm_phase phase); drive(); endtask
    virtual task drive(); endtask
  endclass
  class fast_drv extends drv;
    virtual task drive(); step(); endtask
    function void step(); endfunction
  endclass
  class agt extends uvm_agent;
    drv m_drv;
    function void build_phase(uvm_phase phase); m_drv = drv::type_id::create("m_drv", this); endfunction
  endclass
  class base_env extends uvm_env;
    agt m_agt, m_side;
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    function void build_phase(uvm_phase phase);
      m_agt = agt::type_id::create("m_agt", this);
      m_side = agt::type_id::create("m_side", this);
    endfunction
  endclass
  class slow_agt extends agt; endclass
  class env extends base_env;
    slow_agt m_slow;
    function new(string name, uvm_component parent); super.new(name, parent); endfunction
    function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      m_slow = slow_agt::type_id::create("m_side", this);
    endfunction
  endclass
  class test extends uvm_test;
    env m_env;
    function void build_phase(uvm_phase phase); m_env = env::type_id::create("m_env", this); endfunction
  endclass
  class fast_test extends test;
    function void build_phase(uvm_phase phase);
      drv::type_id::set_type_override(fast_drv::get_type());
      super.build_phase(phase);
    endfunction
  endclass
  class seq extends uvm_sequence;
    ral_block ral;
    task body(); ral.ctrl.write(status, 1); ral.ctrl.read(status, value); endtask
  endclass
  class listed_seq extends uvm_sequence;
    function new(string name = "listed_seq"); super.new(name); endfunction
  endclass
  // The base classes with the build_phase() come from elsewhere.
  class env_cfg extends uvm_object; endclass
  class env_cov extends uvm_component; endclass
  class vip_user extends vip_env #(.CFG(env_cfg)); endclass
  typedef vip_env #(.COV(env_cov)) cov_env;
  class vip_smoke extends vip_base_test #(.ENV(cov_env));
    vip_user m_user;
    function void build_phase(uvm_phase phase); m_user = vip_user::type_id::create("m_user", this); endfunction
  endclass
endpackage
""",
    "dv/ral_pkg.sv": """\
class ctrl_reg extends uvm_reg; endclass
class ral_block extends uvm_reg_block;
  ctrl_reg ctrl;
endclass
""",
    "dv/tb.sv": """\
module tb;
  bus_if bus ();
  chip dut ();
  initial begin
    uvm_config_db#(virtual bus_if)::set(null, "*", "vif", bus);
    uvm_config_db#(int)::set(null, "*", "vif", 1);
  end
endmodule
""",
    "rtl/chip.sv": "module chip; core u_core (); endmodule\nmodule core; alu u_alu (); endmodule\n",
    "rtl/alu.sv": "module alu; endmodule\n",
}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("design")
    for name, text in FILES.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    graph = build_from_json(extract([root / name for name in FILES], cache_root=root, parallel=False), directed=True)
    (root / "graphify-out").mkdir(exist_ok=True)
    to_json(graph, {}, str(root / "graphify-out" / "graph.json"))
    return root


def _ask(project, *command: str, code: int = EXIT_OK) -> list[str]:
    out = io.StringIO()
    graph = str(project / "graphify-out" / "graph.json")
    assert dispatch_terse(command[0], [*command[1:], "--graph", graph], out=out, err=out) == code, out.getvalue()
    return [line for line in out.getvalue().splitlines() if not line.startswith("rg agrees")]


def _design(root, text: str, files: "dict[str, str] | None" = None):
    """The graph of a design in one file, or a few, and a function that finds a line of the first."""
    for name, source in (files := {"dv.sv": text, **(files or {})}).items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(source, encoding="utf-8")
    graph = build_from_json(
        extract([root / name for name in files], root=root, cache_root=root, parallel=False), directed=True)
    (root / "graphify-out").mkdir(exist_ok=True)
    to_json(graph, {}, str(root / "graphify-out" / "graph.json"))
    return lambda part: f"dv.sv:{text[:text.index(part)].count(chr(10)) + 1}"


def _line(text: str, name: str = "dv/env_pkg.sv") -> str:
    """Where a file of the design has this text."""
    return f"{name}:{FILES[name][:FILES[name].index(text)].count(chr(10)) + 1}"


BUILDS = {cls: _line(f"= {cls}::type_id") for cls in ("drv", "agt", "slow_agt", "env")}
SIDE = _line('agt::type_id::create("m_side"')


def test_what_leads_to_a_component_is_who_creates_it(project):
    """UVM calls ``build_phase()`` and ``run_phase()``. The way up is the hierarchy:
    from the driver over agent and environment to the test. A class derived from one
    of them, and created in its place, is on the way as well."""
    above_agt = [
        f"  {BUILDS['agt']}  base_env.build_phase()  as m_agt",
        f"    {BUILDS['env']}  test.build_phase()  as m_env  (creates env)",
        f"  {SIDE}  base_env.build_phase()  as m_side",
        f"  {BUILDS['slow_agt']}  env.build_phase()  as m_side  (creates slow_agt)",
        f"    {BUILDS['env']}  test.build_phase()  as m_env",
    ]
    override = _line("set_type_override")
    assert _ask(project, "callers", "drv", "--depth", "9") == [
        f"{BUILDS['drv']}  agt.build_phase()  as m_drv", *above_agt,
        f"{override}  fast_test.build_phase()  (overrides it with fast_drv)"]
    drive = _line("drive(); endtask")
    assert _ask(project, "callers", "fast_drv.step", "--depth", "9")[:3] == [
        f"{_line('step(); endtask')}  fast_drv.drive()",
        f"  {drive}  drv.run_phase()  (as drv.drive())",
        f"    {BUILDS['drv']}  agt.build_phase()  as m_drv"]


def test_the_library_calls_for_everybody(project):
    """No list of what is in the library, but a word on where to go on."""
    assert _ask(project, "callers", "drv.run_phase", "--depth", "9") == [
        "note: UVM calls it, a phase of a component; `callers drv` shows who creates that"]
    assert _ask(project, "callers", "seq.body", "--depth", "9") == [
        "note: UVM calls it too, as uvm_sequence_base.body()"]
    graph = load_graph(project / "graphify-out" / "graph.json")
    assert "exec_task" not in format_affected(graph, "drv.run_phase")
    # Asked for the library itself, it is listed.
    assert _ask(project, "callers", "uvm_sequence_base.body") == [
        f"{_line('task start()', 'uvm/uvm_pkg.sv')}  uvm_sequence_base.start()"]
    assert "- uvm_run_phase.exec_task() [calls]" in format_affected(graph, "uvm_component.run_phase")


@pytest.mark.parametrize("command", [
    ("callers", "drv", "--depth", "9"), ("callers", "env.build_phase"), ("callers", "seq.body"), ("tests", "drv"),
])
def test_the_answers_do_not_need_the_sources(project, tmp_path, command):
    """The graph may be somewhere else. Without the line, `super.build_phase()` looked
    like a call of every ``build_phase()``."""
    (tmp_path / "graphify-out").mkdir()
    shutil.copy(project / "graphify-out" / "graph.json", tmp_path / "graphify-out")
    assert _ask(tmp_path, *command) == _ask(project, *command)


def test_who_reads_and_writes_a_configuration_entry(project):
    assert _ask(project, "callers", "vif", code=EXIT_AMBIGUOUS)[1:] == [
        "  config_db vif (int)", "  config_db vif (virtual bus_if)"]
    rows = [f"{_line('uvm_config_db#(virtual bus_if)')}  drv.build_phase()  (reads)",
            f"{_line('uvm_config_db#(virtual bus_if)', 'dv/tb.sv')}  tb  (writes)"]
    note = "note: no rg cross-check; a macro that calls set() or get() is not in the graph"
    assert _ask(project, "callers", "config_db vif (virtual bus_if)") == [*rows, note]
    # The brackets and the colon are part of the name.
    assert len(_ask(project, "callers", "clk[0]")) == len(_ask(project, "callers", "config_db clk[0]")) == 2


REGISTER_TESTS = """\
class ctrl_reg extends uvm_reg; uvm_reg_field en; endclass
class mode_reg extends uvm_reg; endclass
class ral_block extends uvm_reg_block;
  ctrl_reg ctrl; mode_reg mode;
  function void build();
    ctrl = ctrl_reg::type_id::create("ctrl"); mode = mode_reg::type_id::create("mode");
    default_map.add_reg(this.ctrl, 0); uvm_callbacks#(uvm_reg)::add(sub.ctrl, cb);
  endfunction
endclass
class env extends uvm_env;
  ral_block ral;
  function void build_phase(uvm_phase phase); ral = ral_block::type_id::create("ral"); endfunction
endclass
class base_test extends uvm_test;
  env m_env;
  function void build_phase(uvm_phase phase);
    m_env = env::type_id::create("m_env", this);
    uvm_config_db#(int)::set(this, "*", "count", 5);
  endfunction
endclass
class other_test extends base_test;
  function void build_phase(uvm_phase phase); env::type_id::set_type_override(choice()); endfunction
endclass
class ctrl_seq extends uvm_sequence;
  ral_block ral;
  int count;
  task body();
    uvm_config_db#(int)::get(null, "", "count", count);
    ral.ctrl.en.set(1);
    csr_update(ral.ctrl);
  endtask
endclass
class ctrl_test extends base_test;
  ctrl_seq seq;
  task run_phase(uvm_phase phase); seq.start(m_env.sqr); endtask
endclass
"""


def test_the_tests_of_a_register_make_use_of_it(tmp_path):
    """Each of them has all registers, since its environment has the model."""
    (tmp_path / "dv").mkdir()
    (tmp_path / "dv" / "all.sv").write_text(REGISTER_TESTS, encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "dv" / "all.sv"], cache_root=tmp_path, parallel=False), directed=True)
    (tmp_path / "graphify-out").mkdir(exist_ok=True)
    to_json(graph, {}, str(tmp_path / "graphify-out" / "graph.json"))

    def line(text: str) -> str:
        return f"dv/all.sv:{REGISTER_TESTS[:REGISTER_TESTS.index(text)].count(chr(10)) + 1}"

    uses = [f"{line('ral.ctrl.en.set')}  ctrl_seq.body()  (writes)",
            f"{line('csr_update')}  ctrl_seq.body()  (hands it to csr_update)"]
    starts = f"{line('seq.start')}  ctrl_test.run_phase()  (by way of ctrl_seq)"
    note = "note: a test that goes through the whole register model, as with uvm_reg_bit_bash_seq, is not listed"
    assert _ask(tmp_path, "callers", "ctrl_reg") == [f"{line('ctrl = ctrl_reg')}  ral_block.build()  as ctrl", *uses]
    assert _ask(tmp_path, "tests", "ctrl_reg") == [*uses, starts, note]
    assert _ask(tmp_path, "tests", "mode_reg") == ["no tests found exercising mode_reg", note]
    assert _ask(tmp_path, "tests", "ral_block") == [
        f"{line('ral = ral_block')}  env.build_phase()", f"{line('m_env = env')}  base_test.build_phase()  (by way of env)"]
    # So it is with an entry of the configuration database.
    assert _ask(tmp_path, "tests", "config_db count (int)") == [
        f"{line('::set')}  base_test.build_phase()  (writes)", f"{line('::get')}  ctrl_seq.body()  (reads)", starts]
    # And the other way round: what does this register block, this sequence or this test have to do with it?
    created = line("ctrl = ctrl_reg")
    assert _ask(tmp_path, "callees", "ral_block") == [
        f"{created}  ctrl_reg  as ctrl", f"{created}  mode_reg  as mode"]
    assert _ask(tmp_path, "tests", "ral_block.ctrl") == [
        "note: ral_block.ctrl is an instance of ctrl_reg", *_ask(tmp_path, "tests", "ctrl_reg")]
    note = "note: ctrl is an instance of ctrl_reg"
    assert _ask(tmp_path, "callers", "ctrl") == [note, *_ask(tmp_path, "callers", "ctrl_reg")]
    assert _ask(tmp_path, "callees", "ctrl_seq") == [
        f"{line('::get')}  config_db count (int)  (read)  (in body())",
        f"{line('ral.ctrl.en.set')}  ctrl_reg  (written)  (in body())",
        f"{line('csr_update')}  ctrl_reg  (handed to csr_update)  (in body())"]
    assert _ask(tmp_path, "callees", "other_test") == [
        f"{line('m_env = env')}  env  as m_env  (by base_test)",
        f"{line('::set_type')}  env  (overridden)  (in build_phase())"]
    assert _ask(tmp_path, "callees", "ctrl_test")[1:] == [f"{line('seq.start')}  ctrl_seq.body()  (in run_phase())"]
    assert [row.split("  ")[1] for row in _ask(tmp_path, "chain", "ctrl_test", "ctrl_reg")] == [
        "ctrl_test -> ctrl_test.run_phase()", "ctrl_test.run_phase() -> ctrl_seq.body()", "ctrl_seq.body() -> ctrl_reg"]
    assert [row.split("  ")[1] for row in _ask(tmp_path, "chain", "ctrl_seq", "ctrl_reg")] == [
        "ctrl_seq -> ctrl_seq.body()", "ctrl_seq.body() -> ctrl_reg"]
    # A test has every register of the model, and that is no way to one.
    assert _ask(tmp_path, "chain", "ctrl_test", "mode_reg") == ["no call path from 'ctrl_test' to 'mode_reg'"]
    assert [row.split("  ")[1] for row in _ask(tmp_path, "chain", "ral_block", "mode_reg")] == ["ral_block -> mode_reg"]


REGISTER_HELPERS = """\
class ctrl_reg extends uvm_reg;
  uvm_reg_field en;
  task pulse(); en.set(1); update(status); endtask
endclass
class mode_reg extends uvm_reg; endclass
class rx_reg extends uvm_reg_fifo; endclass
class watch extends uvm_reg_cbs; function void post_write(); note(); endfunction endclass
class ral_block extends uvm_reg_block;
  ctrl_reg ctrl; mode_reg mode; rx_reg rx; watch cb;
  function void build();
    ctrl = ctrl_reg::type_id::create("ctrl"); mode = mode_reg::type_id::create("mode"); rx = rx_reg::type_id::create("rx");
    cb = new(); uvm_reg_field_cb::add(ctrl.en, cb); uvm_reg_field_cb::add(this.ctrl.en, cb);
  endfunction
  task clear(); mode.write(status, 0); endtask
endclass
class env extends uvm_env;
  ral_block ral;
  function void build_phase(uvm_phase phase); ral = ral_block::type_id::create("ral"); endfunction
endclass
class base_test extends uvm_test;
  env m_env;
  function void build_phase(uvm_phase phase); m_env = env::type_id::create("m_env", this); endfunction
endclass
class base_seq extends uvm_sequence;
  ral_block ral;
  task init(); csr_wr(ral.mode, 1); endtask
endclass
class init_seq extends base_seq; task body(); init(); endtask endclass
class late_seq extends init_seq; endclass
class idle_seq extends base_seq; task body(); idle(); endtask endclass
class pulse_seq extends base_seq; task body(); ral.ctrl.pulse(); endtask endclass
class init_test extends base_test; late_seq seq; task run_phase(uvm_phase phase); seq.start(sqr); endtask endclass
class idle_test extends base_test; idle_seq seq; task run_phase(uvm_phase phase); seq.start(sqr); endtask endclass
class pulse_test extends base_test; pulse_seq seq; task run_phase(uvm_phase phase); seq.start(sqr); endtask endclass
class clear_test extends base_test; task run_phase(uvm_phase phase); m_env.ral.clear(); endtask endclass
class rx_test extends base_test;
  task run_phase(uvm_phase phase); if (m_env.ral.rx.get()) csr_rd(m_env.ral.rx, data); endtask
endclass
"""


def test_the_tests_that_get_to_a_register_by_a_helper(tmp_path):
    """The access may be in a method of the register or of its block, or in one of a base
    class. Then only those who call it count, and not every test with such an object."""
    line = _design(tmp_path, REGISTER_HELPERS)
    note = "note: a test that goes through the whole register model, as with uvm_reg_bit_bash_seq, is not listed"
    assert _ask(tmp_path, "tests", "mode_reg") == [
        f"{line('class init_test')}  init_test.run_phase()  (by way of init_seq)",
        f"{line('class clear_test')}  clear_test.run_phase()  (by way of ral_block.clear())", note]
    # Nobody but the model itself has to do with the callback.
    assert _ask(tmp_path, "tests", "ctrl_reg") == [
        f"{line('class pulse_test')}  pulse_test.run_phase()  (by way of pulse_seq)", note]
    # Both uses in one line, and a register is what derives from any of the library's.
    assert _ask(tmp_path, "tests", "rx_reg") == [
        f"{line('m_env.ral.rx.get()')}  rx_test.run_phase()  (reads)  (hands it to csr_rd)", note]
    assert _ask(tmp_path, "callees", "rx_test")[1:] == [
        f"{line('m_env.ral.rx.get()')}  rx_reg  (read)  (handed to csr_rd)  (in run_phase())"]


def test_the_way_to_a_register_by_what_a_sequence_inherits(tmp_path):
    _design(tmp_path, REGISTER_HELPERS)
    assert [row.split("  ")[1] for row in _ask(tmp_path, "chain", "late_seq", "mode_reg")] == [
        "late_seq -> init_seq.body()", "init_seq.body() -> base_seq.init()", "base_seq.init() -> mode_reg"]
    assert _ask(tmp_path, "chain", "idle_seq", "mode_reg") == ["no call path from 'idle_seq' to 'mode_reg'"]
    # A sequence without a body() of its own is not without any.
    assert _ask(tmp_path, "callees", "late_seq") == [
        "no callees recorded for late_seq", "note: late_seq inherits body() from init_seq"]


def test_the_tests_with_a_register_block_that_is_a_type_argument(tmp_path):
    """A sequence that hands the block on takes nothing away from the test that has it."""
    line = _design(tmp_path, """\
class ctrl_reg extends uvm_reg; endclass
class ral_block extends uvm_reg_block; ctrl_reg ctrl; endclass
class cfg extends base_cfg #(.RAL_T(ral_block)); endclass
class smoke_test extends base_test #(.CFG_T(cfg)); endclass
class smoke_seq extends uvm_sequence; cfg m_cfg; task body(); init_all(m_cfg.ral); endtask endclass
""")
    assert _ask(tmp_path, "tests", "ral_block") == [f"{line('class smoke_test')}  smoke_test  (by way of cfg)"]


def test_two_overrides_in_one_line(tmp_path):
    """There is no telling which class takes the place of which."""
    line = _design(tmp_path, """\
class drv extends uvm_driver; endclass
class mon extends uvm_monitor; endclass
class fast_drv extends drv; endclass
class fast_mon extends mon; endclass
class one_test extends uvm_test;
  function void build_phase(uvm_phase phase); set_type_override_by_type(drv::get_type(), fast_drv::get_type()); endfunction
endclass
class two_test extends uvm_test;
  function void build_phase(uvm_phase phase);
    drv::type_id::set_type_override(fast_drv::get_type()); mon::type_id::set_type_override(fast_mon::get_type());
  endfunction
endclass
""")
    assert _ask(tmp_path, "callers", "drv") == [
        f"{line('set_type_override_by_type')}  one_test.build_phase()  (overrides it with fast_drv)",
        f"{line('drv::type_id')}  two_test.build_phase()  (overrides)"]


def test_the_way_through_a_method_that_others_replace(tmp_path):
    """A test runs its own ``stimulus()`` or the one that it inherits, and not that of
    another test. Of the object in a field nobody knows more than its base class."""
    _design(tmp_path, """\
class part extends uvm_component; virtual task visit(); endtask endclass
class base_test extends uvm_test;
  part next;
  task run_phase(uvm_phase phase); this.stimulus(); endtask
  virtual task stimulus(); endtask
  virtual task visit(); endtask
  function void go(); next.visit(); endfunction
endclass
class one_test extends base_test; virtual task stimulus(); one(); endtask function void one(); endfunction endclass
class two_test extends base_test; virtual task stimulus(); two(); endtask function void two(); endfunction endclass
class late_test extends one_test; endclass
class last_part extends part;
  part next;
  virtual task visit(); hit(); endtask
  function void hit(); endfunction
  function void go(); next.visit(); endfunction
  function void stay(); visit(); endfunction
endclass
class other_part extends part; virtual task visit(); miss(); endtask function void miss(); endfunction endclass
""")

    def way(start: str, goal: str) -> list[str]:
        return [row.split("  ")[1] if " -> " in row else row for row in _ask(tmp_path, "chain", start, goal)]

    assert way("late_test", "one_test.one") == [
        "late_test -> base_test.run_phase()", "base_test.run_phase() -> one_test.stimulus()",
        "one_test.stimulus() -> one_test.one()"]
    assert way("late_test", "two_test.two") == ["no call path from 'late_test' to 'two_test.two'"]
    assert way("base_test", "two_test.two")[-1] == "two_test.stimulus() -> two_test.two()"  # some of the objects do
    assert way("base_test.go", "last_part.hit")[-1] == "last_part.visit() -> last_part.hit()"
    assert way("last_part.go", "other_part.miss")[-1] == "other_part.visit() -> other_part.miss()"
    assert way("last_part.stay", "other_part.miss") == ["no call path from 'last_part.stay' to 'other_part.miss'"]


SEQUENCES = """\
class base_seq extends uvm_sequence;
  virtual task body(); endtask
  virtual task clean(); endtask
  task stop(); clean(); endtask
endclass
class drop_seq extends base_seq;
  task again(); clean(); endtask
endclass
class burst_seq extends base_seq;
  virtual task body(); endtask
  virtual task clean(); endtask
endclass
class long_seq extends burst_seq; endclass
class vseq #(type SEQ = drop_seq) extends base_seq;
  base_seq any; drop_seq drop; burst_seq burst; long_seq longer; SEQ chosen;
  task on_any(); any.clean(); endtask
  task on_drop(); drop.clean(); endtask
  task on_burst(); burst.clean(); endtask
  task on_longer(); longer.clean(); endtask
  task on_chosen(); chosen.clean(); endtask
  task on_two(); drop.clean(); any.clean(); endtask
  task on_lines();
    drop.clean();
    any.clean();  // at last
  endtask
  task start_any(); any.start(null); endtask
  task start_drop(); drop.start(null); endtask
  task start_burst(); burst.start(null); endtask
  task do_any(); `uvm_do(any) endtask
  task do_drop(); `uvm_do(drop) endtask
endclass
"""


def test_a_call_on_an_object_of_another_class(tmp_path):
    """Sequences share a base class, whose ``clean()`` a call names. Which one it runs
    depends on the object, and a ``drop_seq`` never runs that of a ``burst_seq``."""
    line = _design(tmp_path, SEQUENCES)
    last = line("any.clean();  // at last")
    assert _ask(tmp_path, "callers", "burst_seq.clean") == [
        f"{line('burst.clean()')}  vseq.on_burst()", f"{line('longer.clean()')}  vseq.on_longer()",
        *(f"{line(part)}  {caller}()  (as base_seq.clean())" for part, caller in [
            ("task stop()", "base_seq.stop"), ("any.clean()", "vseq.on_any"), ("chosen.clean()", "vseq.on_chosen"),
            ("task on_two", "vseq.on_two"), ("any.clean();  // at last", "vseq.on_lines")]),
        "note: 3 more call(s) of base_seq.clean() are on objects of other classes (drop_seq); "
        "`callers base_seq.clean` has them"]
    assert {"drop_seq.again()", "vseq.on_drop()"} < {
        row.split("  ")[1] for row in _ask(tmp_path, "callers", "base_seq.clean")}
    assert _ask(tmp_path, "chain", "vseq.on_lines", "burst_seq.clean") == [
        f"{last}  vseq.on_lines() -> burst_seq.clean()  (as base_seq.clean())  any.clean();  // at last"]
    for start in ("vseq.on_drop", "drop_seq.again"):
        assert _ask(tmp_path, "chain", start, "burst_seq.clean") == [
            f"no call path from '{start}' to 'burst_seq.clean'"]
    graph = load_graph(tmp_path / "graphify-out" / "graph.json")
    hits = format_affected(graph, "burst_seq.clean", depth=1).splitlines()
    assert {(hit.split()[1], hit.split()[-1]) for hit in hits if hit.startswith("- ")} == {
        (f"{caller}()", line(part).replace(":", ":L")) for caller, part in [
            ("base_seq.stop", "task stop()"), ("vseq.on_any", "any.clean()"), ("vseq.on_burst", "burst.clean()"),
            ("vseq.on_longer", "longer.clean()"), ("vseq.on_chosen", "chosen.clean()"), ("vseq.on_two", "task on_two"),
            ("vseq.on_lines", "any.clean();  // at last")]}


def test_a_call_that_is_certain_goes_before_one_that_is_not(tmp_path):
    line = _design(tmp_path, SEQUENCES + """\
class user extends uvm_component;
  base_seq any; burst_seq burst;
  task run_phase(uvm_phase phase); go(); endtask
  task go();
    any.clean();  // perhaps
    burst.clean();  // for sure
  endtask
endclass
""")
    sure = f"{line('burst.clean();  // for sure')}  user.go() -> burst_seq.clean()  burst.clean();  // for sure"
    for start in ("user", "user.go"):
        assert _ask(tmp_path, "chain", start, "burst_seq.clean")[-1] == sure


def test_a_class_that_may_derive_from_any_other(tmp_path):
    """`retry #(drop_seq)` is a ``drop_seq``. The graph has only the default of ``T``."""
    line = _design(tmp_path, SEQUENCES + """\
class retry #(type T = base_seq) extends T; virtual task clean(); endtask endclass
class slow_drop extends retry #(drop_seq); virtual task clean(); endtask endclass
""")
    for cls in ("retry", "slow_drop"):
        assert f"{line('drop.clean()')}  vseq.on_drop()  (as base_seq.clean())" in _ask(
            tmp_path, "callers", f"{cls}.clean")
        assert _ask(tmp_path, "chain", "vseq.on_drop", f"{cls}.clean") == [
            f"{line('drop.clean()')}  vseq.on_drop() -> {cls}.clean()  (as base_seq.clean())  "
            "task on_drop(); drop.clean(); endtask"]
        graph = load_graph(tmp_path / "graphify-out" / "graph.json")
        assert "- vseq.on_drop() [calls" in format_affected(graph, f"{cls}.clean", depth=1)


def test_a_sequence_started_by_a_handle_of_another_class(tmp_path):
    _design(tmp_path, SEQUENCES)
    *rows, note = _ask(tmp_path, "callers", "burst_seq.body")
    assert [row.split("  ", 1)[1] for row in rows] == [
        "vseq.start_burst()", "vseq.start_any()  (as base_seq.body())", "vseq.do_any()  (as base_seq.body())"]
    assert note.startswith("note: 2 more call(s) of base_seq.body() ")


def test_a_caller_in_a_file_that_the_base_class_includes(tmp_path):
    _design(tmp_path, """\
class base_vseq;
  `include "vseq__errors.svh"
endclass
class uart_vseq extends base_vseq; virtual task check(); endtask endclass
""", {"vseq__errors.svh": "virtual task run_errors(); check(); endtask\nvirtual task check(); endtask\n"})
    assert _ask(tmp_path, "callers", "uart_vseq.check") == [
        "vseq__errors.svh:1  base_vseq.run_errors()  (as base_vseq.check())"]
    assert _ask(tmp_path, "chain", "base_vseq.run_errors", "uart_vseq.check") == [
        "vseq__errors.svh:1  base_vseq.run_errors() -> uart_vseq.check()  (as base_vseq.check())  "
        "virtual task run_errors(); check(); endtask"]


@pytest.mark.parametrize("statement, receiver", [
    ("d.run();", "leaf"), ("run();", "top"), ("this.run();", "top"), ("super.run();", "mid"),
    ("m.run();", "mid"), ("ds[0].run();", "leaf"), ("m.next.run();", "leaf"),
    ("b.run();", None),  # base has it
    ("o.run();", None), ("d.run(); m.run();", None), ("d.run(); d.run();", "leaf"),
    ("t.run();", None), ("x.run();", None),  # only the default of a type parameter is known
    ("fork d.run(); join", "leaf"), ("d.start(null);", "leaf"), ("`uvm_do(d)", "leaf"),
    ("`uvm_do_with(m, {1;})", "mid"), ("d.start(null); b.start(null);", None),
    ("d = leaf::type_id::create(\"d\"); d.start(null);", "leaf"),
])
def test_a_call_says_what_class_the_object_has(tmp_path, statement, receiver):
    """Only where that class has the method from a base class: another one tells nothing."""
    text = f"""\
class base extends uvm_sequence; task run(); endtask task body(); endtask endclass
class mid extends base; leaf next; endclass
class leaf extends mid; endclass
class own extends base; task run(); endtask endclass
class retry #(type T = mid) extends T; endclass
class top #(type T = leaf) extends mid;
  base b; mid m; leaf d; leaf ds[$]; own o; T t; retry #(leaf) x;
  task go(); {statement} endtask
endclass
"""
    (tmp_path / "p.sv").write_text(text, encoding="utf-8")
    result = extract([tmp_path / "p.sv"], root=tmp_path, cache_root=tmp_path, parallel=False)
    methods = {e["target"] for e in result["edges"] if e["relation"] == "method"}
    notes = [e.get("receiver") for e in result["edges"] if e["relation"] == "calls" and e["target"] in methods]
    assert notes == [receiver]


SIBLINGS = """\
class base;
  static function base get(); endfunction
  virtual function bit run(); endfunction
endclass
class other extends base; virtual function bit run(); endfunction endclass
"""


@pytest.mark.parametrize("design", [
    """\
`ifdef FAST
class leaf extends base; int fast; endclass
`else
class leaf extends other; int slow; endclass
`endif
class user; leaf x; task go(); void'(x.run()); /* here */ endtask endclass
""", """\
class leaf extends base; endclass
class pair; rand bit a; base x; endclass
class user;  // `x` is the one in the pair
  leaf x; pair p;
  task go(); void'(p.randomize() with { a == x.run(); }); /* here */ endtask
endclass
""", """\
class leaf extends base; endclass
class pair; rand bit a; base x; endclass
`define RANDOMIZE_WITH(VAR, CONSTRAINT) if (!VAR.randomize() with {CONSTRAINT}) $fatal(1, "none");
class user;
  leaf x; pair p;
  task go(); `RANDOMIZE_WITH(p, a == x.run();) /* here */ endtask
endclass
""", """\
class leaf extends base; endclass
class user; task go(); void'(leaf::get().run()); /* here */ endtask endclass
""", """\
class leaf extends base; endclass
class user #(type T = leaf); T x; task go(); user::T y = x; void'(y.run()); /* here */ endtask endclass
"""], ids=["a base for each variant", "a name in the constraints", "one in those of a macro",
           "an object from the base class", "a type parameter of the class"])
def test_a_caller_stays_where_the_class_is_not_certain(tmp_path, design):
    line = _design(tmp_path, SIBLINGS + design)
    assert _ask(tmp_path, "callers", "other.run") == [f"{line('/* here */')}  user.go()  (as base.run())"]
    assert "no call path" not in _ask(tmp_path, "chain", "user.go", "other.run")[0]


def test_a_caller_stays_where_a_name_has_two_meanings(tmp_path):
    """Two packages include the class that uses the name."""
    _design(tmp_path, f"""\
package lib;
{SIBLINGS}
class leaf extends base; endclass
class box #(type T = int); T held; endclass
endpackage
""", {
        "a/a_pkg.sv": 'package a_pkg; import lib::*; typedef box #(leaf) any_t;\n`include "user.svh"\nendpackage\n',
        "b/b_pkg.sv": 'package b_pkg; import lib::*; typedef box #(base) any_t;\n`include "a/user.svh"\nendpackage\n',
        "a/user.svh": "class user; any_t x; task go(); void'(x.held.run()); endtask endclass\n",
    })
    assert _ask(tmp_path, "callers", "other.run") == ["a/user.svh:1  user.go()  (as base.run())"]


def test_who_randomizes_an_object_with_others_in_it(tmp_path):
    """That runs the post_randomize() of the payload as well, which may be a ``long_item``."""
    line = _design(tmp_path, """\
class item; rand int len; function void post_randomize(); endfunction endclass
class long_item extends item; function void post_randomize(); endfunction endclass
class packet extends item; rand item payload; endclass
class user; packet pkt; task go(); void'(pkt.randomize()); endtask endclass
class seq extends uvm_sequence; packet pkt; task body(); `uvm_do(pkt) endtask endclass
""")
    assert _ask(tmp_path, "callers", "long_item.post_randomize")[:-1] == [
        f"{line('class user')}  user.go()  (as item.post_randomize())",
        f"{line('class seq')}  seq.body()  (as item.post_randomize())"]


def test_a_call_beside_one_of_super(tmp_path):
    line = _design(tmp_path, SIBLINGS + """\
class user extends base;
  base peer;
  virtual function bit run(); return super.run(); endfunction
  function bit both(); return super.run() && peer.run(); endfunction
  function void build(); super.build(); void'(peer.run()); endfunction
  function bit named(); return peer.run(); /* not super.run() */ endfunction
  function bit neither(); return super.run() || base::run(); endfunction
endclass
""")
    assert _ask(tmp_path, "callers", "other.run") == [
        f"{line(f'{name}(); ')}  user.{name}()  (as base.run())" for name in ("both", "build", "named")]


def test_the_calls_that_are_left_out(tmp_path):
    line = _design(tmp_path, SIBLINGS + "".join(f"""\
class leaf_{i} extends base; endclass
class user_{i}; leaf_{i} x; task go(); void'(x.run()); void'(x.run()); endtask endclass
""" for i in range(4)))
    assert _ask(tmp_path, "callers", "other.run") == [
        "note: 4 more call(s) of base.run() are on objects of other classes (leaf_0, leaf_1, leaf_2, ...); "
        "`callers base.run` has them"]
    assert len(_ask(tmp_path, "callers", "base.run")) == 4 and line("class leaf_3")


def test_a_caller_with_an_interface_class(tmp_path):
    """A ``turbo`` has the ``run()`` of ``other``, which knows nothing of ``can_run_fast``."""
    line = _design(tmp_path, """\
interface class can_run; pure virtual task run(); endclass
interface class can_run_fast extends can_run; endclass
class other implements can_run; virtual task run(); endtask endclass
class turbo extends other implements can_run_fast; endclass
class user; can_run_fast quick; task go(); quick.run(); endtask endclass
""")
    assert _ask(tmp_path, "callers", "other.run") == [f"{line('class user')}  user.go()  (as can_run.run())"]


def test_a_monitor_writes_to_a_subscriber_that_the_user_of_the_class_chooses(tmp_path):
    line = _design(tmp_path, """\
class item extends uvm_sequence_item; endclass
class mon extends uvm_monitor;
  uvm_analysis_port #(item) ap;
  task run_phase(uvm_phase phase); item i; ap.write(i); endtask
endclass
class sink extends uvm_subscriber #(item); virtual function void write(item t); endfunction endclass
class cov extends sink; endclass
class log extends sink; virtual function void write(item t); endfunction endclass
class env #(type SUB = cov) extends uvm_env;
  mon m_mon; SUB m_sub;
  function void connect_phase(uvm_phase phase); m_mon.ap.connect(m_sub.analysis_export); endfunction
endclass
class test extends uvm_test; env #(log) m_env; endclass
""")
    assert _ask(tmp_path, "callers", "log.write") == [f"{line('ap.write(i)')}  mon.run_phase()  (as sink.write())"]


def test_a_factory_override_that_the_user_of_the_class_chooses(tmp_path):
    """The default of ``SEQ`` has the body() of ``mid``. An ``other`` may take its place."""
    line = _design(tmp_path, """\
class base extends uvm_sequence; virtual task body(); endtask endclass
class mid extends base; virtual task body(); endtask endclass
class leaf extends mid; endclass
class other extends mid; virtual task body(); endtask endclass
class test #(type SEQ = leaf) extends uvm_test;
  function void build_phase(uvm_phase phase); base::type_id::set_type_override(SEQ::get_type()); endfunction
  task run_phase(uvm_phase phase); base x = base::type_id::create("x"); x.start(null); endtask
endclass
""")
    assert f"{line('SEQ::get_type()')}  test.run_phase()  [INFERRED 0.75]  (as mid.body())" in _ask(
        tmp_path, "callers", "other.body")


def test_a_call_in_a_class_that_may_derive_from_any_other(tmp_path):
    """Its own ``run()`` is that of ``T``, whichever class this is."""
    line = _design(tmp_path, """\
class base; virtual task run(); endtask endclass
class leaf extends base; virtual task run(); endtask endclass
class twice #(type T = base) extends T; task again(); run(); endtask endclass
""")
    assert _ask(tmp_path, "callers", "leaf.run") == [f"{line('class twice')}  twice.again()  (as base.run())"]


def test_a_monitor_writes_to_what_a_subscriber_inherits(tmp_path):
    """The item goes to a ``cov``. A ``log`` has a ``write()`` of its own, and is not connected."""
    _design(tmp_path, """\
class item extends uvm_sequence_item; endclass
class mon extends uvm_monitor;
  uvm_analysis_port #(item) ap;
  task run_phase(uvm_phase phase); item i; ap.write(i); endtask
endclass
class sink extends uvm_subscriber #(item); virtual function void write(item t); endfunction endclass
class cov extends sink; endclass
class log extends sink; virtual function void write(item t); endfunction endclass
class env extends uvm_env;
  mon m_mon; cov m_cov;
  function void connect_phase(uvm_phase phase); m_mon.ap.connect(m_cov.analysis_export); endfunction
endclass
""")
    assert _ask(tmp_path, "callers", "sink.write") == ["dv.sv:4  mon.run_phase()"]
    assert _ask(tmp_path, "callers", "log.write") == [
        "note: 1 more call(s) of sink.write() are on objects of other classes (cov); `callers sink.write` has them"]


def test_the_parts_of_a_component_that_its_base_class_creates(project):
    """`env` gives `m_side` another type, so the one of the base class is not there."""
    assert _ask(project, "callees", "env") == [
        f"{BUILDS['agt']}  agt  as m_agt  (by base_env)", f"{BUILDS['slow_agt']}  slow_agt  as m_side"]


def test_what_a_sequence_starts(tmp_path):
    """It has no parts that would answer `callees`, the answer is in its methods."""
    (tmp_path / "seqs.sv").write_text("""\
class item_seq extends uvm_sequence; task body(); endtask endclass
class all_seq extends uvm_sequence;
  item_seq first;
  task pre_start(); first = item_seq::type_id::create("first"); endtask
  task body(); first.start(m_sequencer); endtask
endclass
class idle_seq extends all_seq; endclass
""", encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "seqs.sv"], cache_root=tmp_path, parallel=False), directed=True)
    (tmp_path / "graphify-out").mkdir(exist_ok=True)
    to_json(graph, {}, str(tmp_path / "graphify-out" / "graph.json"))
    assert _ask(tmp_path, "callees", "all_seq") == [
        "seqs.sv:4  item_seq  (in pre_start())", "seqs.sv:5  item_seq.body()  (in body())"]
    assert _ask(tmp_path, "callees", "idle_seq") == [
        "no callees recorded for idle_seq", "note: idle_seq inherits body() from all_seq"]


def test_a_name_from_a_log_is_as_good_as_that_of_a_class(project):
    assert _ask(project, "def", "uvm_test_top.m_env.m_agt.m_drv")[0].startswith(_line("class drv "))
    # Or only the last part of it.
    for name in ("tb.dut.u_core.u_alu", "u_alu"):
        assert _ask(project, "callers", name) == [
            f"note: {name} is an instance of alu", "rtl/chip.sv:2  core  as u_alu"]
    # So is one of its methods, also where a base class declares it.
    assert _ask(project, "def", "uvm_test_top.m_env.m_agt.m_drv.run_phase")[0].startswith(_line("task run_phase"))
    note, where = _ask(project, "def", "uvm_test_top.m_env.m_side.build_phase")
    assert note == "note: uvm_test_top.m_env.m_side inherits build_phase() from agt"
    assert where.startswith(BUILDS["drv"])
    graph = load_graph(project / "graphify-out" / "graph.json")  # as `explain`, `path` and `affected` do
    for member, line in ("m_agt.m_drv.run_phase", _line("task run_phase")), ("m_side.build_phase()", BUILDS["drv"]):
        assert [graph.nodes[nid]["source_location"][1:] for nid in _find_node(graph, f"uvm_test_top.m_env.{member}")] == [
            line.rpartition(":")[2]]


def test_the_way_from_a_test_to_a_driver(project):
    """Creating a component has UVM call its phases."""
    hops = [line.split("  ")[1:] for line in _ask(project, "chain", "test", "fast_drv.step")]
    assert [hop[0] for hop in hops] == [
        "test -> env", "env -> agt", "agt -> drv",  # base_env creates the agt
        "drv -> drv.run_phase()", "drv.run_phase() -> fast_drv.drive()", "fast_drv.drive() -> fast_drv.step()"]
    assert hops[4][1] == "(as drv.drive())"
    assert _ask(project, "callees", "fast_test") == [
        f"{BUILDS['env']}  env  as m_env  (by test)",
        f"{_line('set_type_override')}  drv  (overridden by fast_drv)  (in build_phase())"]
    # Not by way of the library, which leads from everywhere to everywhere.
    assert _ask(project, "chain", "seq.body", "drv.drive") == ["no call path from 'seq.body' to 'drv.drive'"]


def test_a_name_that_many_have(tmp_path):
    """Every component has a build_phase(), and any of them may call a part of it `cfg_h`."""
    _design(tmp_path, "".join(f"""\
class part_{i:02} extends uvm_component; endclass
class comp_{i:02} extends uvm_component;
  part_{i:02} cfg_h;
  function void build_phase(uvm_phase phase); cfg_h = part_{i:02}::type_id::create("cfg_h", this); endfunction
endclass
""" for i in range(30)))
    head, *rows, last = _ask(tmp_path, "callers", "build_phase", code=EXIT_AMBIGUOUS)
    assert head.startswith("ambiguous: 'build_phase' matches 30 definitions") and last == "  ... and 10 more"
    assert len(rows) == 20
    note, _head, *rows, last = _ask(tmp_path, "callers", "cfg_h", code=EXIT_AMBIGUOUS)
    assert note == "note: instances of 30 definitions are called cfg_h"
    assert "class part_00 " in rows[0] and "class part_19 " in rows[-1] and last == "  ... and 10 more"


def test_a_name_stands_for_all_instances_of_what_it_names(tmp_path):
    """The graph has one node for a class, so an answer cannot be about CTRL alone."""
    line = _design(tmp_path, """\
class ctrl_reg extends uvm_reg; endclass
class block extends uvm_reg_block;
  ctrl_reg CTRL, MODE;
  function void build(); CTRL = new("CTRL"); MODE = new("MODE"); endfunction
endclass
class mode_seq extends uvm_sequence; block ral; task body(); ral.MODE.write(status, 1); endtask endclass
module my_ram; endmodule
module bank; my_ram u_mem (); endmodule
module cache; vendor_ram u_mem (); endmodule
interface bus_if; endinterface
module tb;
  bus_if vif ();
  initial uvm_config_db#(virtual bus_if)::set(null, "*", "vif", vif);
endmodule
""")
    note = "note: the answer is about every instance of ctrl_reg: block.CTRL, block.MODE"
    used = f"{line('ral.MODE.write')}  mode_seq.body()  (writes)"
    assert _ask(tmp_path, "callers", "CTRL")[::2] == _ask(tmp_path, "callers", "block.CTRL")[::2] == [note, used]
    # Three modules may be meant. Nobody scanned the one of the vendor, but it is not my_ram.
    named = "note: instances of 2 definitions are called u_mem"
    assert _ask(tmp_path, "callers", "u_mem", code=EXIT_AMBIGUOUS)[::3] == [
        named, f"  {line('module my_ram')}  module my_ram; endmodule"]
    assert _ask(tmp_path, "def", "u_mem") == [
        named, "vendor_ram", f"{line('module my_ram')}  module my_ram; endmodule"]
    assert _ask(tmp_path, "def", "vif") == [
        "note: vif is also an instance of bus_if", "config_db vif (virtual bus_if)"]


def test_a_step_that_several_lines_make(tmp_path):
    """The way is not always the whole answer: a call may stand in three places, and a
    module be in others, too."""
    line = _design(tmp_path, """\
module ram; endmodule
module fifo; ram u_ram (); endmodule
module uart;
  fifo u_tx ();
  fifo u_rx ();
endmodule
module chip; uart u_uart (); endmodule
module spi;
  fifo u_fifo ();
  ram u_buf ();
  ram u_log ();
endmodule
class mem extends uvm_component;
  function void put(int a); endfunction
  function void load();
    put(1);
    put(2);
    put(3);
  endfunction
endclass
""")
    assert _ask(tmp_path, "chain", "chip", "ram") == [
        f"{line('module chip')}  chip -> uart  as u_uart  module chip; uart u_uart (); endmodule",
        f"{line('fifo u_tx')}  uart -> fifo  as u_tx  (also :5 as u_rx)  fifo u_tx ();",
        f"{line('module fifo')}  fifo -> ram  as u_ram  module fifo; ram u_ram (); endmodule",
        f"note: fifo is also in spi as u_fifo ({line('fifo u_fifo')})",
        f"note: ram is also in spi as u_buf ({line('ram u_buf')} and 1 more)"]
    assert _ask(tmp_path, "chain", "mem.load", "mem.put") == [
        f"{line('put(1)')}  mem.load() -> mem.put()  (also :17, :18)  put(1);"]


def test_a_line_that_does_not_make_the_step(tmp_path):
    """An edge knows all lines of its kind. Not each of them leads to where the way goes."""
    line = _design(tmp_path, """\
class drv extends uvm_driver;
  virtual task close(); endtask
endclass
class fast_drv extends drv;
  virtual task close(); endtask
endclass
class slow_drv extends drv;
  task shut(drv next);
    super.close();
    next.close();
  endtask
endclass
class env extends uvm_env;
  drv m_a, m_b;
  function void build_phase(uvm_phase phase);
    m_a = drv::type_id::create("m_a", this);
    m_b = drv::type_id::create("m_b", this);
  endfunction
endclass
class fast_env extends env;
  function void build_phase(uvm_phase phase);
    super.build_phase(phase);
    m_a = fast_drv::type_id::create("m_a", this);
  endfunction
endclass
class test extends uvm_test;
  function void build_phase(uvm_phase phase); make(); endfunction
  function void make();
    m_env = fast_env::type_id::create("m_env", this);
  endfunction
endclass
class side_test extends uvm_test;
  function void build_phase(uvm_phase phase);
    m_side = fast_env::type_id::create("m_side", this);
  endfunction
endclass
""")
    # `m_a` of a fast_env is a fast_drv, though its base class creates a drv.
    assert _ask(tmp_path, "chain", "env", "drv") == [
        f"{line('m_a = drv')}  env -> drv  as m_a  (also :{line('m_b = drv').rpartition(':')[2]} as m_b)  "
        'm_a = drv::type_id::create("m_a", this);']
    to_drv = f"{line('m_b = drv')}  fast_env -> drv  as m_b  m_b = drv::type_id::create(\"m_b\", this);"
    assert _ask(tmp_path, "chain", "fast_env", "drv") == [to_drv]
    # And `super.close()` runs that of drv.
    assert _ask(tmp_path, "chain", "slow_drv.shut", "fast_drv.close") == [
        f"{line('next.close')}  slow_drv.shut() -> fast_drv.close()  (as drv.close())  next.close();"]
    # From a method, a component has its name, too, and may be in others.
    created = line("m_env = fast_env"), 'm_env = fast_env::type_id::create("m_env", this);'
    assert _ask(tmp_path, "chain", "test.build_phase", "drv")[1:] == [
        f"{created[0]}  test.make() -> fast_env  as m_env  {created[1]}", to_drv,
        f"note: fast_env is also in side_test as m_side ({line('m_side = fast_env')})"]


def test_the_member_of_an_instance_with_the_name_of_a_class(tmp_path):
    """`CTRL.clear()` is no method of the class `ctrl`, where `CTRL` is a `tx_ctrl`."""
    line = _design(tmp_path, """\
class ctrl extends uvm_reg; function void clear(); endfunction endclass
class tx_ctrl extends uvm_reg;
  function void clear(); endfunction
endclass
class tx extends uvm_reg_block;
  tx_ctrl CTRL;
  function void build(); CTRL = tx_ctrl::type_id::create("CTRL"); endfunction
  function void reset(); CTRL.clear(); endfunction
endclass
""")
    graph = load_graph(tmp_path / "graphify-out" / "graph.json")
    clear = _find_node(graph, "tx_ctrl.clear")
    assert _find_node(graph, "CTRL.clear") == _find_node(graph, "tx.CTRL.clear") == clear != _find_node(graph, "ctrl.clear")
    assert f"- tx.reset() [calls] {line('CTRL.clear').replace(':', ':L')}" in format_affected(graph, "CTRL.clear")
    assert _ask(tmp_path, "def", "CTRL.clear")[-1].startswith("dv.sv:3 ")


def test_several_parts_in_one_line(tmp_path):
    """The names tell them apart, and not the line: that of one part may be that of another."""
    line = _design(tmp_path, """\
class drv extends uvm_driver; endclass
class fast_drv extends drv; endclass
class env extends uvm_env;
  drv m_a, m_b;
  function void build_phase(uvm_phase phase);
    m_a = drv::type_id::create("m_a", this); m_b = drv::type_id::create("m_b", this);
  endfunction
endclass
class half_env extends env;
  function void build_phase(uvm_phase phase);
    super.build_phase(phase);
    m_a = fast_drv::type_id::create("m_a", this);
  endfunction
endclass
class fast_env extends half_env;
  function void build_phase(uvm_phase phase);
    super.build_phase(phase);
    m_b = fast_drv::type_id::create("m_b", this);
  endfunction
endclass
module one; chk u_1 (); endmodule module two; chk u_2 (); endmodule
module chk; endmodule
class agt extends uvm_agent;
  drv m_drv;
  function void build_phase(uvm_phase phase);
    m_drv = drv::type_id::create("m_drv", this);
  endfunction
endclass
class test extends uvm_test;
  function void build_phase(uvm_phase phase);
    set_type_override_by_type(drv::get_type(), fast_drv::get_type());
  endfunction
endclass
""")
    parts = line("m_a = drv")
    text = 'm_a = drv::type_id::create("m_a", this); m_b = drv::type_id::create("m_b", this);'
    assert _ask(tmp_path, "chain", "env", "drv")[0] == f"{parts}  env -> drv  as m_a, m_b  {text}"
    assert _ask(tmp_path, "chain", "half_env", "drv")[0] == f"{parts}  half_env -> drv  as m_b  {text}"
    assert f"{parts}  drv  as m_b  (by env)" in _ask(tmp_path, "callees", "half_env")
    # Its base classes create both, but both are something else in a fast_env.
    assert _ask(tmp_path, "chain", "fast_env", "drv") == ["no call path from 'fast_env' to 'drv'"]
    assert not any(" drv " in row for row in _ask(tmp_path, "callees", "fast_env"))
    # Two modules in one line, and an override, which is the line of all parts that it replaces.
    both = "module one; chk u_1 (); endmodule module two; chk u_2 (); endmodule"
    assert _ask(tmp_path, "chain", "one", "chk")[0] == f"{line('module one')}  one -> chk  as u_1  {both}"
    assert _ask(tmp_path, "callers", "chk")[:2] == [f"{line('module one')}  one  as u_1", f"{line('module two')}  two  as u_2"]
    override, guess = line("set_type_override"), "[INFERRED 0.75]"
    hop, note = _ask(tmp_path, "chain", "agt", "fast_drv")
    assert hop.startswith(f"{override}  agt -> fast_drv  as m_drv  {guess}  ")
    # What is certain comes first.
    assert note == (f"note: fast_drv is also in fast_env as m_b ({line('m_b = fast')}), half_env as m_a "
                    f"({line('m_a = fast')}), env as m_a, m_b ({override}) {guess}")
    assert {row for row in _ask(tmp_path, "callers", "fast_drv") if row.startswith(override)} == {
        f"{override}  agt  as m_drv  {guess}", f"{override}  env  as m_a, m_b  {guess}"}


def test_the_way_to_a_register_shows_the_access(tmp_path):
    """The declaration of a variable of its type makes the same link, but is no access."""
    line = _design(tmp_path, """\
class ctrl_reg extends uvm_reg; endclass
class block extends uvm_reg_block;
  ctrl_reg CTRL;
  function void build(); CTRL = new("CTRL"); endfunction
endclass
class seq extends uvm_sequence;
  block ral;
  task body();
    ctrl_reg r;
    csr_wr(ral.CTRL, 1);
    csr_wr(ral.CTRL, 2);
  endtask
endclass
""")
    assert _ask(tmp_path, "chain", "seq.body", "ctrl_reg") == [
        f"{line('CTRL, 1')}  seq.body() -> ctrl_reg  (also :11)  csr_wr(ral.CTRL, 1);"]


def test_the_way_to_a_part_that_a_type_parameter_names(tmp_path):
    """No method names `aes_env`, and `base_env` is there for other tests only."""
    line = _design(tmp_path, """\
class drv extends uvm_driver;
  function new(string name, uvm_component parent); super.new(name, parent); endfunction
endclass
class base_env extends uvm_env; endclass
class aes_env extends uvm_env;
  drv m_drv;
  function new(string name, uvm_component parent); super.new(name, parent); endfunction
  function void build_phase(uvm_phase phase); m_drv = drv::type_id::create("m_drv", this); endfunction
endclass
class lib_test #(type ENV_T = base_env) extends uvm_test;
  ENV_T m_env;
  function void build_phase(uvm_phase phase); m_env = ENV_T::type_id::create("m_env", this); endfunction
endclass
class aes_test extends lib_test #(.ENV_T(aes_env));
  function new(string name, uvm_component parent); super.new(name, parent); endfunction
endclass
class smoke_test extends aes_test;
  function void build_phase(uvm_phase phase); super.build_phase(phase); endfunction
endclass
class own_test extends uvm_test;
  function void build_phase(uvm_phase phase); aes_env::type_id::create("m_env", this); endfunction
endclass
module tb; initial run_test("smoke_test"); endmodule
""")
    creates = line("class aes_test"), line("m_drv = drv")
    *hops, note = _ask(tmp_path, "chain", "tb", "drv")
    assert [hop.split("  ")[:3] for hop in hops] == [
        [line("module tb"), "tb -> smoke_test", "as uvm_test_top"], [creates[0], "smoke_test -> aes_env", "as m_env"],
        [creates[1], "aes_env -> drv", "as m_drv"]]
    assert note == f"note: aes_env is also in own_test as m_env ({line('aes_env::type_id')})"
    *hops, note = _ask(tmp_path, "chain", "own_test.build_phase", "drv")
    assert [hop.split("  ")[1] for hop in hops] == ["own_test.build_phase() -> aes_env", "aes_env -> drv"]
    assert note == f"note: aes_env is also in aes_test as m_env ({creates[0]})"
    assert _ask(tmp_path, "chain", "smoke_test", "base_env") == ["no call path from 'smoke_test' to 'base_env'"]
    assert [row.split("  ")[1] for row in _ask(tmp_path, "chain", "smoke_test", "lib_test")] == [
        "smoke_test -> aes_test.new()", "aes_test.new() -> lib_test"]
    assert [row.split("  ")[1] for row in _ask(tmp_path, "chain", "lib_test", "base_env")] == ["lib_test -> base_env"]
    assert _ask(tmp_path, "callers", "drv", "--depth", "9") == [
        f"{creates[1]}  aes_env.build_phase()  as m_drv", f"  {creates[0]}  aes_test  as m_env",
        f"    {line('module tb')}  tb  as uvm_test_top  (creates smoke_test)",
        f"  {line('aes_env::type_id')}  own_test.build_phase()  as m_env"]


def test_the_tests_above_a_part(project):
    where = f"{BUILDS['env']}  test.build_phase()  (by way of env)"
    assert _ask(project, "tests", "drv") == [f"{BUILDS['drv']}  agt.build_phase()  as m_drv", where,
                                             f"{_line('set_type_override')}  fast_test.build_phase()  "
                                             "(overrides it with fast_drv)"]
    assert _ask(project, "tests", "alu") == [f"{_line('chip dut', 'dv/tb.sv')}  tb  (by way of chip)"]


@pytest.mark.parametrize("name, user, test", [
    ("env_cfg", "vip_user", f"{_line('= vip_user::type_id')}  vip_smoke.build_phase()"),
    ("env_cov", "cov_env", f"{_line('class vip_smoke')}  vip_smoke"),  # of a typedef, and that one of the test
])
def test_a_class_that_is_only_a_type_argument(project, name, user, test):
    """An unknown base class creates it. The name of the test's base class is all that says it is one."""
    assert _ask(project, "callers", name) == [
        f"note: no code creates it by name, but it is a type argument of {user}"]
    assert _ask(project, "tests", name) == [f"{test}  (by way of {user})"]


CONNECTED = """\
package env_pkg;
  import uvm_pkg::*;
  class item extends uvm_sequence_item; endclass
  class drv extends uvm_driver #(item); endclass
  class sqr extends uvm_sequencer #(item); endclass
  class mon extends uvm_monitor;
    uvm_analysis_port #(item) ap;
    function void send(item t); ap.write(t); endfunction
  endclass
  class scb extends uvm_scoreboard;
    uvm_analysis_imp #(item, scb) imp;
    function void write(item t); check(t); endfunction
    function void check(item t); endfunction
  endclass
  class env extends uvm_env;
    drv m_drv; sqr m_sqr; mon m_mon; scb m_scb;
    function void connect_phase(uvm_phase phase);
      m_drv.seq_item_port.connect(m_sqr.seq_item_export);
      m_mon.ap.connect(m_scb.imp);
    endfunction
  endclass
endpackage
"""


@pytest.mark.parametrize("name, hits", [
    ("mon", {"scb [connects_to]"}),  # what the monitor sends goes to the scoreboard ...
    ("scb", {"mon.send() [calls]"}),  # ... which cannot do harm to the monitor, but to who calls write()
    ("sqr", {"drv [connects_to]"}),  # the driver asks for what the sequencer has
    ("drv", set()),
])
def test_affected_follows_what_is_sent(tmp_path, name, hits):
    (tmp_path / "env.sv").write_text(CONNECTED, encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "env.sv"], cache_root=tmp_path, parallel=False), directed=True)
    lines = [line.removeprefix("- ") for line in format_affected(graph, name).splitlines() if line[:2] == "- "]
    # Everything is a part of the environment, or mentions the item.
    assert {line.partition("] ")[0] + "]" for line in lines if " [references]" not in line} == hits


def test_the_members_of_a_component_are_what_it_creates(tmp_path):
    """The graph has one edge per pair, and the creation says more than the field."""
    (tmp_path / "env_pkg.sv").write_text(FILES["dv/env_pkg.sv"], encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "env_pkg.sv"], cache_root=tmp_path, parallel=False), directed=True)
    answer = _query_graph_text(graph, "which members does the base_env have")
    assert "Context: field" in answer
    assert "EDGE base_env --instantiates [EXTRACTED]--> agt at=env_pkg.sv:L" in answer
    lines = (f"{name} (L{_line(f'{name} = agt').rpartition(':')[2]})" for name in ("m_agt", "m_side"))
    assert f" as {', '.join(lines)}" in answer


def test_explain_starts_with_how_a_component_is_tied_in(tmp_path, monkeypatch, capsys):
    """A scoreboard has more fields and methods than there are lines."""
    methods = "".join(f"    function void check_{n}(kind_{n} k); endfunction\n" for n in range(30))
    (tmp_path / "env.sv").write_text(CONNECTED.replace("    function void write(", methods + "    function void write("),
                                     encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "env.sv"], cache_root=tmp_path, parallel=False), directed=True)
    to_json(graph, {}, str(tmp_path / "graph.json"))
    monkeypatch.setattr(mainmod, "_check_skill_version", lambda _: None)
    monkeypatch.setattr(mainmod.sys, "argv", ["graphify", "explain", "scb", "--graph", str(tmp_path / "graph.json")])
    mainmod.main()
    lines = capsys.readouterr().out.splitlines()
    first = next(i for i, line in enumerate(lines, 1) if line.startswith("Connections ("))
    where = f"env.sv:L{CONNECTED[:CONNECTED.index('m_mon.ap.connect')].count(chr(10)) + 31}"
    assert lines[first] == f"  <-- mon [connects_to] [EXTRACTED] {where}"


@pytest.mark.parametrize("name, bases", [
    ("slow_agt", ["agt -> uvm_agent -> uvm_component"]),
    ("vip_smoke", []),  # the connections show the only one that is known
])
def test_explain_says_what_a_class_is_in_the_end(project, monkeypatch, capsys, name, bases):
    """A component, a sequence or neither: that is seven classes further up."""
    graph = project / "graphify-out" / "graph.json"
    monkeypatch.setattr(mainmod, "_check_skill_version", lambda _: None)
    monkeypatch.setattr(mainmod.sys, "argv", ["graphify", "explain", name, "--graph", str(graph)])
    mainmod.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(None, 1)[1] for line in lines if line.startswith("  Extends:")] == bases


def test_explain_lists_the_classes_that_derive_from_one(tmp_path, monkeypatch, capsys):
    """Which tests does a change of the base test reach? The connections name the direct ones only."""
    many = [f"t{n:02}_test" for n in range(22)]
    (tmp_path / "tests.sv").write_text("""\
interface class resettable; pure virtual function void clear(); endclass
class base_test extends uvm_test implements resettable; virtual function void clear(); endfunction endclass
class smoke_test extends base_test; endclass
class long_test extends base_test; endclass
""" + "".join(f"class {name} extends smoke_test; endclass\n" for name in many), encoding="utf-8")
    graph = build_from_json(extract([tmp_path / "tests.sv"], cache_root=tmp_path, parallel=False), directed=True)
    to_json(graph, {}, str(tmp_path / "graph.json"))
    monkeypatch.setattr(mainmod, "_check_skill_version", lambda _: None)

    def derived(*args):
        monkeypatch.setattr(mainmod.sys, "argv", ["graphify", "explain", *args, "--graph", str(tmp_path / "graph.json")])
        mainmod.main()
        return [line.split(None, 1)[1] for line in capsys.readouterr().out.splitlines() if line.startswith("  Derived:")]

    near = ["long_test", "smoke_test"]
    assert derived("base_test") == [", ".join([*near, *many[:18], "and 4 more (--all lists them)"])]
    assert derived("base_test", "--all") == [", ".join([*near, *many])]
    assert derived("resettable", "--all") == [", ".join(["base_test", *near, *many])]
    assert derived("t00_test") == []


@needs_rg
def test_a_class_that_is_created_by_its_name(project):
    """`listed_seq` looked unused, although a sequence of all sequences runs it."""
    later = project / "dv" / "later.svh"
    later.write_text('string names[] = {"seq",\n  "listed_seq"};\n'
                     '`uvm_info("listed_seq", "listed_seq::body() of listed_seq", UVM_LOW)\n// "listed_seq"\n')
    try:
        assert _ask(project, "callers", "listed_seq") == [
            "rg found 1 call line(s) the graph has no edge for (graph-miss):", '  dv/later.svh:2  "listed_seq"};']
    finally:
        later.unlink()


@pytest.mark.parametrize("line, is_use", [
    ("step();", True), ("if (step(1))", True), ("x.step(1);", True), ("x[0].step(1);", True), ("x().step(1);", True),
    ("x .step(1);", True), ("x . step(1);", True),
    ("fifo u_fifo (.step(1'b0));", False), (".step(a), .b(step(1))", True), (".step(1'b0),", False),
    ('`uvm_fatal("T", "step() failed")', False), ('$display("a \\" step()");', False), ('$display("x"); step();', True),
    ("x = 1; // step() is next", False), ("/* step() */ x = 1;", False), ("/* first */ step();", True),
    ("* step() is next", False), ("my_step();", False), ("move(.step(step), .to(b));", False), ("$step(1);", False),
])
def test_what_is_a_call_in_a_line(line, is_use):
    assert bool(_sv_uses("function", "step", line)) is is_use


@pytest.mark.parametrize("line, is_use", [
    ('x = seq::type_id::create("x");', True), ('x = seq #(8) :: type_id::create("x");', True),
    ('names = {"seq", "b"};', True), ('names = {"a", "seq"}; // two', True), ('"seq": x = 1;', True),
    ('x = factory.create_object_by_name("seq", "", "x");', True), ('add_stream("seq", 4);', True),
    ('jobs = db::get(null, "seq", "jobs");', False), ('if (name == "seq") // {"seq"}', False),
    ('function new(string name = "seq");', False), ('const static string type_name = "seq";', False),
    ('return "seq"; // seq::type_id::create("x")', False), ('`uvm_error("seq", "no item")', False),
    ('$display("the seq");', False), ('$display("my_seq");', False), ('// seq::type_id::create("x")', False),
    ('x = my_seq::type_id::create("seq");', False), ('`uvm_type_name_decl("seq")', False), ('x = new(.name("seq"));', False),
])
def test_what_creates_a_class_in_a_line(line, is_use):
    assert bool(_sv_uses("class", "seq", line)) is is_use
