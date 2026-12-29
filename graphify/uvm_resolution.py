"""What a UVM testbench builds and ties together at run time.

A UVM testbench is assembled by calls into the library: the factory creates
components, the configuration database hands out interfaces and settings, ports
are connected, sequences are started. The library stands between the two ends of
each, so no call or instance in the source joins them. The arguments of these
calls name both ends, though (IEEE 1800.2-2020):

    drv = my_drv::type_id::create("drv", this);        my_agent --instantiates--> my_drv
    drv = new("drv", this);                            the same
    run_test("my_test");                               tb --instantiates--> my_test
    mon.ap.connect(scb.imp);                           my_mon --connects_to--> my_scb
    ral.default_map.set_sequencer(agt.sqr, adapter);   my_ral --connects_to--> my_agent
    ap.write(item);                                    my_mon.run_phase() --calls--> my_scb.write()
    seq.start(sqr);                                    my_test.run_phase() --calls--> my_seq.body()
    `uvm_do(seq), `uvm_send(seq)                       the same
    uvm_config_db#(uvm_object_wrapper)::set(this, "sqr.main_phase", "default_sequence", my_seq::get_type());
                                                       the same
    ral.ctrl.write(status, value);                     my_seq.body() --writes_to--> ctrl_reg
    csr_wr(ral.ctrl, value);                           my_seq.body() --references--> ctrl_reg
    `uvm_do_callbacks(my_drv, my_cb, pre_send(this))   my_drv.run_phase() --calls--> my_cb.pre_send()
    uvm_config_db#(T)::set(this, "*", "vif", vif);     tb --writes_to--> config_db vif (T)
    uvm_config_db#(T)::get(this, "", "vif", vif);      my_drv.build_phase() --reads_from--> config_db vif (T)
    my_drv::type_id::set_type_override(...);           my_test.build_phase() --overrides--> my_drv

The older and longer forms of these calls count as well: ``create_component_by_name()``,
``set_config_int()``, ``uvm_resource_db``, ``set_inst_override()`` and ```uvm_create``. So
does ``ap = mon.ap;``, which hands on a port like ``connect()``. A scan that names
nothing of UVM is left as it is.

An edge is EXTRACTED if the call names both of its ends, and INFERRED if it
stands for something the library does: that start() runs body(), say, or that an
overridden component is created as its replacement.

A parameterised base class often holds these calls, and only the class derived
from it names the types: ``class my_agent extends base_agent #(.DRV(my_drv));``.
The edges then start at the derived class, on the line with the types.

The instance path that ``uvm_config_db::set`` limits an entry to is not looked at.
All who write or read a name with one type meet in one node.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import partial
from itertools import chain

from graphify.ids import decl_salt, make_id
from graphify.systemverilog_resolution import (
    _Design,
    _Found,
    _kind,
    _Lookup,
    _name,
    _split,
    _Use,
    RANDOMIZE_HOOKS,
    only_if_same,
    split_arguments,
)

# The library's own components. Any other class of it is an object.
_COMPONENTS = frozenset({
    "uvm_component", "uvm_agent", "uvm_algorithmic_comparator", "uvm_driver", "uvm_env",
    "uvm_in_order_built_in_comparator", "uvm_in_order_class_comparator", "uvm_in_order_comparator",
    "uvm_monitor", "uvm_push_driver", "uvm_push_sequencer", "uvm_random_stimulus", "uvm_reg_predictor",
    "uvm_scoreboard", "uvm_sequencer", "uvm_sequencer_base", "uvm_sequencer_param_base", "uvm_subscriber",
    "uvm_test", "uvm_tlm_analysis_fifo", "uvm_tlm_fifo", "uvm_tlm_fifo_base", "uvm_tlm_req_rsp_channel",
    "uvm_tlm_transport_channel",
})

# Call -> relation, and the place of the entry's name among the arguments.
_CONFIG_CALLS = {
    "uvm_config_db": {"set": ("writes_to", "2"), "get": ("reads_from", "2"), "exists": ("reads_from", "2"),
                      "wait_modified": ("reads_from", "2")},
    "uvm_resource_db": {"set": ("writes_to", "1"), "write_by_name": ("writes_to", "1"),
                        "read_by_name": ("reads_from", "1")},
    "": {"set": ("writes_to", "1"), "get": ("reads_from", "0")},  # set_config_int(...) of UVM 1.1
}
# uvm_config_int is uvm_config_db#(uvm_bitstream_t), and set_config_int() writes to it.
_CONFIG_TYPES = {"int": "uvm_bitstream_t", "string": "string", "object": "uvm_object",
                 "wrapper": "uvm_object_wrapper"}

# The parts of a register model, and what a call does with their value.
_REGISTERS = frozenset({
    "uvm_mem", "uvm_reg", "uvm_reg_block", "uvm_reg_fifo", "uvm_reg_file", "uvm_reg_indirect_data", "uvm_vreg",
})
_REGISTER_BLOCKS = frozenset({"uvm_reg_block", "uvm_reg_file"})
_REGISTER_FIELDS = frozenset({"uvm_reg_field", "uvm_vreg_field"})
_REGISTER_CALLS = {
    **dict.fromkeys(("write", "burst_write", "poke", "predict", "set", "update"), "writes_to"),
    **dict.fromkeys(("read", "burst_read", "get", "get_mirrored_value", "mirror", "peek"), "reads_from"),
}

_ACCESSES = frozenset(_REGISTER_CALLS.values())

_METHODS = frozenset({"function", "task"})

# A regression may override a class in every test, each time with another one. Who
# creates the class then says little about the replacements.
_MAX_REPLACEMENTS = 10
# Of all methods for it, in the order of their declarations. A path goes first or last.
_OVERRIDE_ARGUMENTS = (
    "relative_inst_path", "0", "1", "2", "original_type", "original_type_name", "override_type",
    "override_type_name", "full_inst_path", "inst_path",
)

# What start() calls of a sequence, in this order.
_STARTED = ("pre_start", "pre_body", "body", "post_body", "post_start")

# In a name that is made at run time, `$sformatf("agent_%0d", i)`.
_FORMAT = re.compile(r"(%-?[\d.]*[a-zA-Z])")
_NUMBERS = {"d": r"\d+", "b": "[01]+", "o": "[0-7]+", "h": r"[\da-fA-F]+", "x": r"[\da-fA-F]+"}


# Stand for a class where the library hands on what it was given.
_PROXIES = frozenset({"uvm_object_wrapper", "uvm_registry_common"})


@dataclass(frozen=True)
class _Body:
    """The code around a call, as the objects of one class run it."""

    caller: str  # the method, function or module that the call is written in
    site: dict[str, str]  # file and line of the call, or of the derived class that names its types
    this: _Use | None  # the class of the object, None outside of classes
    place: int = 0  # the class that the call is written in, in the lineage of `this`

    @property
    def source_file(self) -> str:
        return self.site["source_file"]

    @property
    def owner(self) -> str:
        return self.this.nid if self.this else self.caller

    @property
    def user(self) -> str:
        """Who a link starts at: the method, or the derived class that says what
        the types in an inherited method are."""
        return self.owner if self.place else self.caller

    def meaning(self, link: _Link) -> tuple[str | None, ...]:
        """What a link says besides that it starts at the class which runs the code."""
        return "" if link.source in (self.owner, self.user) else link.source, *link.key[1:]


@dataclass(frozen=True)
class _Link:
    source: str
    relation: str
    target: str | None  # None if the scan does not show it
    score: float
    extra: dict = field(default_factory=dict)
    # The class that the factory was asked for, and the method that its object runs here.
    # An override puts another class in its place.
    asked: str | None = None
    method: str = ""
    replacement: str | None = None  # for such an override: what is created instead of the target
    name: str = ""  # what the object is called, or which ones an override is for: "drv*"

    @property
    def key(self) -> tuple[str | None, ...]:
        return self.source, self.relation, self.target, str(self.extra.get("instance") or self.extra.get("argument_of"))


@dataclass(frozen=True, eq=False)
class _Connection:
    source: str  # a class, and its port
    port: str
    target: str
    provider: str
    score: float
    extra: dict[str, str]
    site: dict[str, str]


def _is_numbered(pattern: str) -> bool:
    """Do the names made from ``agent_%0d`` differ by nothing but numbers?"""
    formats = _FORMAT.findall(pattern)
    return bool(formats) and all(text[-1].lower() in _NUMBERS for text in formats)


def is_made_by(pattern: str, name: str) -> bool:
    """``agent_%0d``, the argument of a $sformatf(), stands for every name made from it."""
    ends = {0}  # where the parts so far can end. One regular expression for all of them may run for hours.
    for place, part in enumerate(_FORMAT.split(pattern)):
        if place % 2:  # a format
            made = re.compile(_NUMBERS.get(part[-1].lower(), ".+"))
            ends = {end for start in ends if (match := made.match(name, start))
                    for end in range(start + 1, match.end() + 1)}
        else:
            ends = {start + len(part) for start in ends if name.startswith(part, start)}
    return len(name) in ends


def _pattern(text: str) -> str:
    if text.startswith("{"):
        return "".join(_pattern(part) or "%s" for part in split_arguments(text).values())
    match = re.match(r'(?:\$(?:sformatf|psprintf)\()?"([^\s"\\]+)"', text)
    return match[1] if match else ""


def _literal(text: str) -> str:
    """The name that a string argument spells out. A format string stands for
    all the names made from it, and ``{"agent_", i}`` is written as one: ``agent_%s``."""
    name = _pattern(text)
    return name if _FORMAT.sub("", name) else ""


def _plain(port: str) -> str:
    """The name of a port without what follows it: ``ap[]`` is one of several."""
    return port.partition("[")[0]


def _path(text: str) -> list[str]:
    """``this.agents[i].ap`` as ``["agents[]", "ap"]``; nothing for other expressions."""
    text = re.sub(r"\[(?:[^\[\]]|\[\])+\]", "[]", re.sub(r"\[[^\[\]]+\]", "[]", text)).removeprefix("this.")
    return text.split(".") if re.fullmatch(r"[\w$]+(\[\])*(\.[\w$]+(\[\])*)*", text) else []


class _Testbench:
    def __init__(self, design: _Design, handed_up: set[tuple[str, str]]) -> None:
        self.design = design
        self.handed_up = handed_up  # method, and which one of its base class it calls
        self.classes: dict[str, list[str]] = {}  # name -> node ids
        # Class -> the classes that bind its type parameters, and its place in their lineage.
        self.heirs: dict[str, list[tuple[str, int]]] = {}
        self.varied: set[tuple[str, str]] = set()  # class, method that a derived class replaces
        self.library: dict[str, bool] = {}  # see is_library()
        self.entries: dict[str, dict] = {}  # nodes of the configuration database
        self.settings: dict[str, tuple[str, str]] = {}  # such a node -> type and name of the entry
        self.connections: list[_Connection] = []
        self.leaving: dict[tuple[str, str], list[_Connection]] = {}  # class, port -> where it leads
        for nid, node in design.nodes.items():
            if _kind(node) == "class":
                self.classes.setdefault(str(node.get("label")), []).append(nid)
                bases = design.lineage(design.own(nid))[0][1:]
                for place, base in enumerate(bases if bases and bases[0].types else (), 1):
                    self.heirs.setdefault(base.nid, []).append((nid, place))
                self.varied.update((base.nid, name) for name in _STARTED if design.declared(name, nid, _METHODS, True)
                                   for base in bases)

    # -- classes -------------------------------------------------------------

    def label(self, nid: str) -> str:
        return str(self.design.nodes.get(nid, {}).get("label", ""))

    def names(self, nid: str) -> set[str]:
        """A class and those it is derived from."""
        return {self.label(use.nid) for use in self.design.lineage(_Use(nid))[0]}

    def is_sequence(self, nid: str) -> bool:
        """`uvm_send() starts a sequence, but only finishes an item. If the base class is
        outside the scan, a body() tells the one from the other."""
        return any(re.fullmatch(r"uvm_\w*seq(uence(_base|_library)?)?", name) for name in self.names(nid)) \
            or bool(self.design.members_of((_Use(nid),), "body", _METHODS, True)[0])

    def is_component(self, nid: str) -> bool | None:
        """None if its base class is unknown, such as one outside the scan."""
        classes, gap = self.design.lineage(_Use(nid))
        if any("is_component" in self.design.facts.get(use.nid, {}) for use in classes):
            return True  # `uvm_component_utils(my_driver)
        is_known = self.design.is_declared(nid) and gap == len(classes)
        return bool(names & _COMPONENTS) if self.is_uvm(names := self.names(nid)) or is_known else None

    def is_uvm(self, names: set[str]) -> bool:
        return any(name.startswith("uvm_") for name in names)

    def the(self, found: tuple[_Use, ...], certain: bool, body: _Body) -> tuple[str | None, float]:
        """The one class or method that a lookup found. A class of a library, or one
        of several that are equally near, may be known by its name only."""
        target, score = self.design.pick(found, certain, body.source_file)
        if target is None and len(names := {self.label(use.nid) for use in found}) == 1:
            target = self.design.stubs.get(names.pop())
        return target, score

    def class_named(self, name: str, call: dict, body: _Body) -> tuple[str | None, float]:
        """The class that the factory creates for a string. Of several, it should be
        the one that the name means where the call is: `import test_pkg::*;`."""
        if name not in self.classes:
            return self.design.stubs.get(name), 0.85
        visible, _ = self.type_named(call, name, body)
        target, score = self.design.pick(visible if len(visible) == 1 else tuple(map(_Use, self.classes[name])),
                                         True, body.source_file)
        return target, min(0.95, score)

    def type_named(self, call: dict, name: str, body: _Body) -> _Found:
        return self.design.receiver({**call, "sv_call": "static", "sv_type": name, "sv_fields": ()},
                                    body.this, body.place)

    def argument(self, text: str, call: dict, body: _Body) -> dict:
        """The object that an argument names, such as ``agent.mon.ap``, in the
        form that the resolution has for the object of a call."""
        path, named = _path(text) or [""], {"sv_call": "member", "caller_nid": body.caller}
        name, bracket, dims = path[0].partition("[")
        local = None if text.startswith("this.") else call.get("sv_locals", {}).get(name)
        if local is None:
            return {**named, "sv_fields": path}
        element = local.removesuffix(bracket + dims)
        is_object = element + bracket + dims == local and not element.endswith("[]")
        return {**named, "sv_type": element if is_object else "", "sv_fields": path[1:]}

    def text(self, argument: str, body: _Body) -> str:
        """What a string argument spells out. It may be the name of a constant."""
        return _literal(self.design.constant(argument, body.caller) if re.fullmatch(r"[\w:]+", argument) else argument)

    def object_type(self, text: str, call: dict, body: _Body) -> _Found:
        """The class that ``my_seq::type_id::get()``, ``my_seq::get_type()``,
        ``seq.get_type()`` or ``seq`` stands for."""
        if match := re.fullmatch(r"(.+?)::(?:type_id::get|get_type)(?:\(\))?", text):
            return self.type_named(call, match[1], body)
        named = self.argument(text.removesuffix("()").removesuffix(".get_type"), call, body)
        return self.design.receiver(named, body.this, body.place)

    def is_library(self, nid: str) -> bool:
        """Whether UVM itself declares this. A project may call its classes uvm_* too."""
        if not self.design.is_declared(nid):
            return self.label(nid).startswith("uvm_")
        if nid not in self.library:
            scopes = [nid]
            for scope in scopes:
                scopes += [outer for outer in self.design.around(scope) if outer not in scopes]
            self.library[nid] = "uvm_pkg" in map(self.label, scopes)
        return self.library[nid]

    def is_ours(self, methods: tuple[_Use, ...]) -> bool:
        """Whether a method is declared outside of the library."""
        return any(not self.is_library(use.nid) for use in methods)

    def is_run_by(self, heir: str, method: str, place: int) -> bool:
        """Whether the objects of a derived class run a method of the class at ``place``
        of its lineage. One that replaces the method has to call ``super`` for that."""
        name = _name(self.design.nodes.get(method, {}))
        nearer = [own for use in self.design.lineage(self.design.own(heir))[0][:place]
                  for own in self.design.declared(name, use.nid, _METHODS, True)]
        return name == "new" or all((own, name) in self.handed_up for own in nearer)

    # -- links ---------------------------------------------------------------

    def links(self, call: dict, body: _Body) -> Iterator[_Link]:
        return chain(self.handing(call, body), self.known_call(call, body))

    def known_call(self, call: dict, body: _Body) -> Iterator[_Link]:
        """What a call into the library stands for."""
        callee, arguments = call["callee"], split_arguments(call.get("sv_arguments", "()"))
        if call["sv_call"] == "member" and callee in _REGISTER_CALLS:
            return self.access(call, body)
        if "sv_arguments" not in call:
            return iter(())
        if re.match("run_test|create_|[gs]et_config_|.*override", callee):
            relation, (found, _) = self.design.callee(call)
            if relation == "calls" and self.is_ours(found):
                return iter(())  # the project has a function of this name
        if "override" in callee:
            return self.override(call, arguments, body)
        if callee in ("new", "create"):
            return self.creation(call, arguments, body)
        if callee in ("connect", "set_sequencer"):
            return self.connection(call, arguments, body)
        if callee == "run_test" or callee.startswith("create_"):
            return self.creation_by_name(call, arguments, body)
        if re.search(r"_callbacks(_exit_on)?$", callee):
            return self.callback(call, arguments, body)
        if callee == "start" or call["sv_call"] == "macro":
            return self.sequence(call, body)
        return self.configuration(call, arguments, body)

    def creation(self, call: dict, arguments: dict[str, str], body: _Body) -> Iterator[_Link]:
        """``drv = my_drv::type_id::create("drv", this)`` or ``drv = new("drv", this)``."""
        if call["callee"] == "new":
            found, certain = self.design.receiver(call, body.this, body.place)
        elif call["sv_type"].endswith("::type_id"):
            found, certain = self.type_named(call, call["sv_type"].removesuffix("::type_id"), body)
        else:
            return  # some other create()
        target, score = self.the(found, certain, body)
        if target is None:
            return
        name = self.text(arguments.get("0", arguments.get("name", "")), body)
        parent = arguments.get("1", arguments.get("parent", ""))
        is_component = self.is_component(target)
        if is_component is None and parent == "this":
            # Without the base class, only the parent tells a component from an object.
            is_component, score = True, min(score, 0.85)
        asked = target if call["callee"] != "new" else None
        # UVM names a register by the blocks that hold it, `uart_reg_block.ctrl`.
        if is_component or self.names(target) & _REGISTERS and self.names(body.owner) & _REGISTER_BLOCKS:
            yield self.part(target, score, name, parent, asked, call, body)
        elif self.design.is_declared(target):
            yield _Link(body.user, "calls", target, score, {"context": "call"}, asked, name=name)

    def part(self, target: str | None, score: float, name: str, parent: str, asked: str | None, call: dict,
             body: _Body) -> _Link:
        """``drv::type_id::create("m_drv", m_agent)`` puts a component into another one than this."""
        holder, sure = self.the(*self.object_type(parent, call, body), body)
        if holder is None or self.is_library(holder):
            holder, sure = body.owner, 1.0
        extra = {"instance": name} if name else {}
        return _Link(holder, "instantiates", target, min(score, sure), extra, asked, name=name)

    def creation_by_name(self, call: dict, arguments: dict[str, str], body: _Body) -> Iterator[_Link]:
        """``run_test("smoke_test")``: the factory finds the class by its name."""
        asked = arguments.get("0", arguments.get("requested_type", arguments.get("requested_type_name", "")))
        if call["callee"].endswith("_by_type"):
            target, score = self.the(*self.object_type(asked, call, body), body)
            if self.label(target or "") in _PROXIES:
                return  # a variable, which may stand for any class
        else:
            target, score = self.class_named(self.text(asked, body), call, body)
        if "object" in call["callee"]:
            if target and self.design.is_declared(target):
                yield _Link(body.user, "calls", target, score, {"context": "call"}, target)
            return
        # create_component(type, name) and create_component_by_name(type, path, name, parent)
        name = "uvm_test_top" if call["callee"] == "run_test" else self.text(
            arguments.get("2" if "_by_" in call["callee"] else "1", arguments.get("name", "")), body)
        yield self.part(target, score, name, arguments.get("3", arguments.get("parent", "")), target, call, body)

    def override(self, call: dict, arguments: dict[str, str], body: _Body) -> Iterator[_Link]:
        """The factory is told to create another class than the one asked for."""
        chosen: list[tuple[str | None, float]] = []
        texts = [arguments[name] for name in _OVERRIDE_ARGUMENTS if name in arguments]
        if call["sv_call"] == "static":
            chosen.append(self.the(*self.type_named(call, call["sv_type"].removesuffix("::type_id"), body), body))
        elif not call["callee"].endswith("_by_type"):
            if call["callee"] == "set_inst_override":  # (path, original, replacement) of a component
                texts = texts[1:] + texts[:1]
            chosen, texts = [self.class_named(self.text(name, body), call, body) for name in texts[:2]], texts[2:]
        name = ""
        for text in texts:
            found, certain = self.object_type(text, call, body)
            if found or re.search(r"::(get_type|type_id::get)\b", text):
                chosen.append(self.the(found, certain, body))
            else:  # a flag or a path, `env.agent.drv*`
                name = name or self.text(text, body).rpartition(".")[2]
        chosen = [(None if self.label(target or "") in _PROXIES else target, score) for target, score in chosen]
        (original, score), (replacement, sure) = [*chosen, (None, 1.0), (None, 1.0)][:2]
        yield _Link(body.user, "overrides", original, score, replacement=replacement, name=name)
        yield _Link(body.user, "references", replacement, sure, {"context": "type"})

    def connection(self, call: dict, arguments: dict[str, str], body: _Body) -> Iterator[_Link]:
        """``agent.mon.ap.connect(scb.imp)`` ties the two classes that have the ports,
        and ``ral.default_map.set_sequencer(agent.sqr, adapter)`` sends the accesses
        to the registers of ral through the agent."""
        found, certain = self.design.receiver(call, body.this, body.place)
        if call["callee"] == "set_sequencer":
            # That of a sequence is no connection. The library declares `default_map`.
            if call.get("sv_fields", ())[-1:] != ["default_map"] and "uvm_reg_map" not in {
                    self.label(use.nid) for use in found}:
                return
        elif self.is_ours(self.design.members_of(found, "connect", _METHODS, certain)[0]):
            return
        other = self.argument(arguments.get("0", arguments.get("provider", arguments.get("sequencer", ""))), call, body)
        (source, port, score), (target, provider, sure) = self.holder(call, body), self.holder(other, body)
        if source and target:
            score = min(score, sure)
            # Most ports send. A driver asks its sequencer for the next item, though.
            kind = self.design.field_type(_plain(port), _Use(source))[0].partition("#")[0] or port
            is_pull = call["callee"] == "set_sequencer" or re.search(r"seq_item|_(get|peek|pull)_", kind)
            extra = {"context": "pull"} if is_pull else {}
            link = _Connection(source, port, target, provider, score, extra, body.site)
            self.connections.append(link)
            for use in self.design.lineage(_Use(source))[0]:
                self.leaving.setdefault((use.nid, _plain(port)), []).append(link)
            yield _Link(source, "connects_to", target, score, extra)

    def holder(self, call: dict, body: _Body) -> tuple[str | None, str, float]:
        """The class with the port that a path such as ``agent.mon.ap`` ends at,
        the port's name there, and how sure that is. The port of a FIFO or of
        another part from the library belongs to the class around it, and so does
        that of a part which a class outside the scan declares."""
        steps = list(call.get("sv_fields", ()))
        owners, certain = self.design.receiver({**call, "sv_fields": ()}, body.this, body.place)
        place = 0 if "sv_type" in call else body.place
        while len(steps) > 1 and owners:
            inner, sure = self.design.field(steps[0], owners, certain, place)
            if inner and self.is_library(inner[0].nid):
                break
            if not inner and not self.is_uvm(self.names(owners[0].nid)):
                certain = False
                break
            owners, certain, place = inner, sure, 0
            steps.pop(0)
        holder, score = self.the(owners, certain, body)
        return holder if any(steps) else None, ".".join(steps), score

    def sequence(self, call: dict, body: _Body) -> Iterator[_Link]:
        """``seq.start(sqr)`` runs ``seq.body()``. So do the `uvm_do macros, which
        create the sequence or the item first."""
        found, certain = self.design.receiver(call, body.this, body.place)
        arguments = split_arguments(call.get("sv_arguments", "()"))
        if not arguments:
            return  # a sequence needs a sequencer
        steps = _STARTED
        with_hooks = arguments.get("3", arguments.get("call_pre_post", "1"))
        if call["callee"] != "start" or re.fullmatch(r"(1?'[bdh]?\s*)?0", with_hooks):
            steps = ("pre_start", "body", "post_start")  # it runs as a part of another sequence
        if call["callee"].startswith(("uvm_do", "uvm_rand_send")):
            steps = (*RANDOMIZE_HOOKS, *steps)
        if call["callee"].startswith(("uvm_do", "uvm_create")):
            target, score = self.design.pick(found, certain, body.source_file)
            yield _Link(body.user, "calls", target, min(0.95, score), {"context": "call"}, target)
            if call["callee"].startswith("uvm_create"):
                return
        if self.is_ours(self.design.members_of(found, "start", _METHODS, certain)[0]):
            return
        if call["sv_call"] == "super" and not call.get("sv_fields") and body.this:
            found, certain = (body.this,), True  # the object runs its own body()
        yield from self.started(found, certain, body, steps, call["sv_call"] == "macro")

    def started(self, found: tuple[_Use, ...], certain: bool, body: _Body, steps: tuple[str, ...],
                is_macro: bool = False) -> Iterator[_Link]:
        """The body() of a sequence, and what the project has it do before and after that."""
        found, certain = self.design.real(found, certain)
        asked = found[0].nid if len(found) == 1 else None
        for name in steps:
            methods, sure = self.run(found, name, certain)
            target, score = self.design.pick(methods, sure, body.source_file)
            # An object of a derived class runs what that class has.
            score = min(0.85 if any((use.nid, name) in self.varied for use in found) else 0.95, score)
            extra = {"context": "call", **self.design.received(methods)}
            yield _Link(body.user, "calls", target, score, extra, asked, name)
        if asked and self.design.is_declared(asked) and not self.is_library(asked) \
                and not self.design.declared("body", asked, _METHODS, True) \
                and (self.is_sequence(asked) or not is_macro):
            # Many sequences may share the body() of their base class. This is the one.
            yield _Link(body.user, "calls", asked, 0.95 if certain else 0.85, {"context": "start"})

    def run(self, found: tuple[_Use, ...], name: str, certain: bool = True) -> _Found:
        """The method that a sequence runs as ``name``. What the library has around
        body() does nothing."""
        methods, certain = self.design.members_of(found, name, _METHODS, certain)
        return methods if name == "body" or self.is_ours(methods) else (), certain

    def register(self, call: dict, body: _Body) -> tuple[str | None, float]:
        """The part of a register model that a call is made on, or is given. To the
        library, one register is like another. What tells them apart is the class of
        ``ctrl``."""
        target, score = self.the(*self.design.receiver(call, body.this, body.place), body)
        if target is not None and (self.label(target) in _REGISTERS or self.names(target) & _REGISTER_FIELDS):
            # A field belongs to its register, a plain uvm_reg to its block.
            target, name, _ = self.holder(call, body)
            if target is not None:
                target = self.behind(target, name, body) or target
        is_other = target is not None and target != body.owner and self.names(target) & _REGISTERS
        return target if is_other else None, score

    def behind(self, block: str, name: str, body: _Body) -> str | None:
        """The register of a field that a block has a handle to. Generators write
        ``en = ctrl.en;``, so that ``ral.en`` stands for ``ral.ctrl.en``."""
        for use in self.design.lineage(_Use(block))[0]:
            path = self.design.facts.get(use.nid, {}).get("handles", {}).get(name.partition("[")[0])
            if path is not None:
                return self.holder({"sv_call": "", "sv_fields": path}, _Body(block, body.site, use))[0]
        return None

    def access(self, call: dict, body: _Body) -> Iterator[_Link]:
        """``ral.ctrl.write(status, value)``."""
        yield _Link(body.user, _REGISTER_CALLS[call["callee"]], *self.register(call, body))

    def handing(self, call: dict, body: _Body) -> Iterator[_Link]:
        """``csr_wr(ral.ctrl, value)``. What a task, a macro or a constructor does with
        the register is for its name to say, so the link has that."""
        scope = "`" if call["sv_call"] == "macro" else f"{call['sv_type']}::" if call["sv_call"] == "static" else ""
        extra = {"context": "argument", "argument_of": scope + call["callee"]}
        for path in call.get("sv_handed", ()):
            target, score = self.register(self.argument(path, call, body), body)
            yield _Link(body.user, "references", target, score, extra)

    def callback(self, call: dict, arguments: dict[str, str], body: _Body) -> Iterator[_Link]:
        """```uvm_do_callbacks(my_drv, my_cb, pre_send(this, item))``."""
        found, certain = self.type_named(call, arguments.get("1", ""), body)
        method = str(len(arguments) - (2 if call["callee"].endswith("_exit_on") else 1))
        name = arguments.get(method, "").partition("(")[0]
        methods, certain = self.design.members_of(found, name, _METHODS, certain)
        target, score = self.design.pick(methods, certain, body.source_file)
        extra = {"context": "call", **self.design.received(methods)}
        yield _Link(body.user, "calls", target, min(0.85, score), extra)

    def written_out(self, call: dict, body: _Body) -> tuple[str, _Lookup]:
        """``uvm_config_db#(virtual bus_if)`` for ``typedef uvm_config_db#(virtual bus_if) bus_db; bus_db::set(...)``,
        and what the names in it mean."""
        name, lookup = call.get("sv_type", ""), self.design.scope_of(call, body.this, body.place)
        for use in self.design.find_type(name, lookup)[0] if name else ():
            if alias := self.design.facts.get(use.nid, {}).get("alias"):
                return alias, partial(self.design.near, use)
        return name, lookup

    def configuration(self, call: dict, arguments: dict[str, str], body: _Body) -> Iterator[_Link]:
        """Those who write and read an entry of the database meet in its node."""
        action, _, short = call["callee"].partition("_config_")  # set_config_int
        written, lookup = self.written_out(call, body)
        database, _, parameters = written.partition("#")
        database = database.rpartition("::")[2]
        if database.removeprefix("uvm_config_") in _CONFIG_TYPES:
            database, short = "uvm_config_db", database.removeprefix("uvm_config_")
        relation, place = _CONFIG_CALLS.get(database, {}).get(action, ("", ""))
        name = arguments.get(place, arguments.get("field_name", arguments.get("name", "")))
        if len(choice := _split(name, "?")) == 2:  # is_main ? "vif" : {"vif_", block}
            for name in _split(choice[1], ":"):
                for link in self.configuration(call, {**arguments, place: name}, body):
                    score = min(0.85, link.score) if link.name else link.score  # the type is the same in both
                    yield _Link(link.source, link.relation, link.target, score, link.extra, name=link.name)
            return
        name = self.text(name, body)
        given = split_arguments(parameters)
        type_name = _CONFIG_TYPES.get(short) or given.get("0", given.get("T", ""))
        if not relation or not name or not type_name:
            return
        if name == "default_sequence" and relation == "writes_to":
            # The sequencer creates it, and randomizes and starts it when the phase begins.
            started, certain = self.object_type(arguments.get("3", arguments.get("value", "")), call, body)
            links = list(self.started(started, certain, body, (*RANDOMIZE_HOOKS, *_STARTED)))
            if any(link.target for link in links):
                yield from links
                return
        found, certain = self.design.find_type(type_name, lookup)
        if any(not use.nid for use in found):
            return  # a type parameter, and nothing says what it stands for
        texts = [type_name, *(str(self.design.facts.get(use.nid, {}).get("alias", "")) for use in found)]
        found, certain = self.design.real(found, certain)
        target, score = self.the(found, certain, body)
        if not found:
            score = 1.0  # `bit [31:0]` is what it says
        elif len({self.label(use.nid) for use in found}) == 1:
            is_virtual = _kind(self.design.nodes[found[0].nid]) == "interface" \
                or any(text.startswith("virtual ") for text in texts)
            type_name = "virtual " * is_virtual + self.label(found[0].nid)
        # `{"vif_", i}` and `$sformatf("vif_%0d", i)` make the same names, but "vif" is not "VIF".
        plain = _FORMAT.sub("%", name)
        entry = make_id("config_db", decl_salt(f"{target or type_name} {plain}"), plain)
        self.settings[entry] = target or type_name, plain
        node = self.entries.setdefault(entry, {
            "id": entry, "label": "", "file_type": "code", "source_file": "", "source_location": "",
            "confidence_score": 1.0, "metadata": {"language": "systemverilog", "kind": "config_db"},
        })
        # Only some of those who name a type outside the scan may say that it is virtual.
        node["label"] = max(node["label"], f"config_db {name} ({type_name})", key=lambda label: (len(label), label))
        yield _Link(body.user, relation, entry, score, name=name)
        yield _Link(entry, "references", target, score, {"context": "type"})

    def spelled_out(self, link: _Link) -> Iterator[_Link]:
        """Who reads ``$sformatf("vif%0d", i)`` reads what others write as "vif0" and "vif1"."""
        type_name, _ = self.settings[link.target or ""]
        for entry, (other, name) in self.settings.items():
            if other == type_name and is_made_by(link.name, name):
                yield _Link(link.source, link.relation, entry, min(0.85, link.score))

    # -- what the library does -----------------------------------------------

    def onwards(self, holder: str | None, port: str) -> Iterator[_Connection]:
        """The connections that lead on from a port, one behind the other."""
        seen, ports = set(), [(holder, _plain(port))]
        while ports:
            holder, port = ports.pop()
            if holder is None or (holder, port) in seen:
                continue
            seen.add((holder, port))
            # A connection made for a base class or a derived one counts too.
            for link in (link for use in self.design.lineage(_Use(holder))[0]
                         for link in self.leaving.get((use.nid, port), ()) if use.nid in (holder, link.source)):
                yield link
                ports.append((link.target, _plain(link.provider)))

    def ends(self) -> Iterator[tuple[_Connection, _Connection]]:
        """The port of an agent often only hands on what its monitor sends. The first and
        the last connection of each such way, from the monitor to the scoreboard."""
        behind = {link: list(self.onwards(link.target, link.provider)) for link in self.connections}
        inner = {link for way in behind.values() for link in way}
        for first, way in behind.items():
            if first not in inner and first.source != first.target:
                yield from ((first, last) for last in way if not behind[last])

    def subscribers(self, call: dict, body: _Body) -> Iterator[_Use]:
        """The methods that the write() to an analysis port ends in."""
        for link in self.onwards(*self.holder(call, body)[:2]):
            kind = self.design.field_type(_plain(link.provider), _Use(link.target))[0].partition("#")[0]
            kind = kind.rpartition("::")[2]
            if kind.startswith("uvm_analysis_imp"):
                name = "write" + kind.removeprefix("uvm_analysis_imp")
            elif link.provider == "analysis_export" and not kind:
                name = "write"  # of a uvm_subscriber
            else:
                continue
            yield from self.design.members_of((_Use(link.target),), name, _METHODS, link.score == 1)[0][:1]


def resolve_uvm(design: _Design, per_file: list, all_nodes: list[dict], all_edges: list[dict]) -> None:
    """Add the edges that the UVM calls of a scan stand for."""
    # A file that changed comes first in an update. Which of two sites is the first one must not depend on that.
    known = sorted((call for result in per_file for call in result.get("raw_calls") or () if "sv_call" in call),
                   key=lambda call: str(call["source_file"]))
    calls = [call for call in known if {"sv_arguments", "sv_handed"} & call.keys() or call["callee"] in _REGISTER_CALLS]
    if not calls or not any("names_uvm" in facts for facts in design.facts.values()):
        return
    testbench = _Testbench(design, {(call["caller_nid"], call["callee"]) for call in known
                                    if call["sv_call"] == "super"})
    asked: dict[str, list[_Link]] = {}  # class -> where the factory is asked for one, or its object runs
    # class -> its replacements, and for objects of which name -> the classes that say so, and where
    replaced: dict[str, dict[tuple[str, str], dict[str, dict]]] = {}
    edges: list[dict] = []
    patterns: list[tuple[_Link, dict]] = []  # where names of config_db entries are made at run time
    # An object that a class creates by itself is a call that is known already.
    made = {nid: design.class_around(nid) for nid, node in design.nodes.items() if _kind(node) == "constructor"}
    seen: dict[tuple, dict] = {
        (edge["source"], "calls", made.get(edge["target"]) or edge["target"], "None",
         edge["source_file"], edge["source_location"]): edge
        for edge in all_edges if edge["relation"] == "calls"}

    def add(link: _Link, site: dict) -> None:
        if link.asked:
            asked.setdefault(link.asked, []).append(link)
        if link.target is None:
            return
        if link.replacement:
            sites = replaced.setdefault(link.target, {}).setdefault((link.replacement, link.name), {})
            user = design.class_around(link.source) or ""
            sites[user] = min(site, sites.get(user, site), key=in_order)
        if link.source == link.target:
            return
        if (*link.key, *site.values()) in seen:
            only_if_same(seen[*link.key, *site.values()], link.extra)
            return
        # One that is put together from strings may be any name.
        if link.target in testbench.settings and _is_numbered(link.name):
            patterns.append((link, site))
        target = design.runs(link.target, link.source) if link.extra.get("context") == "call" else link.target
        seen[*link.key, *site.values()] = edge = {
            "source": link.source, "target": target, "relation": link.relation,
            "confidence": "EXTRACTED" if link.score == 1 else "INFERRED", "confidence_score": link.score,
            "weight": 1.0, **site, **link.extra,
        }
        edges.append(edge)

    def place(item: dict) -> dict[str, str]:
        return {"source_file": str(item["source_file"]), "source_location": str(item["source_location"])}

    def in_order(site: dict) -> tuple[str, ...]:
        return tuple(site.values())

    def replace(link: _Link, source: str, replacement: str, name: str, site: dict) -> None:
        """Let ``source`` have what the factory makes of a link to a class it was asked for."""
        if name and link.name and "%" not in name + link.name and not fnmatchcase(link.name, name):
            return
        target: str | None = replacement
        extra = link.extra
        if link.method:
            methods, sure = testbench.run((_Use(replacement),), link.method)
            target, _ = design.pick(methods, sure, "")
            extra = {"context": "call"}
        if target != link.target:
            add(_Link(source, link.relation, target, 0.75, extra), site)

    writes = []
    for call in calls:
        nid = call["caller_nid"]
        around = design.class_around(nid)
        body = _Body(nid, place(call), design.own(around) if around else None)
        links = list(testbench.links(call, body))
        for link in links:
            add(link, body.site)
        if call["callee"] == "write":
            writes.append((call, body))
        known = {body.meaning(link) for link in links}
        for heir, distance in testbench.heirs.get(around or "", ()):
            if not testbench.is_run_by(heir, nid, distance):
                continue
            inherited = _Body(nid, place(design.nodes[heir]), design.own(heir), distance)
            for link in testbench.links(call, inherited):
                if inherited.meaning(link) not in known:
                    add(link, inherited.site)
    for first, last in testbench.ends():
        add(_Link(first.source, "connects_to", last.target, min(0.95, first.score, last.score), first.extra), last.site)
    for link, site in patterns:
        for other in testbench.spelled_out(link):
            add(other, site)
    for call, body in writes:
        for use in testbench.subscribers(call, body):
            extra = {"context": "port", **design.received((use,))}
            add(_Link(body.caller, "calls", use.nid, 0.85, extra), body.site)
    # The library calls every test so, though its class is often named on the command line only.
    holders = {"uvm_test_top", *(str(edge["instance"]) for edge in edges if "instance" in edge)}
    for original in replaced:
        chosen: dict[tuple[str, str], dict[str, dict]] = {}
        todo = [original]
        for cls in todo:  # a replacement may be replaced itself
            for new, sites in replaced.get(cls, {}).items():
                if new[0] != original and new not in chosen:
                    chosen[new] = sites
                    todo.append(new[0])
        makers: dict[str, list[_Link]] = {}
        for link in asked.get(original, ()):
            makers.setdefault(design.class_around(link.source) or "", []).append(link)
        is_choice = len({cls for cls, _ in chosen}) <= _MAX_REPLACEMENTS
        for (replacement, name), sites in chosen.items():
            if name.endswith("*") and not any(fnmatchcase(link.name, name) for link in asked.get(original, ())) \
                    and any(fnmatchcase(holder, name) or is_made_by(holder, name.strip("*")) for holder in holders):
                name = ""  # `env.agent1*` means the parts of agent1 as well
            bases = {user: [use.nid for use in design.lineage(design.own(user))[0][1:]] for user in sites}
            # A test that overrides what its base class creates has the replacement. The base class has not.
            for user, site in sites.items():
                for link in (link for base in bases[user] for link in makers.get(base, ())):
                    replace(link, user, replacement, name, site)
            for maker, links in makers.items() if is_choice else ():
                if elsewhere := [site for user, site in sites.items() if maker not in bases[user]]:
                    for link in links:
                        replace(link, link.source, replacement, name, min(elsewhere, key=in_order))
    # `ral.ctrl.en.set(1); csr_update(ral.ctrl);`: the build keeps one link between a
    # method and a register, and one with two places says more than a write alone. The
    # write goes last, or the build drops it as a repetition with less to say.
    edges.sort(key=lambda edge: "argument_of" not in edge)
    accessed = {(edge["source"], edge["target"]): edge["relation"]
                for edge in sorted(edges, key=lambda edge: edge["relation"]) if edge["relation"] in _ACCESSES}
    for edge in edges:
        if "argument_of" in edge and (relation := accessed.get((edge["source"], edge["target"]))):
            edge["relation"] = relation
            del edge["context"]
    all_nodes.extend(testbench.entries.values())
    all_edges.extend(edges)
