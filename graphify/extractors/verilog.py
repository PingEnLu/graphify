"""Verilog / SystemVerilog extractor (tree-sitter-systemverilog).

One walk over a file's syntax tree collects its declarations and what they
refer to. References are bound at the end of the walk, because a module, class
or typedef may be used above the line that declares it. A name that another file
may declare becomes a sourceless stub, and calls are only collected: what they
mean depends on base classes and imported packages. That is decided by
graphify.systemverilog_resolution, which reads what it needs besides the graph
from the ``_sv`` entry of a node. Nothing here depends on another file, so the
result can be cached for as long as this one does not change.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path

from tree_sitter import Node

from graphify.extractors.base import _file_stem, _make_id, _read_source_bytes, _read_text
from graphify.extractors.engine import _first_parse_error_line, _get_parser, _has_multiline_error
from graphify.ids import decl_salt

# What a design is built from. These names are global: any file may instantiate
# a module, whatever scope it was written in (IEEE 1800-2017, 3.13).
_SV_UNITS = {
    "module_declaration": "module",
    "interface_declaration": "interface",
    "program_declaration": "program",
    "checker_declaration": "checker",
    "udp_declaration": "primitive",
    "package_declaration": "package",
}

# The node that carries a unit's name, one level below its declaration.
_SV_HEADERS = {
    "module_ansi_header": "module",
    "module_nonansi_header": "module",
    "interface_ansi_header": "interface",
    "interface_nonansi_header": "interface",
    "program_ansi_header": "program",
    "program_nonansi_header": "program",
    "udp_ansi_declaration": "primitive",
    "udp_nonansi_declaration": "primitive",
}

_SV_CALLABLES = {
    "function_declaration": "function",
    "function_prototype": "function",
    "task_declaration": "task",
    "task_prototype": "task",
    "class_constructor_declaration": "constructor",
    "class_constructor_prototype": "constructor",
}

# Named verification items, each a member of the scope it is written in.
_SV_ITEMS = {
    "covergroup_declaration": "covergroup",
    "constraint_declaration": "constraint",
    "constraint_prototype": "constraint",
    "extern_constraint_declaration": "constraint",
    "property_declaration": "property",
    "sequence_declaration": "sequence",
}

_SV_INSTANTIATIONS = (
    "module_instantiation", "interface_instantiation", "program_instantiation",
    "udp_instantiation", "checker_instantiation",
)

_SV_IDENTIFIERS = ("simple_identifier", "escaped_identifier")

# Where a declaration keeps its ``data_type``, and where its names.
_SV_TYPE_WRAPPERS = ("data_type_or_implicit", "data_type_or_void", "variable_port_header", "variable_port_type",
                     "net_port_header", "net_port_type", "input_declaration", "output_declaration")
_SV_NAME_LISTS = ("list_of_variable_decl_assignments", "list_of_net_decl_assignments",
                  "list_of_tf_variable_identifiers")

# Classes the language itself provides (9.7, clause 15).
_SV_BUILTIN_CLASSES = frozenset({"mailbox", "process", "semaphore", "std"})

# What `uvm_component_utils(drv), and the macros that projects build on it,
# declare in a class. A parameterized class has no name for the factory.
_UVM_DECLARES = {
    re.compile(r"\w*(?<!_field)_utils(_begin)?|uvm_(object|component)_registry"):
        ("get_type", "get_object_type", "create"),
    re.compile(r"\w*(?<!_field)(?<!_param)_utils(_begin)?|uvm_type_name_decl"): ("get_type_name", "type_name"),
}

# Calls and macros by which a UVM testbench creates its parts and ties them
# together. graphify.uvm_resolution needs them with their arguments.
_UVM_CALLS = {
    how: re.compile(pattern) for how, pattern in {
        "static": r"create|set|get|exists|wait_modified|(read|write)_by_name|set_(type|inst)_override",
        "member": r"connect|start|run_test|set_sequencer|(create|set)_\w+_by_(type|name)|set_(type|inst)_override",
        "bare": r"run_test|create_(object|component)|set_(type|inst)_override(_by_type)?|[sg]et_config_\w+",
        "macro": r"uvm_(do|create|send|rand_send)(_\w+)?",
    }.items()
}
_UVM_PORT = re.compile(r"(uvm_pkg::)?uvm_\w+_port\b")
_FIELD = re.compile(rb"[\w\]]\s*\.\s*[a-zA-Z_]")  # `ral.ctrl`, but neither `.ptr(x)` nor `1.5`
_SV_ASSERTED = re.compile(rb"\b(?:property|sequence)\s+(\w+)")


# What tools accept but the grammar does not. The parser gives up on the rest of
# the module or class around it, so it is rewritten first, on the same lines.
_SV_QUIET = rb'//[^\n]*|/\*.*?(?:\*/|\Z)'
_SV_STRING = rb'"(?:\\.|[^"\\\n])*"?'
_SV_INCLUDE = rb'`include\s*(?:"[^"\n]*"|<[^>\n]*>)'
# A design without UVM may well have a `connect()` and a `start()` of its own. A
# comment may name anything.
_UVM_NAME = re.compile(_SV_QUIET + rb"|\b(uvm_\w|type_id\s*::)", re.S)
# An `include in a list of ports, parameters or connections, and a list that ends
# with a comma.
_SV_LIST_INCLUDE = re.compile(
    _SV_QUIET + rb"|" + _SV_STRING + rb"|([(,](?:\s|" + _SV_QUIET + rb")*+(?:\)|"
    + _SV_INCLUDE + rb"(?:\s|" + _SV_QUIET + rb"|" + _SV_INCLUDE + rb")*+\)?))", re.S)
# `ifdef DBG , output d `endif ): directives in front of a comma or the end of a list.
_SV_CONDITION = rb"`(?:(?:ifn?def|elsif)\s+\w+|else|endif)\b"
_SV_CONDITIONS = re.compile(_SV_CONDITION + rb"(?:\s|" + _SV_QUIET + rb"|" + _SV_CONDITION + rb")*+", re.S)
# `extern function build();` does not say `void`.
_SV_BARE_PROTOTYPE = re.compile(
    rb'(\b(?:extern|import\s+"DPI(?:-C)?")[^;()]{1,200}?\bfunction\s+)(?!new\b)(?=[\w$]+\s*[(;])')
# `r.addr == limit[cfg.a][cfg.b]` in a constraint: every dot in an index doubles
# the ways to read it. `\bus[a.b] ` is a name (5.6.1).
_SV_INDEX = re.compile(rb"\\\S+|\[[^\[\]();,\"`\n]*\]")
# `STR(`CORE.`MEM): a path of macros.
_SV_MACRO_PATH = re.compile(rb"(?<=[\w)])\.`(?=[A-Za-z_])")
# `ICG_CELL u_gate (...);, `CELL(X2) u_and (...); and bind `CORE checker u_chk (...);:
# as an escaped name (5.6.1) the macro keeps its backquote, and refer() leaves it out.
_SV_MACRO_NAME = re.compile(
    rb"\b(bind[ \t]+)(`\w+(?:\([^()\n]*\))?)|^([ \t]*)"
    rb"(?!`(?:define|undef|ifn?def|elsif|else|endif|include|line|timescale|uvm_\w+)\b)(`\w+(?:\([^()\n]*\))?)"
    rb"(?=[ \t]*\#\s*\(|[ \t]+(?!(?:property|if|for|foreach|case[xz]?|while|repeat|wait|assert|assume|cover)\b)"
    rb"\w+[ \t]*(?:\[[^\]\n]*\][ \t]*)*\()", re.M)
# `ASSERT(Ack_A, req |-> ##[1:3] ack): a macro takes any text, the grammar only
# expressions. `req && ack` reads the same names, and coverage items have none.
_SV_MACRO_CALL = re.compile(_SV_QUIET + rb"|" + _SV_STRING + rb"|(`\w+\s*\()|(\()|(\))", re.S)
_SV_DELAY = rb"##\s*(?:\[[^\[\]]*\]|\w+|\([^()]*\))"
_SV_SEQUENCE = re.compile(rb"\|[-=]>(?:\s*" + _SV_DELAY + rb")?|" + _SV_DELAY)
_SV_COVERAGE = re.compile(rb"\b(?:coverpoint|bins)\b")


def _hide_includes(place: re.Match) -> bytes:
    """Comments instead of the `include lines, which visit_include reads, and no
    comma in front of the closing parenthesis."""
    if place[1] is None:
        return place[0]
    hidden = re.sub(_SV_QUIET + rb"|`(" + _SV_INCLUDE[1:] + rb")",
                    lambda token: b"/*\x01" + token[1] + b"*/" if token[1] else token[0], place[0], flags=re.S)
    return b" " + hidden[1:] if hidden[:1] == b"," and hidden[-1:] == b")" else hidden


def _blank(text: bytes) -> bytes:
    return re.sub(rb"[^\n\\]", b" ", text)


def _hide_conditions(run: re.Match) -> bytes:
    """Blanks for the directives where the grammar expects the next port."""
    return _blank(run[0]) if run.string[run.end():run.end() + 1] in (b",", b")", b";") else run[0]


def _plain_arguments(source: bytes) -> bytes:
    """``source`` with expressions as the arguments of its macros."""
    parts, done, start, depth = [], 0, 0, 0
    for token in _SV_MACRO_CALL.finditer(source):
        if not depth:
            start, depth = token.end(), int(token[1] is not None)
        elif token.lastindex:
            depth += -1 if token[3] else 1
            if not depth:
                text = source[start:token.start()]
                parts += source[done:start], _blank(text) if _SV_COVERAGE.search(text) else _SV_SEQUENCE.sub(
                    lambda operator: b"&&" + _blank(operator[0][2:]), text)
                done = token.start()
    return b"".join([*parts, source[done:]])


def _readable(source: bytes) -> bytes:
    source = _SV_CONDITIONS.sub(_hide_conditions, source.replace(b"\r\n", b"\n"))
    source = _SV_LIST_INCLUDE.sub(_hide_includes, source)
    source = _SV_BARE_PROTOTYPE.sub(rb"\1void ", source)
    source = _SV_INDEX.sub(lambda index: index[0] if index[0][:1] == b"\\" else re.sub(
        rb"(?<=\w)\.(?=[A-Za-z_])", b"_", index[0]), source)
    source = _SV_MACRO_NAME.sub(
        lambda macro: (macro[1] or macro[3]) + b"\\" + re.sub(rb"\s", b"", macro[2] or macro[4]) + b" ",
        _SV_MACRO_PATH.sub(b"__", source))
    return _plain_arguments(source) if _SV_SEQUENCE.search(source) or _SV_COVERAGE.search(source) else source


def _child(node: Node | None, *types: str) -> Node | None:
    """First direct child of one of ``types``."""
    if node is not None:
        for child in node.children:
            if child.type in types:
                return child
    return None


def _ident(node: Node | None, source: bytes) -> str:
    """An identifier's name; ``\\bus `` and ``bus`` are the same name (5.6.1)."""
    if node is None:
        return ""
    text = _read_text(node, source)
    return text[1:].rstrip() if text.startswith("\\") else text


def _line(node: Node) -> int:
    """Line of a declaration, past the ``(* attributes *)`` in front of it."""
    for child in node.children:
        if child.type in _SV_HEADERS:
            return _line(child)
        if child.type != "attribute_instance":
            return child.start_point[0] + 1
    return node.start_point[0] + 1


def _dims(node: Node) -> str:
    """``[]`` for every array dimension written directly under ``node``."""
    return "[]" * sum(child.type.endswith("dimension") for child in node.children)


def _declared_type(node: Node | None) -> Node | None:
    """The ``data_type`` that a variable, net, port or function is declared with."""
    while node is not None and node.type != "data_type":
        node = _child(node, "data_type", *_SV_TYPE_WRAPPERS)
    return node


def _type_name(node: Node | None, source: bytes) -> str:
    """The user-defined type a type node names, ``""`` for a built-in one.

    ``virtual bus_if.master`` names the interface ``bus_if``: what follows the
    dot is a modport. ``pkg::queue #(int)::entry_t`` is ``pkg::queue::entry_t``.
    """
    names: list[str] = []
    stack = [node] if node is not None else []
    while stack and (current := stack.pop()).type != ".":
        if current.type in _SV_IDENTIFIERS:
            names.append(_ident(current, source))
        elif current is node or current.type in ("class_type", "class_scope", "package_scope"):
            stack.extend(reversed(current.children))
    return "" if names and names[0] in _SV_BUILTIN_CLASSES else "::".join(names)


def _text(nodes: list[Node], source: bytes) -> str:
    """What the nodes say, without comments and with a space only where two
    words meet: ``fifo #( item )`` and ``fifo#(item)`` are the same type."""
    text = ""
    stack = nodes[::-1]
    while stack:
        current = stack.pop()
        if current.child_count:
            stack.extend(reversed(current.children))
        elif not current.type.endswith("comment") and current.type != "interface":  # `virtual interface bus_if`
            word = _read_text(current, source)
            text += f" {word}" if text[-1:].isalnum() and word[:1].isalnum() else word
    return text


def _type_text(node: Node | None, source: bytes) -> str:
    """The type with its arguments, ``pkg::fifo#(item,.D(drv))``: what the type
    parameters of the class stand for depends on them."""
    if node is None or not _type_name(node, source):
        return ""
    if node.type in _SV_IDENTIFIERS:
        return _ident(node, source)
    named = list(takewhile(lambda child: child.type != ".", node.children))  # a modport follows the dot
    return _text([child for child in named if child.type in (
        "class_type", "class_scope", "parameter_value_assignment", "::", *_SV_IDENTIFIERS)], source).removesuffix("::")


def _arguments(call: Node | None) -> Node | None:
    """The list of what a call or a macro is given. ``find``, ``exists`` and the
    like have a node of their own around it."""
    while call is not None and (arguments := _child(call, "list_of_arguments", "list_of_actual_arguments")) is None:
        call = next((child for child in call.children if child.type.endswith(("_call", "method_call_body"))), None)
    return arguments if call is not None else None


def _type_refs(node: Node | None, source: bytes) -> Iterator[tuple[str, Node, bool]]:
    """``(name, node, is type argument)`` for every type a type node mentions."""
    stack = [node] if node is not None else []
    while stack:
        current = stack.pop()
        if current.type in ("data_type", "class_type", "interface_class_type", "enum_base_type", *_SV_IDENTIFIERS) \
                and _child(current, "class_type") is None and (name := _type_name(current, source)):
            yield name, current, False
        # `pkg::list #(item)::node_t [3:0]` keeps what is before the last `::` apart.
        qualifier = _child(_child(current, "class_scope"), "class_type")
        for child in reversed([*(qualifier.children if qualifier is not None else ()), *current.children]):
            if child.type == "param_expression":
                yield from _argument_refs(child, source)
            elif child.type in (
                "data_type", "class_type", "data_type_or_void", "enum_base_type", "struct_union_member",
                "parameter_value_assignment", "list_of_parameter_value_assignments",
                "ordered_parameter_assignment", "named_parameter_assignment",
            ):
                stack.append(child)


def _argument_refs(node: Node, source: bytes) -> Iterator[tuple[str, Node, bool]]:
    """Types named by one ``#(...)`` argument. A plain name is taken for a type:
    the grammar cannot tell ``#(packet_t)`` from ``#(WIDTH)``."""
    if (named := _child(node, "data_type")) is not None:
        for name, where, _ in _type_refs(named, source):
            yield name, where, True
        return
    while node.child_count == 1:
        node = node.children[0]
    if node.type in _SV_IDENTIFIERS:
        yield _ident(node, source), node, True


@dataclass
class _Scope:
    """A region of the file, with the names declared in it."""

    nid: str
    kind: str
    outer: "_Scope | None" = None
    # The names in `#(type T = packet, int W = 8)`, in order: a type with its
    # default, "" for none, and a value with None.
    type_params: dict[str, str | None] = field(default_factory=dict)
    types: dict[str, str] = field(default_factory=dict)  # class or typedef -> node id
    # Variable, port, argument, parameter or instance -> its type, with a `[]`
    # for every array dimension: "pkg::fifo#(item)[]". "" has no members to
    # call: a built-in type, or a name with two declarations that disagree.
    variables: dict[str, str] = field(default_factory=dict)
    # String constant, variable or argument -> its text, "" if it may have another one.
    texts: dict[str, str] = field(default_factory=dict)
    # A module or class without its own end keyword. The parser gave up in it, or
    # the `ifdef and the `else variant of its header share one body. The next one
    # is not declared inside, though the parser sees it there.
    is_unclosed: bool = False
    # Another file may declare a name here: a base class, an imported package or
    # an included file. It goes before what this file declares further out.
    is_open: bool = False
    # An instance may override a `parameter` in the body of a module that has no
    # `#(...)` list for them (IEEE 1800-2017, 6.20.1).
    has_open_parameters: bool = False

    def outwards(self) -> Iterator["_Scope"]:
        scope: _Scope | None = self
        while scope is not None:
            yield scope
            scope = scope.outer

    def add_variable(self, name: str, type_name: str = "") -> None:
        if name and self.variables.setdefault(name, type_name) != type_name:
            self.variables[name] = ""

    def is_type_param(self, name: str) -> bool:
        first = name.partition("::")[0]
        return any(scope.type_params.get(first) is not None for scope in self.outwards())


class _SvFile:
    """Nodes, edges and call sites of one source file."""

    def __init__(self, path: Path, source: bytes) -> None:
        self.source = source
        self.str_path = str(path)
        self.stem = _file_stem(path)
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.raw_calls: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.name_of_id: dict[str, tuple[str, str, str]] = {}
        self.scopes: dict[str, _Scope] = {}
        self.units: dict[tuple[bool, str], str] = {}  # (is a package, name) -> node id
        self.used_packages: set[tuple[str, str]] = set()
        self.foreign: list[tuple[str, str, str, str]] = []  # scope, name, import or export, name in C
        self.asserted = {name.decode() for name in _SV_ASSERTED.findall(source)}
        self.unread = 0  # line of the first declaration that the parser gave up on
        # Bound by finish(), when every declaration of the file is known.
        self.references: list[tuple[str, str, str, str | None, int, _Scope, dict]] = []
        self.calls: list[tuple[dict, list[str], _Scope]] = []
        self.root = self.open_scope(_make_id(self.str_path), "file", None)
        self.add_node(self.claim_id(self.root.nid, "file", "", path.name), path.name, None, 1)
        self.handlers = {
            **dict.fromkeys(_SV_UNITS, self.visit_unit),
            **dict.fromkeys(("class_declaration", "interface_class_declaration"), self.visit_class),
            **dict.fromkeys(_SV_CALLABLES, self.visit_callable),
            **dict.fromkeys(_SV_ITEMS, self.visit_item),
            **dict.fromkeys(_SV_INSTANTIATIONS, self.visit_instance),
            **dict.fromkeys(("data_declaration", "class_property", "for_variable_declaration", "net_declaration",
                             "tf_port_declaration"), self.visit_variables),
            **dict.fromkeys(("seq_block", "par_block", "loop_statement", "generate_block", "rs_code_block"),
                            self.visit_block),
            **dict.fromkeys(("ansi_port_declaration", "port_declaration"), self.visit_port),
            **dict.fromkeys(("tf_port_list", "class_constructor_arg_list"), self.visit_arguments),
            **dict.fromkeys(("parameter_declaration", "local_parameter_declaration",
                             "parameter_port_declaration"), self.visit_parameter),
            "param_assignment": self.visit_value_parameter,
            "type_assignment": self.visit_type_parameter,
            "type_declaration": self.visit_typedef,
            "package_import_declaration": self.visit_import,
            "package_export_declaration": self.visit_export,
            **dict.fromkeys(("include_compiler_directive", "block_comment"), self.visit_include),
            "bind_directive": self.visit_bind,
            "dpi_import_export": self.visit_dpi,
            "subroutine_call": self.visit_call,
            "array_manipulation_call": self.visit_array_method,
            "randomize_call": self.visit_randomize,
            **dict.fromkeys(("sequence_instance", "property_instance"), self.visit_assertion_use),
            "sequence_expr": self.visit_sequence,
            "text_macro_usage": self.visit_macro,
            "class_new": self.visit_new,
            "operator_assignment": self.visit_assignment,
            "package_scope": self.visit_package_scope,
            "loop_variables": self.visit_loop_variables,
            "ERROR": self.visit_error,
            # Lists functions that the interface declares elsewhere.
            "modport_tf_ports_declaration": lambda node, scope: None,
        }

    # -- the graph -----------------------------------------------------------

    def add_node(self, nid: str, label: str, kind: str | None, line: int | None) -> None:
        if nid in self.by_id:
            return
        node = {"id": nid, "label": label, "file_type": "code",
                "source_file": self.str_path if line else "",
                "source_location": f"L{line}" if line else "",
                "confidence_score": 1.0}
        if kind:
            node["metadata"] = {"language": "systemverilog", "kind": kind}
        self.by_id[nid] = node
        self.nodes.append(node)

    def facts(self, nid: str) -> dict:
        """What the resolution needs to know about a node besides the graph."""
        return self.by_id[nid].setdefault("_sv", {})

    def add_edge(self, source: str, target: str, relation: str, line: int,
                 context: str | None = None, **extra: object) -> None:
        self.edges.append({
            "source": source, "target": target, "relation": relation,
            "confidence": "EXTRACTED", "confidence_score": 1.0,
            "source_file": self.str_path, "source_location": f"L{line}", "weight": 1.0,
            **extra, **({"context": context} if context else {}),
        })

    def claim_id(self, plain: str, name_space: str, scope_nid: str, name: str) -> str:
        """``plain``, or a salted id if another declaration has it: ids fold case
        and drop a leading ``_``, so ``Fifo`` and ``fifo`` would share a node."""
        key = (name_space, scope_nid, name)
        if self.name_of_id.setdefault(plain, key) == key:
            return plain
        # The path of the project must not show in the id.
        place = scope_nid.removeprefix(_make_id(self.stem))
        salted = _make_id(plain, decl_salt("\0".join((name_space, place, name))))
        self.name_of_id[salted] = key
        return salted

    def declare(self, name: str, kind: str, scope: _Scope, line: int) -> str:
        """Add the node of a declaration and the edges that place it."""
        is_unit = kind in _SV_UNITS.values()
        if is_unit:
            nid = self.claim_id(_make_id(self.stem, name), "package" if kind == "package" else "unit", "", name)
            self.units.setdefault((kind == "package", name), nid)
        else:
            # A class keeps its file-level id unless it is nested in another:
            # two classes of a file may each declare a `cfg`.
            parent = self.stem if kind == "class" and scope.kind != "class" else scope.nid
            nid = self.claim_id(_make_id(parent, name), "type", scope.nid, name)
            scope.types.setdefault(name, nid)
        self.add_node(nid, name, kind, line)
        self.add_edge(scope.nid, nid, "contains", line)
        return nid

    def open_scope(self, nid: str, kind: str, outer: _Scope | None,
                   type_params: dict[str, str | None] | None = None) -> _Scope:
        # The `ifdef variants of one module share a node, and so a scope.
        return self.scopes.setdefault(nid, _Scope(nid, kind, outer, type_params or {}))

    def refer(self, source: str, name: str, relation: str, line: int, scope: _Scope,
              context: str | None = None, **extra: object) -> None:
        if name and name[0] != "`" and not scope.is_type_param(name):
            self.references.append((source, name, relation, context, line, scope, extra))

    def refer_types(self, source: str, node: Node | None, context: str, scope: _Scope,
                    arguments_only: bool = False) -> None:
        """References from ``source`` to every type a type node mentions."""
        for name, where, is_argument in _type_refs(node, self.source):
            if is_argument or not arguments_only:
                self.refer(source, name, "references", where.start_point[0] + 1, scope,
                           "generic_arg" if is_argument else context)

    # -- binding -------------------------------------------------------------

    def find_type(self, name: str, scope: _Scope) -> str | None:
        """Node id of the class or typedef ``name`` means in ``scope``, if this
        file is enough to tell. ``pkg::`` is the class or package itself."""
        first, *members = name.split("::")
        nid = None
        for current in scope.outwards():
            if (nid := current.types.get(first)) or current.is_open:
                break
        else:
            nid = self.units.get((bool(members), first))
        for member in filter(None, members):
            inner = self.scopes.get(nid or "")
            nid = inner.types.get(member) if inner else None
        return nid

    def stub(self, name: str, kind: str) -> str:
        """A sourceless node for a name that another file declares. The salt
        keeps `Fifo` apart from `fifo`, and both from a file ``fifo.sv``. The
        name stays last: an update looks there for who waits for a new file."""
        nid = _make_id(decl_salt(name), Path(name).stem)
        self.add_node(nid, name, kind, None)
        return nid

    def finish(self) -> None:
        for source, name, relation, context, line, scope, extra in self.references:
            if relation == "imports_from":
                target = self.units.get((True, name)) or self.stub(name, "package")
            elif context == "value" and "::" not in name:
                target = self.find_type(f"{name}::", scope) or self.stub(name, "package")
                if any(target == around.nid for around in scope.outwards()):
                    continue  # a constant of the class or package around it
            elif relation == "instantiates":
                target = self.units.get((False, name)) or self.stub(name, "module")
            elif relation == "imports":
                target = self.stub(name, "file")
            else:
                target = self.find_type(name, scope)
                if target is None:
                    if context == "generic_arg" and any(name in s.variables for s in scope.outwards()):
                        continue  # `#(WIDTH)`
                    target = self.stub(name, "type")
            if target != source:
                self.add_edge(source, target, relation, line, context, **extra)
        for scope_nid, name, direction, c_name in self.foreign:
            nid = self.claim_id(_make_id(scope_nid, name), "callable", scope_nid, name)
            if nid in self.by_id:
                self.by_id[nid]["metadata"][direction] = c_name
        for call, receiver, scope in self.calls:
            if receiver and not self.type_receiver(call, receiver, scope):
                call["sv_call"] = "builtin"
            if call["sv_call"] != "builtin" or "sv_handed" in call:  # `queue.push_back(ral.ctrl)`
                self.raw_calls.append(call)
            passed = "(" + ",".join(call.get("sv_handed", ()))
            if local := self.local_types(call.get("sv_arguments", passed), scope):
                call["sv_locals"] = local
            if "sv_arguments" in call:
                call["sv_arguments"] = self.with_text(call["sv_arguments"], scope)
        for nid, scope in self.scopes.items():
            if scope.kind in ("class", "interface", "file") and scope.variables:
                self.facts(nid)["fields"] = scope.variables
            if any(default is not None for default in scope.type_params.values()):
                self.facts(nid)["type_params"] = scope.type_params
            # A field whose text is not known hides a constant around its class.
            if texts := {name: text for name, text in scope.texts.items() if text or scope.kind == "class"}:
                self.facts(nid)["texts"] = texts
        if any(name[1] for name in _UVM_NAME.finditer(self.source)):
            self.facts(self.root.nid)["names_uvm"] = True

    def type_receiver(self, call: dict, receiver: list[str], scope: _Scope) -> bool:
        """Start a member call from the declared type of its variable. False for
        a call on something that is no object, such as a queue's ``size()``."""
        first, *fields = receiver
        name = first.partition("[")[0]
        dims = first[len(name):]
        for current in scope.outwards():
            if name in ("this", "super") or (current.kind == "class" and current.variables.get(name) != ""):
                # A field, maybe one that a base class in another file declares.
                call["sv_fields"] = fields if name in ("this", "super") else receiver
                if name == "super":
                    call["sv_call"] = name
                return True
            if (declared := current.variables.get(name)) is not None:
                call["sv_type"] = declared.removesuffix(dims)
                call["sv_fields"] = fields
                return bool(declared) and call["sv_type"] + dims == declared and not call["sv_type"].endswith("[]")
        if not any(current.kind in _SV_CALLABLES.values() and current.outer is self.root for current in scope.outwards()):
            return False
        call["sv_fields"] = receiver  # a field of the class that includes this file, if one does
        return True

    def local_types(self, arguments: str, scope: _Scope) -> dict[str, str]:
        """The types of the variables of a method that its call passes on."""
        local = list(takewhile(lambda around: around.kind != "class", scope.outwards()))
        return {name: declared for name in re.findall(r"[(,](\w+)", arguments)
                for around in reversed(local) if (declared := around.variables.get(name))}

    def with_text(self, arguments: str, scope: _Scope) -> str:
        """``("agent_0",this)`` for ``string name = "agent_0"; create(name, this)``."""
        # A block in a method has a scope of its own.
        blocks = list(takewhile(lambda around: around.nid == scope.nid, scope.outwards()))

        def text(argument: re.Match[str]) -> str:
            name = argument[0]
            return next((block.texts[name] for block in blocks if name in block.texts), name) or '""'

        # A whole argument, or either name in `is_main ? name : pkg::NAME`.
        return re.sub(r'"(?:\\.|[^"\\])*"|(?:(?<=[(,?])|(?<=[^:]:))\w+(?=[,)]|:(?!:))', text, arguments)

    # -- walking -------------------------------------------------------------

    def visit_children(self, node: Node, scope: _Scope) -> None:
        # Iterative: a long `a | b | c ...` nests as deep as it is long.
        stack = node.children[::-1]
        while stack:
            child = stack.pop()
            handler = self.handlers.get(child.type)
            if handler is not None:
                handler(child, scope)
            else:
                stack.extend(reversed(child.children))

    def visit_pieces(self, node: Node, scope: _Scope) -> _Scope:
        """A file, or what the parser salvaged from a declaration it could not
        finish: the pieces after a header belong to it, up to its end. Returns
        the scope that is still open there."""
        for place, child in enumerate(node.children):
            following = node.children[place + 1:place + 2]
            if child.type in _SV_HEADERS:
                scope = self.open_unit(child, child, _SV_HEADERS[child.type], scope)
                self.visit_children(child, scope)
            elif child.type in ("module_keyword", "package") and following and following[0].type in _SV_IDENTIFIERS:
                scope = self.open_unit(child, node, child.type.removesuffix("_keyword"), scope)
            elif child.type == "class" and (place == 0 or node.children[place - 1].type != "typedef"):
                scope = self.open_class(node.children[place:], scope)
            elif child.type in ("endmodule", "endinterface", "endprogram", "endprimitive", "endpackage", "endclass"):
                scope = scope.outer or scope
            elif child.type in ("module_keyword", "interface", "program", "package", "class", "function", "task"):
                self.unread = self.unread or child.start_point[0] + 1
            else:
                scope = self.handlers.get(child.type, self.visit_children)(child, scope) or scope
        return scope

    def visit_block(self, node: Node, scope: _Scope) -> None:
        # Not a node of its own, but its variables hide those around it.
        self.visit_children(node, _Scope(scope.nid, scope.kind, scope))

    def visit_loop_variables(self, node: Node, scope: _Scope) -> None:
        for name in node.children:
            scope.add_variable(_ident(name, self.source) if name.type in _SV_IDENTIFIERS else "")

    def visit_error(self, node: Node, scope: _Scope) -> _Scope:
        """After an `ifdef in a method, the parser takes ``item first = next;`` for
        an assignment to ``item`` that has an error in it."""
        if scope.kind in _SV_CALLABLES.values() and len(node.children) == 1 and node.parent is not None:
            name, before = node.children[0], list(takewhile(lambda child: child != node, node.parent.children))
            if name.type in _SV_IDENTIFIERS:
                scope.add_variable(_ident(name, self.source), _text(before, self.source))
        return self.visit_pieces(node, scope)

    def visit_unit(self, node: Node, scope: _Scope) -> _Scope | None:
        if node.children[0].type == "extern":
            return None  # announces a module that is defined elsewhere
        # `module m (.*);` has its name on the declaration itself.
        header = _child(node, *_SV_HEADERS) or node
        inner = self.open_unit(node, header, _SV_UNITS[node.type], scope)
        if not node.children[-1].is_missing:
            self.visit_children(node, inner)
            return inner.outer if inner is scope else scope
        inner.is_unclosed = True  # the parser closed it at the first error in it: the rest follows
        for child in node.children:
            inner = self.handlers.get(child.type, self.visit_children)(child, inner) or inner
        return inner

    def open_unit(self, node: Node, header: Node, kind: str, scope: _Scope) -> _Scope:
        name = _ident(_child(header, *_SV_IDENTIFIERS), self.source)
        if not name:
            return scope
        while scope.is_unclosed and scope.outer is not None:
            scope = scope.outer
        inner = self.open_scope(self.declare(name, kind, scope, _line(node)), kind, scope)
        parameters = _child(header, "parameter_port_list")
        inner.type_params |= self.type_params(parameters)
        inner.has_open_parameters = parameters is None and kind in ("module", "interface", "program")
        return inner

    def type_params(self, ports: Node | None) -> dict[str, str | None]:
        """Names declared by ``#(type T = packet, int W = 8)``."""
        names: dict[str, str | None] = {}
        stack = [ports] if ports is not None else []
        while stack:
            current = stack.pop()
            if current.type == "type_assignment":
                names[_ident(current.child_by_field_name("name"), self.source)] = \
                    _type_text(current.child_by_field_name("value"), self.source)
            elif current.type == "param_assignment":
                names[_ident(_child(current, *_SV_IDENTIFIERS), self.source)] = None
            else:
                stack.extend(reversed(current.children))
        return names

    def visit_class(self, node: Node, scope: _Scope) -> _Scope | None:
        inner = self.open_class(node.children, scope)
        inner.is_unclosed |= any(n.is_missing for n in node.children)
        self.visit_children(node, inner)
        return inner if inner.is_unclosed else inner.outer

    def open_class(self, header: list[Node], scope: _Scope) -> _Scope:
        """Declare the class whose header the nodes start with."""
        name = _ident(next((n for n in header if n.type in (*_SV_IDENTIFIERS, ";")), None), self.source)
        if name in ("", ";"):
            return scope
        while scope.kind == "class" and scope.is_unclosed and scope.outer is not None:
            scope = scope.outer
        line = next(n for n in header if n.type != "attribute_instance").start_point[0] + 1
        nid = self.declare(name, "class", scope, line)
        inner = self.open_scope(nid, "class", scope, self.type_params(
            next((n for n in header if n.type == "parameter_port_list"), None)))
        if inner.type_params:
            self.by_id[nid]["metadata"]["is_generic"] = True  # nothing creates it by its name
        is_interface = any(n.type == "interface" for n in header)
        if is_interface:
            self.facts(nid)["is_interface"] = True
        for previous, base in zip(header, header[1:]):
            if base.type == ";":
                break
            if base.type not in ("class_type", "interface_class_type"):
                continue
            base_name, extra = _type_name(base, self.source), {}
            # `extends `BASE` leaves its backquote in an ERROR node.
            if (is_macro := previous.type == "ERROR") or inner.is_type_param(base_name):
                # The user of the class decides what it extends. Without a word
                # from them that is the parameter's default.
                self.facts(nid)["has_open_base"] = True
                base_name = "" if is_macro else (inner.type_params.get(base_name) or "").partition("#")[0]
                extra = {"confidence": "INFERRED", "confidence_score": 0.85}
            elif "#" in (text := _type_text(base, self.source)):
                self.facts(nid).setdefault("bases", {})[base_name.rpartition("::")[2]] = text
            inner.is_open = True
            implements = base.type == "interface_class_type" and not is_interface
            self.refer(nid, base_name, "implements" if implements else "inherits", line, scope, **extra)
            self.refer_types(nid, base, "type", inner, arguments_only=True)
        return inner

    def visit_typedef(self, node: Node, scope: _Scope) -> None:
        self.visit_children(node, scope)
        declared = _child(node, "data_type")
        name = _ident(node.child_by_field_name("type_name"), self.source)
        # `typedef class x;` only announces a name.
        if declared is None or not name or _has_multiline_error(declared):
            return
        nid = self.declare(name, "typedef", scope, _line(node))
        is_struct = _child(declared, "struct_union") is not None
        self.refer_types(nid, declared, "field" if is_struct else "type", scope)
        if not _dims(node) and (alias := _type_text(declared, self.source)):
            alias = "virtual " * (_child(declared, "virtual") is not None) + alias
            # The `ifdef and the `else variant may disagree: then it is no alias.
            if self.facts(nid).setdefault("alias", alias) != alias:
                self.facts(nid)["alias"] = ""

    def visit_item(self, node: Node, scope: _Scope) -> None:
        owner = self.owner(node, scope)
        name = _ident(_child(node, *_SV_IDENTIFIERS), self.source)
        if name:
            nid = self.declare(name, _SV_ITEMS[node.type], owner, _line(node))
            self.note_prototype(node, nid)
            if node.type == "covergroup_declaration" and owner.kind == "class":
                owner.add_variable(name, name)  # the class has one instance of it
            owner = self.open_scope(nid, _SV_ITEMS[node.type], owner)
        self.visit_children(node, owner)

    def owner(self, node: Node, scope: _Scope) -> _Scope:
        """The class that ``function void driver::run();`` belongs to, or ``scope``."""
        qualifier = _type_name(_child(_child(node, "class_scope"), "class_type"), self.source)
        if not qualifier:
            return scope
        return self.open_scope(self.find_type(qualifier, scope) or self.stub(qualifier, "class"), "class", scope)

    def note_prototype(self, node: Node, nid: str) -> None:
        """An ``extern`` member's node points at its body once that is seen."""
        if node.type.endswith("_prototype"):
            self.facts(nid)["is_prototype"] = True
        elif self.by_id[nid].get("_sv", {}).pop("is_prototype", False):
            self.by_id[nid]["source_location"] = f"L{_line(node)}"

    def visit_callable(self, node: Node, scope: _Scope) -> None:
        kind = _SV_CALLABLES[node.type]
        head = _child(node, "function_body_declaration", "task_body_declaration") or node
        name = "new" if kind == "constructor" else _ident(head.child_by_field_name("name"), self.source)
        if not name:
            return self.visit_children(node, scope)
        owner, line = self.owner(head, scope), _line(node)
        nid = self.claim_id(_make_id(owner.nid, name), "callable", owner.nid, name)
        is_method = owner.kind == "class"
        if nid not in self.by_id:
            self.add_node(nid, f".{name}()" if is_method else f"{name}()", kind, line)
            self.add_edge(owner.nid, nid, "method" if is_method else "contains", line)
        self.note_prototype(node, nid)
        inner = self.open_scope(nid, kind, owner)
        returned = _declared_type(head)
        self.refer_types(nid, returned, "return_type", inner)
        if type_name := _type_text(returned, self.source):
            inner.add_variable(name, type_name)  # `get = new;` sets the result of get()
            if is_method and name == "get":
                owner.add_variable("get()", type_name)  # the object that `cfg::get().f()` is a call on
        self.visit_children(node, inner)
        if (base := _child(node, "super")) is not None:
            self.add_call(base, "super", "new", inner)

    def visit_arguments(self, ports: Node, inner: _Scope) -> None:
        declared = None
        for item in ports.children:
            item = _child(item, "tf_port_item") or item
            # In `(packet a, b)`, b has the type written for a.
            if _child(item, "data_type_or_implicit", "tf_port_direction") is not None:
                declared = _declared_type(item)
            self.refer_types(inner.nid, _declared_type(item), "parameter_type", inner)
            self.declare_variable(item, _type_text(declared, self.source), inner)
            if self.is_string(declared):
                self.note_text(item, None, inner)
            self.visit_children(item, inner)

    def declare_variable(self, node: Node, type_name: str, scope: _Scope) -> None:
        """Record the type of the variable ``node`` declares, or is the name of."""
        name = node if node.type in _SV_IDENTIFIERS else _child(node, *_SV_IDENTIFIERS)
        scope.add_variable(_ident(name, self.source), type_name + _dims(node) if type_name else "")

    def visit_variables(self, node: Node, scope: _Scope) -> None:
        error = _child(node, "ERROR")
        if error is not None and error.children and error.children[0].type == ":":
            return  # `cp_rd: coverpoint ...` in a covergroup that a macro opens
        declared = _declared_type(node)
        if declared is None:
            declared = _child(node, *_SV_IDENTIFIERS)  # `bus_t bus;` reads as a net of the net type `bus_t`
        type_name = _type_text(declared, self.source)
        if node.type == "tf_port_declaration":
            self.refer_types(scope.nid, declared, "parameter_type", scope)
        elif scope.kind not in _SV_CALLABLES.values():
            self.refer_types(scope.nid, declared, "field", scope)
        names = _child(node, *_SV_NAME_LISTS)
        is_constant = scope.kind != "class" or _child(node, "const")
        for item in names.children if names is not None else [node]:
            self.declare_variable(item, type_name, scope)
            if self.is_string(declared):
                self.note_text(item, _child(item, "expression", "constant_expression") if is_constant else None, scope)
            if (created := _child(item, "class_new")) is not None:
                self.add_new(created, type_name, [], scope)
        self.visit_children(node, scope)

    def is_string(self, declared: Node | None) -> bool:
        return declared is not None and _text([declared], self.source) == "string"

    def note_text(self, node: Node, value: Node | None, scope: _Scope) -> None:
        """UVM names its components and settings with strings."""
        name = _ident(node if node.type in _SV_IDENTIFIERS else _child(node, *_SV_IDENTIFIERS), self.source)
        text = _text([value], self.source) if value is not None else ""
        if name:
            scope.texts[name] = text if scope.texts.get(name, text) == text else ""

    def visit_port(self, node: Node, scope: _Scope) -> None:
        declared, header = _declared_type(node), _child(node, "interface_port_header")
        if header is not None:
            declared = header.child_by_field_name("interface_name")
        self.refer_types(scope.nid, declared, "parameter_type", scope)
        scope.add_variable(_ident(node.child_by_field_name("port_name"), self.source),
                           _type_text(declared, self.source))
        self.visit_children(node, scope)

    def visit_parameter(self, node: Node, scope: _Scope) -> None:
        self.refer_types(scope.nid, _declared_type(node), "type", scope)
        before = set(scope.texts)
        self.visit_children(node, scope)
        in_header = node.type == "parameter_port_declaration" and _child(node, "local_parameter_declaration") is None
        if in_header or node.type == "parameter_declaration" and scope.has_open_parameters:
            scope.texts.update(dict.fromkeys(scope.texts.keys() - before, ""))  # an instance may override it

    def visit_value_parameter(self, node: Node, scope: _Scope) -> None:
        scope.add_variable(_ident(_child(node, *_SV_IDENTIFIERS), self.source))
        value = _child(node, "constant_param_expression")
        declaration = node.parent.parent if node.parent is not None else None
        if value is not None and (self.source.startswith(b'"', value.start_byte)  # `VIF = "bus_vif"`
                                  or self.is_string(_declared_type(declaration))):
            self.note_text(node, value, scope)
        self.visit_children(node, scope)

    def visit_type_parameter(self, node: Node, scope: _Scope) -> None:
        default = node.child_by_field_name("value")
        scope.type_params.setdefault(_ident(node.child_by_field_name("name"), self.source),
                                     _type_text(default, self.source))
        self.refer_types(scope.nid, default, "type", scope)
        self.visit_children(node, scope)

    def visit_import(self, node: Node, scope: _Scope) -> None:
        for item in node.children:
            if item.type == "package_import_item":
                package, *names = (_ident(n, self.source) for n in item.children if n.type in _SV_IDENTIFIERS)
                self.refer(scope.nid, package, "imports_from", node.start_point[0] + 1, scope, "import")
                imported = self.facts(scope.nid).setdefault("imports", {}).setdefault(package, [])
                imported.append(names[0] if names else "*")
                scope.is_open = self.scopes[scope.nid].is_open = True

    def visit_export(self, node: Node, scope: _Scope) -> None:
        """``export pkg::*;``: whoever imports this package sees pkg through it."""
        exported = [_ident(_child(item, *_SV_IDENTIFIERS), self.source) or "*" for item in node.children
                    if item.type in ("package_import_item", "*::*")]
        self.facts(scope.nid).setdefault("exports", []).extend(exported)

    def visit_include(self, node: Node, scope: _Scope) -> None:
        """`include pastes a file into the scope it is written in, so that scope
        is the source of the edge: a class file is part of its package."""
        named = re.match(r'(?:`|/\*\x01)include\s*("[^"]+"|<[^>]+>)', _read_text(node, self.source))
        if named is None:
            return  # a comment, or `include `PATH_MACRO
        file_name = named[1].strip('"').strip()
        scope.is_open = self.scopes[scope.nid].is_open = True
        self.refer(scope.nid, file_name, "imports", node.start_point[0] + 1, scope, "import",
                   metadata={"raw_include": file_name})

    def add_instances(self, node: Node, name: str, parent: str, scope: _Scope, context: str | None = None) -> None:
        """An edge for each instance in ``fifo u_rx (...), u_tx (...);``."""
        instances = [child for child in node.children if child.type in ("hierarchical_instance", "udp_instance")]
        for place, instance in enumerate(instances or [node]):  # a checker_instantiation has the name itself
            named = _ident(_child(_child(instance, "name_of_instance"), *_SV_IDENTIFIERS), self.source)
            self.refer(parent, name, "instantiates", (instance if place else node).start_point[0] + 1, scope, context,
                       **({"instance": named} if named else {}))

    def visit_instance(self, node: Node, scope: _Scope) -> None:
        if scope.kind == "class":  # a class has none: this is `cross a, b;` after a macro that the parser could not read
            self.visit_children(node, scope)
            return
        name = _ident(node.child_by_field_name("instance_type"), self.source)
        self.add_instances(node, name, scope.nid, scope)
        for child in node.children:
            if child.type == "hierarchical_instance":
                if (named := _child(child, "name_of_instance")) is not None:
                    self.declare_variable(named, name, scope)
            elif child.type == "parameter_value_assignment":
                for argument, where, _ in _type_refs(child, self.source):
                    if "::" in argument:  # a plain name is mostly a constant here
                        self.refer(scope.nid, argument, "references", where.start_point[0] + 1, scope,
                                   "generic_arg")
        self.visit_children(node, scope)

    def visit_bind(self, node: Node, scope: _Scope) -> None:
        """``bind target checker u_chk (...);`` instantiates inside ``target``."""
        instance = _child(node, *_SV_INSTANTIATIONS)
        if instance is None:
            return
        parent = scope.nid  # `bind top.u_a.u_b ...` does not name the module, nor does bind `CORE
        target = _ident(_child(_child(node, "bind_target_scope"), *_SV_IDENTIFIERS), self.source)
        if target and target[0] != "`":
            parent = self.units.get((False, target)) or self.stub(target, "module")
        self.add_instances(instance, _ident(instance.child_by_field_name("instance_type"), self.source),
                           parent, scope, "bind")

    def visit_dpi(self, node: Node, scope: _Scope) -> None:
        """``import "DPI-C" c_f = function void f();`` calls ``c_f`` of C, and
        ``export "DPI-C" c_g = function g;`` lets C call ``g`` as ``c_g``."""
        declared = _child(_child(node, "dpi_function_proto", "dpi_task_proto"), "function_prototype", "task_prototype")
        name = _ident(declared.child_by_field_name("name") if declared else _child(node, *_SV_IDENTIFIERS), self.source)
        c_name = _child(node, "c_identifier")
        self.foreign.append((scope.nid, name, "dpi_import" if declared else "dpi_export",
                             _read_text(c_name, self.source) if c_name else name))
        self.visit_children(node, scope)

    def visit_package_scope(self, node: Node, scope: _Scope) -> None:
        """``pkg::WIDTH`` in an expression. Constants are not in the graph, so
        what the code depends on is the package, or the class that reads the
        same. ``pkg::state_t'(x)`` names a type."""
        package, holder = _ident(_child(node, *_SV_IDENTIFIERS), self.source), node.parent
        if holder is None or not package or package in _SV_BUILTIN_CLASSES:
            return
        line = node.start_point[0] + 1
        if holder.type == "casting_type":
            self.refer(scope.nid, _text(holder.children, self.source), "references", line, scope, "value")
        elif holder.type in ("primary", "constant_primary") and (scope.nid, package) not in self.used_packages:
            self.used_packages.add((scope.nid, package))
            self.refer(scope.nid, package, "references", line, scope, "value")

    # -- calls ---------------------------------------------------------------

    def add_call(self, node: Node, how: str, callee: str, scope: _Scope,
                 receiver: list[str] | None = None, **extra: object) -> None:
        arguments = _arguments(node)
        if handed := self.handed(arguments):
            extra["sv_handed"] = handed
        if callee == "new" or how in _UVM_CALLS and _UVM_CALLS[how].fullmatch(callee):
            text = f"({_text([arguments] if arguments is not None else [], self.source)})"
            if callee != "new" or text != "()":  # `new("driver", this)`
                extra["sv_arguments"] = text
        elif how == "macro" and not handed:
            return
        self.calls.append(({
            "caller_nid": scope.nid, "callee": callee, "language": "systemverilog", "sv_call": how,
            "source_file": self.str_path, "source_location": f"L{node.start_point[0] + 1}", **extra,
        }, receiver or [], scope))

    def add_new(self, node: Node, type_name: str, target: list[str], scope: _Scope) -> None:
        """``item = new(...)`` creates the declared type, ``item = sub::new`` that one.
        ``item = new other`` makes a copy, and that runs no constructor."""
        if _child(node, "expression") is not None:
            return
        type_name = _type_text(_child(_child(node, "class_scope"), "class_type"), self.source) or type_name
        if type_name:
            self.add_call(node, "static", "new", scope, sv_type=type_name)
        elif target:
            self.add_call(node, "member", "new", scope, target)

    def visit_new(self, node: Node, scope: _Scope) -> None:
        # The one in `packet p = new;` is handled with the declaration of p.
        if node.parent is not None and node.parent.type == "blocking_assignment":
            self.add_new(node, "", self.receiver(node.parent), scope)
        self.visit_children(node, scope)

    def parts(self, node: Node) -> list[str]:
        """``this.q[0].cfg`` as ``["this", "q[]", "cfg"]``."""
        names: list[str] = []
        for child in node.children:
            if child.type in _SV_IDENTIFIERS:
                names.append(_ident(child, self.source))
            elif child.type == "implicit_class_handle":
                names.append("this" if _child(child, "super") is None else "super")
            elif child.type in ("constant_bit_select", "bit_select"):
                names.append("[]" * sum(c.type == "[" for c in child.children))
            elif child.type in ("hierarchical_identifier", "select", "class_qualifier", "class_scope", "class_type"):
                names.extend(self.parts(child))
            if len(names) > 1 and names[-1].startswith("["):
                names[-2:] = [names[-2] + names[-1]]
        return names

    def visit_call(self, node: Node, scope: _Scope) -> None:
        call = node.children[0]
        if call.type == "tf_call":
            self.add_named_call(call, scope)
        elif call.type == "randomize_call":
            self.add_call(node, "member", "randomize", scope)
        elif call.type == "method_call" and (name := self.method_name(call)):
            holder = call.children[0]
            if _child(call, "::") is not None:
                self.add_call(node, "static", name, scope, sv_type=_text([holder], self.source))
                # In `fifo #(item)::type_id` the qualifier has the arguments.
                self.refer_types(scope.nid, _child(holder, "class_qualifier") or holder, "type", scope,
                                 arguments_only=True)
            elif receiver := self.receiver(holder):
                self.add_call(node, "member", name, scope, receiver)
            elif single := re.fullmatch(r"(.+)::get(_type)?\(\)", _text([holder], self.source)):
                # `uvm_factory::get().f()` is a call on the one uvm_factory, and
                # `drv::get_type().create_object()` what drv::type_id::create() is.
                if single[2] is None:
                    self.add_call(node, "member", name, scope, sv_type=single[1], sv_fields=["get()"])
                elif name in ("create_object", "create_component"):
                    self.add_call(node, "static", "create", scope, sv_type=f"{single[1]}::type_id")
        self.visit_children(node, scope)

    def visit_array_method(self, node: Node, scope: _Scope) -> None:
        """``q.find with (item.is_ok())`` calls a method of what is in ``q``."""
        before = len(self.calls)
        self.visit_children(node, scope)
        array = self.receiver(node.parent.parent.children[0]) if node.parent and node.parent.parent else []
        given = _child(node, "list_of_arguments")  # `q.find(x) with (x.is_ok())`
        name = "item" if given is None else _text([given], self.source)
        calls, self.calls[before:] = self.calls[before:], []
        for call, receiver, where in calls:
            first, *fields = receiver or [""]
            if first.partition("[")[0] != name:
                self.calls.append((call, receiver, where))
            elif array:
                self.calls.append((call, [*array[:-1], array[-1] + "[]" + first[len(name):], *fields], where))

    def visit_randomize(self, node: Node, scope: _Scope) -> None:
        """In ``req.randomize() with { len < cfg.max(); }`` a name may be a field of ``req``.
        So it may in ```uvm_do_with(req, {len < cfg.max();})``."""
        before = len(self.calls)
        self.visit_children(node, scope)
        for call, *_ in self.calls[before:]:
            call["sv_is_guess"] = True

    def add_named_call(self, node: Node, scope: _Scope) -> None:
        *receiver, name = self.parts(node) or [""]
        if package := _ident(_child(_child(node, "package_scope"), *_SV_IDENTIFIERS), self.source):
            self.add_call(node, "static", name, scope, sv_type=package)
        elif name:
            self.add_call(node, "member" if receiver else "bare", name, scope, receiver)

    def visit_assertion_use(self, node: Node, scope: _Scope) -> None:
        """``assert property (p_ack(req))`` and ``req |-> stable(data)``: a property,
        a sequence and a function look the same here."""
        self.add_named_call(node, scope)
        self.visit_children(node, scope)

    def visit_sequence(self, node: Node, scope: _Scope) -> None:
        """``assert property (p_ack)``. A signal looks the same, so the name has to be one of this file."""
        name = node
        while len(name.children) == 1:
            name = name.children[0]
        if _ident(name, self.source) in self.asserted:
            self.add_call(node, "bare", _ident(name, self.source), scope)
        self.visit_children(node, scope)

    def visit_macro(self, node: Node, scope: _Scope) -> None:
        """Macros are not expanded, but those of UVM have a known meaning."""
        name = _ident(_child(node, *_SV_IDENTIFIERS), self.source)
        for pattern, methods in _UVM_DECLARES.items():
            if pattern.fullmatch(name):
                self.facts(scope.nid).setdefault("macro_methods", []).extend(methods)
        if re.fullmatch(r"uvm_component(_param)?_utils(_begin)?", name):
            self.facts(scope.nid)["is_component"] = True
        first = _child(_child(node, "list_of_actual_arguments"), "actual_argument")
        if first is not None and name == "uvm_declare_p_sequencer":
            scope.add_variable("p_sequencer", _text([first], self.source))
            for type_name, where, _ in _argument_refs(first, self.source):
                self.refer(scope.nid, type_name, "references", where.start_point[0] + 1, scope, "field")
        elif first is not None and _UVM_CALLS["macro"].fullmatch(name):
            if receiver := self.object(first):
                self.add_call(node, "macro", name, scope, receiver)
        elif not name.startswith("uvm_"):
            self.add_call(node, "macro", name, scope)
        if "_callbacks" not in name:  # `pre_send(1)` there is a method of the callback
            (self.visit_randomize if "with" in name.lower() else self.visit_children)(node, scope)

    def visit_assignment(self, node: Node, scope: _Scope) -> None:
        """``ap = monitor.ap;`` hands a port on, much as ``monitor.ap.connect(ap);`` does."""
        own = _text([node.children[0]], self.source).removeprefix("this.")
        name = own.partition("[")[0]
        owner = next((around for around in scope.outwards() if name in around.variables), scope)
        if name in owner.texts:
            owner.texts[name] = ""
        if _UVM_PORT.match(owner.variables.get(name, "")) and (port := self.object(node.children[-1])):
            self.add_call(node, "alias", "connect", scope, port, sv_arguments=f"({own})")
        elif owner.variables.get(name, "").rstrip("[]") == "uvm_reg_field":  # `en = this.ctrl.en;` in a register block
            path = [step for step in self.object(node.children[-1]) if step != "this"]
            handles = self.facts(owner.nid).setdefault("handles", {})
            handles[name] = path if handles.get(name, path) == path else []  # set twice, it could be either
        self.visit_children(node, scope)

    def method_name(self, call: Node) -> str:
        """The name after the dot. `first`, `size` and the like come in a node of
        their own, though a class may declare them as well as an array has them."""
        leaf = _child(call, "method_call_body")
        while leaf is not None and leaf.child_count:
            leaf = leaf.children[0]
        return _ident(leaf, self.source)

    def handed(self, arguments: Node | None) -> list[str]:
        """The objects that a call hands on, as far as they are fields of others:
        ``ral.ctrl`` in ``csr_wr(ral.ctrl, data)``. A plain name is left out.
        Most of them are data, and in a register model the registers for its map."""
        if arguments is None or not _FIELD.search(self.source, arguments.start_byte, arguments.end_byte):
            return []
        paths = [".".join(self.object(choice)) for argument in arguments.children
                 if argument.type in ("expression", "actual_argument") for choice in self.choices(argument)]
        return [path for path in paths if "." in path.removeprefix("this.")]

    def choices(self, node: Node) -> Iterator[Node]:
        """What an expression may stand for: ``sel ? ral.a : ral.b`` for either."""
        while node.type != "primary" and node.child_count == 1:
            node = node.children[0]
        if node.type == "conditional_expression":
            for choice in [child for child in node.children if child.type == "expression"][1:]:
                yield from self.choices(choice)
        elif node.type == "primary" and (inner := _child(
                _child(node, "cast") or node, "mintypmax_expression", "expression")) is not None:
            yield from self.choices(inner)  # in parentheses
        else:
            yield node

    def object(self, node: Node) -> list[str]:
        """The object that an expression names, as far as it is a path of fields."""
        while node.type != "primary" and node.child_count == 1:
            node = node.children[0]
        return self.receiver(node)

    def receiver(self, node: Node) -> list[str]:
        """The object a method is called on, as far as it is a path of fields.
        A field reads as a call without parentheses: ``this.cfg.start()``. An
        object that a real call returned has no path, and yields ``[]``. So does
        the variable of a package, ``pkg::queue[0].start()``."""
        if node.type == "implicit_class_handle":
            return ["this" if _child(node, "super") is None else "super"]
        call = _child(_child(_child(node, "function_subroutine_call"), "subroutine_call"), "method_call")
        if call is None:
            return self.parts(node) if _child(node, "package_scope") is None else []
        name = self.method_name(call)
        if _ident(_child(call, "method_call_body"), self.source) != name or _child(call, "::") is not None:
            return []  # it has arguments
        before = self.receiver(call.children[0])
        return [*before, name] if before else []


def extract_verilog(path: Path) -> dict:
    """Extract modules, interfaces, packages, classes, functions, tasks and
    typedefs from a .v/.sv file, with the instances, imports, includes,
    inheritance, type references and calls between them."""
    parser, error = _get_parser("tree_sitter_systemverilog", "language")
    if parser is None:
        return {"nodes": [], "edges": [], "error": error}
    try:
        source = _readable(_read_source_bytes(path))
        root = parser.parse(source).root_node
    except Exception as e:
        return {"nodes": [], "edges": [], "error": str(e)}

    extracted = _SvFile(path, source)
    extracted.visit_pieces(root, extracted.root)
    extracted.finish()
    result: dict = {"nodes": extracted.nodes, "edges": extracted.edges, "raw_calls": extracted.raw_calls}
    if root.has_error:
        # Macros make errors a common thing. Most of them cost no symbol.
        result["parse_errors"] = {"multiline_error": bool(extracted.unread),
                                  "first_error_line": extracted.unread or _first_parse_error_line(root)}
    return result
