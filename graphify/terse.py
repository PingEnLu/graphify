"""Terse `file:line` lookup subcommands — a token-cheap alternative to `query`.

``graphify query "<q>"`` prints a scored subgraph (~1.6k-3.9k tokens) regardless
of how small the question is. For a precise structural lookup — "where is this
defined", "who calls it", "what does it call" — the answer is a handful of
``file:line`` lines (tens of tokens). These subcommands read an existing
``graphify-out/graph.json`` and print exactly that, in the shape ``rg`` prints:
no banners, no JSON, one answer per line.

This module only READS the graph. It never builds or mutates it, never touches an
extractor or the AST cache schema, and never calls an LLM or the network.

The one place the graph alone is not trusted is ``callers``: the graph's
``calls``/``indirect_call`` edges under-report call sites (a measured example:
``normalize_id`` had 12 caller sites in 3 files in the graph, but ``rg`` found
call sites in ~9 files the graph missed). So ``callers`` always cross-checks with
``rg`` over the target's language and reports any call line the graph has no edge
for, or prints ``rg agrees`` when there is nothing to add.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections import Counter
from functools import cache, cached_property, partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import networkx as nx

# Reuse the same exit codes as query/path/explain so callers can script on them.
EXIT_OK = 0
EXIT_AMBIGUOUS = 3
EXIT_NOT_FOUND = 4

# Relations that represent one symbol calling another. `method` is a
# class->member containment relation, not a call, so it is excluded here.
# `instantiates` is how a hardware module is used: another module places it. DreamMaker's
# `new /obj/item` is one too.
CALL_RELATIONS = frozenset({"calls", "indirect_call", "instantiates"})
# A SQL table is not called: these are to it what callers are to a function. The
# same goes for a UVM register, an entry of the configuration database, and a class
# that a test has the factory replace. The first word is for `callers`, the second
# for `callees`. A reference has none: it counts only where a call gets the register.
_ACCESS_RELATIONS = {
    "reads_from": ("reads", "read"), "writes_to": ("writes", "written"), "overrides": ("overrides", "overridden"),
    "triggers": ("fires on it", "its table"), "executes": ("executes", "executed"), "references": ("", ""),
}
# How SystemVerilog text uses a name, by the kind of its declaration. UVM classes
# are created through the factory, by name too; `x = new()` does not name the class.
_SV_USES = {
    "class": r"(\s*(#.*)?::\s*type_id\s*::\s*create\b|\")",
    "function": r"\s*\(",
    "task": r"\s*\(",
    "constraint": r"\s*\.\s*constraint_mode\b",
    "property": r"\s*[()]",  # `assert property (p_ack)`
    "sequence": r"\s*[()]",
}
# What UVM runs of an object by itself: its constructor, the phases of a component
# and the steps of a sequence.
_RUN_BY_UVM = re.compile(r"(_phase|\.(new|body|(pre|post)_(body|start|do)|mid_do))\(\)$")
# Bound for the member expansion in cmd_tests: outer type -> nested type ->
# its methods is 2 edges; 8 leaves generous headroom without walking a
# pathological graph forever.
_MEMBER_EXPANSION_DEPTH = 8
# How many definitions of a SystemVerilog name to offer before one of them is asked for.
_MOST_CANDIDATES = 20
IMPORT_RELATIONS = frozenset({"imports", "imports_from"})

TERSE_COMMANDS = frozenset(
    {"def", "callers", "callees", "chain", "importers", "tests", "outline"}
)

# Node file_types that describe prose/evidence attached to a file rather than a
# real code symbol (semantic "rationale" nodes carry a sentence as their label).
# They must never be mistaken for a definition or listed in a file outline.
_NON_SYMBOL_FILE_TYPES = frozenset(
    {"rationale", "section", "doc", "paper", "image", "video", "url"}
)

# ripgrep globs keyed by file extension, so the caller cross-check scans the
# target symbol's own language rather than the whole tree. Each entry covers the
# whole language family: a function in ``util.ts`` is called from ``App.tsx``, a
# ``.jsx`` component's helper from ``index.js``, a header's inline function from
# ``.c``/``.cpp`` files. Scanning only the target's own extension would hide those
# call sites and print "rg agrees" over a real graph miss.
_JS_TS_GLOBS = ("*.ts", "*.tsx", "*.mts", "*.cts", "*.js", "*.jsx", "*.mjs", "*.cjs")
_C_CPP_GLOBS = ("*.c", "*.h", "*.cc", "*.cpp", "*.cxx", "*.hpp", "*.hh", "*.hxx", "*.ino")
_PY_GLOBS = ("*.py", "*.pyi")
_KT_GLOBS = ("*.kt", "*.kts")
_EX_GLOBS = ("*.ex", "*.exs")
_SV_SUFFIXES = (".v", ".vh", ".sv", ".svh")
_SV_GLOBS = tuple("*" + suffix for suffix in _SV_SUFFIXES)
_EXT_TO_GLOB: dict[str, tuple[str, ...]] = {
    **{g[1:]: _JS_TS_GLOBS for g in _JS_TS_GLOBS},
    **{g[1:]: _C_CPP_GLOBS for g in _C_CPP_GLOBS},
    **{g[1:]: _PY_GLOBS for g in _PY_GLOBS},
    **{g[1:]: _KT_GLOBS for g in _KT_GLOBS},
    **{g[1:]: _EX_GLOBS for g in _EX_GLOBS},
    **{g[1:]: _SV_GLOBS for g in _SV_GLOBS},
    ".go": ("*.go",),
    ".java": ("*.java",),
    ".rb": ("*.rb",),
    ".rs": ("*.rs",),
    ".cs": ("*.cs",),
    ".swift": ("*.swift",),
    ".php": ("*.php",),
    ".scala": ("*.scala",),
    ".dart": ("*.dart",),
}
# The method that a construction has its edge on: `_CONSTRUCTION_CTOR_NAME_BY_SUFFIX`
# of extract.py, which takes too long to import here.
_CONSTRUCTOR_BY_SUFFIX = {
    **dict.fromkeys((".py", ".pyi"), "__init__"),
    **{g[1:]: "constructor" for g in _JS_TS_GLOBS},
    **dict.fromkeys((".php", ".phtml"), "__construct"),
    ".rb": "initialize",
}


# ---------------------------------------------------------------------------
# Graph access
# ---------------------------------------------------------------------------
class TerseGraph:
    """A thin, read-only view over a parsed ``graph.json``.

    Deliberately works on the raw node/link dicts (not a NetworkX graph): the
    call SITE lives on the edge (``source_file``/``source_location`` point at the
    caller's line), which is exactly what a terse ``file:line`` answer needs, and
    the raw form keeps the direction (``source`` is the caller, ``target`` the
    callee) without any canonicalization to undo.
    """

    def __init__(self, raw: dict, root: Path, out_dir: "Path | None" = None):
        self.root = root
        self.out_dir = out_dir
        self.nodes: dict[str, dict] = {}
        for n in raw.get("nodes") or []:
            nid = n.get("id")
            if nid is not None:
                # What a model wrote may have a text in this place.
                self.nodes[str(nid)] = n if isinstance(n.get("metadata"), dict) else {**n, "metadata": {}}
        self.links: list[dict] = list(raw.get("links") or raw.get("edges") or [])
        # Files the extractor flagged as partially extracted (a syntax-error
        # region cost them symbols). The record rides on the file node (see
        # extract()); keyed by normalized source_file so lookups can warn
        # instead of presenting an incomplete map as whole.
        self.partial_files: dict[str, dict] = {}
        for n in raw.get("nodes") or []:
            info = n.get("partial_extraction")
            if isinstance(info, dict) and n.get("source_file"):
                self.partial_files[_norm_path(n["source_file"])] = info
        # `.run()` -> `Widget.run()`: a method's label leaves its class out, and
        # `callers` and the others accept only the full name where several match.
        owners: dict[str, set[str]] = {}
        for e in self.links:
            if e.get("relation") == "method":
                owners.setdefault(self.edge_tgt(e), set()).add(self.edge_src(e))
        self._owner = {nid: found.pop() for nid, found in owners.items() if len(found) == 1}
        # Cache the source text of files we have already read for line lookups.
        self._line_cache: dict[str, list[str]] = {}

    @cached_property
    def types(self) -> "nx.DiGraph":
        """The classes with their methods and what they derive from."""
        import networkx as nx

        from graphify.affected import _SUPERTYPE_RELATIONS

        types = nx.DiGraph()
        types.add_nodes_from(self.nodes.items())
        types.add_edges_from((self.edge_src(e), self.edge_tgt(e), e) for e in self.links
                             if e.get("relation") in {"method", *_SUPERTYPE_RELATIONS})
        return types

    @cached_property
    def overridden(self) -> dict[str, list[str]]:
        """The base-class methods that a SystemVerilog method overrides. `source.close()`
        on a `Base` runs `Reader.close` for some objects, and the edge of that call ends
        on `Base.close`."""
        from graphify.affected import _overridden_members
        from graphify.paths import is_constructor

        supertypes: dict[str, list[str]] = {}
        members: dict[str, dict[str | None, list[str]]] = {}
        return {nid: _overridden_members(self.types, nid, supertypes, members)
                for nid, node in self.nodes.items() if nid in self.types and _is_sv(node) and not is_constructor(node)}

    @cached_property
    def class_names(self) -> "Callable[[str], frozenset[str]]":
        """A method -> the names of its class and of the classes that this derives from."""
        from graphify.affected import class_names

        return cache(partial(class_names, self.types, supertype_cache={}))

    @cached_property
    def replacements(self) -> dict[tuple[str, tuple[str, int | None]], str]:
        """The method and the line with a UVM factory override -> what it puts in the place of
        a class. With several on one line there is no telling which of them it is."""
        found: dict[tuple[str, tuple[str, int | None]], list[str]] = {
            (self.edge_src(e), site): [] for e in self.links if e.get("relation") == "overrides" for site in _edge_sites(e)}
        for e in self.links if found else ():
            if e.get("relation") == "references" and e.get("context") == "type":
                for site in _edge_sites(e):
                    if (self.edge_src(e), site) in found:
                        found[self.edge_src(e), site].append(self.name(self.edge_tgt(e)))
        return {place: names[0] for place, names in found.items() if len(names) == 1}

    @cached_property
    def methods(self) -> dict[str, dict[str, dict]]:
        """A class -> its methods by their label, each as the edge to it."""
        methods: dict[str, dict[str, dict]] = {}
        for e in self.links:
            if e.get("relation") == "method":
                label = str(self.nodes.get(self.edge_tgt(e), {}).get("label"))
                methods.setdefault(self.edge_src(e), {})[label] = e
        return methods

    @cached_property
    def parts(self) -> dict[str, list[dict]]:
        """A module or a class -> its instances and what it creates, each as the edge to it."""
        parts: dict[str, list[dict]] = {}
        for e in self.links:
            if e.get("relation") == "instantiates":
                parts.setdefault(self.edge_src(e), []).append(e)
        return parts

    @cached_property
    def handed_up(self) -> set[tuple[str, str]]:
        """A method, and the one of a base class that it calls by ``super``."""
        return {(self.edge_src(e), self.edge_tgt(e)) for e in self.links if e.get("context") == "super_call"}

    @cached_property
    def super_calls(self) -> set[tuple[str, int | None]]:
        """Where a call goes through `super`, for a graph that is away from its sources."""
        return {site for e in self.links if e.get("context") == "super_call" for site in _edge_sites(e)}

    # -- edge direction (legacy canonicalized files flip the arc; _src/_tgt hold
    # the truth, mirroring the rest of the codebase) --
    @staticmethod
    def edge_src(e: dict) -> str:
        raw = e.get("_src")
        return str(e.get("source") if raw in (None, "") else raw)

    @staticmethod
    def edge_tgt(e: dict) -> str:
        raw = e.get("_tgt")
        return str(e.get("target") if raw in (None, "") else raw)

    def name(self, nid: str) -> str:
        """The label of a node, for a method with its class in front."""
        label = str(self.nodes.get(nid, {}).get("label") or nid)
        owner = self.nodes.get(self._owner.get(nid, ""), {}).get("label") if label.startswith(".") else None
        return f"{owner}{label}" if owner else label

    def source_lines(self, source_file: str) -> list[str]:
        """The lines of ``source_file``, or ``[]`` if it cannot be read."""
        lines = self._line_cache.get(source_file)
        if lines is None:
            from graphify.sections import _resolve_inside

            resolved = _resolve_inside(source_file, self.root)
            if resolved is None:
                lines = []
            else:
                try:
                    text = resolved.read_text(encoding="utf-8", errors="replace")
                    lines = text.splitlines()
                except (OSError, ValueError):
                    lines = []
            self._line_cache[source_file] = lines
        return lines

    def source_line(self, source_file: str, line: int | None) -> str:
        """The stripped text of ``source_file`` at 1-indexed ``line``, or ``""``."""
        if not source_file or not line:
            return ""
        lines = self.source_lines(source_file)
        if 1 <= line <= len(lines):
            return lines[line - 1].strip()
        return ""


def load_graph(graph_path: str) -> "TerseGraph | tuple[None, str]":
    """Parse ``graph_path`` into a :class:`TerseGraph`, or return (None, error)."""
    from graphify.paths import graph_root_for, read_graph_json
    from graphify.security import check_graph_file_size_cap

    gp = Path(graph_path).resolve()
    if not gp.exists():
        return None, f"error: graph file not found: {gp}"
    try:
        check_graph_file_size_cap(gp)
    except ValueError as exc:
        return None, f"error: {exc}"
    try:
        raw = read_graph_json(gp)
    except Exception as exc:  # noqa: BLE001 - surface any parse failure terse-style
        return None, f"error: could not load graph: {exc}"
    root = graph_root_for(gp)
    return TerseGraph(raw, root, gp.parent)


# ---------------------------------------------------------------------------
# Name resolution
# ---------------------------------------------------------------------------
def _loc_to_int(loc: object) -> "int | None":
    m = re.fullmatch(r"L?(\d+)", str(loc or ""))
    return int(m.group(1)) if m else None


def _symbol_of_label(label: str) -> str:
    """The dotted symbol a node label names: trailing ``()`` and a leading ``.``
    stripped. ``"normalize_id()"`` -> ``"normalize_id"``, ``".resolve()"`` ->
    ``"resolve"``, ``"Foo.bar()"`` -> ``"Foo.bar"``."""
    s = str(label or "").strip()
    if s.endswith("()"):
        s = s[:-2]
    return s.lstrip(".")


def _simple(name: str) -> str:
    """Final dotted component: ``"Foo.bar"`` -> ``"bar"``."""
    return name.rsplit(".", 1)[-1]


def _norm_path(path: object) -> str:
    return str(path or "").replace("\\", "/")


def _basename(path: str) -> str:
    return PurePosixPath(_norm_path(path)).name


def _parse_name(name: str) -> tuple[str | None, str]:
    """Split a ``FILE:NAME`` qualifier. Returns (file_or_None, symbol).

    A single trailing ``:`` qualifier is a file filter (``ids.py:normalize_id``
    or ``ids:normalize_id``). ``Class.method`` carries no colon, so it is left
    whole as the symbol.
    """
    # Only treat as FILE:NAME when there is exactly one colon and both sides are
    # non-empty; this keeps ``Class.method`` and bare names intact.
    if name.count(":") == 1:
        left, right = name.split(":", 1)
        if left and right:
            return left, right
    return None, name


def _inherited(graph: TerseGraph, classes: list[dict], member: str) -> list[tuple[str, dict]]:
    """(base class, its member) for each member of that name that ``classes`` get from one.
    A SystemVerilog class can have the name of an instance, so its own members count too."""
    from graphify.paths import BASE_RELATIONS, nearest_declaring

    members: dict[str, list[dict]] = {}
    bases: dict[str, list[tuple[str, str]]] = {}
    for e in graph.links:
        if e.get("relation") in ("method", "contains", "defines"):
            node = graph.nodes.get(graph.edge_tgt(e), {})
            if _simple(_symbol_of_label(node.get("label") or "")) == member:
                members.setdefault(graph.edge_src(e), []).append(node)
        elif e.get("relation") in BASE_RELATIONS:
            bases.setdefault(graph.edge_src(e), []).append((graph.edge_tgt(e), e["relation"]))

    def bases_of(nid: str, relations: frozenset[str]) -> list[str]:
        return [base for base, relation in bases.get(nid, ()) if relation in relations]

    hits: list[str] = []
    for cls in classes:
        nid = str(cls.get("id"))
        if nid not in members:
            hits += nearest_declaring(nid, bases_of, members.__contains__)
        elif _is_sv(cls):
            hits.append(nid)
    own = {str(cls.get("id")) for cls in classes}
    return [("" if base in own else _symbol_of_label(graph.nodes.get(base, {}).get("label") or base), node)
            for base in dict.fromkeys(hits) for node in members[base]]


def resolve(graph: TerseGraph, name: str, err=None, owned_by: tuple[str, ...] = ("method",),
            colons: bool = True) -> list[dict]:
    """Every definition node matching ``name``.

    Matching strips a trailing ``()``; supports ``Class.method`` (the label's
    dotted tail must match) and ``FILE:NAME`` (the node's source file basename or
    stem must match ``FILE``). A bare name matches on the final dotted component
    so ``resolve`` finds both ``resolve()`` and ``Foo.resolve()``.
    With ``colons``, ``Class::method`` reads as ``Class.method`` unless a label has them.

    A class also has the methods of its base classes. For one of these a note on
    ``err`` says which class declares it.
    """
    if name.startswith("config_db "):
        return _config_entries(graph, name)
    file_filter, sym = _parse_name(name)
    sym = _symbol_of_label(sym)
    sym_has_dot = "." in sym
    sym_simple = _simple(sym)
    class_part = sym.rsplit(".", 1)[0] if sym_has_dot else ""

    file_filter_norm = None
    if file_filter:
        bn = _basename(file_filter)
        file_filter_norm = {bn, bn.rsplit(".", 1)[0]}

    # Class membership for `Class.method` disambiguation. In many languages
    # (notably Python) the method node's label drops the class ("".resolve()""),
    # so the class is only recoverable from the edge class->member, and so is the
    # one around it in `Outer.Inner.method`.
    owners: dict[str, list[str]] = {}
    if sym_has_dot:
        for e in graph.links:
            # A constraint or a typedef of a SystemVerilog class counts like a method. An
            # `include makes the file, with what it declares, a part of the package around it.
            if e.get("relation") in owned_by or (
                    e.get("relation") == "contains" and _is_sv(graph.nodes.get(graph.edge_tgt(e), {}))) or (
                    e.get("relation") == "imports" and str(e.get("source_file")).lower().endswith(_SV_SUFFIXES)):
                owners.setdefault(graph.edge_tgt(e), []).append(graph.edge_src(e))

    def is_member(nid: str, scope: str) -> bool:
        outer, _, inner = scope.rpartition(".")
        for owner in (holders := [*owners.get(nid, ())]):
            node = graph.nodes.get(owner, {})
            cls = _symbol_of_label(node.get("label") or "")
            # `c.start` is not `start()` of `device.c`: a file counts under its whole name.
            is_file = cls == _basename(str(node.get("source_file") or ""))
            if node.get("file_type") != "document" and (  # a heading
                    cls == scope or cls.endswith("." + scope) and not is_file
                    or outer and cls == inner and is_member(owner, outer)):
                return True
            holders += [around for around in owners.get(owner, ()) if is_file and around not in holders]
        return False

    matches: list[dict] = []
    for node in graph.nodes.values():
        label = node.get("label")
        if not label:
            continue
        if node.get("file_type") in _NON_SYMBOL_FILE_TYPES:
            continue  # prose/evidence node, never a definition
        node_sym = _symbol_of_label(label)
        if not node_sym:
            continue
        if sym_has_dot:
            # Label carries the class (TS/Java style), or the class is recovered
            # from the method edge (Python style, label is ".method").
            label_ok = node_sym == sym or node_sym.endswith("." + sym)
            ok = label_ok or (_simple(node_sym) == sym_simple
                              and is_member(str(node.get("id")), class_part))
        else:
            ok = node_sym == sym or _simple(node_sym) == sym_simple
        if not ok:
            continue
        if file_filter_norm is not None:
            sf = str(node.get("source_file") or "")
            bn = _basename(sf)
            if bn not in file_filter_norm and bn.rsplit(".", 1)[0] not in file_filter_norm:
                continue
        matches.append(node)
    if file_filter:  # `env.svh` and `env.cc` may both have it, an import and its function in C
        bn = _basename(file_filter)
        matches = [n for n in matches if _basename(str(n.get("source_file") or "")) == bn] or matches

    entries = _config_entries(graph, name) if not matches and owned_by == ("method",) else []
    if not matches and not file_filter and owned_by == ("method",):
        # `tb.dut.u_core`, the name of an instance in a log or a waveform
        from graphify.instance_path import resolve_instance_path

        matches = [graph.nodes[nid] for nid in resolve_instance_path(
            name, graph.nodes, ((graph.edge_src(e), graph.edge_tgt(e), e) for e in graph.links)) if nid in graph.nodes]
        if err and (note := _instance_note(graph, name, _definitions(matches), bool(entries))):
            print(note, file=err)
    matches = entries or matches
    if not matches and sym_has_dot and owned_by == ("method",):
        # The class can be an instance, too: `uvm_test_top.env.driver.run_phase`
        classes = resolve(graph, name.strip().removesuffix("()").rpartition(".")[0], colons=False)
        inherited = _inherited(graph, classes, sym_simple)
        matches = [node for _base, node in inherited]
        for note in sorted({f"{str(node.get('label')).rpartition('.')[2]} from {base}"
                            for base, node in inherited if base}) if err else ():
            print(f"note: {class_part} inherits {note}", file=err)
    if not matches and sym_has_dot and owned_by == ("method",):
        # A field, a nested class, a method of one: only if no class has such a method.
        matches = resolve(graph, name, err, ("method", "contains", "defines", "case_of"), colons=False)
    if not matches and colons and "::" in name:
        return resolve(graph, ".".join(name.rsplit("::", 1)), err)

    # Collapse exact duplicate (id) nodes and give a byte-stable order.
    seen: set[str] = set()
    uniq: list[dict] = []
    for n in sorted(matches, key=_node_sort_key):
        nid = str(n.get("id"))
        if nid not in seen:
            seen.add(nid)
            uniq.append(n)
    return uniq


def _definitions(nodes: list[dict]) -> list[dict]:
    """*nodes* without the placeholders for a name if a definition of it is among them. (Of
    the modules that have an instance `u_mem`, one may be a vendor's.)"""
    from graphify.paths import is_definition

    def name(node: dict) -> str:
        return _simple(_symbol_of_label(node.get("label") or ""))

    defined = {name(n) for n in nodes if is_definition(n)}
    return [n for n in nodes if n.get("source_file") or name(n) not in defined]


def _instance_note(graph: TerseGraph, name: str, found: list[dict], is_entry: bool, limit: int = 8) -> str:
    """What an answer for ``name`` is about, if that is no declaration but an instance: about
    its module or class, and so about every other instance of it."""
    if len(found) != 1:
        return f"note: instances of {len(found)} definitions are called {name}" if found and "." not in name else ""
    what = str(found[0]["id"])
    if is_entry:
        return f"note: {name} is also an instance of {graph.name(what)}"
    names = sorted({f"{graph.name(graph.edge_src(e))}.{seen['instance']}" for e in graph.links
                    if e.get("relation") == "instantiates" and graph.edge_tgt(e) == what
                    for seen in _sightings(e) if seen.get("instance")})
    if len(names) < 2:
        return f"note: {name} is an instance of {graph.name(what)}"
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return f"note: the answer is about every instance of {graph.name(what)}: {', '.join(names[:limit])}{more}"


def _config_entries(graph: TerseGraph, name: str) -> list[dict]:
    """The entries `config_db vif (virtual bus_if)` of the UVM configuration
    database that are called ``vif``, or have this label."""
    key = name.removeprefix("config_db ")
    entries = {str(n["label"]).removeprefix("config_db "): n for n in graph.nodes.values()
               if (n.get("metadata") or {}).get("kind") == "config_db"}
    return [entry for label, entry in sorted(entries.items()) if key in (label, label.partition(" (")[0])]


def _node_sort_key(n: dict) -> tuple:
    return (
        str(n.get("source_file") or ""),
        _loc_to_int(n.get("source_location")) or 0,
        str(n.get("label") or ""),
        str(n.get("id") or ""),
    )


def _fmt_def(graph: TerseGraph, node: dict, with_text: bool = True) -> str:
    sf = str(node.get("source_file") or "")
    line = _loc_to_int(node.get("source_location"))
    loc = f"{sf}:{line}" if line else (sf or (str(node["label"]) if _is_sv(node) else "(unknown)"))
    if with_text and line:
        text = graph.source_line(sf, line)
        if text:
            return f"{loc}  {text}"
    return loc


def _partial_note(graph: TerseGraph, source_file: str) -> "str | None":
    """The partial-extraction warning for ``source_file``, or None.

    A file in this state lost symbols to a syntax-error region, so any
    answer drawn from it (a def, an outline) may be incomplete even
    though it looks authoritative.
    """
    info = graph.partial_files.get(_norm_path(source_file))
    if not info:
        return None
    line = info.get("error_line")
    kept = info.get("symbols_extracted")
    where = f"syntax error at line {line}" if line else "syntax error"
    return (
        f"note: {source_file} was partially extracted ({where}; "
        f"{kept} symbol(s) kept) — its symbols may be missing from this graph"
    )


def _not_found(out, name: str) -> int:
    file_filter, sym = _parse_name(name)
    sym = _symbol_of_label(sym)
    print(f"not found: no symbol matching '{name}'", file=out)
    hint_file = file_filter or f"<file>"
    print(
        f"  try `graphify def {sym}`, or `graphify outline {hint_file}` to list "
        f"a file's symbols",
        file=out,
    )
    return EXIT_NOT_FOUND


def _report_ambiguous(out, name: str, nodes: list[dict], graph: TerseGraph) -> int:
    print(
        f"ambiguous: '{name}' matches {len(nodes)} definitions; "
        f"disambiguate with Class.method or FILE:NAME:",
        file=out,
    )
    # A testbench has a build_phase() in every component.
    shown = nodes[:_MOST_CANDIDATES] if all(map(_is_sv, nodes)) else nodes
    for n in shown:
        print(f"  {_fmt_def(graph, n)}", file=out)
    if len(shown) < len(nodes):
        print(f"  ... and {len(nodes) - len(shown)} more", file=out)
    return EXIT_AMBIGUOUS


# ---------------------------------------------------------------------------
# Edge helpers
# ---------------------------------------------------------------------------
def _edge_sites(edge: dict) -> list[tuple[str, int | None]]:
    """Every (file, line) an edge was seen at: its own, then each ``also_seen``."""
    own_file = str(edge.get("source_file") or "")
    sites: list[tuple[str, int | None]] = []
    seen: set[tuple[str, int | None]] = set()

    def add(f: str, ln: int | None):
        key = (_norm_path(f), ln)
        if key not in seen:
            seen.add(key)
            sites.append(key)

    add(own_file, _loc_to_int(edge.get("source_location")))
    also = edge.get("also_seen")
    if isinstance(also, list):
        for ev in also:
            if not isinstance(ev, dict):
                continue
            f = str(ev.get("source_file") or own_file)
            add(f, _loc_to_int(ev.get("source_location")))
    return sites


def _sightings(edge: dict) -> list[dict]:
    """An edge, and what it notes of the other places that make the same link."""
    also = edge.get("also_seen")
    return [edge, *(seen for seen in (also if isinstance(also, list) else ()) if isinstance(seen, dict))]


def _site(edge: dict, seen: dict) -> tuple[str, int | None]:
    return _norm_path(seen.get("source_file") or edge.get("source_file")), _loc_to_int(seen.get("source_location"))


def _names_at(edge: dict, key: str = "instance") -> dict[tuple[str, int | None], set[str]]:
    """Where an edge was seen -> the names of the instances there."""
    names: dict[tuple[str, int | None], set[str]] = {}
    for seen in _sightings(edge):
        if seen.get(key):
            names.setdefault(_site(edge, seen), set()).add(str(seen[key]))
    return names


def _instances(edge: dict, key: str = "instance", text: str = "  as {}") -> dict[tuple[str, int | None], str]:
    """Where an edge was seen -> the names that it has there: ``  as u_rx, u_tx``."""
    return {site: text.format(", ".join(sorted(found))) for site, found in _names_at(edge, key).items()}


def _guess(graph: TerseGraph, edge: dict) -> str:
    """The mark of a link in SystemVerilog that may lead to the wrong place: to the nearest of
    several modules of one name, or to what a factory override puts in."""
    score = edge.get("confidence_score")
    is_sv = any(_is_sv(graph.nodes.get(nid, {})) for nid in (graph.edge_src(edge), graph.edge_tgt(edge)))
    return f"  [{edge.get('confidence')} {score:.2f}]" if is_sv and isinstance(score, float) and score < 0.8 else ""


def _accesses(graph: TerseGraph, edge: dict, is_passive: bool = False) -> dict[tuple[str, int | None], str]:
    """Where an edge was seen -> what a method does there with a register, an entry of the
    configuration database or a class: ``  (reads)``, ``  (hands it to csr_wr)``."""
    relation = edge.get("relation")
    if relation not in _ACCESS_RELATIONS:
        return {}
    access = _ACCESS_RELATIONS[relation][is_passive]
    uses = {site: f"  ({access})" for site in _edge_sites(edge) if access}
    for site in uses if relation == "overrides" else ():
        if other := graph.replacements.get((graph.edge_src(edge), site)):
            uses[site] = f"  ({access} by {other})" if is_passive else f"  ({access} it with {other})"
    # `csr_wr(ral.ctrl, ral.ctrl.get());` does both. Where the register is only handed on, that is all.
    handed = _instances(edge, "argument_of", "  (handed to {})" if is_passive else "  (hands it to {})")
    own = {site for seen in _sightings(edge) if not seen.get("argument_of")
           for site in _edge_sites({"source_file": edge.get("source_file"), **seen, "also_seen": None})}
    return uses | {site: uses.get(site, "") * (site in own) + text for site, text in handed.items()}


# ---------------------------------------------------------------------------
# rg cross-check
# ---------------------------------------------------------------------------
def _run_rg(
    symbol: str, root: Path, glob: "str | tuple[str, ...] | None", use: str = ""
) -> "list[tuple[str, int, str]] | None":
    """Run ``rg`` for ``symbol(`` under ``root``, or for ``symbol`` followed by the
    pattern ``use``. Returns (file, line, text) hits relative to ``root``, or
    ``None`` when ``rg`` is unavailable/unusable."""
    if shutil.which("rg") is None:
        return None
    pattern = r"\b" + re.escape(symbol) + (use or r"\s*\(")
    if glob and "*.sv" in glob and not use:
        # or an instance: `fifo u_tx (...)`, `fifo #(.W(8)) u_tx (...)`, `fifo u_tx [3:0] (...)`,
        # and the names may have a line for themselves
        name = re.escape(symbol)
        pattern = rf"^\s*{name}(\s+\w+)?\s*$|\b{name}(\s*[(#]|\s+\w+\s*(\[.*\]\s*)?\()"
    cmd = ["rg", "--no-heading", "-n", "--null", "--no-messages"]
    for g in (glob,) if isinstance(glob, str) else (glob or ()):
        cmd += ["-g", g]
    # graph.json is a single line with the label of every symbol, so it always matched.
    cmd += ["-g", "!graphify-out/", "--", pattern, "."]
    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # rg exits 1 when there are no matches (not an error); 2 is a real failure.
    if proc.returncode not in (0, 1):
        return None
    hits: list[tuple[str, int, str]] = []
    out = proc.stdout
    pos = 0
    end = len(out)
    while pos < end:
        nul = out.find("\0", pos)
        if nul == -1:
            if out[pos:].strip("\r\n"):
                return None
            break
        path = out[pos:nul]
        if not path:
            return None
        nl = out.find("\n", nul + 1)
        if nl == -1:
            rest = out[nul + 1:]
            pos = end
        else:
            rest = out[nul + 1:nl]
            pos = nl + 1
        lineno, sep, text = rest.rstrip("\r").partition(":")
        if not sep or not (lineno.isascii() and lineno.isdigit()):
            return None
        hits.append((_norm_path(path).removeprefix("./"), int(lineno), text.strip()))
    return hits


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_def(graph: TerseGraph, name: str, out, err) -> int:
    nodes = _definitions(resolve(graph, name, err))
    if not nodes:
        code = _not_found(err, name)
        if graph.partial_files:
            print(
                f"note: this graph has {len(graph.partial_files)} partially "
                "extracted file(s); the symbol may be among their missing "
                "symbols",
                file=err,
            )
        return code
    # def LISTS every definition (ambiguity is the answer here, not a refusal).
    noted: set[str] = set()
    for n in nodes:
        print(_fmt_def(graph, n), file=out)
        sf = str(n.get("source_file") or "")
        if sf and sf not in noted:
            note = _partial_note(graph, sf)
            if note:
                print(note, file=err)
                noted.add(sf)
    return EXIT_OK


def _with_constructors(graph: TerseGraph, ids: set[str]) -> set[str]:
    """``ids``, and the constructors of the classes among them: `Reader("x")` is a
    call of `Reader.__init__` where the class declares one."""
    found = set(ids)
    for e in graph.links:
        if e.get("relation") == "method" and graph.edge_src(e) in ids:
            cls, member = graph.nodes.get(graph.edge_src(e), {}), graph.nodes.get(graph.edge_tgt(e), {})
            name, metadata = _simple(_symbol_of_label(member.get("label") or "")), member.get("metadata")
            ext = PurePosixPath(_norm_path(cls.get("source_file"))).suffix.lower()
            if (name == _CONSTRUCTOR_BY_SUFFIX.get(ext)
                    or isinstance(metadata, dict) and metadata.get("kind") == "constructor"  # Java, C#, ...
                    or _EXT_TO_GLOB.get(ext) == _C_CPP_GLOBS and name == cls.get("label")):
                found.add(graph.edge_tgt(e))
    return found


def _resolve_one(graph: TerseGraph, name: str, out, err) -> "dict | int":
    nodes = _definitions(resolve(graph, name, err))
    if not nodes:
        return _not_found(err, name)
    if len(nodes) > 1:
        # A class and its constructor are one answer.
        ids = {str(n["id"]) for n in nodes}
        classes = [n for n in nodes if not str(n.get("label")).endswith("()")]
        if len(classes) == 1 and ids <= _with_constructors(graph, {str(classes[0]["id"])}):
            return classes[0]
        return _report_ambiguous(err, name, nodes, graph)
    return nodes[0]


def _base_name(graph: TerseGraph, method: str) -> str:
    """``Base.close``: a method's label may leave the class out."""
    cls = next((cls for cls, _, e in graph.types.in_edges(method, data=True) if e["relation"] == "method"), "")
    return f"{graph.nodes.get(cls, {}).get('label')}.{_simple(_symbol_of_label(graph.nodes[method].get('label') or ''))}"


def _receivers(graph: TerseGraph, called: str, edge: dict, sites: "list[tuple[str, int | None]]") -> set[str]:
    """The classes of the objects that the ``sites`` of ``edge`` call the base-class method
    ``called`` on, "" for that class itself. Those of `super.close()` and `Base::close()`
    are left out: they never run a method that overrides this one."""
    cls, _, member = map(re.escape, _base_name(graph, called).rpartition("."))
    noted: dict[tuple[str, int | None], set[str]] = {}
    for seen in _sightings(edge):
        noted.setdefault(_site(edge, seen), set()).add(str(seen.get("receiver") or ""))

    def is_handed_up(site: tuple[str, int | None]) -> bool:
        code = re.sub(r'"(?:\\.|[^"\\])*"|//.*|/\*.*?(?:\*/|$)|\b(?:task|function)\b[^;(]*', "", graph.source_line(*site))
        calls = re.findall(rf"(\bsuper\.|\b{cls}::)?\b{member}\b", code)
        return bool(calls) and all(calls)

    return {name for site in (sites if edge.get("context") != "super_call" else ()) if not is_handed_up(site)
            for name in noted.get(site, ("",))}


def _may_run(graph: TerseGraph, method: str, receivers: set[str]) -> bool:
    """Whether a call on one of the ``receivers`` may run ``method``, which overrides the one
    that is called. `writer.close()` never runs that of a `Reader`: both only share a base."""
    from graphify.affected import may_run

    return any(may_run(graph.class_names(method), name) for name in receivers)


def _names_object(graph: TerseGraph, name: str, file: str, line: "int | None") -> bool:
    """Whether a call of the method ``name`` is one of another object: `env.reset()`, not `reset()`."""
    member = re.escape(name.rpartition(".")[2].removesuffix("()"))
    return bool(re.search(rf"(?<!\bthis)(?<!\bsuper)\.{member}\b", graph.source_line(file, line)))


def _caller_rows(
    graph: TerseGraph, target_ids: "set[str]", overriding: "tuple[str, ...]" = (),
    left_out: "dict[tuple[str, int | None], set[str]] | None" = None,
) -> list[tuple[str, int | None, str, str]]:
    """(file, line, caller_label, caller_id) for every call site into ``target_ids``. With
    ``overriding``, only those that may run one of these methods, which override the target.
    The others go to ``left_out``, with the classes of their objects."""
    rows: list[tuple[str, int | None, str, str]] = []
    seen: set[tuple[str, int | None, str, str]] = set()
    placed: set[tuple[str, int | None, str, str]] = set()
    guesses: dict[tuple[str, int | None, str, str], str] = {}
    instances: dict[tuple[tuple[str, int | None], str], str] = {}
    for e in graph.links:
        is_access = e.get("relation") in _ACCESS_RELATIONS
        if e.get("relation") not in CALL_RELATIONS and not is_access:
            continue
        accesses: dict[tuple[str, int | None], str] = {}
        if graph.edge_tgt(e) in target_ids:
            caller_id, called, call = graph.edge_src(e), graph.edge_tgt(e), e
            accesses = _accesses(graph, e)
            sites = list(accesses) if is_access else _edge_sites(e)
        elif e.get("reverse_call") and graph.edge_src(e) in target_ids:
            # The target is called through the reverse-direction leg the
            # undirected build dropped (#5944). The stamp carries the dropped
            # leg's call site; fall back to the caller's definition if absent.
            caller_id, called = graph.edge_tgt(e), graph.edge_src(e)
            stamp = e.get("reverse_call")
            call = stamp if isinstance(stamp, dict) else {}
            sites = [s for s in _edge_sites(call) if s[0]]
            if not sites:
                # Older stamps without site info: point at the caller's
                # definition rather than a misleading kept-leg site.
                caller_node = graph.nodes.get(caller_id, {})
                sites = [(
                    str(caller_node.get("source_file") or ""),
                    _loc_to_int(caller_node.get("source_location")),
                )]
        else:
            continue
        caller_label = graph.name(caller_id)
        if e.get("relation") == "instantiates":
            instances.update({(site, caller_id): name for site, name in _instances(e).items()})
        for f, ln in sites:
            if overriding:
                receivers = _receivers(graph, called, call, [(f, ln)])
                if not any(_may_run(graph, nid, receivers) for nid in overriding):
                    if receivers and left_out is not None:
                        left_out.setdefault((f, ln), set()).update(receivers)
                    continue
            key = (f or str(graph.nodes.get(caller_id, {}).get("source_file") or ""), ln,
                   caller_label + accesses.get((f, ln), ""), caller_id)
            if e.get("relation") == "instantiates":
                placed.add(key)
            if key not in seen:
                seen.add(key)
                rows.append(key)
                guesses[key] = _guess(graph, e)
    # A UVM component belongs to the class whose method creates it. The method says it all.
    created = {row[:2] for row in rows if row not in placed}
    # One line can create a part of several classes, as that of a factory override does.
    names = {row: instances.get((row[:2], row[3])) or instances.get((row[:2], graph._owner.get(row[3], "")), "")
             for row in rows}
    rows = [(*row[:2], row[2] + names[row] + guesses[row], row[3]) for row in rows
            if row not in placed or row[:2] not in created]
    rows.sort(key=lambda r: (r[0], r[1] or 0, r[2], r[3]))
    return rows


def _component(graph: TerseGraph, nid: str) -> str:
    """The component if ``nid`` is one of its phases, or its constructor, else ``""``.
    UVM itself calls the phases, so what leads to one is who creates the component."""
    is_phase = _is_sv(graph.nodes.get(nid, {})) and re.search(r"(_phase|\.new)\(\)$", graph.name(nid))
    return graph._owner.get(nid, "") if is_phase else ""


def _lineage(graph: TerseGraph, cls: str) -> list[str]:
    """A SystemVerilog class and the classes it derives from, the nearest first."""
    found = [cls] if _is_sv(graph.nodes.get(cls, {})) and cls in graph.types else []
    for nid in found:
        found += [base for _, base, e in graph.types.out_edges(nid, data=True)
                  if e["relation"] == "inherits" and base not in found]
    return found


def _inherited_parts(graph: TerseGraph, cls: str, replaced: bool = False) -> list[
        tuple[str, dict, tuple[str, int | None], str]]:
    """What the base classes of a component create for it: (base class, edge, place, ``  as name``).
    ``replaced``: what they do not, since it, or a class between them, gives the part another type."""
    found: list[tuple[str, dict, tuple[str, int | None], str]] = []
    known: set[str] = set()
    for base in _lineage(graph, cls):
        own: set[str] = set()
        for e in graph.parts.get(base, ()):
            for site, names in _names_at(e).items():
                own |= names
                left = names - known  # `u_a` and `u_b` may stand in one line, and `u_a` be replaced
                if base != cls and bool(left) != replaced:
                    found.append((base, e, site, "  as " + ", ".join(sorted(left or names))))
        known |= own
    return found


def _derives_from(graph: TerseGraph, cls: str, *names: str) -> bool:
    return any(graph.name(base) in names for base in _lineage(graph, cls))


def _is_register(graph: TerseGraph, nid: str) -> bool:
    return _derives_from(graph, nid, "uvm_reg", "uvm_reg_fifo", "uvm_reg_indirect_data", "uvm_mem", "uvm_vreg")


def _is_of_model(graph: TerseGraph, nid: str) -> bool:
    """Whether this is a register block or a method of one."""
    return any(_derives_from(graph, cls, "uvm_reg_block", "uvm_reg_file") for cls in (nid, graph._owner.get(nid, "")))


def _builds_model(graph: TerseGraph, nid: str) -> bool:
    """Whether this is a register block, or the method in which it creates its registers."""
    name = graph.name(nid)
    return _is_of_model(graph, nid) and (not name.endswith("()") or name.endswith((".new()", ".build()")))


def _only_has(graph: TerseGraph, edge: dict) -> bool:
    """Whether an edge says no more than that a register model has a register. It creates
    them all and puts them on a map, which is no use of any of them."""
    user = graph.edge_src(edge)
    return _is_of_model(graph, user) and (_builds_model(graph, user) or not _accesses(graph, edge))


def _heirs(graph: TerseGraph, cls: str) -> dict[str, str]:
    """The classes that derive from ``cls``, and their constructors -> the name."""
    found = [cls]
    for base in found if not graph.name(cls).startswith("uvm_") else ():
        found += [heir for heir, _, e in graph.types.in_edges(base, data=True)
                  if e["relation"] == "inherits" and heir not in found]
    return {nid: graph.name(heir) for heir in found[1:] for nid in _with_constructors(graph, {heir})}


def _running(graph: TerseGraph, method: str) -> list[str]:
    """The classes whose objects run a method: its own, and those that derive from it.
    One with another method of this name has to call ``super`` for that."""
    cls, label = graph._owner[method], str(graph.nodes.get(method, {}).get("label"))
    runs = {cls: method}
    for base in (found := [cls]):
        for heir, _, e in graph.types.in_edges(base, data=True) if not graph.name(base).startswith("uvm_") else ():
            own = graph.methods.get(heir, {}).get(label)
            method = graph.edge_tgt(own) if own else runs[base]
            if e["relation"] == "inherits" and heir not in runs and (
                    method == runs[base] or (method, runs[base]) in graph.handed_up):
                runs[heir] = method
                found.append(heir)
    return found


def _sv_code(line: str) -> str:
    """The line without its comments."""
    return re.sub(r'("(?:\\.|[^"\\])*")|//.*|/\*.*?(\*/|$)|^\*+(?![\w(*]).*', r"\1", line)


def _sv_uses(kind: str, name: str, line: str) -> int:
    """How often a line that rg found has the name in code, and not in a comment, in a
    message, as a port (`.clear(1'b0)`) or as what a class calls itself
    (`super.new("my_seq")`). The name of a class in a string is one for the factory as
    the first argument of a call and in a list (`string seqs[] = {"my_seq", "other"}`)."""
    code, name = _sv_code(line), re.escape(name)
    if kind == "class":
        text = rf'(^|[({{])\s*("\w+"\s*,\s*)*"{name}"'
        own = rf"\b(new|create|name|\w*type_name\w*|uvm_(info|warning|error|fatal)\w*)\s*{text}"
        return bool(re.search(rf"\b{name}\s*(#.*)?::|{text}", code) and not re.search(own, code))
    code = re.sub(r'"(\\.|[^"\\])*"', '""', code)
    if kind not in _SV_USES:  # `bus_if u_bus (`, but not `interface bus_if (` or `virtual bus_if #(8) vif`
        return bool(re.search(rf"(?<!\w){name}(?!\w)", re.sub(
            r"\b(virtual|interface|(macro)?module|program|checker|covergroup|class|extends|implements|typedef"
            r"|function|task)\s+"
            rf"(automatic\s+|static\s+|\w+\s*::\s*)*{name}(?!\w)",
            "", code)))
    use = rf"((?<![\w.$])|[\w)\]]\s*\.\s*){name}\s*" + (r"\(" if kind in ("function", "task") else r"[()]")
    return len(re.findall(rf"\b{name}\s*\." if kind == "constraint" else use, code))


def _is_sv(node: dict) -> bool:
    return (node.get("metadata") or {}).get("language") == "systemverilog"


def _kind(graph: TerseGraph, nid: str) -> str:
    """``class``, ``module``, ... of a SystemVerilog declaration."""
    node = graph.nodes.get(nid, {})
    return str((node.get("metadata") or {}).get("kind") or "") if _is_sv(node) else ""


def _full_name(graph: TerseGraph, nid: str) -> str:
    """``Reader.close`` or ``io.py:close``, as the commands take it."""
    symbol = _symbol_of_label(graph.name(nid))
    return symbol if "." in symbol or "::" in symbol else f"{_basename(graph.nodes[nid]['source_file'])}:{symbol}"


def _exported_name(graph: TerseGraph, source_file: str, name: str) -> str:
    """What C calls the Verilog function or task by, or ``""`` if its file does not export it."""
    found = re.search(
        rf'^[^/\n]*\bexport\s+"DPI(-C)?"\s+((\w+)\s*=\s*)?(function|task)\s+{re.escape(name)}\s*;',
        "\n".join(graph.source_lines(source_file)), re.MULTILINE)
    return (found[3] or name) if found else ""


def cmd_callers(graph: TerseGraph, name: str, depth: int, out, err) -> int:
    from graphify.paths import is_constructor

    node = _resolve_one(graph, name, out, err)
    if isinstance(node, int):
        return node
    target_id = str(node["id"])

    # Print the caller tree to the requested depth.
    target_ids = _with_constructors(graph, {target_id})
    visited: set[str] = set(target_ids)
    by_library: set[str] = set()
    elsewhere: dict[str, dict[tuple[str, int | None], set[str]]] = {}

    def walk(targets: set[str], level: int, heirs: "dict[str, str] | None" = None):
        rows = [(*row, "") for row in _caller_rows(graph, targets)]
        if heirs is not None:  # who creates a component, or one derived from it
            made = {site: f"  (creates {heirs[graph.edge_tgt(e)]})" for e in graph.links if graph.edge_tgt(e) in heirs
                    and e.get("relation") in CALL_RELATIONS for site in _edge_sites(e)}
            rows = [(*row[:4], made.get(row[:2], "")) for row in rows if row[:2] not in graph.super_calls]
        overridden: dict[str, tuple[str, ...]] = {}
        for nid in sorted(targets):
            for method in graph.overridden.get(nid, ()):
                overridden[method] = *overridden.get(method, ()), nid
        for method, overriding in sorted(overridden.items()):
            base = _base_name(graph, method)
            left_out = elsewhere.setdefault(base, {}) if level == 0 else None
            found = [(*row, f"  (as {base}())") for row in _caller_rows(graph, {method}, overriding, left_out)]
            if base.startswith("uvm_") and not any(graph.name(nid).startswith("uvm_") for nid in targets):
                # The library calls whatever there is, for everybody.
                by_library.update({base} if level == 0 else ())
                found = [row for row in found if not row[2].startswith("uvm_")]
            rows += found
        for f, ln, caller_label, caller_id, note in rows:
            loc = f"{f}:{ln}" if ln else f
            print(f"{'  ' * level}{loc}  {caller_label}{note}", file=out)
            component = _component(graph, caller_id) or (caller_id if _kind(graph, caller_id) == "class" else "")
            caller_id = component or caller_id
            if level + 1 < depth and caller_id not in visited:
                visited.add(caller_id)
                above = _with_constructors(graph, {component}) if component else {caller_id}
                heirs = _heirs(graph, component) if component else None
                walk({*above, *(heirs or ())}, level + 1, heirs)

    walk(target_ids, 0)
    for base, places in elsewhere.items():
        if places and not base.startswith("uvm_"):
            classes = sorted(set().union(*places.values()))
            print(f"note: {len(places)} more call(s) of {base}() are on objects of other classes "
                  f"({', '.join(classes[:3])}{', ...' if len(classes) > 3 else ''}); `callers {base}` has them", file=out)
    given = sorted({graph.name(graph.edge_src(e)) for e in graph.links if graph.edge_tgt(e) == target_id
                    and e.get("context") == "generic_arg"}) if _kind(graph, target_id) == "class" else []
    if given and not _caller_rows(graph, target_ids):
        print(f"note: no code creates it by name, but it is a type argument of {', '.join(given[:8])}"
              + (f" and {len(given) - 8} more" if len(given) > 8 else ""), file=out)
    if component := _component(graph, target_id):
        if not is_constructor(node):
            print(f"note: UVM calls it, a phase of a component; `callers {graph.name(component)}` "
                  "shows who creates that", file=out)
    elif by_library:
        print(f"note: UVM calls it too, as {', '.join(sorted(by_library))}()", file=out)
    elif _is_sv(node) and _simple(_symbol_of_label(node["label"])) in ("pre_randomize", "post_randomize"):
        print("note: `randomize()` runs it, also as part of an object with a `rand` field of the class", file=out)
    kind = (node.get("metadata") or {}).get("kind") if _is_sv(node) else None
    if kind == "config_db":
        print("note: no rg cross-check; a macro that calls set() or get() is not in the graph", file=out)
        return EXIT_OK
    if kind in ("typedef", "type"):  # `type`: a class or a typedef of a library
        kind = "class"

    # rg cross-check over the target's language (non-optional: the graph
    # under-reports callers). Exclude the call sites the graph already has and the
    # definition lines themselves; whatever remains is a graph miss. rg finds every
    # symbol of this name, so what the graph knows about the others counts too.
    sym_simple = _simple(_symbol_of_label(node["label"]).replace("::", "."))
    if kind == "constructor":
        sym_simple, kind = graph.name(target_id).removesuffix(".new()"), "class"
    target_sf = str(node.get("source_file") or "")
    ext = PurePosixPath(target_sf.replace("\\", "/")).suffix
    if (ext == ".sql" or target_sf.startswith("postgresql:")) and not str(node.get("label") or "").endswith("()"):
        # `orders(` is not how SQL uses a table, so a search for it proves nothing.
        used = sym_simple.strip('"')
        print(f"note: rg cross-check skipped ({used} is not a routine); search for {used} "
              "to find what the graph does not know", file=out)
        return EXIT_OK
    glob = _SV_GLOBS if _is_sv(node) else _EXT_TO_GLOB.get(ext)  # one of a library has no file
    is_hdl = glob == _SV_GLOBS
    out_dir = graph.out_dir
    if out_dir and out_dir != graph.root and out_dir.is_relative_to(graph.root):
        own = re.sub(r"[*?[{}]", r"[\g<0>]", out_dir.relative_to(graph.root).as_posix())
        glob = (*(glob or ()), f"!/{own}/")
    hits = _run_rg(sym_simple, graph.root, glob, *filter(None, [_SV_USES.get(str(kind))]))
    c_name = _exported_name(graph, target_sf, sym_simple) if is_hdl else ""
    if hits is not None and c_name:
        in_c = _run_rg(c_name, graph.root, _C_CPP_GLOBS)
        # `int c_log(int n);` declares it: only a type is in front. A file with a function of the name calls that one.
        declares = re.compile(rf"(?!(return|else|do|throw|case)\b)([a-zA-Z_]\w*(::\w+)*[\s*&]+)+{re.escape(c_name)}\s*\(")
        own_files = {_norm_path(n.get("source_file")) for n in graph.nodes.values() if n.get("label") == f"{c_name}()"}
        hits = None if in_c is None else hits + [
            hit for hit in in_c if hit[0] not in own_files and not declares.match(hit[2])
            # A prototype may have its type on the line above.
            and ("(" in (above := graph.source_line(hit[0], hit[1] - 1)) or not declares.match(f"{above} {hit[2]}"))]
    if hits is None:
        print(
            "note: rg cross-check skipped (ripgrep not installed); "
            "graph callers may under-report",
            file=out,
        )
        return EXIT_OK

    def place(nid: str) -> tuple[str, int | None]:
        found = graph.nodes.get(nid, {})
        return _norm_path(found.get("source_file")), _loc_to_int(found.get("source_location"))

    # A node without a file stands for "one of these, or another", so it is left out,
    # and so is the `Reader` that Java's `new Reader() {...}` makes.
    outside = [n for n in graph.nodes.values() if str(n.get("label")).endswith(f"::{sym_simple}()")]
    namesakes = _with_constructors(graph, {str(n["id"]) for n in resolve(graph, sym_simple) + outside
                                           if n.get("source_file") and not n.get("_java_anonymous")})
    functions = {nid for nid in namesakes if str(graph.nodes[nid].get("label")).endswith("()")}
    known_sites = {row[:2] for row in _caller_rows(graph, target_ids)}
    if _is_sv(node):  # it declares every variable, so what a call leads to is known, but not for a call in C
        known_sites |= {row[:2] for row in _caller_rows(graph, namesakes) if row[0].endswith(_SV_SUFFIXES)} | {
            *map(place, (target_ids | namesakes) - functions)}
    if kind == "class":
        known_sites |= {site for e in graph.links if e.get("relation") == "references" and graph.edge_tgt(e) in namesakes
                        for site in _edge_sites(e)}
    declared = {place(nid) for nid in target_ids | functions}
    # The edge from reader.cpp has the line of `void Reader::close() {`, and the one from a
    # class in TypeScript those of all overloads.
    declared.update(site for e in graph.links if e.get("relation") in ("contains", "method")
                    and graph.edge_tgt(e) in functions for site in _edge_sites(e))
    called: dict[tuple[str, int | None], set[str]] = {}
    for e in graph.links:
        back = e.get("reverse_call")  # the other half of a mutual call
        for nid, call in (graph.edge_tgt(e), e), (graph.edge_src(e), back):
            if nid in namesakes and e.get("relation") == "calls" and isinstance(call, dict):
                for site in _edge_sites(call):
                    # C# ties `new Reader(1)` to the class and to its constructor.
                    called.setdefault(site, set()).add(
                        graph._owner[nid] if graph._owner.get(nid) in namesakes else nid)
    use = re.compile(rf"\b({re.escape(sym_simple)}|{re.escape(c_name or sym_simple)})\s*\(")
    # The definition keyword line, even if the node had no recorded line.
    words = "def|fun|func|function|fn|public|private|protected|internal|static|override"
    if is_hdl:
        words = rf"(?:/\*.*?\*/\s*)*(?:{words}|task|extern|pure|virtual|local)"
    definition = re.compile(
        rf"(({words})[\s*][^=({{;]*"
        r"|func\s*\([^)]*\)\s*"  # func (r *Reader) Close() {
        r"|.*\b(class|record|struct)\s+)" + use.pattern)
    misses: list[tuple[str, int, str]] = []
    others: list[set[str]] = []
    for f, ln, text in hits:
        # `bus_if bus` as the last port of a header looks like `fifo u_tx`
        if (f, ln) in known_sites or (
                f.endswith(_SV_SUFFIXES) and "(" not in text and graph.source_line(f, ln + 1).startswith(")")):
            continue
        uses = len(use.findall(text))
        if is_hdl:  # an instance is one too, `fifo u_tx (...)`
            uses = _sv_uses(str(kind), sym_simple if f.endswith(_SV_SUFFIXES) else c_name, text)
        # `void close() { inner.close(); }` declares one and calls another.
        known = called.get((f, ln), set())
        is_declared = (f, ln) in declared or definition.match(text)
        if not is_declared and f.endswith(_SV_SUFFIXES):  # `import "DPI-C" function int` may end its line there
            header = "\n".join(_sv_code(graph.source_line(f, line)) for line in range(ln - 3, ln + 1))
            is_declared = re.search(rf'\b(function|task)\b[^;()"]*\b{re.escape(sym_simple)}\s*\(.*\Z', header)
        if uses > len(known) + bool(is_declared):
            misses.append((f, ln, text))
        elif known:
            others.append(known)
    if others:
        lines = Counter(_full_name(graph, nid) for known in others for nid in known)
        ranked = sorted(lines.items(), key=lambda line: (-line[1], line[0]))
        names = [f"{other} ({count})" for other, count in ranked[:5]]
        more = f" and {len(lines) - 5} more" if len(lines) > 5 else ""
        print(f"note: {len(others)} more call line(s) lead to another {sym_simple}: "
              f"{', '.join(names)}{more}", file=out)
    if not misses:
        print("rg agrees" + (f' (on `{sym_simple}::type_id::create` and "{sym_simple}" in SystemVerilog files; '
                             "`x = new()` names no class)" if kind == "class" else ""), file=out)
    else:
        print(
            f"rg found {len(misses)} call line(s) the graph has no edge for "
            f"(graph-miss):",
            file=out,
        )
        for f, ln, text in sorted(misses, key=lambda r: (r[0], r[1])):
            print(f"  {f}:{ln}  {text}", file=out)
    return EXIT_OK


def cmd_callees(graph: TerseGraph, name: str, out, err) -> int:
    node = _resolve_one(graph, name, out, err)
    if isinstance(node, int):
        return node
    source_id = str(node["id"])
    lineage = _lineage(graph, source_id)
    # What its methods call tells what a sequence does. Of a component they say which
    # sequences it starts, what it overrides and how it configures the parts.
    methods = dict.fromkeys({source_id} if _is_sv(node) else _with_constructors(graph, {source_id}), "") | {
        method: f"  (in {str(graph.nodes.get(method, {}).get('label')).lstrip('.')})"
        for _, method, e in (graph.types.out_edges(source_id, data=True) if lineage else ()) if e["relation"] == "method"}
    sources = {source_id: ""} if any(map(graph.parts.get, lineage)) else methods
    rows: list[tuple[str, int | None, str]] = []
    seen: set[tuple[str, int | None, str]] = set()
    for e in graph.links:
        if e.get("relation") not in CALL_RELATIONS:
            continue
        if graph.edge_src(e) in sources or (
                graph.edge_src(e) in methods and graph.name(graph.edge_tgt(e)).endswith(".body()")):
            caller_id, callee_id = graph.edge_src(e), graph.edge_tgt(e)
            sites = _edge_sites(e)
        elif e.get("reverse_call") and graph.edge_tgt(e) in sources:
            # The source's own call into the surviving edge's source was the
            # reverse-direction duplicate the undirected build dropped
            # (#5944); the stamp carries the dropped leg's call site.
            caller_id, callee_id = graph.edge_tgt(e), graph.edge_src(e)
            stamp = e.get("reverse_call")
            sites = (
                [s for s in _edge_sites(stamp) if s[0]]
                if isinstance(stamp, dict)
                else []
            )
            if not sites:
                callee_node = graph.nodes.get(callee_id, {})
                sites = [(
                    str(callee_node.get("source_file") or ""),
                    _loc_to_int(callee_node.get("source_location")),
                )]
        else:
            continue
        callee_label = graph.name(callee_id)
        instances = _instances(e) if e.get("relation") == "instantiates" else {}
        for f, ln in sites:
            key = (f, ln, callee_label + instances.get((f, ln), "") + methods.get(caller_id, "") + _guess(graph, e))
            if key not in seen:
                seen.add(key)
                rows.append(key)
    # `ral.ctrl.write()` is a method of uvm_reg. Which register it writes says more.
    uses = {(site, graph.name(graph.edge_tgt(e)) + use + methods[graph.edge_src(e)] + _guess(graph, e))
            for e in graph.links if _is_sv(node) and graph.edge_src(e) in methods
            for site, use in _accesses(graph, e, is_passive=True).items()}
    used = {site for site, _label in uses}
    rows = [row for row in rows if row[:2] not in used or not row[2].startswith("uvm_")]
    rows += [(*site, label) for site, label in uses]
    rows += [(*site, f"{graph.name(graph.edge_tgt(e))}{name}  (by {graph.name(base)}){_guess(graph, e)}")
             for base, e, site, name in _inherited_parts(graph, source_id)]
    if not rows:
        print(f"no callees recorded for {graph.name(source_id)}", file=out)
    for f, ln, callee_label in sorted(rows, key=lambda r: (r[0], r[1] or 0, r[2])):
        loc = f"{f}:{ln}" if ln else f
        print(f"{loc}  {callee_label}", file=out)
    if len(lineage) > 1 and ".body()" not in graph.methods.get(source_id, {}):  # what a sequence does
        for base, _node in _inherited(graph, [node], "body"):
            if not base.startswith("uvm_"):
                print(f"note: {graph.name(source_id)} inherits body() from {base}", file=out)
    return EXIT_OK


def cmd_chain(graph: TerseGraph, from_name: str, to_name: str, out, err, to_overrides: bool = False) -> int:
    """The shortest call path. ``to_overrides``: `source.close()` on a `Base` leads
    to `Reader.close` too."""
    from collections import deque

    from graphify.paths import is_constructor

    notes = None if to_overrides else err  # printed already
    starts = resolve(graph, from_name, notes)
    goals = resolve(graph, to_name, notes)
    if not starts:
        return _not_found(err, from_name)
    if not goals:
        return _not_found(err, to_name)
    goal_ids = _with_constructors(graph, {str(n["id"]) for n in goals})
    start_ids = _with_constructors(graph, {str(n["id"]) for n in starts})

    # A test gets to a register by an access. That it has the model with all of
    # them is no answer, unless the way starts in the model.
    registers = {nid for nid in goal_ids if _is_register(graph, nid)}
    if any(_builds_model(graph, nid) for nid in start_ids):
        registers = set()
    # Adjacency over directed call edges, keeping the edge for later rendering.
    adj: dict[str, list[tuple[str, dict]]] = {}
    for e in graph.links:
        if e.get("relation") not in CALL_RELATIONS and not (
                _is_sv(graph.nodes.get(graph.edge_src(e), {})) and e.get("relation") != "overrides"
                and _accesses(graph, e)):
            continue
        if graph.edge_tgt(e) in registers and _only_has(graph, e):
            continue
        adj.setdefault(graph.edge_src(e), []).append((graph.edge_tgt(e), e))
        if stamp := e.get("reverse_call"):
            # A mutual call keeps one stored edge; the dropped leg runs the
            # other way (#5944). It has its own call sites, unless the graph is an older one.
            back = {"relation": e["relation"], "source": graph.edge_tgt(e), "target": graph.edge_src(e), **stamp} \
                if isinstance(stamp, dict) and isinstance(stamp.get("source_file"), str) else e
            adj.setdefault(graph.edge_tgt(e), []).append((graph.edge_src(e), back))

    overriders: dict[str, list[str]] = {}
    for method, bases in graph.overridden.items() if to_overrides else ():
        for base in bases:
            if not graph.name(base).startswith("uvm_") or graph.name(method).startswith("uvm_"):
                overriders.setdefault(base, []).append(method)

    lineage = cache(partial(_lineage, graph))

    @cache
    def replaced(holder: str) -> set[tuple[str, tuple[str, int | None]]]:
        return {(graph.edge_tgt(e), site) for _, e, site, _ in _inherited_parts(graph, holder, replaced=True)}

    def steps(nid: str, holder: str) -> list[tuple[str, str, dict]]:
        """Where a method leads to. ``holder``: the class of the object that runs it, as
        `dut_init()` in a base class runs that of the test it is called for."""
        found: list[tuple[str, str, dict]] = []
        is_class = to_overrides and _kind(graph, nid) == "class"
        # UVM calls the phases of a component that somebody creates, and the body() of a
        # sequence. A class may have them from its base class. The way from a class may
        # start in any of its own methods too.
        known: set[str] = set()
        for cls in _lineage(graph, nid) if is_class else ():
            for label, e in graph.methods.get(cls, {}).items() if not graph.name(cls).startswith("uvm_") else ():
                method = graph.edge_tgt(e)
                if label not in known and (_component(graph, method) or nid in start_ids and (
                        cls == nid or _RUN_BY_UVM.search(graph.name(method)))):
                    found.append((method, nid, e))
            known.update(graph.methods.get(cls, {}))
        # No method names what `class my_test extends base_test #(.ENV_T(my_env))` creates.
        found += [(graph.edge_tgt(e), nid, e) for _, e, _, _ in _inherited_parts(graph, nid)] if is_class else []
        for called, edge in adj.get(nid, []):
            owner, sites = graph._owner.get(called, ""), _edge_sites(edge)
            if replaced(holder).issuperset((owner or called, site) for site in sites):
                continue  # `agent = AGENT_T::type_id::create("agent", this)` creates another class here
            if edge.get("context") == "super_call":
                if not owner and called not in goal_ids:
                    continue  # the class has no constructor, and `super.new()` creates no object
            elif owner and _is_sv(graph.nodes[called]) and is_constructor(graph.nodes[called]):
                found.append((owner, nid, edge))  # what a component creates is noted on its class
            own = lineage(holder) if owner in lineage(holder) else []
            if own and any(_names_object(graph, graph.name(called), *site) for site in sites):
                own = []
            found.append((called, holder if own or not owner else owner, edge))
            if called not in overriders or called != graph.edge_tgt(edge) or not (
                    receivers := _receivers(graph, called, edge, sites)):
                continue
            label = str(graph.nodes.get(called, {}).get("label"))
            nearest = next((cls for cls in own if label in graph.methods.get(cls, {})), "")
            for method in overriders[called]:
                cls = graph._owner.get(method, "")
                if not _may_run(graph, method, receivers):
                    continue
                if not own or holder in lineage(cls):
                    found.append((method, cls, edge))
                elif cls == nearest:
                    found.append((method, holder, edge))
        # A call that names the method goes before one that may run it.
        return sorted(found, key=lambda t: (*t[:2], t[0] not in (graph.edge_tgt(t[2]), graph.edge_src(t[2]))))

    # Multi-source BFS from every start definition to the nearest goal.
    prev: dict[tuple[str, str], tuple[tuple[str, str], dict]] = {}
    q: deque[tuple[str, str]] = deque((sid, graph._owner.get(sid, "")) for sid in sorted(start_ids))
    seen: set[tuple[str, str]] = set(q)
    found: tuple[str, str] | None = None
    # The edge that closes a cycle back onto a start that is also a goal
    # (`chain f f` for a recursive f, or f -> g -> f): the start is already
    # `seen`, so the plain BFS step below would never reach it again.
    closing: "tuple[tuple[str, str], dict] | None" = None
    while q:
        cur = q.popleft()
        if cur[0] in goal_ids and cur[0] not in start_ids:
            found = cur
            break
        for nid, holder, edge in steps(*cur):
            nxt = nid, holder
            if nid in start_ids and nid in goal_ids:
                found, closing = nxt, (cur, edge)
                break
            if nxt not in seen:
                seen.add(nxt)
                prev[nxt] = (cur, edge)
                q.append(nxt)
                if nid in goal_ids:
                    found = nxt
                    break
        if found:
            break

    if found is None and not to_overrides:
        return cmd_chain(graph, from_name, to_name, out, err, to_overrides=True)
    if found is None:
        print(
            f"no call path from '{from_name}' to '{to_name}'", file=out
        )
        return EXIT_OK
    # Reconstruct the traversed hops, keeping direction: a hop across a
    # mutual-call stamp runs opposite to the stored edge (#5944).
    hops: list[tuple[str, str, dict, str]] = []
    cur = found
    if closing is not None:
        cur, last_edge = closing
        hops.append((cur[0], found[0], last_edge, cur[1]))
    while cur in prev:
        parent, edge = prev[cur]
        hops.append((parent[0], cur[0], edge, parent[1]))
        cur = parent
    hops.reverse()

    def places(frm: str, to: str, e: dict, holder: str) -> list[tuple[str, int | None]]:
        """Where an edge makes this step. Not every place of it has to: at one of them, the
        class on the way may have another part, or the call goes to `super`."""
        called, sites = graph.edge_tgt(e), list(_accesses(graph, e)) or _edge_sites(e)
        if e.get("relation") == "instantiates" and graph.edge_src(e) != frm:
            return [site for _, part, site, _ in _inherited_parts(graph, frm) if part is e] or sites
        if to not in (graph.edge_src(e), called, graph._owner.get(called)):
            return [site for site in sites if _may_run(graph, to, _receivers(graph, called, e, [site]))] or sites
        return [site for site in sites if (graph._owner.get(called) or called, site) not in replaced(holder)] or sites

    # Which modules and components have a part of the kind that is on the way, and its names
    parts: dict[str, list[dict]] = {nid: [] for hop in hops for nid in hop[:2] if _is_sv(graph.nodes.get(nid, {}))}
    for e in graph.links if parts else ():
        if e.get("relation") == "instantiates" and graph.edge_tgt(e) in parts:
            parts[graph.edge_tgt(e)].append(e)
    created: list[str] = []
    for frm, to, e, holder in hops:
        src_label = graph.name(frm)
        tgt_label = graph.name(to)
        f = str(e.get("source_file") or "")
        ln = _loc_to_int(e.get("source_location"))
        if _is_sv(graph.nodes.get(frm, {})):
            (f, ln), *others = sorted(places(frm, to, e, holder), key=lambda site: (site[0] != f, site[0], site[1] or 0))
            holders = {frm, graph._owner.get(frm), graph.edge_src(e)}
            names = {site: name for part in parts.get(to, ()) if graph.edge_src(part) in holders
                     for site, name in _instances(part).items()}
            names |= {site: name for _, part, site, name in _inherited_parts(graph, frm) if part is e}
            if (f, ln) in names:
                created.append(to)
            also = [f"{'' if file == f else file}:{line}{names.get((file, line), '')[1:]}" for file, line in others]
            more = f" and {len(also) - 5} more" if len(also) > 5 else ""
            tgt_label += names.get((f, ln), "") + (f"  (also {', '.join(also[:5])}{more})" if also else "")
        loc = f"{f}:{ln}" if ln else (f or "?")
        text = graph.source_line(f, ln)
        tail = f"  {text}" if text else ""
        if to not in (graph.edge_src(e), graph.edge_tgt(e), graph._owner.get(graph.edge_tgt(e))):
            tgt_label += f"  (as {_base_name(graph, graph.edge_tgt(e))}())"
        print(f"{loc}  {src_label} -> {tgt_label}{_guess(graph, e)}{tail}", file=out)
    # There are other ways to a module with instances elsewhere, or to a component that others
    # create as well. Who asks for the path of an instance has to know.
    on_way = {nid for frm, _, e, _ in hops for nid in (frm, graph._owner.get(frm, ""), graph.edge_src(e))}
    for nid in created:
        if elsewhere := _other_holders(graph, [e for e in parts[nid] if graph.edge_src(e) not in on_way]):
            print(f"note: {graph.name(nid)} is also in {elsewhere}", file=out)
    return EXIT_OK


def _other_holders(graph: TerseGraph, instances: list[dict]) -> str:
    """What has these instances, with one instance of each: ``spi as u_fifo (rtl/spi.sv:8 and 2 more)``.
    Those of which that is a guess come last."""
    listed = []
    for e in sorted(instances, key=lambda e: (_guess(graph, e), graph.name(graph.edge_src(e)), graph.edge_src(e))):
        names = _instances(e)
        (f, ln, name), *others = sorted((f, ln or 0, names.get((f, ln), "")[1:]) for f, ln in _edge_sites(e))
        more = f" and {len(others)} more" if others else ""
        listed.append(f"{graph.name(graph.edge_src(e))}{name} ({f}:{ln}{more}){_guess(graph, e)[1:]}")
    return ", ".join(listed[:3]) + (f" and {len(listed) - 3} more" if len(listed) > 3 else "")


_MODULE_NAME_RE = re.compile(r"[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*")


def _module_file_ids(graph: TerseGraph, target: str) -> set[str]:
    """Nodes of the file a dotted module name (``pkg.store``, ``com.acme.Util``)
    names: ``pkg/store.<ext>`` or the package's ``pkg/store/__init__.<ext>``,
    matched on whole path components from the end of ``source_file``."""
    if not _MODULE_NAME_RE.fullmatch(target):
        return set()
    mod = target.replace(".", "/")
    ids: set[str] = set()
    for nid, n in graph.nodes.items():
        sf = str(n.get("source_file") or "").replace("\\", "/")
        p = PurePosixPath(sf)
        stem = str(p.with_suffix("")) if p.suffix else sf
        if p.stem == "__init__":
            stem = str(p.parent)
        if stem == mod or stem.endswith("/" + mod):
            ids.add(nid)
    return ids


def cmd_importers(graph: TerseGraph, target: str, out, err) -> int:
    # Match the imported file/module node(s). A node of a source file matches by
    # that file's name or stem (`store`, `store.py`, `foo.test` for foo.test.ts),
    # never by its own label (but see packages): a class or Markdown heading named
    # `store` elsewhere is not the module `store.py`, and matching it reported
    # that other file's importers. A node with no source_file (an external or
    # unresolved module such as `react`) matches by label, and any node by id.
    bn = _basename(target)
    wanted = {target, bn, bn.rsplit(".", 1)[0]}
    # A file named exactly like the target wins over files that only have it as
    # their stem (`config.py` is not config.py.json).
    target_ids: set[str] = set()
    exact_ids: set[str] = set()
    stem_ids: set[str] = set()
    for nid, n in graph.nodes.items():
        label = str(n.get("label") or "")
        sf = str(n.get("source_file") or "")
        # `import bus_pkg::*;` names the package, whatever file it is in.
        if nid == target or label == target and (n.get("metadata") or {}).get("kind") == "package":
            target_ids.add(nid)
        elif sf:
            bsf = _basename(sf)
            if bsf == bn:
                exact_ids.add(nid)
            elif bsf.rsplit(".", 1)[0] == bn:
                stem_ids.add(nid)
        elif {label, label.rsplit(".", 1)[0]} & wanted:
            target_ids.add(nid)
    target_ids |= exact_ids or stem_ids
    if not target_ids:
        target_ids = _module_file_ids(graph, target)
    if not target_ids:
        print(f"not found: no file or module matching '{target}'", file=err)
        return EXIT_NOT_FOUND
    rows: list[tuple[str, int | None, str]] = []
    seen: set[tuple[str, int | None]] = set()
    for e in graph.links:
        if e.get("relation") not in IMPORT_RELATIONS:
            continue
        if graph.edge_tgt(e) not in target_ids:
            continue
        importer = graph.nodes.get(graph.edge_src(e), {})
        imp_file = str(importer.get("source_file") or e.get("source_file") or "")
        for f, ln in _edge_sites(e):
            ff = f or imp_file
            if (ff, ln) not in seen:
                seen.add((ff, ln))
                rows.append((ff, ln, imp_file))
    if not rows:
        print(f"no importers recorded for '{target}'", file=out)
        return EXIT_OK
    for f, ln, _imp in sorted(rows, key=lambda r: (r[0], r[1] or 0)):
        print(f"{f}:{ln}" if ln else f, file=out)
    return EXIT_OK


def _is_test_file(path: str) -> bool:
    """The tests of a hardware design are ``tb/fifo_tb.sv`` or ``dv/env/...``."""
    from graphify.paths import _is_test_path

    return _is_test_path(path) or _EXT_TO_GLOB.get(PurePosixPath(path).suffix) == _SV_GLOBS and bool(re.search(
        r"(^|/)(tb|testbench|dv|verif)/|(^|/|_)(tb|testbench)([._][^/]*)?$", _norm_path(path)))


def _is_uvm_test(graph: TerseGraph, cls: str) -> bool:
    """Whether a class derives from ``uvm_test``. The graph may lack the last steps
    to it, as after ``class my_test extends vendor_test_base;``."""
    return any(re.search(r"(^|_)test(_base)?(_[a-z])?$", graph.name(base)) for base in _lineage(graph, cls)[1:])


def _tests_above(graph: TerseGraph, nid: str) -> dict[tuple[str, int], str]:
    """Where a testbench or a UVM test makes use of ``nid``, though maybe not itself.

    A testbench has the top of a design, and that has the other modules. A UVM test
    has the environment, and that has the other components. The sequences that a
    test starts may start others."""
    users: dict[str, list[tuple[str, tuple[str, int | None]]]] = {}  # class, module or method -> who has or runs it
    takers: dict[str, list[tuple[str, tuple[str, int | None]]]] = {}  # class -> what has it as a type argument
    ported: set[str] = set()  # methods that an analysis port leads to
    replaced = {site: graph.edge_src(e) for e in graph.links if e.get("relation") == "overrides"
                for site in _edge_sites(e)}
    for e in graph.links:
        used, user, relation = graph.edge_tgt(e), graph.edge_src(e), e.get("relation")
        if e.get("context") in ("super_call", "port"):  # what counts is who has the object, see above()
            ported.update({used} if e["context"] == "port" else ())
            continue
        if relation == "calls" and re.search(r"\.(new|body)\(\)$", graph.name(used)):
            used = graph._owner.get(used, "")
        for site in _edge_sites(e) if relation in ("calls", "instantiates", "references") else ():
            # The factory creates a replacement for the test that asks for it.
            if relation != "references" or site in replaced:
                users.setdefault(used, []).append((replaced.get(site, user), site))
            elif e.get("context") == "generic_arg" or _kind(graph, user) == "typedef":
                takers.setdefault(used, []).append((user, site))
    # A test may have a register, with all the others, and make no use of it.
    is_register = _is_register(graph, nid)
    accesses = {(graph.edge_src(e), site): text for e in graph.links if graph.edge_tgt(e) == nid
                and e.get("relation") != "overrides" and not (is_register and _only_has(graph, e))
                for site, text in _accesses(graph, e).items()}
    members = [graph.edge_tgt(e) for e in graph.methods.get(nid, {}).values()] if is_register else [nid]
    users[nid] = [*accesses, *(use for member in members for use in users.get(member) or takers.get(member, ()))]

    def is_run(method: str) -> bool:
        """Whether more than the callers of a method tell who runs it. UVM may, or the
        call names the method of a base class that it replaces."""
        label = str(graph.nodes.get(method, {}).get("label"))
        return method in ported or bool(_RUN_BY_UVM.search(graph.name(method))) or any(
            graph.edge_tgt(graph.methods[base][label]) in users
            for base in _lineage(graph, graph._owner[method])[1:] if label in graph.methods.get(base, {}))

    def above(user: str) -> list[str]:
        """Where to go on from: from a method to those who call it or have an object that runs it."""
        if user not in graph._owner:
            return [user, *_heirs(graph, user)]
        if is_register and _is_of_model(graph, user):
            return [] if _builds_model(graph, user) else [user]
        return [user, *(_running(graph, user) if is_run(user) or user not in users else ())]

    rows: dict[tuple[str, int], str] = {}
    itself = {nid, graph._owner.get(nid, nid)}
    parts = [nid, *(_running(graph, nid) if nid in graph._owner and is_run(nid) else _heirs(graph, nid))]
    for part in parts:
        # A base class that the graph lacks may create what it gets as a type argument.
        for user, (f, ln) in sorted(users.get(part) or takers.get(part, ()),
                                    key=lambda use: not graph.name(use[0]).endswith("()")):
            cls = graph._owner.get(user, user)
            if _is_uvm_test(graph, cls) or _kind(graph, cls) in ("module", "program") and _is_test_file(f):
                rows.setdefault((f, ln or 0), graph.name(user) + (
                    accesses.get((user, (f, ln)), "") if part in itself else f"  (by way of {graph.name(part)})"))
            else:
                parts += [other for other in above(user) if other not in parts]
    return rows


def cmd_tests(graph: TerseGraph, name: str, out, err) -> int:
    # Like callers/callees, fail closed on an ambiguous name: merging the tests
    # of every same-named definition would report tests of unrelated code as
    # exercising this one.
    node = _resolve_one(graph, name, out, err)
    if isinstance(node, int):
        return node
    target_ids = {str(node["id"])}
    # Tests exercise a type through its members far more often than through
    # the type node itself: a Kotlin test in the same package calls
    # `SelectionReport.render(...)`, and that calls edge targets the
    # `.render()` member node, not `SelectionReport` — so a class with a
    # thorough test suite reported "no tests found". Expand the target set
    # with the members hung off this node (`method` edges, plus `contains`
    # where a language emits membership that way) so member calls count.
    # The expansion walks member edges transitively (bounded): a method of
    # a nested class hangs two or more edges away, and a one-level walk
    # silently dropped its tests. It never starts from a file node: a file
    # `contains` every symbol it declares, so expanding one would report
    # tests of unrelated symbols as exercising the file.
    from graphify.build import _is_file_node_label

    if not _is_file_node_label(node.get("label"), node.get("source_file")):
        frontier = {str(node["id"])}
        for _ in range(_MEMBER_EXPANSION_DEPTH):
            nxt = {
                graph.edge_tgt(e)
                for e in graph.links
                if graph.edge_src(e) in frontier
                and e.get("relation") in ("method", "contains")
            } - target_ids
            if not nxt:
                break
            target_ids |= nxt
            frontier = nxt
    having = {(*site, graph.edge_src(e)) for e in graph.links if graph.edge_tgt(e) in target_ids
              and _only_has(graph, e) for site in _edge_sites(e)}
    itself = target_ids if _is_sv(node) else ()  # what a class of a testbench calls of its own is no test of it
    found = {(f, ln or 0, label) for f, ln, label, nid in _caller_rows(graph, target_ids)
             if _is_test_file(f) and nid not in itself and (f, ln, nid) not in having}
    known = {row[:2] for row in found}
    found |= {(*site, label) for site, label in (_tests_above(graph, str(node["id"])) if _is_sv(node) else {}).items()
              if site not in known}
    rows = sorted(found)
    if not rows:
        print(f"no tests found exercising {graph.name(str(node['id']))}", file=out)
    for f, ln, caller_label in rows:
        print(f"{f}:{ln}  {caller_label}" if ln else f"{f}  {caller_label}", file=out)
    if _is_register(graph, str(node["id"])):
        print("note: a test that goes through the whole register model, as with uvm_reg_bit_bash_seq, is not listed",
              file=out)
    return EXIT_OK


def cmd_outline(graph: TerseGraph, target: str, out, err) -> int:
    bn = _basename(target)
    # The target names a FILE, so match it against each node's source_file only.
    # Matching node labels too pulled in every file holding a symbol or Markdown
    # heading that happens to be named like the target (`# config` in a doc for
    # `outline config.py`), and could miss the file itself (`outline config`).
    # A file named exactly like the target wins (`config.py` is not
    # config.py.json); only when there is none does the target stand for a stem
    # (`config` -> config.py, `foo.test` -> foo.test.ts).
    exact: set[str] = set()
    by_stem: set[str] = set()
    for n in graph.nodes.values():
        sf = str(n.get("source_file") or "")
        bsf = _basename(sf)
        if not sf:
            continue
        if bsf == bn:
            exact.add(sf)
        elif bsf.rsplit(".", 1)[0] == bn:
            by_stem.add(sf)
    source_files = exact or by_stem
    if not source_files:
        print(f"not found: no file matching '{target}'", file=err)
        return EXIT_NOT_FOUND

    # Symbols: nodes whose source_file is one of the target files, excluding the
    # file node itself (its label is the basename).
    rows: list[tuple[int, str, str]] = []
    seen: set[str] = set()
    for n in graph.nodes.values():
        sf = str(n.get("source_file") or "")
        if sf not in source_files:
            continue
        if n.get("file_type") in _NON_SYMBOL_FILE_TYPES:
            continue  # prose/evidence node, not a symbol
        label = str(n.get("label") or "")
        if label == _basename(sf):
            continue  # the file node, not a symbol
        line = _loc_to_int(n.get("source_location")) or 0
        nid = str(n.get("id"))
        if nid in seen:
            continue
        seen.add(nid)
        rows.append((line, sf, label))
    if not rows:
        print(f"no symbols recorded for '{target}'", file=out)
    else:
        for line, sf, label in sorted(rows, key=lambda r: (r[1], r[0], r[2])):
            loc = f"{sf}:{line}" if line else sf
            print(f"{loc}  {label}", file=out)
    for sf in sorted(source_files):
        note = _partial_note(graph, sf)
        if note:
            print(note, file=err)
    return EXIT_OK


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
def _pop_graph_flag(args: list[str]) -> tuple[list[str], str]:
    """Strip ``--graph PATH`` / ``--graph=PATH`` from ``args``; return (rest, path)."""
    from graphify.paths import default_graph_json

    graph_path = default_graph_json()
    rest: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--graph" and i + 1 < len(args):
            graph_path = args[i + 1]
            i += 2
        elif a.startswith("--graph="):
            graph_path = a.split("=", 1)[1]
            i += 1
        else:
            rest.append(a)
            i += 1
    return rest, graph_path


_USAGE = {
    "def": 'Usage: graphify def NAME [--graph path]',
    "callers": "Usage: graphify callers NAME [--depth N] [--graph path]",
    "callees": "Usage: graphify callees NAME [--graph path]",
    "chain": "Usage: graphify chain FROM TO [--graph path]",
    "importers": "Usage: graphify importers FILE_OR_MODULE [--graph path]",
    "tests": "Usage: graphify tests NAME [--graph path]",
    "outline": "Usage: graphify outline FILE [--graph path]",
}


def dispatch_terse(cmd: str, argv: list[str], out=None, err=None) -> int:
    """Run a terse subcommand. ``argv`` is the args after the command name
    (i.e. ``sys.argv[2:]``). Returns an exit code; never calls ``sys.exit``."""
    out = out if out is not None else sys.stdout
    err = err if err is not None else sys.stderr
    usage = _USAGE.get(cmd, "")

    # --depth is only meaningful for callers; pull it before the graph flag.
    depth = 1
    args = list(argv)
    if cmd == "callers":
        rest: list[str] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a == "--depth" and i + 1 < len(args):
                try:
                    depth = int(args[i + 1])
                except ValueError:
                    print("error: --depth must be an integer", file=err)
                    return 1
                i += 2
            elif a.startswith("--depth="):
                try:
                    depth = int(a.split("=", 1)[1])
                except ValueError:
                    print("error: --depth must be an integer", file=err)
                    return 1
                i += 1
            else:
                rest.append(a)
                i += 1
        args = rest
        if depth < 1:
            print("error: --depth must be >= 1", file=err)
            return 1

    args, graph_path = _pop_graph_flag(args)

    # Arity check.
    need = 2 if cmd == "chain" else 1
    positionals = [a for a in args if not a.startswith("-")]
    if len(positionals) < need:
        print(usage, file=err)
        return 1

    loaded = load_graph(graph_path)
    if isinstance(loaded, tuple):
        print(loaded[1], file=err)
        return 1
    graph = loaded

    if cmd == "def":
        return cmd_def(graph, positionals[0], out, err)
    if cmd == "callers":
        return cmd_callers(graph, positionals[0], depth, out, err)
    if cmd == "callees":
        return cmd_callees(graph, positionals[0], out, err)
    if cmd == "chain":
        return cmd_chain(graph, positionals[0], positionals[1], out, err)
    if cmd == "importers":
        return cmd_importers(graph, positionals[0], out, err)
    if cmd == "tests":
        return cmd_tests(graph, positionals[0], out, err)
    if cmd == "outline":
        return cmd_outline(graph, positionals[0], out, err)
    print(f"error: unknown terse command '{cmd}'", file=err)
    return 1
