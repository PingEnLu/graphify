"""Corpus-level resolution for Verilog / SystemVerilog.

What a name means depends on the scope it is written in: the class and its
bases, then the package around it, then the packages that one imports (IEEE
1800-2017, 26.3). `include pastes text, so the scope around a class that has a
file of its own is the package that includes the file. What a type parameter
means is said by whoever uses the class, mostly in ``extends base #(my_cfg)``.
A single file shows none of this. Here the whole scan is known, in an
incremental run too: see ``watch._verilog_partners``.

A name is bound only where these rules leave one declaration. The edge is marked
INFERRED where they cannot rule out another: an imported package outside the
scan may declare the name too, a type parameter has only its default to go by,
or the only file that declares a class is one that nothing in the scan includes.
A base class outside the scan is taken to declare no type of that name, but it
may well declare the function that is called. INFERRED is also a call through an
object, whose class may be derived from the declared one. Of several modules or
files with the wanted name (vendored copies, technology cells) the nearest
directory has it, INFERRED as well; a tie stays unbound.
"""
from __future__ import annotations

import os.path
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from pathlib import Path

from graphify.build import _is_file_node_label
from graphify.rcfile import effective_suffix

SYSTEMVERILOG_SUFFIXES = frozenset({".v", ".vh", ".sv", ".svh"})
_UNITS = frozenset({"module", "interface", "program", "checker", "primitive"})
_TYPES = frozenset({"class", "typedef", "covergroup"})
_CALLABLES = frozenset({"function", "task", "property", "sequence"})
_CONSTRUCTORS = frozenset({"constructor"})
# What randomize() runs of the object, before and after it chooses the values (18.6.2).
RANDOMIZE_HOOKS = ("pre_randomize", "post_randomize")


# What a testbench uses of the UVM library without declaring it, for a scan
# that does not have the library's source.
_UVM_CLASSES = dict.fromkeys(("uvm_driver", "uvm_push_driver", "uvm_sequence"), {
    "type_params": {"REQ": "uvm_sequence_item", "RSP": "REQ"}, "fields": {"req": "REQ", "rsp": "RSP"},
})


@dataclass(frozen=True, eq=False)
class _Use:
    """A declaration as it is used somewhere, with what the type parameters
    around it stand for there: in ``fifo #(item)``, T is ``item``."""

    nid: str
    types: dict[str, Callable[[], "_Found"]] = field(default_factory=dict)
    receiver: str = ""  # for a member: the class that inherits it, if that is certain


# What a lookup found: the declarations, and whether that is certain. It is not
# when a class outside the scan, such as a library's base class, may declare the
# same name closer by.
_Found = tuple[tuple[_Use, ...], bool]

# What the scan does not show: the type that a type parameter stands for, or the
# method that a macro declares. It hides others of the same name all the same.
_UNKNOWN = _Use("")

# What a name means at some place in the source.
_Lookup = Callable[[str], _Found]


def _kind(node: dict | None) -> str | None:
    metadata = node.get("metadata") if node else None
    if isinstance(metadata, dict) and metadata.get("language") == "systemverilog":
        return metadata.get("kind")
    return None


def _name(node: dict) -> str:
    return str(node.get("label", "")).removesuffix("()").removeprefix(".")


def _split(text: str, separator: str) -> list[str]:
    """``text`` cut at every ``separator`` outside of brackets and strings."""
    parts, depth, start = [], 0, 0
    for token in re.finditer(rf'"(?:\\.|[^"\\])*+"|[(\[{{)\]}}]|::|{re.escape(separator)}', text):  # `::` is no `:`
        if token[0] == separator and not depth:
            parts.append(text[start:token.start()])
            start = token.end()
        depth += (token[0] in "([{") - (token[0] in ")]}")
    return [*parts, text[start:]]


def split_arguments(text: str) -> dict[str, str]:
    """``(item,.D(drv))`` as ``{"0": "item", "D": "drv"}``."""
    arguments: dict[str, str] = {}
    for place, argument in enumerate(_split(text[1:-1], ",") if text[1:-1].strip() else ()):
        if argument.startswith("."):
            name, _, value = argument[1:].partition("(")
            arguments[name] = value[:-1]
        else:
            arguments[str(place)] = argument
    return arguments


class Places:
    """Where the declarations of a scan stand."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.sources: dict[str, str] = {}  # node id -> file, "" for a name that no file declares
        self._directories: dict[str, tuple[str, ...]] = {}

    def directories(self, source_file: str) -> tuple[str, ...]:
        """Those between the scan root and the file. In an incremental run the
        unchanged files of other languages have a path relative to the root."""
        if source_file not in self._directories:
            path = Path(source_file)
            path = path.relative_to(self.root) if path.is_relative_to(self.root) else path
            self._directories[source_file] = path.parent.parts
        return self._directories[source_file]

    def nearest(self, nids: list[str], source_file: str) -> tuple[str | None, float]:
        """The one of several whose directory is the nearest to that of ``source_file``."""
        here = self.directories(source_file)
        shared = [len(os.path.commonprefix([here, self.directories(self.sources[nid])])) for nid in nids]
        best = max(shared, default=0)
        return (nids[shared.index(best)] if shared.count(best) == 1 else None), 0.75


class _Design(Places):
    """The declarations of a scan, and the scopes they can be seen from."""

    def __init__(self, nodes: Iterable[dict], edges: Iterable[dict], files: Iterable[dict], root: Path) -> None:
        super().__init__(root)
        self.nodes: dict[str, dict] = {}
        self.facts: dict[str, dict] = {}  # what the extractor noted besides the graph
        for node in nodes:
            if _kind(node):
                self.nodes[node["id"]] = node
                self.sources[node["id"]] = str(node.get("source_file") or "")
                self.facts[node["id"]] = node.get("_sv") or _UVM_CLASSES.get(node["label"], {})
        # Any language may be included: a C header with `define lines, say.
        self.files: set[str] = set()
        self.file_nodes: dict[tuple[str, ...], str] = {}  # path in the scan -> node id
        self.named: dict[str, list[str]] = {}  # file name -> node ids
        for node in files:
            nid, source_file = node["id"], str(node.get("source_file") or "")
            if _is_file_node_label(node.get("label"), source_file):
                self.files.add(nid)
                self.sources.setdefault(nid, source_file)
                self.facts.setdefault(nid, node.get("_sv") or {})
                name = Path(source_file).name
                if self.file_nodes.setdefault((*self.directories(source_file), name), nid) == nid:
                    self.named.setdefault(name, []).append(nid)
        self.link(edges)

    def link(self, edges: Iterable[dict]) -> None:
        """Read the scopes off the edges."""
        self.owner: dict[str, str] = {}
        self.bases: dict[str, list[str]] = {}
        self.imports: dict[str, dict[str, frozenset[str]]] = {}  # scope -> package -> names
        self.exports: dict[str, list[str]] = {}
        self.includes: dict[str, list[str]] = {}
        self.included_by: dict[str, list[str]] = {}
        self.guesses: set[str | tuple[str, str]] = set()  # classes whose base is not certain, and imports
        for edge in edges:
            source, target, relation = edge["source"], edge["target"], edge["relation"]
            if source not in self.facts:
                continue
            if relation in ("contains", "method"):
                self.owner.setdefault(target, source)
            elif relation == "inherits":
                self.bases.setdefault(source, []).append(target)
                if edge.get("confidence") == "INFERRED":
                    self.guesses.add(source)
            elif relation == "imports_from" and target in self.nodes:
                package = self.nodes[target].get("label")
                names = self.facts[source].get("imports", {}).get(package, "*")
                self.imports.setdefault(source, {})[target] = frozenset(names)
                if edge.get("confidence") == "INFERRED":
                    self.guesses.add((source, target))
                if {package, "*"} & set(self.facts[source].get("exports", ())):
                    self.exports.setdefault(source, []).append(target)
            elif relation == "imports":
                self.includes.setdefault(source, []).append(target)
                self.included_by.setdefault(target, []).append(source)
        # (is a package, name) -> node ids; these names are global
        self.units: dict[tuple[bool, str], tuple[str, ...]] = {}
        self.stubs: dict[str, str] = {}  # class that the scan does not declare -> node id
        self.members: dict[str, dict[str, list[str]]] = {}  # scope -> name -> node ids
        self.file_types: dict[str, list[str]] = {}  # type written directly in a file -> node ids
        for nid, node in self.nodes.items():
            kind, name = _kind(node), _name(node)
            if not self.is_declared(nid):
                self.stubs.setdefault(name, nid)
            elif kind == "package" or kind in _UNITS:
                key = (kind == "package", name)
                self.units[key] = (*self.units.get(key, ()), nid)
            elif scope := self.owner.get(nid):
                self.members.setdefault(scope, {}).setdefault(name, []).append(nid)
                if kind in _TYPES and scope in self.files:
                    self.file_types.setdefault(name, []).append(nid)
        self._texts: dict[str, tuple[dict[str, list[str]], list[str]]] = {}  # scope -> its names, what it exports
        self._own: dict[str, _Use] = {}
        self._lineage: dict[_Use | str, tuple[list[_Use], int]] = {}
        self._visible: dict[tuple[str, str, frozenset[str]], _Found] = {}
        self._followed: list[str] = []  # the typedefs that real() is looking behind

    def is_declared(self, nid: str) -> bool:
        return nid in self.nodes and bool(self.sources[nid])

    # -- scopes --------------------------------------------------------------

    def around(self, scope: str) -> list[str]:
        """The next scopes outwards; around a file, those that include it."""
        owner = self.owner.get(scope)
        return [owner] if owner else self.included_by.get(scope, [])

    def class_around(self, scope: str) -> str | None:
        """The class whose method ``scope`` is, the ``this`` of its calls."""
        seen: set[str] = set()
        while _kind(self.nodes.get(scope)) != "class":
            around = self.around(scope)
            if len(around) != 1 or scope in seen:
                return None
            seen.add(scope)
            scope = around[0]
        return scope

    def own(self, scope: str) -> _Use:
        """``scope`` as its own text sees it, where a type parameter has only
        its default to go by."""
        if scope not in self._own:
            self._own[scope] = _Use(scope, self.type_params(scope, None))
        return self._own[scope]

    def lineage(self, use: _Use) -> tuple[list[_Use], int]:
        """A class and its bases, nearest first, and the place of the first one
        whose own base is unknown: the length of the list if there is none."""
        key = use if use.types else use.nid
        if key not in self._lineage:
            self._lineage[key] = [use], 1  # a class that inherits from its own member
            classes, gap = [use], None
            for place, current in enumerate(classes):
                facts, bases = self.facts.get(current.nid, {}), self.bases.get(current.nid, ())
                # More than one: the `ifdef and the `else variant of its header.
                unknown = "has_open_base" in facts or current.nid in self.guesses or len(set(bases)) > 1
                for base in bases:
                    text = facts.get("bases", {}).get(self.nodes.get(base, {}).get("label"), "")
                    real, sure = self.real(self.specialized((_Use(base),), text, partial(self.near, current)))
                    # One that the scan does not have, or a typedef with two meanings.
                    unknown = unknown or not sure or len(real) != 1 or not self.is_declared(real[0].nid) \
                        or _kind(self.nodes[real[0].nid]) != "class"
                    if len(real) == 1 and all(real[0].nid != known.nid for known in classes):
                        classes.append(real[0])
                if unknown and gap is None:
                    gap = place
            self._lineage[key] = classes, len(classes) if gap is None else gap
        return self._lineage[key]

    # -- names ---------------------------------------------------------------

    def whole(self, scope: str) -> list[str]:
        """``scope`` and the text it includes."""
        parts = [scope]
        for part in parts:
            parts += [inner for inner in self.includes.get(part, ()) if inner not in parts]
        return parts

    def declared(self, name: str, scope: str, kinds: frozenset[str], is_inside: bool = False) -> tuple[str, ...]:
        """``name`` as declared in ``scope`` or in the text it includes. A package that
        does not declare it may offer others that of a package it exports."""
        found: list[str] = []
        scopes = [scope]
        for current in scopes:
            if current not in self._texts:
                parts, members = self.whole(current), {}
                for part in parts:
                    for member, nids in self.members.get(part, {}).items():
                        members.setdefault(member, []).extend(nids)
                self._texts[current] = members, [package for part in parts for package in self.exports.get(part, ())]
            members, exports = self._texts[current]
            if name in members:
                found += members[name]
            elif not is_inside:
                scopes += [package for package in exports if package not in scopes]
        return tuple(dict.fromkeys(nid for nid in found if _kind(self.nodes[nid]) in kinds))

    def member(self, name: str, kinds: frozenset[str], use: _Use, start: int = 0, is_inside: bool = False) -> _Found:
        """``name`` in the nearest class of a lineage, from ``start`` on, that has it.

        A base outside the scan may well declare the method that is called: a
        library's classes are made for that. It hardly declares a type."""
        classes, gap = self.lineage(use)
        if kinds is _TYPES:
            gap = len(classes)
        for place, current in enumerate(classes[start:], start):
            if name in current.types:
                found, certain = current.types[name]()
                return found or (_UNKNOWN,), certain
            if nids := self.declared(name, current.nid, kinds, is_inside):
                receiver = use.nid if 0 < place <= gap else ""
                return tuple(_Use(nid, current.types, receiver) for nid in nids), place <= gap
            if name in self.facts.get(current.nid, {}).get("macro_methods", ()):
                return (_UNKNOWN,), place <= gap
        return (), gap == len(classes)

    def visible(self, name: str, scope: str, kinds: frozenset[str]) -> _Found:
        """What the unqualified ``name`` means inside ``scope``."""
        key = (name, scope, kinds)
        if key not in self._visible:
            self._visible[key] = self.search(name, [scope], kinds)
        return self._visible[key]

    def outside(self, name: str, scope: str, kinds: frozenset[str]) -> _Found:
        """What ``name`` means around ``scope``."""
        return self.search(name, self.around(scope), kinds)

    def search(self, name: str, scopes: Iterable[str], kinds: frozenset[str]) -> _Found:
        """``name`` in the first scope outwards that has it. Several files may
        include the one that uses the name, and then there are several ways."""
        found, certain, scopes = [], True, list(scopes)
        for scope in scopes:
            imports = self.imports.get(scope, {}).items()
            uses, sure = self.member(name, kinds, self.own(scope), is_inside=True)
            certain = certain and sure
            for wanted in (name, "*"):  # `import p::name;` goes before `import p::*;`
                for package in () if uses else [package for package, names in imports if wanted in names]:
                    if nids := self.declared(name, package, kinds):
                        uses += tuple(map(_Use, nids))
                        certain = certain and (scope, package) not in self.guesses
            if uses:
                known = {(use.nid, use.receiver) for use in found if not use.types}
                found.extend(use for use in uses if (use.nid, use.receiver) not in known)
                continue
            # A package outside the scan may have it.
            certain = certain and all(self.is_declared(package) or not names & {name, "*"}
                                      for package, names in imports)
            scopes.extend(outer for outer in self.around(scope) if outer not in scopes)
        return tuple(found), certain

    def constant(self, name: str, scope: str) -> str:
        """The text of the string constant ``NAME`` or ``pkg::NAME`` as seen in ``scope``."""
        place, _, name = name.rpartition("::")
        found, _ = self.find_type(f"{place}::", partial(self.outside, scope=scope, kinds=_TYPES))
        scopes = [use.nid for use in found] if place else [scope]
        for current in scopes:
            imports = self.imports.get(current, {}).items()
            parts = [*(use.nid for use in self.lineage(self.own(current))[0]),
                     *(package for wanted in (name, "*") for package, names in imports if wanted in names)]
            for part in parts:
                for inner in self.whole(part):
                    if name in (texts := self.facts.get(inner, {}).get("texts", {})):
                        return texts[name]
                    parts += [package for package in self.exports.get(inner, ()) if package not in parts]
            scopes += [outer for outer in self.around(current) if outer not in scopes]
        return ""

    def near(self, use: _Use, name: str) -> _Found:
        """What the type ``name`` means in the head of a class or in a typedef:
        a type parameter, or what it means around the declaration."""
        if name in use.types:
            return use.types[name]()
        around = self.owner.get(use.nid, "")
        if use.types and _kind(self.nodes.get(around)) == "class":
            return self.inside(_Use(around, use.types), 0, name)  # another typedef, `typedef T item_t;`
        return self.outside(name, use.nid, _TYPES)

    def inside(self, use: _Use, place: int, name: str) -> _Found:
        """What the type ``name`` means in the class at ``place`` of a lineage."""
        found, certain = self.member(name, _TYPES, use, place)
        return (found, certain) if found else self.visible(name, self.lineage(use)[0][place].nid, _TYPES)

    # -- types ---------------------------------------------------------------

    def find_type(self, text: str, lookup: _Lookup) -> _Found:
        """The class, typedef or (``virtual bus_if``) interface that the type
        ``text`` names, such as ``pkg::fifo#(item)::node_t``. ``pkg::`` is the
        class or package itself."""
        text = text.removeprefix("virtual ")
        first, *rest = _split(text, "::")
        name, _, arguments = first.partition("#")
        found, certain = lookup(name)
        if not found:
            found = tuple(_Use(nid) for nid in self.units.get((bool(rest), name), ())
                          if _kind(self.nodes[nid]) in ("package", "interface"))
            certain = certain or bool(found)  # these names are global
        if not found and name in self.file_types:
            # Whatever includes the file that uses the name, or the one that
            # declares it, may be outside the scan.
            found, certain = tuple(map(_Use, self.file_types[name])), False
        if not found and (stub := self.stubs.get(text.partition("#")[0].rpartition("::")[2])):
            return (_Use(stub),), True  # a class of a library, known by its name only
        # In a class with type parameters, `fifo::T` is what the user of the class makes of T.
        found = self.specialized(found, arguments, lookup, is_own=any(rest) and not arguments)
        for part in filter(None, rest):
            name, _, arguments = part.partition("#")
            found, certain = self.members_of(found, name, _TYPES, certain)
            found = self.specialized(found, arguments, lookup)
        return found, certain

    def specialized(self, found: tuple[_Use, ...], arguments: str, lookup: _Lookup,
                    is_own: bool = False) -> tuple[_Use, ...]:
        """``found`` used with the type arguments ``(item)``."""
        given = None if is_own else split_arguments(arguments[arguments.find("("):])
        return tuple(_Use(use.nid, use.types | self.type_params(use.nid, given, lookup))
                     if "type_params" in self.facts.get(use.nid, {}) and (given or not use.types) else use
                     for use in found)

    def type_params(self, nid: str, given: dict[str, str] | None,
                    lookup: _Lookup | None = None) -> dict[str, Callable[[], _Found]]:
        """What the type parameters of ``nid`` stand for: the arguments
        ``given``, as ``lookup`` sees them, or their defaults."""
        types: dict[str, Callable[[], _Found]] = {}
        for place, (name, default) in enumerate(self.facts.get(nid, {}).get("type_params", {}).items()):
            text = (given or {}).get(name) or (given or {}).get(str(place))
            if default is not None and lookup and text:
                types[name] = partial(self.find_type, text, lookup)
            elif not default:
                types[name] = lambda: ((_UNKNOWN,), True)  # `int WIDTH` is no type, and `type T` may be any
            else:
                # Seen from inside the class it is a guess: others may replace it.
                types[name] = partial(self.default, default, _Use(nid, dict(types)), given is not None)
        return types

    def default(self, text: str, use: _Use, is_final: bool) -> _Found:
        found, certain = self.find_type(text, partial(self.near, use))
        return found, certain and is_final

    def real(self, found: tuple[_Use, ...], certain: bool = True) -> _Found:
        """``found`` with every typedef replaced by the class behind it, as in
        ``typedef base #(int) base_t;``."""
        classes: dict[str, _Use] = {}
        for use in found:
            behind = (use,) if use.nid else ()
            if alias := self.facts.get(use.nid, {}).get("alias"):
                # Two typedefs may name each other, or one itself: `typedef item::sub item;`
                self._followed.append(use.nid)
                behind, sure = self.real(*self.find_type(alias, partial(self.near, use))) \
                    if use.nid not in self._followed[:-1] else ((), True)
                self._followed.pop()
                certain = certain and sure
            for cls in behind:
                # `holder #(item)` in one package may be `holder #(other)` in the next.
                is_new = classes.setdefault(cls.nid, cls) is cls
                certain = certain and (is_new or not cls.types)
        return tuple(classes.values()), certain

    def members_of(self, scopes: tuple[_Use, ...], name: str, kinds: frozenset[str], certain: bool) -> _Found:
        scopes, certain = self.real(scopes, certain)
        inner = [self.member(name, kinds, use) for use in scopes]
        return tuple(use if certain else _Use(use.nid, use.types) for found, _ in inner for use in found), \
            certain and all(sure for _, sure in inner)

    def received(self, found: tuple[_Use, ...]) -> dict[str, str]:
        """What the edge of a call says of the object, if its class inherits the method:
        `drop.start()` runs what drop_seq has from base_seq, and never the body() that
        another class derived from base_seq has. That is no rule for an interface class:
        what implements it may have the method from a base class that does not. Nor for
        randomize(): it runs the hooks of all `rand` objects in the object as well."""
        methods = {(use.nid, use.receiver) for use in found}
        method, receiver = methods.pop() if len(methods) == 1 else ("", "")
        if not receiver or "is_interface" in self.facts[receiver] or _name(self.nodes[method]) in RANDOMIZE_HOOKS:
            return {}
        return {"receiver": _name(self.nodes[receiver])}

    def pick(self, found: tuple[_Use, ...], certain: bool, source_file: str) -> tuple[str | None, float]:
        """The declaration that a name in ``source_file`` means, and how sure that is."""
        nids = list(dict.fromkeys(use.nid for use in found if self.is_declared(use.nid)))
        return self.nearest(nids, source_file) if len(nids) > 1 else (nids[0] if nids else None, 1.0 if certain else 0.85)

    def included(self, name: str, source_file: str) -> tuple[str | None, float]:
        """The file that `include "inc/defs.svh"` pastes: the one beside the
        file with that line, or one in some include directory."""
        *wanted, base = name.replace("\\", "/").split("/")
        path = list(self.directories(source_file))
        for part in wanted:
            path = path[:-1] if part == ".." else path if part == "." else [*path, part]
        if beside := self.file_nodes.get((*path, base)):
            return beside, 1.0
        wanted = tuple(part for part in wanted if part not in (".", ".."))
        others = [nid for nid in self.named.get(base, ())
                  if self.directories(self.sources[nid])[-len(wanted):][:len(wanted)] == wanted]
        return (others[0], 1.0) if len(others) == 1 else self.nearest(others, source_file)

    def bodies(self) -> dict[str, str]:
        """`extern task run();` in one file and `task driver::run();` in another
        are one method: the node of the first and that of the second."""
        found: dict[str, str] = {}
        for nid, node in self.nodes.items():
            if "is_prototype" in self.facts[nid]:
                siblings = self.members.get(self.owner.get(nid, ""), {}).get(_name(node), ())
                others = [other for other in siblings if "is_prototype" not in self.facts[other]]
                if len(others) == 1:
                    found[nid] = others[0]
        return found

    # -- calls ---------------------------------------------------------------

    def field(self, step: str, owners: tuple[_Use, ...], certain: bool, start: int = 0) -> _Found:
        """The class of the field ``step``, such as ``cfg`` or ``agents[]``."""
        name, found = step.partition("[")[0], []
        for owner in owners:
            declared, place, sure = self.field_type(name, owner, start)
            certain = certain and sure
            text = declared.removesuffix(step[len(name):])
            if text and not text.endswith("[]"):  # else a method of the array itself
                classes, sure = self.real(*self.find_type(text, partial(self.inside, owner, place)))
                found, certain = [*found, *classes], certain and sure
        return tuple(found), certain

    def field_type(self, name: str, owner: _Use, start: int = 0) -> tuple[str, int, bool]:
        """What the nearest class of a lineage declares the field ``name`` with,
        the place of that class, and whether that is certain."""
        classes, gap = self.lineage(owner)
        for place, current in enumerate(classes[start:], start):
            for part in self.whole(current.nid):
                if (declared := self.facts.get(part, {}).get("fields", {}).get(name)) is not None:
                    return declared, place, place <= gap
        return "", len(classes), gap == len(classes)

    def scope_of(self, call: dict, this: _Use | None = None, place: int = 0) -> _Lookup:
        """What the types in a call mean, see ``receiver``."""
        if place and this:
            return partial(self.inside, this, place)
        return partial(self.visible, scope=call["caller_nid"], kinds=_TYPES)

    def receiver(self, call: dict, this: _Use | None = None, place: int = 0) -> _Found:
        """The class, interface or package that a call names a member of.

        ``this`` is the class of the object that makes the call. It may have
        inherited the method from the class at ``place`` of its lineage."""
        if "sv_type" in call:
            found, certain = self.real(*self.find_type(call["sv_type"], self.scope_of(call, this, place)))
            if not found:
                found = tuple(map(_Use, self.units.get((True, call["sv_type"]), ())))
            place = 0
        else:
            if this is None and (around := self.class_around(call["caller_nid"])):
                this = self.own(around)
            found, certain = ((this,) if this else ()), True
            if call["sv_call"] == "super" and this:
                classes, gap = self.lineage(this)
                found, certain, place = tuple(classes[place + 1:place + 2]), gap > place, 0
        for step in call.get("sv_fields", ()):
            found, certain = self.field(step, found, certain, place)
            place = 0
        return found, certain

    def reached(self, call: dict) -> Iterator[tuple[str, _Found]]:
        """The relation a call stands for, and what it reaches."""
        if call["callee"] != "randomize":
            yield self.callee(call)
            return
        for name in RANDOMIZE_HOOKS:
            relation, (found, _) = self.callee({**call, "callee": name})
            yield relation, (found, False)

    def callee(self, call: dict) -> tuple[str, _Found]:
        name = call["callee"]
        if call["sv_call"] == "bare":
            return "calls", self.visible(name, call["caller_nid"], _CALLABLES)
        created, is_proxy = name == "new", False
        *before, last = _split(call.get("sv_type", ""), "::")
        if before and last == "type_id":
            # `drv::type_id` is the UVM factory's proxy for drv. The macro that
            # declares it names the class whose create() makes one.
            call, created, is_proxy = {**call, "sv_type": "::".join(before)}, name == "create", True
        owners, certain = self.receiver(call)
        found, sure = ((), certain) if created or is_proxy else self.members_of(owners, name, _CALLABLES, certain)
        found = tuple(use for use in found if use.nid)
        if name == "sample" and not found:
            found = tuple(use for use in owners if _kind(self.nodes.get(use.nid)) == "covergroup")
        if found or not created and call["sv_call"] != "static":
            # An object may be of a derived class that overrides the method.
            is_object = bool(call.get("sv_fields")) or "sv_type" in call and call["sv_call"] == "member"
            is_class = any(_kind(self.nodes.get(use.nid)) == "class" for use in owners)
            return "calls", (found, sure and not (is_object and is_class))
        # The class itself: it is created, or a macro declares the method, as in
        # `drv::get_type()`, and the class is named here.
        classes = tuple(use for use in owners if _kind(self.nodes.get(use.nid)) == "class")
        return "calls" if created else "references", (classes, sure)

    def runs(self, nid: str, caller: str) -> str:
        """What a call that leads to ``nid`` runs. One that leads to a class creates an object
        of it, which runs the ``new()`` that the class declares, if any."""
        return next((own for own in self.declared("new", nid, _CONSTRUCTORS, True) if own != caller), nid)

    def meaning(self, edge: dict, end: str) -> tuple[str | None, float]:
        """The declaration that the stub at one end of ``edge`` stands for, and
        ``""`` for a name that is no type of this design."""
        relation, context, source_file = edge["relation"], edge.get("context"), str(edge["source_file"])
        name = str(self.nodes[edge[end]]["label"])
        if relation == "imports":
            return self.included(name, source_file)
        if relation in ("imports_from", "instantiates"):
            return self.pick(tuple(map(_Use, self.units.get((relation == "imports_from", name), ()))),
                             True, source_file)
        scope = edge["source"] if end == "target" else self.file_nodes.get(
            (*self.directories(source_file), Path(source_file).name), "")
        if relation in ("inherits", "implements"):
            lookup = partial(self.near, self.own(scope))  # a class is not found through its own base
        else:
            lookup = partial(self.visible, scope=scope, kinds=_TYPES)
        # The constant `name::WIDTH` is one of a class or of a package.
        found, certain = self.find_type(f"{name}::" if context == "value" else name, lookup)
        if found and not any(use.nid for use in found):
            return "", 0.0  # a type parameter
        target, score = self.pick(found, certain, source_file)
        if target is None and context in ("generic_arg", "value") and ("::" in name or name.isupper()):
            # `#(XLEN)`, `#(pkg::XLEN)` or `pkg::XLEN'(x)` is probably no type.
            package = name.rpartition("::")[0]
            target, score = self.pick(tuple(map(_Use, self.units.get((True, package), ()))), True, source_file)
            return target or self.stubs.get(package, ""), score
        return target, score


def only_if_same(edge: dict, received: dict[str, str]) -> None:
    """`first.run(); second.run();` on one line: the edge can tell of one object only."""
    if edge.get("receiver") != received.get("receiver"):
        edge.pop("receiver", None)


def included_methods(design: _Design, edges: Iterable[dict]) -> Iterable[dict]:
    """`class base_seq; `include "base_seq__errors.svh" endclass`: the methods in that file are those of the class."""
    found: dict[tuple[str, str], dict] = {}
    for edge in edges:
        if edge["relation"] != "imports" or _kind(design.nodes.get(edge["source"])) != "class":
            continue
        for part in design.whole(edge["target"]):
            for nid in chain(*design.members.get(part, {}).values()):
                node = design.nodes[nid]
                if node["label"].endswith("()"):
                    node["label"] = f".{_name(node)}()"
                    found[edge["source"], nid] = {
                        "source": edge["source"], "target": nid, "relation": "method",
                        "confidence": edge["confidence"], "confidence_score": edge["confidence_score"],
                        "source_file": node["source_file"], "source_location": node["source_location"], "weight": 1.0,
                    }
    return found.values()


def resolve_systemverilog(per_file: list, all_nodes: list[dict], all_edges: list[dict],
                          file_nodes: Iterable[dict], root: Path) -> _Design:
    """Bind the stubs of names that another file declares, and add the calls.
    ``file_nodes`` may hold more than the file nodes of the scan."""
    design = _Design(all_nodes, all_edges, file_nodes, root)
    # Those of other languages may be many, and none of them leads to a stub of these.
    references = [edge for edge in all_edges
                  if effective_suffix(str(edge.get("source_file") or "")).lower() in SYSTEMVERILOG_SUFFIXES]
    bound: set[str] = set()
    # What later lookups go through comes first: files, packages, base classes.
    for wanted in ("imports", "imports_from", "inherits", None):
        for edge in references:
            for end in ("source", "target") if wanted in (None, edge["relation"]) else ():
                if edge[end] not in design.nodes or design.is_declared(edge[end]):
                    continue
                target, score = design.meaning(edge, end)
                if target is None:
                    continue
                bound.add(edge[end])
                edge[end] = target
                if edge["source"] == edge["target"]:
                    edge["target"] = ""  # `static drv first;` in class drv says nothing about the design
                if score < 1:
                    edge.update(confidence="INFERRED", confidence_score=score)
        design.link(all_edges)
    bodies = design.bodies()
    written = set(bodies.values())
    for edge in references:
        if edge["target"] in written:
            edge["target"] = ""  # it is the class that declares the method
        for end in ("source", "target"):
            edge[end] = bodies.get(edge[end], edge[end])
    bound.update(bodies)
    # Several files may bind a module to the same one. In an update the file that changed comes first.
    all_edges[:] = sorted((edge for edge in all_edges if edge["target"]),
                          key=lambda edge: str(edge["source_file"]) if edge.get("context") == "bind" else "")
    bound.difference_update(end for edge in all_edges for end in (edge["source"], edge["target"]))
    all_nodes[:] = [node for node in all_nodes if node.get("id") not in bound]
    for stub in bound:
        del design.nodes[stub]
    design.link(all_edges)
    # `typedef driver #(item) item_driver; class fast extends item_driver;`: what reads the
    # graph looks for the members that fast inherits in driver.
    for edge in references:
        if edge["relation"] in ("inherits", "implements") and edge["target"]:
            classes, certain = design.real((_Use(edge["target"]),))
            target, score = design.pick(classes, certain, str(edge["source_file"]))
            if target is None and len(classes) == 1:
                target = classes[0].nid  # one of a library
            if target not in (None, edge["target"]):
                all_edges.append({**edge, "relation": "references", "context": "type"})
                edge["target"] = target
                if score < edge["confidence_score"]:
                    edge.update(confidence="INFERRED", confidence_score=score)

    all_edges.extend(included_methods(design, references))

    # One edge per call site: the build folds repeats into `also_seen`.
    calls: dict[tuple[str, ...], dict] = {}
    ordinary: set[tuple[str, str]] = set()
    for result in per_file:
        for call in result.get("raw_calls") or ():
            if call.get("sv_call") in (None, "macro", "builtin", "alias"):
                continue
            for relation, (found, certain) in design.reached(call):
                target, score = design.pick(found, certain, str(call["source_file"]))
                if target is None or target == call["caller_nid"]:
                    continue
                if relation == "calls":
                    target = design.runs(target, call["caller_nid"])
                if call["sv_call"] != "super" or call.get("sv_fields"):  # `super.cfg.load()` is a call on cfg
                    ordinary.add((call["caller_nid"], target))
                received = design.received(found) if relation == "calls" and "sv_is_guess" not in call else {}
                site = (call["caller_nid"], target, relation, call["source_file"], call["source_location"])
                if site in calls:
                    only_if_same(calls[site], received)
                    continue
                calls[site] = {
                    "source": call["caller_nid"], "target": target, "relation": relation,
                    "context": "call" if relation == "calls" else "type",
                    "confidence": "EXTRACTED" if score == 1 else "INFERRED", "confidence_score": score,
                    "source_file": call["source_file"], "source_location": call["source_location"],
                    "weight": 1.0, **received,
                }
    # `super.f()` never runs an override of f. The build keeps one context for a
    # pair of nodes, so this has to hold for all the calls between them.
    for edge in calls.values():
        if (edge["source"], edge["target"]) not in ordinary:
            edge["context"] = "super_call"
    all_edges.extend(calls.values())
    return design
