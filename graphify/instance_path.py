"""Hierarchical names: what is `tb.dut.u_core.u_alu` an instance of?

Simulator logs and waveforms name everything by its place in the hierarchy, the
components of a UVM testbench too (`uvm_test_top.env.m_agent.driver`). The graph
keeps the last name of each: the ``instance`` of an ``instantiates`` edge. That name
alone will do as well: nobody calls the register `CTRL` by the name of its class.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping

from graphify.build import edge_evidence
from graphify.uvm_resolution import is_made_by

_UVM_TOP = "uvm_test_top"  # the test that run_test() creates
_INDEX = re.compile(r"\[[^\]]*\]")


def resolve_instance_path(
    path: str, nodes: Mapping[str, dict], edges: Iterable[tuple[str, str, dict]],
) -> list[str]:
    """The declarations that ``path`` may be an instance of. ``edges`` yields
    (source, target, attributes).

    Every step has to hold the next one. There are two exceptions. A generate
    block is a step too, but the graph does not know it, so a name that no
    instance has is passed over. And the first step may be the top, which is no
    instance: a module of that name. The top of a testbench alone is any test,
    and any other single name is that of an instance.
    """
    path = path.strip().partition("@@")[0]  # `uvm_test_top.env.sqr@@seq`: a sequence, and where it runs
    steps = _INDEX.sub("", path).split(".")
    if not all(re.fullmatch(r"[\w$]+", step) for step in steps):
        return []
    parts: dict[str, list[tuple[str, str]]] = {}  # instance name -> (what holds it, what it is)
    bases: dict[str, list[str]] = {}
    for source, target, attributes in edges:
        if attributes.get("relation") == "instantiates":
            # "" for `create(name, this)`
            for name in {_INDEX.sub("", str(site.get("instance") or "")) for site in edge_evidence(attributes)}:
                parts.setdefault(name, []).append((source, target))
        elif attributes.get("relation") == "inherits":
            bases.setdefault(source, []).append(target)
    if len(steps) < 2 and path != _UVM_TOP:
        # `agent_0` is made by `agent_%0d`. By `m_%s` anything may be.
        made = [name for name in parts if re.match(r"\w{4,}%", name) and is_made_by(name, steps[0])]
        return sorted({part for name in (steps if steps[0] in parts else made) for _, part in parts[name]})

    def label(nid: str) -> str:
        return str(nodes.get(nid, {}).get("label"))

    def named(step: str) -> list[tuple[str, str]]:
        return [pair for name, pairs in parts.items() if is_made_by(name, step) for pair in pairs]

    def line(nid: str) -> Iterator[list[str]]:
        """A class, then what it derives from, then what those derive from, ..."""
        level, seen = [nid], {nid}
        while level:
            yield level
            level = [base for nid in level for base in bases.get(nid, ()) if base not in seen]
            seen.update(level)

    def held(ends: list[tuple[str, str]], by: str) -> list[str]:
        """The ends that a class holds, itself or through the nearest base that does.
        If nothing says how the next step is called there, any base may hold it."""
        levels = ([end for holder, end in ends if holder in level] for level in line(by))
        return next(filter(None, levels), []) if is_named else [end for level in levels for end in level]

    def library(nid: str) -> list[str]:
        """The class of UVM that a class derives from most directly."""
        names = ([name for name in map(label, level) if name.startswith("uvm_")] for level in line(nid))
        return next(filter(None, names), [])

    # The factory finds a test by its name, and a class with parameters has none.
    tests = {nid for nid in bases if "uvm_test" in library(nid)}
    tests = {nid for nid in tests if not (nodes.get(nid, {}).get("metadata") or {}).get("is_generic")} or tests
    if path == _UVM_TOP:
        return sorted(tests)

    def may_be_test(nid: str) -> bool:
        """+UVM_TESTNAME can name any component, but it is no agent that one names.
        The graph may lack what a class derives from."""
        nearest = library(nid)
        return not nearest or "uvm_component" in nearest

    # From the end, because the graph may not reach up to the top. Each entry is
    # (what holds the step reached so far, what the whole path is an instance of).
    ends, known, is_named = named(steps[-1]), 1, True
    for step in reversed(steps[1:-1]):
        if above := named(step):
            known += 1
            ends, is_named = [(parent, end) for parent, part in above for end in held(ends, part)], True
        elif above := [(parent, end) for parent, part in parts.get("", ()) for end in held(ends, part)]:
            ends, is_named = above, False  # by way of a component whose name is not known
    if steps[0] == _UVM_TOP:
        tests.update(test for _, test in named(_UVM_TOP))
        return sorted({end for holder, end in ends if may_be_test(holder)}.union(*(held(ends, test) for test in tests)))
    tops = [part for _, part in named(steps[0])]
    tops += [nid for nid in {*bases, *(holder for pairs in parts.values() for holder, _ in pairs)}
             if label(nid) == steps[0]]
    if tops:
        return sorted({end for part in tops for end in held(ends, part)})
    # A single known name is too little to go by.
    return sorted({end for _, end in ends}) if known > 1 else []
