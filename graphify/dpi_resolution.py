"""Links between SystemVerilog and C through the DPI (IEEE 1800-2017, clause 35).

``import "DPI-C" function int model_step(int a);`` declares a function that is
written in C, and ``export "DPI-C" function sv_log;`` lets C call one that is
written in SystemVerilog. These names are global, so the one function that has
the name is meant. Of several (a vendored copy) the nearest directory has it,
INFERRED; a tie stays unbound.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from graphify.rcfile import effective_suffix
from graphify.systemverilog_resolution import Places

C_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"})


def _suffix(item: dict) -> str:
    return effective_suffix(str(item.get("source_file") or "")).lower()


def resolve_dpi(per_file: list, nodes: Iterable[dict], all_edges: list[dict], root: Path) -> None:
    """Add a ``calls`` edge from each DPI import to the C function that it declares,
    and from C code to the exported function or task that it calls. ``nodes`` may
    hold those of unchanged files."""
    places = Places(root)
    written: dict[str, list[str]] = {}  # label of a function in C -> node ids. A prototype has no node.
    imports: list[dict] = []
    exports: dict[str, list[str]] = {}
    for node in nodes:
        nid, metadata = node["id"], node.get("metadata") or {}
        places.sources[nid] = str(node.get("source_file"))
        if _suffix(node) in C_SUFFIXES:
            written.setdefault(str(node.get("label")), []).append(nid)
        elif "dpi_import" in metadata:
            imports.append(node)
        elif "dpi_export" in metadata:
            exports.setdefault(metadata["dpi_export"], []).append(nid)

    links = [(node["id"], node, written.get(f"{node['metadata']['dpi_import']}()", [])) for node in imports]
    links += [(call["caller_nid"], call, exports[call["callee"]])
              for result in per_file for call in result.get("raw_calls") or ()
              if call.get("callee") in exports and not call.get("is_member_call")
              and _suffix(call) in C_SUFFIXES and f"{call['callee']}()" not in written]
    for source, site, found in links:
        target, score = (found[0], 1.0) if len(found) == 1 else places.nearest(found, str(site["source_file"]))
        if target is not None:
            all_edges.append({
                "source": source, "target": target, "relation": "calls", "context": "dpi",
                "confidence": "EXTRACTED" if score == 1 else "INFERRED", "confidence_score": score,
                "source_file": site["source_file"], "source_location": site["source_location"], "weight": 1.0,
            })
