"""A C function with several definitions is the one that the caller includes.

A test double has the name of the real function, so in firmware and in libraries with
mocks many names have two definitions. The caller's `#include` says which is meant."""
from __future__ import annotations

from pathlib import Path

import pytest

from graphify.extract import extract
from graphify.watch import _rebuild_code

ROM = "int main(void) { return otp_read(1); }\n"
DECLARED = "int otp_read(int address);\n"
DEFINED = "int otp_read(int address) { return address; }\n"
INLINE = "static inline int otp_read(int address) { return address; }\n"
# The parser takes the unknown macro for the type, and a long type name for a namespace.
MACRO = 'extern "C" {\nNODISCARD\ninline otp_region_t otp_read(int address) { return address; }\n}\n'


def _write(root: Path, files: dict[str, str]) -> list[Path]:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return [root / name for name in files]


def _called(graph: dict, name: str = "otp_read()") -> set[tuple[str, str, str]]:
    """(file of the caller, file of the definition, confidence)"""
    nodes = {n["id"]: n for n in graph["nodes"]}
    return {
        (e["source_file"], nodes[e["target"]]["source_file"], e["confidence"])
        for e in graph["edges"]
        if e["relation"] == "calls" and nodes[e["target"]]["label"] == name
    }


@pytest.mark.parametrize("files, definition", [
    # The header has the function itself.
    ({"lib/otp.h": INLINE, "lib/mock_otp.c": DEFINED,
      "boot/rom.c": '#include "lib/otp.h"\n' + ROM}, "lib/otp.h"),
    ({"lib/otp.h": MACRO, "lib/mock_otp.c": DEFINED,
      "boot/rom.c": '#include "lib/otp.h"\n' + ROM}, "lib/otp.h"),
    # The header declares what the source file beside it has.
    ({"lib/otp.h": DECLARED, "lib/otp.c": DEFINED, "lib/mock_otp.c": DEFINED,
      "boot/rom.c": '#include "lib/otp.h"\n' + ROM}, "lib/otp.c"),
    # The source file of this name is in another folder.
    ({"include/otp.h": DECLARED, "src/otp.c": DEFINED, "src/fake.c": DEFINED,
      "boot/rom.c": '#include "../include/otp.h"\n' + ROM}, "src/otp.c"),
    # A folder above has a file of this name too: the one beside the header is meant.
    ({"a/otp.h": DECLARED, "a/otp.c": DEFINED, "b/otp.c": DEFINED,
      "boot/rom.c": '#include "../a/otp.h"\n' + ROM}, "a/otp.c"),
    # The header comes through another header.
    ({"lib/otp.h": DECLARED, "lib/otp.c": DEFINED, "lib/mock_otp.c": DEFINED,
      "lib/drivers.h": '#include "otp.h"\n',
      "boot/rom.c": '#include "lib/drivers.h"\n' + ROM}, "lib/otp.c"),
    # The test of the mock: its own include is nearer than what the mock includes.
    ({"lib/otp.h": INLINE, "lib/mock_otp.h": '#include "otp.h"\n', "lib/mock_otp.c": DEFINED,
      "boot/rom.c": '#include "lib/mock_otp.h"\n' + ROM}, "lib/mock_otp.c"),
    # A struct of this name is in an included header, but it is not what is called.
    ({"lib/otp.h": DECLARED, "lib/otp.c": DEFINED, "lib/mock_otp.c": DEFINED,
      "lib/types.h": "struct otp_read { int address; };\n", "lib/drivers.h": '#include "otp.h"\n',
      "boot/rom.c": '#include "lib/types.h"\n#include "lib/drivers.h"\n' + ROM}, "lib/otp.c"),
])
def test_the_included_definition_is_called(tmp_path, files, definition):
    graph = extract(_write(tmp_path, files), cache_root=tmp_path, parallel=False)
    assert _called(graph) == {("boot/rom.c", definition, "INFERRED")}


@pytest.mark.parametrize("includes", [
    "",
    '#include "lib/crc.h"\n',  # says nothing about otp_read
    '#include "lib/otp.h"\n#include "lib/mock_otp.h"\n',  # both at the same distance
])
def test_without_one_nearest_definition_there_is_no_link(tmp_path, includes):
    graph = extract(_write(tmp_path, {
        "lib/otp.h": DECLARED, "lib/otp.c": DEFINED,
        "lib/mock_otp.h": DECLARED, "lib/mock_otp.c": DEFINED,
        "lib/crc.h": "int crc(void);\n", "boot/rom.c": includes + ROM,
    }), cache_root=tmp_path, parallel=False)
    assert _called(graph) == set()


def test_an_update_links_like_a_full_build(tmp_path, monkeypatch):
    """Only rom.c is read again, so the include in drivers.h comes from the old graph."""
    import json

    monkeypatch.chdir(tmp_path)
    _write(tmp_path, {
        "lib/otp.h": DECLARED, "lib/otp.c": DEFINED, "lib/mock_otp.c": DEFINED,
        "lib/drivers.h": '#include "otp.h"\n', "boot/rom.c": "int main(void) { return 0; }\n",
    })
    assert _rebuild_code(tmp_path, no_cluster=True)
    _write(tmp_path, {"boot/rom.c": '#include "lib/drivers.h"\n' + ROM})
    assert _rebuild_code(tmp_path, changed_paths=[tmp_path / "boot/rom.c"], no_cluster=True)
    graph = json.loads((tmp_path / "graphify-out/graph.json").read_text(encoding="utf-8"))
    assert _called({"nodes": graph["nodes"], "edges": graph["links"]}) == {("boot/rom.c", "lib/otp.c", "INFERRED")}
