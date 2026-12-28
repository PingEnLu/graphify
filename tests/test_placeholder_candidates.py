"""A name that cannot be bound to a definition gets a placeholder, a node without a
source file. The commands counted it as a second definition: `callers Engine` was
refused, and `(unknown)` was one of the two candidates to choose from."""
from __future__ import annotations

import io
from pathlib import Path

import networkx as nx
import pytest

from graphify.affected import format_affected, resolve_seed, resolve_seed_outcome
from graphify.build import build_from_json
from graphify.extract import extract
from graphify.serve import _resolve_path_endpoint, _resolve_single_node, _shortest_path_text
from graphify.terse import EXIT_AMBIGUOUS, EXIT_OK, TerseGraph, cmd_callers, cmd_chain, cmd_def, resolve


@pytest.fixture
def two_languages(tmp_path: Path) -> nx.Graph:
    (tmp_path / "engine.hpp").write_text("class Engine {\npublic:\n    void start();\n};\n")
    (tmp_path / "main.cpp").write_text(
        '#include "engine.hpp"\n\nvoid run() {\n    Engine engine = Engine();\n    engine.start();\n}\n')
    # The class of a compiled module: no Python file declares it.
    (tmp_path / "tool.py").write_text("from _native import Engine\n\n\nclass Turbo(Engine):\n    pass\n")
    files = [tmp_path / name for name in ("engine.hpp", "main.cpp", "tool.py")]
    return build_from_json(extract(files, cache_root=tmp_path, root=tmp_path), directed=True)


def _terse(graph: nx.Graph, root: Path) -> TerseGraph:
    return TerseGraph({"nodes": [{"id": nid, **data} for nid, data in graph.nodes(data=True)],
                       "links": [{"source": s, "target": t, **data} for s, t, data in graph.edges(data=True)]}, root)


def test_a_placeholder_is_no_second_definition(two_languages: nx.Graph, tmp_path: Path) -> None:
    labels = [data["label"] for _, data in two_languages.nodes(data=True)]
    assert labels.count("Engine") == 2, "the C++ class, and the placeholder for tool.py"
    out, err = io.StringIO(), io.StringIO()

    assert cmd_callers(_terse(two_languages, tmp_path), "Engine", 1, out, err) == 0
    assert "main.cpp:4  run()" in out.getvalue()
    assert err.getvalue() == ""


def test_the_other_commands_agree(two_languages: nx.Graph) -> None:
    assert _resolve_single_node(two_languages, "Engine") == ("engine_engine", None)
    assert _resolve_path_endpoint(two_languages, "Engine")[0] == "engine_engine"
    assert resolve_seed(two_languages, "Engine") == "engine_engine"


def test_a_note_leads_to_the_placeholder(two_languages: nx.Graph) -> None:
    """Something may depend on it, and nobody would ask for it."""
    placeholder, = (nid for nid, data in two_languages.nodes(data=True)
                    if data["label"] == "Engine" and not data.get("source_file"))
    note = f"Note: 1 node without a source file has the same name ({placeholder})"

    assert note in format_affected(two_languages, "Engine")
    assert "Turbo" in format_affected(two_languages, placeholder)
    assert "Note:" not in format_affected(two_languages, placeholder) + format_affected(two_languages, "Turbo")
    # `Turbo` extends the other `Engine`, so "no path" alone would be misleading.
    answer = _shortest_path_text(two_languages, {"source": "Turbo", "target": "Engine"})
    assert answer.startswith("No directed path found") and note in answer
    answer = _shortest_path_text(two_languages, {"source": "Turbo", "target": placeholder})
    assert answer.startswith("Shortest path (1 hops)") and "Note:" not in answer


def _graph(*nodes: tuple[str, str, str, str]) -> nx.Graph:
    graph = nx.DiGraph()
    for nid, label, source_file, file_type in nodes:
        graph.add_node(nid, label=label, source_file=source_file, source_location="L1", file_type=file_type)
    return graph


def test_a_long_list_of_placeholders_is_cut() -> None:
    graph = _graph(("engine", "Engine", "engine.hpp", "code"),
                   *((f"model{n}_py_engine", "Engine", "", "code") for n in range(5)))

    assert ("Note: 5 nodes without a source file have the same name (model0_py_engine, model1_py_engine, "
            "model2_py_engine, ...)") in format_affected(graph, "Engine")


def test_the_id_of_a_node_comes_first() -> None:
    """`json` is the module, also in a project with a method or a function `json()`."""
    graph = _graph(("json", "json", "", "code"), ("models_response_json", ".json()", "models.py", "code"),
                   ("tools_json", "json()", "tools.py", "code"))

    assert _resolve_single_node(graph, "json") == ("json", None)
    assert _resolve_path_endpoint(graph, "json")[0] == "json"
    assert resolve_seed(graph, "json") == "json"


def test_a_chain_can_end_in_a_library(tmp_path: Path) -> None:
    """`chain` takes every node of the name, so there was no refusal to avoid."""
    graph = _graph(("app_start", "start()", "app.py", "code"), ("queue", "queue", "", "code"),
                   ("jobs_queue", "queue()", "jobs.py", "code"))
    graph.add_edge("app_start", "queue", relation="calls", source_file="app.py", source_location="L4")
    out, err = io.StringIO(), io.StringIO()

    assert cmd_chain(_terse(graph, tmp_path), "start", "queue", out, err) == EXIT_OK
    assert out.getvalue().startswith("app.py:4  start() -> queue")


def test_the_case_of_the_letters_still_tells_two_names_apart() -> None:
    """The client library `redis`, and a class of the project that wraps it."""
    graph = _graph(("redis", "redis", "", "code"), ("cache_redis", "Redis", "cache.py", "code"))

    for name, nid in {"redis": "redis", "Redis": "cache_redis", "cache_redis": "cache_redis"}.items():
        assert _resolve_single_node(graph, name) == (nid, None)
        assert _resolve_path_endpoint(graph, name)[0] == nid
        assert resolve_seed(graph, name) == nid


def test_two_definitions_are_still_ambiguous(tmp_path: Path) -> None:
    """A use that fits both is linked to the placeholder, so that is offered with its id."""
    graph = _graph(("codec", "Codec", "", "code"), ("a_codec", "Codec", "a.py", "code"),
                   ("b_codec", "Codec", "b.py", "code"))
    out, err = io.StringIO(), io.StringIO()

    assert cmd_callers(_terse(graph, tmp_path), "Codec", 1, out, err) == EXIT_AMBIGUOUS
    assert "matches 2 definitions" in err.getvalue() and "(unknown)" not in err.getvalue()
    assert cmd_def(_terse(graph, tmp_path), "Codec", out, err) == EXIT_OK
    assert "(unknown)" not in out.getvalue()
    refusal = _resolve_single_node(graph, "Codec")[1] or ""
    assert "matches 3 nodes" in refusal and "id: codec" in refusal


def test_a_placeholder_does_not_decide_between_two_functions() -> None:
    """It is the only one whose label is just `run`, without parentheses."""
    graph = _graph(("model_py_run", "run", "", "code"), ("a_run", "run()", "a.c", "code"),
                   ("b_run", "run()", "b.c", "code"))

    seed, candidates = resolve_seed_outcome(graph, "run")
    assert seed is None and set(candidates) == {"model_py_run", "a_run", "b_run"}
    assert "matches 3 nodes" in (_resolve_single_node(graph, "run")[1] or "")


def test_a_name_without_a_definition_is_still_found(tmp_path: Path) -> None:
    graph = _graph(("requests", "requests", "", "code"), ("notes", "requests", "notes.md", "document"))

    assert _resolve_single_node(graph, "requests") == ("requests", None)
    assert {node["id"] for node in resolve(_terse(graph, tmp_path), "requests")} == {"requests", "notes"}
