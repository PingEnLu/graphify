"""`graphify affected <table>` and `graphify callers <table>` have to name the SQL
that reads and writes the table, and a trigger is what runs its function."""
from __future__ import annotations

import io

import pytest

pytest.importorskip("tree_sitter_sql")

from graphify.affected import affected_nodes, resolve_seed  # noqa: E402
from graphify.build import build_from_json  # noqa: E402
from graphify.export import to_json  # noqa: E402
from graphify.extract import extract  # noqa: E402
from graphify.terse import EXIT_OK, dispatch_terse  # noqa: E402

FILES = {
    "schema.sql": """\
CREATE TABLE orders (id INT PRIMARY KEY, total INT);
CREATE TABLE audit (id INT);
CREATE TABLE unused (id INT);
CREATE VIEW big_orders AS SELECT * FROM orders WHERE total > 100;
CREATE VIEW big_order_ids AS SELECT id FROM big_orders;
CREATE TABLE stock (id INT);
CREATE FUNCTION count_down() RETURNS trigger AS $$ BEGIN RETURN NEW; END; $$ LANGUAGE plpgsql;
CREATE TRIGGER on_stock AFTER INSERT ON stock FOR EACH ROW EXECUTE FUNCTION count_down();
""",
    "procs.sql": """\
CREATE PROCEDURE archive_orders AS
BEGIN
  INSERT INTO audit (id) SELECT id FROM orders;
END;
""",
}


@pytest.fixture
def graph(tmp_path):
    paths = []
    for name, sql in FILES.items():
        paths.append(tmp_path / name)
        paths[-1].write_text(sql, encoding="utf-8")
    return build_from_json(extract(paths, cache_root=tmp_path, parallel=False), directed=True)


def _callers(graph, root, *arguments: str) -> list[str]:
    (root / "graphify-out").mkdir(exist_ok=True)
    path = root / "graphify-out" / "graph.json"
    to_json(graph, {}, str(path))
    out = io.StringIO()
    assert dispatch_terse("callers", [*arguments, "--graph", str(path)], out=out, err=out) == EXIT_OK
    return out.getvalue().splitlines()


@pytest.mark.parametrize("table, users", [
    ("orders", {"big_orders": "reads_from", "archive_orders()": "reads_from", "big_order_ids": "reads_from"}),
    ("audit", {"archive_orders()": "writes_to"}),
    ("unused", {}),
    ("stock", {"on_stock": "triggers"}),
    ("count_down", {"on_stock": "executes"}),
])
def test_affected_table_lists_its_readers_and_writers(graph, table, users):
    seed = resolve_seed(graph, table)
    assert seed is not None
    hits = affected_nodes(graph, seed)
    assert {graph.nodes[hit.node_id]["label"]: hit.via_relation for hit in hits} == users


@pytest.mark.parametrize("table, options, rows", [
    ("orders", [], ["procs.sql:3  archive_orders()  (reads)", "schema.sql:4  big_orders  (reads)"]),
    ("orders", ["--depth", "2"], ["procs.sql:3  archive_orders()  (reads)", "schema.sql:4  big_orders  (reads)",
                                  "  schema.sql:5  big_order_ids  (reads)"]),
    ("audit", [], ["procs.sql:3  archive_orders()  (writes)"]),
    ("unused", [], []),
    ("stock", [], ["schema.sql:8  on_stock  (fires on it)"]),
])
def test_callers_of_a_table_are_its_readers_and_writers(graph, tmp_path, table, options, rows):
    """`INSERT INTO audit (` looked like a call that the graph had missed. A search
    for `audit(` finds few uses of a table, so it cannot say that the list is complete."""
    *found, last = _callers(graph, tmp_path, table, *options)
    assert found == rows and last == (f"note: rg cross-check skipped ({table} is not a routine); search for {table} "
                                      "to find what the graph does not know")


def test_a_trigger_calls_its_function(graph, tmp_path):
    first, second, *_ = _callers(graph, tmp_path, "count_down")
    assert first == "schema.sql:8  on_stock  (executes)"
    assert "is not a routine" not in second


def test_a_table_is_not_affected_by_its_view(graph):
    """The walk goes from a table to its users, never back."""
    hits = affected_nodes(graph, resolve_seed(graph, "big_order_ids") or "")
    assert hits == []
