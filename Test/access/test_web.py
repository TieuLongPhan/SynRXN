"""Test the unified DuckDB web explorer, REST endpoints and documentation mount."""

from __future__ import annotations

import duckdb
import httpx
import pytest

from synrxn.access.web import _query_selection_page, create_web_app, render_chemical_svg
from synrxn.reconstruction.catalogue import evaluation
from synrxn.reconstruction.catalogue.storage import SCHEMA

pytest.importorskip("fastapi")
pytest.importorskip("duckdb")


@pytest.fixture()
def web_fixture(tmp_path):
    db_path = tmp_path / "synrxn.duckdb"
    with duckdb.connect(str(db_path)) as db:
        db.execute("""
            CREATE SCHEMA catalog;
            CREATE SCHEMA data;
            CREATE TABLE catalog.build_info (key VARCHAR, value_json JSON);
            CREATE TABLE catalog.families AS
                SELECT * FROM (VALUES ('physics', 'Reaction physics', '{}'::JSON))
                f(family_id, title, metadata_json);
            CREATE TABLE catalog.tasks AS
                SELECT * FROM (VALUES ('physics', 'activation_barrier', 'Activation barrier', '{}'::JSON))
                t(family_id, task_id, title, metadata_json);
            CREATE TABLE catalog.dataset_tables AS
                SELECT * FROM (VALUES (
                    'coverage', 'solution_context/snar_solution_context', 'SNAr Barriers',
                    true, 'materialized_table', 'snar', 2, 'CC-BY-4.0', 'parquet', 'abc123'
                )) d(
                    namespace, table_key, title, release_admitted, view_status,
                    view_name, stored_rows, effective_license_expression, format, sha256
                );
            CREATE TABLE catalog.task_table_bindings AS
                SELECT *, 'primary' AS "role", 'calculation' AS counting_unit,
                          'fixture' AS qualification, '{}'::JSON AS binding_json
                FROM (VALUES ('coverage', 'solution_context/snar_solution_context', 'physics', 'activation_barrier'))
                b(namespace, table_key, family_id, task_id);
            CREATE TABLE data.snar AS
                SELECT * FROM (VALUES
                    ('001', 'CCO>>CC=O', 'water', '12.50', 'g1', 'test', 'train'),
                    ('002', 'CCC>>CC=C', 'DMSO',  '14.20', 'g2', 'train', 'test')
                ) r(source_record_id, reaction_smiles, solvent, activation_free_energy_kcal_mol,
                    reaction_group, proposed_split, source_split);
        """)
        db.execute("INSERT INTO catalog.build_info VALUES ('schema', to_json(?::VARCHAR))", [SCHEMA])
        db.execute("INSERT INTO catalog.build_info VALUES ('storage_mode', '\"materialized\"'::JSON)")
        evaluation.install(db, [{
            "table_key": "solution_context/snar_solution_context",
            "view": "data.snar",
            "status": "materialized_table",
        }])
    docs_dir = tmp_path / "docs_html"
    docs_dir.mkdir()
    (docs_dir / "index.html").write_text("<html><body><h1>SynRXN Sphinx Docs</h1></body></html>", encoding="utf-8")
    return db_path, docs_dir


@pytest.fixture()
def anyio_backend():
    return "asyncio"


@pytest.fixture()
async def web_client(web_fixture):
    db_path, docs_dir = web_fixture
    app = create_web_app(database_path=db_path, docs_dir=docs_dir, max_page_size=10)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
    app.state.database.close()


@pytest.mark.anyio
async def test_explorer_ui_docs_mount_and_summary(web_client):
    home = await web_client.get("/")
    assert home.status_code == 200
    assert "SynRXN Explorer" in home.text

    docs_redirect = await web_client.get("/docs", follow_redirects=True)
    assert docs_redirect.status_code == 200
    assert "SynRXN Sphinx Docs" in docs_redirect.text

    health = (await web_client.get("/api/v1/health")).json()
    assert health["status"] == "ready"
    assert health["docs_available"] is True
    assert health["counts"] == {
        "families": 1,
        "tasks": 1,
        "admitted_tables": 1,
        "readable_tables": 1,
        "total_tables": 1,
        "panels": 2,
        "stored_rows": 2,
        "bindings": 1,
    }

    compat = await web_client.get("/api/summary")
    assert compat.status_code == 200
    assert compat.json()["families"][0]["family_id"] == "physics"


@pytest.mark.anyio
async def test_api_reference_describes_every_endpoint(web_client):
    redirect = await web_client.get("/api/docs", follow_redirects=False)
    assert redirect.headers["location"] == "/#/api"
    paths = (await web_client.get("/openapi.json")).json()["paths"]
    for url, methods in paths.items():
        operation = methods["get"]
        assert operation["description"], url
        for parameter in operation.get("parameters", []):
            assert parameter.get("description"), (url, parameter["name"])
    names = [p["name"] for p in paths["/api/v1/table/rows"]["get"]["parameters"]]
    assert names.count("filter") == 1


@pytest.mark.anyio
async def test_table_and_panel_queries_and_svg_depiction(web_client):
    detail = await web_client.get(
        "/api/v1/table",
        params={"namespace": "coverage", "table_key": "solution_context/snar_solution_context"},
    )
    assert detail.status_code == 200
    assert "reaction_smiles" in detail.json()["chem_columns"]

    rows = await web_client.get(
        "/api/v1/table/rows",
        params={
            "namespace": "coverage",
            "table_key": "solution_context/snar_solution_context",
            "q": "DMSO",
            "limit": 5,
        },
    )
    assert rows.status_code == 200
    payload = rows.json()
    assert payload["total_rows"] == 2
    assert payload["matched_rows"] == 1
    assert payload["rows"][0]["source_record_id"] == "002"

    panel_rows = await web_client.get(
        "/api/v1/panel/rows",
        params={
            "task": "activation_barrier",
            "panel": "snar_reaction_only",
            "split_scheme": "proposed",
            "split": "test",
        },
    )
    assert panel_rows.status_code == 200, panel_rows.text
    assert panel_rows.json()["matched_rows"] == 1
    assert panel_rows.json()["rows"][0]["source_record_id"] == "001"

    svg = await web_client.get("/api/v1/render/svg", params={"smiles": "CCO>>CC=O", "theme": "dark"})
    assert svg.status_code == 200
    assert "<svg" in svg.text


@pytest.mark.parametrize(
    ("descending", "expected"),
    [(False, ["-2", "9.5", "99", "100", "n/a", "nan", None]), (True, ["100", "99", "9.5", "-2", "nan", "n/a", None])],
)
def test_numbers_stored_as_text_sort_by_value(descending, expected):
    with duckdb.connect() as db:
        db.execute(
            "CREATE TABLE t AS SELECT * FROM (VALUES ('99'), ('n/a'), ('100'), (NULL), ('9.5'), ('nan'), ('-2')) v(x)"
        )
        page = _query_selection_page(
            db, "t", columns=None, filters={}, search_query=None, split_filter=None,
            order_by="x", descending=descending, limit=10, offset=0,
        )
    assert [row["x"] for row in page["rows"]] == expected


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_structures_are_drawn_with_coloured_atoms(theme):
    pytest.importorskip("rdkit")
    for smiles in ("CCO", "CCO>>CC=O"):
        svg = render_chemical_svg(smiles, theme=theme)
        assert "<path" in svg
        assert "#FF" in svg.upper().replace("#FFFFFF", "")
    assert "Could not parse" in render_chemical_svg("not a molecule", theme=theme)
