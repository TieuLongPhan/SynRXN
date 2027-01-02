"""Exercise the portable database API without downloading release data."""

from contextlib import closing

import duckdb
import pytest

from synrxn import open_database
from synrxn.reconstruction.catalogue import evaluation
from synrxn.reconstruction.catalogue.storage import SCHEMA


@pytest.fixture
def database_path(tmp_path):
    path = tmp_path / "synrxn.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("""
            CREATE SCHEMA catalog;
            CREATE SCHEMA data;
            CREATE TABLE catalog.build_info (key VARCHAR, value_json JSON);
            CREATE TABLE catalog.families AS
                SELECT * FROM (VALUES ('physics', 'Reaction physics'), ('outcomes', 'Reaction outcomes'))
                f(family_id, title);
            CREATE TABLE catalog.tasks AS
                SELECT * FROM (VALUES
                    ('physics', 'activation_barrier'), ('physics', 'reaction_energetics'),
                    ('outcomes', 'yield_conversion')
                ) t(family_id, task_id);
            CREATE TABLE catalog.dataset_tables AS
                SELECT * FROM (VALUES
                    ('coverage', 'solution_context/snar_solution_context', true, 'materialized_table', 'snar'),
                    ('canonical', 'synthesis/da', false, 'held_no_view', NULL)
                ) d(namespace, table_key, release_admitted, view_status, view_name);
            CREATE TABLE catalog.task_table_bindings AS
                SELECT *, 'primary' AS "role", 'calculation' AS counting_unit,
                          'fixture' AS qualification, '{}'::JSON AS binding_json
                FROM (VALUES
                    ('coverage', 'solution_context/snar_solution_context', 'physics', 'activation_barrier'),
                    ('coverage', 'solution_context/snar_solution_context', 'physics', 'reaction_energetics'),
                    ('canonical', 'synthesis/da', 'outcomes', 'yield_conversion')
                ) b(namespace, table_key, family_id, task_id);
            CREATE TABLE data.snar AS
                SELECT * FROM (VALUES
                    ('001', 'A>>B', 'water', '12.50', 'g1', 'test', 'train'),
                    ('002', 'C>>D', NULL,    '14.20', 'g2', 'train', 'test')
                ) r(source_record_id, reaction_smiles, solvent, activation_free_energy_kcal_mol,
                    reaction_group, proposed_split, source_split);
        """)
        db.execute("INSERT INTO catalog.build_info VALUES ('schema', to_json(?::VARCHAR))", [SCHEMA])
        evaluation.install(db, [{
            "table_key": "solution_context/snar_solution_context",
            "view": "data.snar", "status": "materialized_table",
        }])
    return path


def test_panel_preserves_source_values_and_split_semantics(database_path):
    with open_database(database_path) as db:
        assert [panel["panel"] for panel in db.panels(task="activation_barrier")] == ["snar", "snar_reaction_only"]
        with pytest.raises(ValueError, match="Choose a split_scheme"):
            db.examples(task="activation_barrier", panel="snar", split="test")
        for scheme, expected in (("source", "002"), ("proposed", "001")):
            selection = db.examples(task="activation_barrier", panel="snar_reaction_only",
                                    split="test", split_scheme=scheme)
            frame = selection.to_pandas()
            assert frame["source_record_id"].tolist() == [expected]
            assert "solvent" not in frame
            assert frame.attrs["synrxn"]["task_fields"]["inputs"] == ["reaction_smiles"]
            assert frame.attrs["synrxn"]["split_scheme"] == scheme
            batches = list(selection.to_arrow_batches(columns=["source_record_id"]))
            assert batches[0].to_pylist() == [{"source_record_id": expected}]
            split_column = selection.metadata["split_schemes"][scheme]
            assert selection.to_pandas(filters={split_column: "train"}).empty
            assert selection.count(filters={split_column: "train"}) == 0
            assert selection.count() == 1


def test_catalogue_filters_family_task_and_release_admission(database_path):
    with open_database(database_path) as db:
        assert [row["family_id"] for row in db.families()] == ["outcomes", "physics"]
        assert [row["task_id"] for row in db.tasks(family="physics")] == ["activation_barrier", "reaction_energetics"]
        assert len(db.tables(family="physics", admitted=True)) == 1
        assert db.tables(family="outcomes", admitted=False)[0]["table_key"] == "synthesis/da"
        assert db.tables(family="outcomes", admitted=True) == []
        assert db.tables(family="outcomes", task="activation_barrier") == []
        assert db.tables(family="physics", task="activation_barrier")[0]["counting_unit"] == "calculation"
        assert {row["family_id"] for row in db.panels(family="physics")} == {"physics"}
        assert db.panels(family="outcomes") == []


def test_source_access_preserves_metadata_only_entries_and_native_types(database_path):
    with open_database(database_path) as db:
        assert any(row["table_key"] == "synthesis/da" for row in db.tables())
        with pytest.raises(KeyError, match="unavailable"):
            db.table("canonical", "synthesis/da")
        data = db.table("coverage", "solution_context/snar_solution_context")
        assert data.schema()["activation_free_energy_kcal_mol"] == "VARCHAR"
        assert data.count(filters={"solvent": None}) == 1
        assert data.to_pandas(filters={"solvent": None})["source_record_id"].tolist() == ["002"]
        with pytest.raises(KeyError, match="Unknown columns"):
            data.to_pandas(columns=["unknown"])
        with closing(data.to_arrow_batches(batch_size=1)) as stream:
            values = [next(stream).to_pylist()[0]]
            assert len(db.tables(task="activation_barrier")) == 1
            values.extend(next(stream).to_pylist())
        assert {row["activation_free_energy_kcal_mol"] for row in values} == {"12.50", "14.20"}
        options = {"columns": ["source_record_id"], "order_by": "activation_free_energy_kcal_mol",
                   "descending": True, "limit": 1}
        assert data.to_pandas(**options)["source_record_id"].tolist() == ["002"]
        assert list(data.to_arrow_batches(**options))[0].to_pylist() == [{"source_record_id": "002"}]
        with pytest.raises(KeyError, match="Unknown columns"):
            data.to_pandas(order_by="unknown")


def test_missing_or_unrelated_database_is_rejected(tmp_path):
    path = tmp_path / "unrelated.duckdb"
    with pytest.raises(FileNotFoundError):
        open_database(path)
    assert not path.exists()
    with duckdb.connect(str(path)):
        pass
    with pytest.raises(ValueError, match="Expected a SynRXN"):
        open_database(path)


def test_split_schemes_name_assignments_by_column():
    from synrxn.access.database import _split_schemes

    assert _split_schemes({"split": True}) == (("source", "split"),)
    assert _split_schemes({"derived_split": True, "native_split": True, "split": False}) == (
        ("native", "native_split"), ("derived", "derived_split"))
    assert _split_schemes({"split": True, "source_split": True}) == (("source", "split"),)
    assert _split_schemes({"upstream_split": False}) == ()
