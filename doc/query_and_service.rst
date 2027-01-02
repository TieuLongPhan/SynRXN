.. _query-and-service:
.. _database-access:

Database access
===============

Use ``synrxn.duckdb`` to find datasets, read source records and select
evaluation splits. The database includes the task catalog, source terms
and native files. Queries run locally with DuckDB.

The current ``1.5.0`` database has been built and verified locally. Its public
download and DOI are pending. The files below are available in the author checkout.

Files and availability
----------------------

.. list-table:: Database files
   :header-rows: 1
   :widths: 37 63

   * - File
     - Use
   * - ``synrxn.duckdb``
     - **11.44 GB.** The full database opened by DuckDB.
   * - ``synrxn.duckdb.zst``
     - **7.63 GB.** Lossless transfer archive. Decompress before opening.
   * - ``SHA256SUMS``
     - A small text file for checking the database bytes against the release checksum.
   * - Builder ``manifest.json``
     - Records construction and verification. Query the build metadata in
       ``catalog.build_info``.

The main download includes **5,485,077 stored rows** and the admitted native
assets. Some source views share the same observations.

The original database and archive are under
``.cache/synrxn/releases/1.5.0/main/`` in the author checkout.
The compact database builds with the current evaluation views are under
``.cache/synrxn/releases/1.5.0/mapping-panels-full/`` with the Transition1x
configuration file embedded and ``.cache/synrxn/releases/1.5.0/mapping-panels/``
with the same asset listed as an external download.
The data deposit files are staged in
``.cache/synrxn/releases/1.5.0/zenodo-dataset/`` in the author checkout.
GitHub release archiving uses the software files. The dataset deposit contains
the database archive, build manifest, source terms and SHA-256 checksums.

If using the compressed copy, decompress it with the Zstandard command-line
tool, then check the uncompressed file using its matching ``SHA256SUMS``::

    zstd --decompress synrxn.duckdb.zst --output synrxn.duckdb
    sha256sum --check SHA256SUMS

Query from SynRXN Python
------------------------

Install ``synrxn[query]`` and pass the path to a local database. See the
:ref:`DuckDB API reference <duckdb-python-api>` for arguments and return values.

Find and preview a source table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

List the task IDs in a family, then inspect the tables for the task that
interests you. A table entry's namespace and key identify the prepared source
records.

.. code-block:: python

   from synrxn import open_database

   with open_database("synrxn.duckdb") as db:
       print([family["family_id"] for family in db.families()])
       print([task["task_id"] for task in db.tasks(family="outcomes")])
       tables = db.tables(task="yield_conversion", admitted=True)
       for entry in tables:
           print(entry["namespace"], entry["table_key"], entry["counting_unit"])

       hitea = db.table("canonical", "yield/hitea")
       print(hitea.schema())
       print(hitea.to_pandas(
           columns=["sample_id", "yield_pct", "yield_measurement_type"],
           order_by="sample_id",
           limit=5,
       ))

A family listing shows a shared table once. A task listing includes its role,
counting unit and any conditions on its use for that task. ``admitted=True``
filters for entries cleared for redistribution in the release. The listing
also supports metadata-only builds. Reading rows requires a database with
stored source data.

Select a panel and split
~~~~~~~~~~~~~~~~~~~~~~~~

A panel identifies a scoring set or input variant for a task. Use
``db.panels(task=...)`` to find the names and split schemes available in
your database. For SNAr, ``source`` uses the recorded source assignments
and ``proposed`` uses the SynRXN assignments. The reaction-only panel keeps
the same observations and split choices.

.. code-block:: python

   from synrxn import open_database

   with open_database("synrxn.duckdb") as db:
       for panel in db.panels(task="activation_barrier"):
           print(panel["panel"], panel["split_schemes"])

       test_rows = db.examples(
           task="activation_barrier", panel="snar",
           split="test", split_scheme="proposed",
       )
       filters = {"solvent": "DMSO"}
       print(test_rows.count(filters=filters))
       frame = test_rows.to_pandas(
           columns=["source_record_id", "temperature_K", "activation_free_energy_kcal_mol"],
           filters=filters,
           order_by="source_record_id",
           limit=10,
       )
       print(frame)
       print(test_rows.metadata["target_units"])

``count()`` counts matching rows in the selected split. The row unit varies
by table and panel. Record the panel name, split scheme and source entries from
``test_rows.metadata`` when reporting an evaluation.

Filter, sort and stream rows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both pandas and Arrow reads accept column names, equality filters, sort
keys and a row limit. All filters must match. Use ``None`` for a missing
SQL value. For repeatable previews, sort by a column or combination of
columns that uniquely identifies a row in the selection. Numeric values
stored as text sort lexicographically. Use ``schema()`` to check the type.

Iterate over Arrow batches inside the database context to read a selection
without loading it into one DataFrame.

.. code-block:: python

   from synrxn import open_database

   with open_database("synrxn.duckdb") as db:
       hitea = db.table("canonical", "yield/hitea")
       total_rows = 0
       for batch in hitea.to_arrow_batches(columns=["sample_id", "yield_pct"], batch_size=1000):
           total_rows += batch.num_rows
       print(total_rows)

Query with DuckDB SQL
---------------------

The following example was checked with DuckDB 1.5.4::

    python -m pip install "duckdb==1.5.4"

Use the path to an existing database. ``read_only=True`` prevents a mistyped path
from creating a new, empty database.

.. code-block:: python

   from pathlib import Path
   import duckdb

   database = Path("synrxn.duckdb").resolve(strict=True)
   with duckdb.connect(str(database), read_only=True) as db:
       print(db.sql("SELECT family_id, title FROM catalog.families ORDER BY family_id").fetchall())

       name = db.execute("""
           SELECT view_name
           FROM catalog.dataset_tables
           WHERE namespace = ? AND table_key = ? AND release_admitted
       """, ["canonical", "yield/hitea"]).fetchone()[0]

       identifier = name.replace('"', '""')
       table = db.sql(f'SELECT * FROM data."{identifier}"')
       print(table.project(
           "sample_id, reaction_smiles, yield_pct, yield_measurement_type"
       ).limit(5).fetchall())

This reads five HiTEA source records from the database file. For a pandas
result, use ``df()`` in place of ``fetchall()``. Resolve the SQL relation name
through the catalog using the namespace and table key.

What is inside the file
-----------------------

The scientific hierarchy is **family → task → source table → stored row**.
Task membership is recorded in a separate binding table because a source table
can support several tasks. A recent compact build has the following layout:

.. code-block:: text

   synrxn.duckdb
   ├── catalog
   │   ├── families              scientific families
   │   ├── tasks                 task definitions and parent families
   │   ├── dataset_tables        source IDs, schemas, hashes, counts and terms
   │   ├── task_table_bindings   membership, units, roles and qualifications
   │   ├── assets                paths and hashes of embedded native files
   │   ├── verified_inputs       checked construction inputs
   │   └── build_info            software versions and storage mode
   ├── data
   │   └── v_*                   102 source relations
   ├── source_extensions        source-specific fields used by internal views
   ├── evaluation               scoring populations and split assignments
   └── assets
       └── chunks                compressed native files and notices

The database contains **12 families, 40 tasks and 102 admitted table names**.
Primary task counts use 95 of those tables. The held Diels–Alder record is
metadata only. The 144 task–table bindings include references to shared tables.
In a compact build, verified internal views reuse columns or observations across
source relations. The registered names, source row counts, and fields stay available.

Read the storage mode from the catalog.

.. code-block:: sql

   SELECT value_json AS storage_mode
   FROM catalog.build_info
   WHERE key = 'storage_mode';

The result is ``"materialized"`` for a database with stored source rows. A
``"file_views"`` catalog reads its original source files. A
``"metadata_only"`` catalog contains no source-row relations. Builders and
these development modes are documented in :doc:`data_concept`.

Use the compact builder to reuse columns across matched source tables.

.. code-block:: bash

   python -m synrxn.reconstruction storage build --materialize --compact \
       --output .cache/synrxn/compact

Add ``--external-transition1x`` for a smaller database. The trajectory index,
final geometries, and source terms remain available in SQL. Reading the per-frame
energies, forces, and positions requires the matching native HDF5 file. The
database lists the file's path, size, and SHA-256 in ``catalog.external_assets``.
The Python method ``db.external_assets()`` reads those entries.

Scoring records and splits
--------------------------

The task registry records ``counted_under`` when a companion table shares the
primary table's observations and prediction target. The ``evaluation`` schema
exposes the primary records and preserves access to named comparisons.
Use the enriched SNAr and cycloaddition views for new evaluations. The source
formats ``property/snar`` and ``property/cycloadd`` support reproduction of
earlier workflows.

* ``evaluation.snar`` supplies 503 activation free energies with solvent and
  temperature. ``evaluation.snar_reaction_only`` uses the same IDs, targets
  and splits for an input ablation. Use ``reaction_smiles`` as the sole model
  feature in the reaction-only comparison.
* ``evaluation.cycloaddition`` supplies 5,269 rows with both free-energy
  targets, all in water at 298.15 K. Use
  ``evaluation.cycloaddition_activation_barrier`` or
  ``evaluation.cycloaddition_reaction_energetics`` to select one target.
* ``evaluation.catechol`` flags the 656 published single-solvent observations
  within 1,227 full-panel records. ``evaluation.catechol_single_solvent`` retains
  the original solvent conditions and adds ``full_panel_record_id`` and
  ``full_panel_split``. The assignments differ for 270 matched observations.
  Use the full-panel split for a comparison across the two views. The subset's
  ``split`` supports reproduction of its published evaluation.
* Score NatComm on the 491 published rows in
  ``evaluation.atom_mapping_natcomm``. Score the rest of Golden on the
  1,267 rows in ``evaluation.atom_mapping_golden_only``. These panels have
  no shared reaction identities under the catalog's normalization checks.
  The full Golden table has 1,758 rows for reproducing the original evaluation.
  The NatComm view keeps its published mapper outputs and links to full Golden
  by ``golden_record_id``.
* Schneider, TPL and USPTO-50K retain their separate balanced and unbalanced
  reaction inputs. Join both variants to the corresponding
  ``evaluation.classification_{schneider,tpl,uspto_50k}_paired_split`` view
  by source record ID to use the same published assignment.

New builds expose ``evaluation.rbl_complex_references``, which selects the 1,747
Complex rows with reference completions. The original relation retains the case
with a missing completion. ``evaluation.phosphatase_assay_response`` exposes the
original values under ``assay_response`` to identify their measurement endpoint.

The ``evaluation`` schema also exposes proposed group splits for ECReact, RGD1,
RDB7, and the three USPTO synthesis tables. Each view retains the published
assignment. The proposed split assigns each literal reaction string as a unit.
Rows with a missing reaction string retain their source membership and have an
unassigned proposed split. Use separate grouping protocols to test scaffold,
source, or canonical chemistry transfer.

.. code-block:: sql

   SELECT proposed_split, count(*) AS rows, count(DISTINCT group_id) AS groups
   FROM evaluation.property_rgd1_split
   GROUP BY proposed_split;

Find data by scientific task
----------------------------

Run these examples in a DuckDB client or use ``db.sql(...)`` in Python.
The first query lists tasks in the outcomes family.

.. code-block:: sql

   SELECT task_id, title
   FROM catalog.tasks
   WHERE family_id = 'outcomes'
   ORDER BY task_id;

The next query lists the source tables for ``yield_conversion``.

.. code-block:: sql

   SELECT d.namespace, d.table_key, d.stored_rows,
          b.counting_unit, b.role, b.qualification,
          d.effective_license_expression, d.view_name
   FROM catalog.task_table_bindings AS b
   JOIN catalog.dataset_tables AS d
     ON d.namespace = b.namespace AND d.table_key = b.table_key
   WHERE b.task_id = 'yield_conversion' AND d.release_admitted
   ORDER BY d.namespace, d.table_key;

``namespace`` and ``table_key`` together identify a source table, such as
``canonical`` and ``yield/hitea``. The :doc:`family browser <families>` displays
task memberships, row units and reuse terms.

Inspect values, units and terms
-------------------------------

The source format determines how DuckDB stores the values.

.. list-table:: Source values in the database
   :header-rows: 1
   :widths: 22 78

   * - Source format
     - Database representation
   * - CSV or CSV.gz
     - Text columns, preserving identifiers, leading zeros and recorded numerical text.
   * - Parquet
     - Native column types from the prepared table.
   * - JSONL or JSONL.gz
     - One JSON ``payload`` per stored row, preserving nested native fields.

Use ``table.columns`` and ``table.types`` on a DuckDB relation. Check the
measurement type and units before converting a text field to a number with
``TRY_CAST(yield_pct AS DOUBLE)``. Yield, assay response and conversion can
represent different endpoints. See :doc:`task_evaluation` for their
evaluation protocols.

``catalog.dataset_tables.effective_license_expression`` and ``rights_json``
record the reuse terms and the evidence for redistribution. ``source_urls_json``
lists source links, and ``sha256`` gives the prepared file's checksum.
See ``catalog.assets`` for the terms of each native file.

Use ``table.limit(1000).write_parquet("hitea-preview.parquet")`` on a DuckDB
relation to export up to 1,000 rows with the database's column types.

Recover a native file
---------------------

Some rows identify a native spectrum matrix or HDF5 trajectory by its source
path. Extract an embedded file to open it with the source-specific reader.

Find the PMG 284 NMR matrix in the assets catalog.

.. code-block:: sql

   SELECT path, bytes, sha256, license_expression
   FROM catalog.assets
   WHERE path = 'Data/raw/coverage/process/magnetstein_reactions/data/PMG_284/preprocessed_mixture.csv';

Use the helper from the current SynRXN checkout to extract its original bytes::

    python -m pip install -e ".[query]"
    python -m synrxn.reconstruction storage extract-asset \
        --database synrxn.duckdb \
        --path Data/raw/coverage/process/magnetstein_reactions/data/PMG_284/preprocessed_mixture.csv \
        --output pmg-284-mixture.csv

Extraction checks the recovered bytes against the recorded SHA-256 and
requires a new destination path. The command also extracts embedded notices
and metadata.

Verify the database
-------------------

From the current checkout, run a complete internal verification::

    python -m synrxn.reconstruction storage verify --database synrxn.duckdb

The command checks stored relations, row counts and the hashes of embedded
files with external file access disabled. Use ``--skip-asset-hashes`` to
check the registered tables and counts without reading the native files.
Use ``SHA256SUMS`` to verify the bytes of the complete release file.

The current build also passed a relocation check in an independent process
with no access to the reconstruction source folders. For scientific checks,
see :doc:`task_evaluation`.

.. _unified-web-explorer:

Unified web explorer and documentation server
---------------------------------------------

Start the unified FastAPI server to browse ``synrxn.duckdb``, query ``/api/v1``
endpoints and serve the built Sphinx documentation from one port::

    python -m pip install -e ".[service,docs]"
    ./run_server.sh --db synrxn.duckdb

Open ``http://127.0.0.1:8000/`` for the interactive database explorer (table
and panel filtering, live row search, 2D reaction drawings, CSV/JSON
export and Python/SQL code generation), ``http://127.0.0.1:8000/docs/`` for
this documentation manual, and ``http://127.0.0.1:8000/api/docs`` for the
API reference, where each endpoint can be tried. Swagger is at ``/api/swagger``. ``/api`` remains available as an alias for ``/api/v1``.

The explorer also has leaderboards. Each one ranks a method, an alternative method and
a control that does no learning, scored on the same test examples of one dataset. To
add a result, put one JSON file in ``leaderboard/submissions`` and open a pull request.
The workflow ``.github/workflows/leaderboard.yml`` checks the fields, the evaluation
name, the score and the links. After a merge it rebuilds ``leaderboard.json``. The
workflow does not recompute scores, so a submitted result stays marked as submitted
until a maintainer reruns it. The explorer page *Leaderboard guidelines* lists the
fields and a template.

The *Structure* column, an opened record and the example on the opening page are drawn
by the public `CDK Depict <https://www.simolecule.com/cdkdepict/depict.html>`_ service,
which receives the displayed SMILES. Tick *Use local RDKit* in the record pane to keep
drawing on your own server. Local RDKit also draws the small examples in the dataset
list, and takes over when CDK Depict is unavailable. In the *Structure* column, CDK
Depict abbreviates common groups and reagents, and reactions with more than six
molecules leave out those that are the same on both sides and state how many. The
opened record shows the full reaction.

.. _compatibility-file-access:

Python file access
------------------

``DataLoader`` reads individual canonical CSV and Parquet tables. See
:doc:`getting_started` for a local example and :doc:`api` for filtering, batch
iteration and the optional HTTP file service.
