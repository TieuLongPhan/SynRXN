Proposed database design
========================

SynRXN should let a researcher start with a question such as “Which barrier
measurements include solvent and temperature?” and recover the eligible
records, their units, their source and their split. The read-only Python
interface to the versioned DuckDB database is available through
``synrxn.open_database``. This proposal describes the next database revision,
including a relational model for observations and benchmark examples where
the sources support a verified correspondence. See :doc:`query_and_service`
for the Python interface.

What counts as a duplicate?
---------------------------

Count a reported result once within a task when two records refer to the
**same source observation and the same endpoint result**. An observation is
the unit the source measured, computed or annotated, such as an assay well, a
calculation, a spectrum or a document. Its endpoint expresses what was
measured or assigned. Its input representation describes what the predictor
gets to see.

For example, the released record ``CycloaddSolution2023:0`` reports an
activation free energy of 15.876 and a reaction free energy of −51.882 kcal/mol
at 298.15 K (rounded here). That is one calculation with two results. In
SNAr, hiding solvent and temperature from the predictor changes only the
inputs. The two evaluations use the same 503 barrier records. Those records
span 346 reaction groups, so grouping by reaction would also collapse
distinct records.

Before retiring a public table, require evidence that *every* row maps to a
retained row with the same multiplicity, task, target, permitted inputs,
eligibility and split meaning. Preserve source attribution and any original
identifiers or fields needed for reproduction. A subset, an input comparison
or a published test panel can retain a name and be generated as a view.
Unresolved matches stay visible as unresolved. Exact equality of chemical
structures or numeric results alone supplies insufficient evidence for a merge.

Logical model
-------------

Use the existing family, task and source-table catalogue. The following
relations describe the proposed additions. Their keys are scoped to a
scientific release unless a source supplies a verified persistent identity.

.. list-table::
   :header-rows: 1
   :widths: 21 79

   * - Entity
     - Identity and relationships
   * - Source record
     - One row in a pinned table, addressed by namespace, table key and native
       row key. Include the native partition when IDs restart in each split,
       as in ECReact. If a source lacks a stable key, use the source file's
       checksum and the record's location in that file. Preserve raw values
       and units.
   * - Observation
     - One identified unit, with an observation ID and a declared grain.
       Link source records to observations through an evidence table carrying
       the source key, observation ID, matching rule and evidence reference.
       Several reports can describe one observation. A single source record
       can also describe several observations. Track parent/child relationships
       such as mechanism and step separately from identity.
   * - Endpoint and result
     - An endpoint defines a quantity or label, value type, and unit or label
       vocabulary. Each result has its own ID, observation ID, endpoint ID,
       source details and method or replicate where supplied. Link each reported
       result to its source record and field or asset location. A converted
       unit retains the original value and conversion rule. Preserve distinct
       results from repeated analyses and record corrections as revisions.
       Scalars can have typed values and units. Spectra, vectors or structures
       can refer to a typed source column or a checksummed asset and locator.
   * - Task definition and panel
     - Version the task's permitted inputs, target definition, eligibility
       rule, scoring unit and metric. A panel names a source population or a
       published comparison. A task can use several panels. A panel can supply
       examples to several task definitions.
   * - Benchmark example
     - Assign an example ID within a task definition revision. Link the example to
       its input records or observations and target results by role, with
       ordering for sequences. Store panel membership separately. This also
       covers a next-spectrum example whose input and target come from
       different times. For example, the 1,023 sucrose NMR spectra supply
       1,022 next-spectrum examples. A derived target records its source
       results and rule.
   * - Split assignment
     - Key each assignment by panel, task revision, split scheme and
       revision, repeat, fold and example ID. Store the partition and any
       dependency group used by that scheme. Record missing assignments and
       label each scheme as source-supplied or constructed by SynRXN.

A reaction identifier supports chemical search and grouping. It is optional
for observations such as documents and spectra. Record the normalization
method and version alongside a derived structure key. Preserve an observation
ID across releases only with verified continuity. A release manifest pins the
source revisions, mapping and task versions, rights, and checksums so readers
can reproduce analyses from earlier releases.

How the model handles existing tables
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 23 77

   * - Dataset or comparison
     - Counting and access rule
   * - Cycloaddition
     - 5,269 calculation records supply 5,269 barriers and 5,269 reaction
       free energies. Report a denominator for each endpoint. Give each task
       an explicit input allowlist to prevent either target entering its
       features by accident.
   * - Catechol
     - All 656 single-solvent records link to the full panel of 1,227.
       Keep both memberships. For 270 matched observations the published
       assignments differ. Use the full-panel split for a paired comparison
       and expose the subset's split for reproduction.
   * - Golden and NatComm
     - Expose NatComm (491) and Golden-only (1,267) as separate scoring
       panels. Keep the original Golden (1,758) addressable for reproduction
       and retain NatComm's mapper outputs and links to Golden.
   * - Balanced and unbalanced classification
     - Keep separate named inputs for Schneider, TPL and USPTO-50K. Pair by
       source ID and align splits when comparing the input variants. Count
       the shared reference label once per matched source case.
   * - E2, SN2 and E2SN2
     - Keep all three primary datasets. E2 (1,264) and SN2 (2,361) together
       reproduce the combined product (3,625), including repeated entries.
       Use that combined count for the union. The component datasets supply
       splits. The combined source leaves them unspecified. Assigning
       individual IDs to indistinguishable repeats requires additional evidence.
   * - Mechanisms and trajectories
     - Count M-CSA chains, steps and complete proposals at their own grains.
       For Transition1x, one trajectory ID links a sequence of configurations
       to its endpoint and transition-state geometries. A query for
       trajectories, frames or geometry targets must name the requested unit.

For each result set, report the release, task definition, panel, split scheme,
counting unit and identity coverage. Offer source-row count, distinct verified
observations, endpoint-result count and eligible example count as separate
statistics. If only some rows have verified identities, label the count with
its mapped population and show the unresolved row count. In 1.5.0, the
95 primary table names and seven companion names describe catalogue roles.
The 17 SQL views within the compact database describe how source relations
are stored. Neither number measures duplicate observations.

Storage and query interface
---------------------------

* **Release files.** Keep the pinned source tables and manifest as the
  reconstruction inputs. GitHub already serves the 102 prepared tables with
  per-file checksums and use terms. For Zenodo, offer the compact DuckDB
  database as the default and identify the optional Transition1x HDF5 by
  digest and locator. The compact and full local databases occupy 5.21 GB
  and 11.44 GB on disk, respectively. Give each downloadable file its
  own checksum under the same scientific release.
* **Python.** The :doc:`query guide <query_and_service>` shows how to find
  source tables, select a split and read the metadata needed to cite the
  selection.
* **Hosted search.** Use the same selections through the existing HTTP
  service when a shared browser is needed. Benchmark representative structure
  and metadata searches at the expected concurrency. Add a PostgreSQL/RDKit
  index if substructure or similarity search misses the service's agreed
  latency target. Index only eligible structures, roles, release IDs and
  record links. Rebuild from a pinned release and verify the result IDs
  before promoting the index.

ORD records inputs, conditions, outcomes, units and sources.
Its schema package derives searchable Parquet representations queried by
DuckDB and marks its PostgreSQL ORM as deprecated. The ORD web-interface
repository documents a separate PostgreSQL/RDKit setup. The useful pattern
for SynRXN is a citable source representation with independently rebuildable
query formats. SynRXN also needs task definitions and units for data such
as spectra and mechanism steps.
`ORD reaction schema <https://docs.open-reaction-database.org/en/latest/schema.html>`_,
`ORD query architecture <https://github.com/open-reaction-database/ord-schema/blob/main/ord_schema/README.md#querying-at-scale>`_,
`ORD web interface <https://github.com/open-reaction-database/ord-interface>`_.

First implementation and acceptance criteria
--------------------------------------------

1. **Expose the existing database.** The Python interface resolves table and evaluation
   names through the catalogue or a versioned list of evaluation views.
   Compare Python and direct SQL on row values, types and multiplicity.
   Preserve the existing file-based loader. A held dataset can return its
   catalogue entry. Row reads and exports must respect its release decision.
2. **Pilot row identity on SNAr and cycloaddition.** Reproduce both SNAr
   feature sets on the same 503 IDs, targets and chosen split. Verify all
   5,269 cycloaddition IDs contribute one result to each endpoint. Trace a
   result back to its source field and original unit. Include one non-scalar
   or multi-record task, such as next-spectrum prediction, before fixing
   the example schema for all families.
3. **Verify views and release variants.** Reproduce the Catechol split
   discrepancies, disjoint NatComm and Golden-only panels, and E2/SN2
   product counts above. Compare each promised equivalent relation in both
   directions with duplicate-preserving SQL (``EXCEPT ALL``). Check split
   dependency groups under the declared protocol and asset access with and
   without the optional file. Publish identity coverage by table as
   additional sources pass these checks.

For the existing source and split rules, see :doc:`data_concept`,
:doc:`query_and_service` and :doc:`task_evaluation`.
