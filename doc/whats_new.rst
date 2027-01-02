Release notes
=============

1.6.0
-----

- The review dashboard adds task decisions for 125 candidate evaluations, baseline
  results for the 93 retained evaluations and follow-up studies of those results.
- ``baseline/script/common/verify_results.py`` checks the saved results offline.
- The prepared tables are unchanged from 1.5.0 and remain in
  ``Data/releases/1.5.0/``.

1.5.0
-----

- The main DuckDB database covers **12 families, 40 tasks and 102 data tables**.
  Source terms, observation units and admitted native assets are embedded.
- Prepared files live in ``Data/families/``. A table shared across tasks is stored
  once. Catalogs, source locks and license notices live in ``Data/metadata/``.
- The Diels–Alder source record is metadata only. FREA is available as an
  optional source collection through the full local catalog.
- Per-table preparation verifies source pins and writes to the family tree.
  Metric and split profiles are available for all 40 release tasks.

The wheel and source distribution have been built locally. The main database
has passed table-count and embedded-asset checks. Its public deposit and DOI
are pending. See :doc:`query_and_service` for the local database and
:doc:`data_concept` for reconstruction.
