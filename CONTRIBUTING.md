# Contributing to SynRXN

Open an [issue](https://github.com/TieuLongPhan/SynRXN/issues) for a data problem or a new dataset.
Leaderboard results go through [leaderboard/submissions](leaderboard/).

## Repository

| Location | Contents |
|---|---|
| [synrxn/reconstruction/](synrxn/reconstruction/) | Source acquisition, table preparation, task hierarchy, and storage |
| [synrxn/metrics/](synrxn/metrics/) | Metric profiles and chemistry evaluators |
| [synrxn/split/](synrxn/split/) | Split protocols, grouping constraints and repeated folds |
| [synrxn/benchmarks/](synrxn/benchmarks/) | Tasks, reference data, eligibility, and evaluation views |
| [synrxn/data/](synrxn/data/) | Loading, catalog metadata, manifests, and release checks |
| [synrxn/access/](synrxn/access/) | Queries, access measurements and the optional service |
| [Data/families/](Data/families/) | Prepared tables organized by family and task. Tasks that share a table link to one file. |
| [Data/metadata/](Data/metadata/) | Source URLs, checksums, licenses, task definitions and split assignments |
| [doc/](doc/) | Data access, evaluation methods, source records, and API documentation |
| `archive/` (local, ignored) | Native downloads in `datasets/raw/`, held data, and historical sources |

The preparation scripts read the pinned inputs in `archive/datasets/raw/`
and write verified tables to `Data/families/`. The NMR preparation, for
example, produces 3,022 spectrum records in three tables. It computes
integral targets from the spectra.

## Checks

Install the development dependencies with `pip install -e ".[all,dev]"`, then run:

```bash
scripts/pytest.sh
scripts/lint.sh
# Select a subset when working on one component:
scripts/pytest.sh -q Test/io Test/reconstruction/expansion
scripts/lint.sh scripts Test/io Test/reconstruction/expansion
```

Run `python scripts/check_release.py` to check candidate version consistency,
and pass `--dist-dir PATH` to inspect built wheels and source distributions.
See the [1.6.0 release notes](doc/whats_new.rst) for the data scope and deposit status. The database guide also covers
the [compact build and scoring views](doc/query_and_service.rst).

Both launchers accept `PYTHON=/path/to/python` and work from any directory.
`Test/` follows the Python package directories. Pytest uses importlib mode
to allow repeated test filenames.
Lint checks the layout, Python file sizes, Sphinx docstring fields and flake8.
Use Sphinx fields (`:param name:`, `:type name:`, `:return:`, `:rtype:` and
`:raises Exception:`) in docstrings. Keep examples in reStructuredText code
blocks.
Its conventions follow [SynKit's scripts](https://github.com/TieuLongPhan/SynKit/tree/4830aa2d1609b4c6522c0e6f3eaa0918c28d9c2f/scripts).
The full suite requires local source files and the chemistry backend. Two
modules have existing limits in `pyproject.toml`. Other files are limited
to 1,000 lines excluding docstrings.

## Rebuild the data

```bash
python -m synrxn.reconstruction families list
python -m synrxn.reconstruction families plan --family outcomes
python -m synrxn.reconstruction families build --family outcomes --check-rows --output .cache/synrxn/runs/outcomes-001
python -m synrxn.reconstruction families verify --all --check-rows --output .cache/synrxn/runs/verify-001
python -m synrxn.reconstruction families organize
python -m synrxn.benchmarks.protocols --output .cache/synrxn/task-protocols.json
```

Construction regenerates supported native views and verifies pinned canonical
inputs. All 40 release tasks have metric profiles and split protocols.
Check each source's targets, units, and split groups before evaluation.
See [task evaluation](doc/task_evaluation.rst) and
[reconstruction and storage](doc/data_concept.rst).

## Database contents

The main database holds **95 primary tables** and **seven companion views**
for earlier source formats, named subsets, and mechanism checks. The
Diels–Alder entry contains metadata. The full DuckDB deposit on Zenodo
is pending.

The evaluation views pair the same observations across input variants and named
subsets. Use the enriched SNAr and cycloaddition tables for the primary energy
records, the full Catechol panel for product distributions and sequential
selection, and the separate NatComm and Golden-only panels for atom mapping.
[Scoring records and splits](doc/query_and_service.rst#scoring-records-and-splits)

The two FREA tables are available separately from the upstream
[expert benchmark](https://huggingface.co/datasets/FREA-benchmark/FREA-benchmark)
and [training corpus](https://huggingface.co/datasets/FREA-benchmark/FREA-corpus).
The original table files total **1.01 GiB**. The DuckDB database also embeds
native source files. It occupies **11.44 GB** as a database and **7.63 GB**
as a Zstandard archive.

`catalog.*` describes sources and task membership, `data.*` stores source rows,
and `assets.chunks` stores compressed native files and notices. Several tasks can
share one table. Row counts retain their source units and can overlap.

Follow [Database access](doc/query_and_service.rst) for file locations, checksum
verification, task queries, types, terms and native-file extraction.
[Data model and reconstruction](doc/data_concept.rst) explains the source folders
and `storage build --materialize`. Use `--scope catalogue` to build the full local
catalog with FREA. Building requires the matching source files. Open an existing database with `synrxn.open_database` for Python access to source
tables and named evaluation panels, or use DuckDB SQL directly.

`DataLoader` and the legacy Parquet HTTP mode remain available for earlier CSV and Parquet
releases. Optional extras include `dev`, `docs`, `expansion` and `service`. The author checkout
stores the chemistry backend under `archive/releases/candidate/software/`.

The workflow figure has a [LaTeX source](doc/figure/synrxn-workflow-1.5.0.tex) and there is a
[task-by-task atlas](doc/figure/evaluation-atlas-1.5.0.png).
