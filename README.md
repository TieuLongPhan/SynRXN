<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="doc/figure/explorer-dark.png">
    <img src="doc/figure/explorer.png" alt="SynRXN: open benchmark and curated data for computational reaction modeling">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/synrxn/"><img src="https://img.shields.io/pypi/v/synrxn.svg" alt="PyPI version"></a>
  <a href="https://github.com/TieuLongPhan/SynRXN/actions/workflows/test-and-lint.yml"><img src="https://github.com/TieuLongPhan/SynRXN/actions/workflows/test-and-lint.yml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://synrxn.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read%20the%20Docs-blue" alt="Documentation"></a>
  <a href="https://doi.org/10.1038/s41597-026-07260-w"><img src="https://img.shields.io/badge/paper-Scientific%20Data-blue" alt="Paper in Scientific Data"></a>
</p>

SynRXN collects 102 published reaction datasets in one database. They cover 40 tasks,
from atom mapping to reactor control, each with defined metrics, splits and controls.

## Install

SynRXN needs Python 3.11 or later. This branch is the 1.6.0 release candidate, so
install it from a checkout. `pip install synrxn` gives the published version.

```bash
git clone https://github.com/TieuLongPhan/SynRXN.git
cd SynRXN
pip install -e ".[query]"
```

## Get the data

- **Single tables.** All 102 prepared tables are in [Data/releases/1.5.0](Data/releases/1.5.0/).
- **Database.** `synrxn.duckdb` holds every table, its source files and its terms of use
  (11.44 GB, or 7.63 GB compressed). Its public deposit is pending. Until then, build it with the
  [reconstruction guide](doc/data_concept.rst).

## Use it

Load a dataset with its split, then score a prediction:

```python
from synrxn import open_database
from synrxn.metrics import evaluate_task

with open_database("synrxn.duckdb") as db:
    panel = dict(task="activation_barrier", panel="rdb7", split_scheme="source")
    train = db.examples(**panel, split="train").to_pandas()
    test = db.examples(**panel, split="test").to_pandas()

# Predict the training median for every reaction. Put your model here.
predictions = [train["ea"].astype(float).median()] * len(test)
result = evaluate_task("activation_barrier", test["ea"].astype(float).tolist(),
                       predictions, unit="kcal/mol")
print(result["reported_metrics"]["mae"])  # 24.489
```

`db.tasks()`, `db.tables()` and `db.panels()` list what is available. The
[database guide](doc/query_and_service.rst) covers filters, SQL and source files.

## Explorer and API

Browse the data, the leaderboards and the documentation in your browser:

```bash
pip install -e ".[service,docs]"
./run_server.sh --db synrxn.duckdb
```

Open <http://127.0.0.1:8000>. The documentation is at `/docs/` and the REST API at `/api/docs`.

## Leaderboards

There are 114 leaderboards on 24 of the tasks. Each one ranks a method, an alternative
and a control on the same test examples. To add your method, put one JSON file in
[leaderboard/submissions](leaderboard/) and open a pull request.

## Tasks

| Family | Tasks |
|---|---|
| Mechanisms & networks | Electron-pushing mechanisms, Transition-state geometry, Elementary networks |
| Physics & kinetics | Activation barriers, Reaction thermochemistry, Reaction rates, Reactive energies & forces, Kinetic parameter inference |
| Single-step transformations | Forward products, Single-step precursors, Reaction centers |
| Representation & search | Atom mapping, Completion & balancing, Reaction classification, Reaction clustering, Similarity & retrieval |
| Selectivity & mixtures | Regioselectivity, Enantioselectivity, Product distributions, Side products & impurities |
| Outcomes & feasibility | Yield, response & conversion, Experimental success |
| Conditions & procedures | Condition recovery, Measured-condition ranking, Experiment selection, Procedure generation |
| Analysis & monitoring | Mixture interpretation, Progress & endpoint monitoring |
| Data acquisition & curation | Literature extraction, Record validation & correction |
| Components & new reactivity | Conditioned component design, New reactivity & scope |
| Process engineering | Reactor & scale effects, Dynamic process control, Resource & impact assessment |
| Biocatalysis & enzyme function | Enzyme/assay activity, Enzyme-reaction retrieval, Mutation effects, Conditioned active sites, Enzyme kinetic parameters |

[Task evaluation](doc/task_evaluation.rst) defines the metrics, splits and controls.

## Contributing

Report a problem or suggest a dataset in the [issues](https://github.com/TieuLongPhan/SynRXN/issues).
[CONTRIBUTING.md](CONTRIBUTING.md) explains the repository layout, the checks and how to rebuild the data.

## Citation

> Phan, T.-L., Nguyen Song, N.-N., and Stadler, P. F. SynRXN: An Open Benchmark and Curated
> Dataset for Computational Reaction Modeling. *Scientific Data* **13**, 625 (2026).
> <https://doi.org/10.1038/s41597-026-07260-w>

Please also cite the [software version](https://doi.org/10.5281/zenodo.17297258) and the data
version you used. BibTeX entries are on the [reference page](doc/reference.rst).

## License

The code is under [Apache 2.0](LICENSE). Each dataset keeps the terms of its source, listed in the
[data license notice](Data/metadata/LICENSE) and the
[release manifest](Data/metadata/reconstruction/coverage/release_manifest.json).

## Funding

This project has received funding from the European Union's Horizon Europe Doctoral Network programme
under the Marie Skłodowska-Curie grant agreement No 101072930 ([TACsy](https://tacsy.eu/)).
