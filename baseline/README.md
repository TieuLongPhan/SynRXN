# Baselines

Reference results for the SynRXN tasks, and the scripts that produced them. Both are arranged by family and task, for example `physics/activation_barrier`.

```
baseline/
  script/
    common/         shared code, checks and the launcher
    <family>/<task>/   the scripts that score this task
  result/
    <family>/<task>/
      results.csv      one row per score, with a method, an alternative and a control
      records.json     the full record of each evaluation
    shared/            pilot scores, input files with checksums, table overlaps
    data/<task>/       GPT-5.6 Luna on literature extraction and record curation: leaderboard.json and scores.json
    data/summary.md    the EnzChemRED run in words, with token totals
```

The S3 comparison covers 93 evaluations with 114 scores on 24 tasks. Its results include intervals, repeats and seeds where applicable. Use rows with `stage` equal to `Compared` for the main comparison. `Limited` and `Check first` rows describe their limitations in `notes`.

The standalone [ChemSINDy benchmark](script/mechanisms/reaction_network_modeling/chemsindy.py) adds two scores for elementary networks. Run `python baseline/script/mechanisms/reaction_network_modeling/chemsindy.py` from the repository root with NumPy and SciPy installed. Each fold holds out a complete trajectory and fits on the remaining trajectories of the same family. The two simulated families support a within-family comparison only.

The [EnzChemRED retrieval benchmark](script/representation/reaction_retrieval/enzchemred.py) ranks all 1,210 titles and abstracts for each of the 261 test pairs. Run `python baseline/script/representation/reaction_retrieval/enzchemred.py` with NumPy, PyArrow and scikit-learn. The [saved rankings](result/representation/reaction_retrieval/rankings.json) list five document IDs per query and method. Recall and mean reciprocal rank use the expert links only. Chemical names come from the annotated queries and can match the source text directly.

The [impurity baselines](script/selectivity/impurity_prediction/impurities.py) use five grouped folds. PBA holds out all compositions with the same set of metals on the first site. Solid-state retrieval keeps linked publications and reaction identities together and scores recall of reported formulas. The [results](result/selectivity/impurity_prediction/) include predictions and fold assignments.

The [HiTEA diagnostic](script/selectivity/enantioselectivity/hitea_diagnostic.py) predicts absolute ee within each screen by holding out one agent–solvent recipe at a time. The [results](result/selectivity/enantioselectivity/hitea_diagnostic.json) report the single unseen-agent case separately. The [source review](../dashboard/source-review-1.5.0.md) excludes the two OrgAIcat validation workbooks, and the [input review](../dashboard/review/task-specific-inputs.md#hitea-within-screen-regression-diagnostic) keeps HiTEA outside the primary leaderboard.

## Check the results

```sh
python baseline/script/common/verify_results.py
```

This takes a few seconds and needs only the Python standard library and the release files in `Data/releases/1.5.0`.

## Run the baselines again

```sh
python -m pip install -r baseline/script/common/requirements-cluster.txt
python -B baseline/script/common/run_suite.py .cache/baseline-run --jobs 4
```

Use a separate environment, because the package versions are pinned. Predictions and checkpoints go to the run folder, which is not committed. Atom mapping, classification, clustering, balancing and electron flow have their own guides in their task folders. The [script guide](script/README.md) lists which script scores which task.

## Update the leaderboards

After changing a `results.csv`:

```sh
python synrxn/access/leaderboard.py baselines
python synrxn/access/leaderboard.py build
```

The code for the EnzChemRED results is in `synrxn/benchmarks/enzchemred.py`.
