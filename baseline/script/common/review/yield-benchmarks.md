# Yield and conversion baselines

These four regression benchmarks cover the seven yield and conversion assignments without a matching published result. Minot pre-AL and AL1–AL3 contribute to one benchmark, bringing the full evaluation plan to 128 entries across 131 source assignments. Each benchmark predicts one numeric response per experiment.

| Benchmark | Source tables and eligible rows | Target | Evaluation split |
|---|---|---|---|
| BH-HTE-OOD | 13 · 27,438 | Recorded yield or assay response, expressed as a fraction of the source percentage | Seed-42 split of complete transformations within each of the eight source cohorts. Fit and score each cohort separately because measurement protocols differ. |
| USPTO patent yield | 15 · 526,449 | Curated patent-reported yield fraction | Release train, validation, and test membership. Identical reactant–product groups stay together. |
| Minot borylation | 53–56 · 5,968 | LC–MS monoborylation conversion fraction | Primary random split grouped by starting material within each campaign. A chronological AL3 holdout is available as a separate transfer experiment. |
| Cernak C–N | 58 · 50,668 | Calibrated UPLC assay yield fraction of the specified desired product | Release test substrate pairs. The smaller of the two release training panels supplies validation, and the other panel supplies training. |

| Benchmark | Train | Validation | Test |
|---|---:|---:|---:|
| BH-HTE-OOD | 21,275 | 3,710 | 2,453 |
| USPTO patent yield | 473,945 | 26,101 | 26,403 |
| Minot borylation | 4,880 | 514 | 574 |
| Cernak C–N | 27,648 | 3,064 | 19,956 |

USPTO excludes 19 experiments with structures the standard parser could not read. Cernak excludes 20 assay values above 100% from this bounded-yield evaluation. The flagged values remain in the release and are listed with their record IDs in the exclusion CSV. Minot excludes 873 mixed-method literature rows and 24 screening wells with catalyst parsing failures. The [Minot evaluation guide](minot-benchmark.md) records those decisions and the four input fields.

## Features and model

- **BH-HTE-OOD, USPTO and Cernak** use the SynRFP regression preset. It combines 1,024 signed-change bits and 1,024 pooled-context bits with WL radius 2, parity folding, and fingerprint seed 1. Read the reactant, agent and product roles separately and add agent tokens to both sides. Reading the roles separately preserves dative-bond SMILES in BH and Cernak. For Cernak, use the specified desired product in the product role.
- **Minot** uses four pooled 512-bit WL blocks for the reactant, reagent, catalyst system, and solvent. The prepared Parquet stores the concatenated 2,048 bits. Each block comes from the measured experiment's recorded ingredients.
- Use a **2,048 → 512 → 1 MLP** for each fit. Standardize the target using training statistics. Use one ReLU hidden layer, Adam at 0.001, weight decay 0.0001, batch size 256, and seed 42. Train with MSE for up to 200 epochs, using 15 epochs of patience against validation loss. Return final predictions to the original fraction scale. Physical settings and experimental identifiers stay outside this structure-only baseline.

## Evaluation

Use the held-out test partition for **MAE in percentage points**, RMSE, and coverage. Compare each fit with the **training-median predictor** using the same test IDs. For BH, report results by source cohort. For Minot, also report substrate-macro MAE. The archived BH and USPTO SynRFP results used different cohorts and splits, so benchmark results for these release tables require fresh fits.

## Files and scoring

The prepared Parquet files and exclusion lists are under `.cache/synrxn/benchmark-types/yield-synrfp/`. To rebuild from the repository root, use PyArrow, pandas, and RDKit.

```sh
PYTHONPATH=. python3 -B baseline/script/common/review/yield_benchmarks.py prepare bh
PYTHONPATH=. python3 -B baseline/script/common/review/yield_benchmarks.py prepare uspto
PYTHONPATH=. python3 -B baseline/script/common/review/yield_benchmarks.py prepare cernak
```

For these three files, use `fingerprint(reactants, agents, product)` in [yield_benchmarks.py](yield_benchmarks.py) with SynRFP and SynKit installed. The function accepts the three literal SMILES fields and returns the 2,048 bits. For Minot, load the packed bits as described in its evaluation guide.

Supply a CSV with `record_id,prediction` and one conversion or yield fraction per test well. For example, score BH from the repository root as follows.

```sh
PYTHONPATH=. python3 -B baseline/script/common/review/yield_benchmarks.py score \
  .cache/synrxn/benchmark-types/yield-synrfp/bh-yield-clean.parquet predictions.csv
```

Use the same scorer for USPTO and Cernak. The [Minot scorer](minot-benchmark.md#prepare-and-score) also supports its chronological holdout.
