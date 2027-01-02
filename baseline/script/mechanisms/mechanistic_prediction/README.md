# Electron-flow comparison

The model sees the starting and final molecules with atom correspondences. It must predict which electrons move, in which order and between which atoms. SynKit checks whether the predicted moves can be replayed. Matching a recorded answer shows agreement with that annotation. Physical plausibility requires separate evidence.

## Reproduce

Run from the repository root in an isolated Python 3.12 environment with the [direct dependencies](requirements.txt). The data release and source registry must already be present. The mechanism comparison uses SynKit 1.7.0. The environment for the earlier S3 runs is different.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42
code=baseline/script/mechanisms/mechanistic_prediction/paths.py
output=.cache/my-s3/mech2
python3 -B "$code" primary "$output"
python3 -B "$code" repeat "$output"
python3 -B "$code" summarize "$output"
```

Each run uses a new directory and writes one line per held-out record, including the template source IDs, ordered arrows, replay verdicts and any failures. The summary checks the complete ID set, the expected fold of every row, the fold of each chosen template, validity flags and output hashes. The independent processes must use the same settings. The comparison reports any discrepancy. The raw ledgers stay local.

## Which records are used

| Table | Source rows | Evaluated | Connected groups | Eligibility |
|---|---:|---:|---:|---|
| 10 · SynEPD | 1,926 | 1,924 | 1,905 | 1,913 exact and 11 normalized replays. Exclude the two diagnostics. |
| 30 · M-CSA | 278 | 78 | 70 | Require exact replay, a rating of at least two and neither development flag. The 71 eligible entries form 70 groups when shared endpoint pairs are linked. |

A group contains entries linked by a source identifier or identical canonical endpoints after removing atom maps. The keys are shuffled with seed 42 and divided into five folds. Each fold is the test set once. The other folds supply training templates. The test endpoint pair is provided by the task. Hidden arrows from a test record never enter its ranking or atom assignment. The exact mapped strings are distinct across these 2,002 records, so each prediction has one recorded path to match. The exact and normalized groups describe the reference annotations.

The split tests new endpoints. Similar local changes can appear in more than one fold. SynEPD has 179 mechanism-center groups and 182 reaction-center groups that span folds. The event F1 below is a partial-credit diagnostic, distinct from the registry’s top-k event recovery.

## Three predictions for each input

1. The proposed method ranks training examples by overlap in changed bonds, charges and local atom environments. It gives changes four times the weight of context.
2. The control ranks training patterns by frequency in that fold. Patterns remove individual atom numbers and retain element and move constraints.
3. The alternative uses local reactant environments for retrieval. The ranking ignores the bond-change similarity.

For each method, take up to five distinct compatible templates. Compatibility means the input has enough atoms of every required element. A minimum-cost one-to-one assignment transfers the pattern to those atoms, favoring similar changes, charges and neighbors. All three methods share this conversion. The alternatives therefore compare which template to select.

## How the result is scored

Strict replay runs without repair. First-choice recovery credits a valid prediction only when the ordered trajectory matches. Move groups within each step are compared without relying on their input order. A direct match uses the given atom IDs with the same endpoints. When a symmetry could make two paths equivalent, SynKit checks for one consistent relabeling on both sides. Missing and invalid guesses score zero. The top-five measure accepts a match at any of the first five ranks. Event F1 gives partial credit for the overlap of typed moves, using atom IDs for a partial match and full credit for an equivalent trajectory. These annotations have no separate per-step stereo effects. The runner stops if the schema introduces them.

The uncertainty check resamples whole connected groups 2,000 times and compares the same groups for each method. The intervals describe variability among the available groups. They do not address missing mechanisms, missing chemical detail or unknown alternative pathways. Keep M-CSA in **Check first**.

In the SynEPD first-choice test the proposed method recovered 691 of 1,924 paths (35.91%). The control recovered 28 (1.46%) and the alternative recovered 342 (17.78%). Of the 1,233 primary misses, 1,165 failed strict replay, 67 were valid but different and one had no candidate. On M-CSA the counts were 9, 6 and 7 of 78. Both prediction ledgers matched exactly in fresh runs.
