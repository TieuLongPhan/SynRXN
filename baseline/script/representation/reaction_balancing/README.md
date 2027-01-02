# S3 equation completion for tasks 90 to 92

Start with `results.json` in the run directory. Each entry has one primary score,
the percentage of distinct held-out incomplete equations completed exactly. Higher is better.
The released inputs and pinned file checksums are in `evaluate.TABLES`.

| Table | Missing participants | Source rows | Unique train inputs | Unique test inputs |
| --- | --- | ---: | ---: | ---: |
| 90 MBS | Both sides | 491 | 388 | 103 |
| 91 MNC | Non-carbon species | 33,147 | 26,610 | 6,531 |
| 92 MOS | One side | 12,781 | 10,296 | 2,485 |

All 46,419 release rows are read. Six repeated input rows in MNC explain the
difference between the source count and the 46,413 unique inputs. Every
source row must have a distinct ID, parse successfully and have a balanced
reference. Each distinct input keeps all its recorded answers in one group.

## What gets compared

- **SynRBL 1.0.6** receives only the canonical incomplete reaction. It runs
  the packaged rules, common substructure search and confidence estimator
  on up to 96 reactions at a time, with one worker and no result cache.
  Atom maps are already removed, so the package's additional removal is
  disabled. The default confidence cutoff is zero.
- **Unchanged input** returns that same reaction as supplied. This control
  measures the success rate without adding or replacing any participants.
- **Training edit** learns which molecules were inserted and removed on each
  side in the training set. It tries up to 50 common edits for the same
  element and charge difference, using the global list for unseen differences.
  It returns the first applicable edit that conserves elements and net charge.
  If none works, that case counts as a miss. This is the prior S3 pilot method.
- An extra diagnostic applies the single most frequent training edit to
  every input. It has no role in the primary comparison or the paired intervals.

For each table, RDKit removes atom maps and sorts the canonical components of
each side. Repeated molecules, stereochemistry, hydrogen counts and charges
matter. The split matches the pilot. It hashes the string `42:` plus Python's
representation of the two sorted tuples with SHA-256. A first byte below 51
selects the test group. Only training pairs contribute to either edit list.
SynRBL does no additional fitting. The split does not establish whether an
input appeared during prior development of the packaged software or rules.

The scorer accepts a prediction matching *any* recorded completion for the
same input. It also counts returned answers and independently checks element
counts, including added hydrogens, and net charge on each side. All three
percentages divide by the full number of held-out inputs. Empty and unsolved
answers score zero. A missing batch is retried in smaller batches. If the
package still omits a row altogether, verification fails.

For example, table 91 row `mnc_32` is missing a byproduct. SynRBL adds
`[H+].[Cl-]` while the reference uses `Cl`, the SMILES for neutral HCl.
Both conserve atoms and net charge. The two outputs differ in molecular
form, so the exact comparison scores a miss. The separate count
`hydrogen_halide_form_only` records such differences for HF, HCl, HBr and HI
without changing any scores.

## Reproduce

Run at the repository root with Python 3.12, all three 1.5.0 release files,
and a fresh writable output directory. Set `SYN_ROOT` if the release lives
under a different repository root. The original Mac run used two Python
processes with identical settings and reversed table order. The commands
below can also run one after the other.

```sh
code=baseline/script/representation/reaction_balancing
work=.cache/s3-93/balance3-reproduction
mkdir -p "$work"
python3.12 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install --no-cache-dir -r "$code/requirements.txt"
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" "$code/test_balance.py" -v
"$py" -u "$code/evaluate.py" "$work/first" 90 92 91
"$py" -u "$code/evaluate.py" "$work/repeat" 91 92 90
"$py" -u "$code/score.py" "$work"
```

The supplied SynRBL confidence estimator warns about older versions of
scikit-learn and XGBoost used when it was saved. The run uses the versions
required or supported by the package. Confidence calibration is outside
this comparison. Treat the results as S3 scores on selected incomplete
equations. The source paper's full-table figures used different inputs
and canonicalization.

## Inspect one prediction

In each of `first/` and `repeat/`, search `91.jsonl` for `mnc_32`.
Read `query` as the unchanged input control, `accepted` as the list of
valid references, and `raw` as the original SynRBL response. The ordered
`predictions` array contains SynRBL, the extra global edit and the
deficit-based training edit. Join its `key` to `id` in `91-scores.csv`.
Each row has separate exact, conservation and returned flags. The same
file pattern applies to 90 and 92.

The run directory also contains one changes CSV per table. Look for
`mos_441` and `mos_6451` in `92-changes.csv` from the original S3 run.
For `mos_441`, the second prediction added an extra ammonia molecule
on both sides. Cancelling it gives the same net equation, but the strict
score keeps every participant. For `mos_6451`, the first run left the
input unsolved and the second matched the reference. These changes
cancel out in the aggregate score of 2,317 exact matches out of 2,485.
SynRBL limits the time spent searching for matching substructures.
The logs cannot establish what caused these predictions to change. Both
launches are preserved, and the first launch remains the primary score.

The per-table JSON metadata stores source, fitting script, split and
prediction hashes. The scorer verifies those against the release and
rebuilds reference sets from all rows. It checks both launches separately
and stores hash comparisons as well as the number of changed exact-match
flags. Score intervals resample the same canonical inputs across the three
methods 2,000 times with the common S3 code in `baseline/script/common/paired.py`.
Intervals describe paired differences on this particular split.
