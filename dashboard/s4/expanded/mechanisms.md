# Electron flow on unfamiliar reaction centers

Can the same method predict an ordered sequence of electron moves if training lacks a similar reaction center? We kept the S3 test records, fold assignments, three methods and scoring rules fixed. The proposed method recovered **503 of 1,924** SynEPD paths after excluding related training examples. It had recovered **691 of 1,924** in S3. These results compare predictions with recorded paths. Other chemically plausible answers may exist.

## Which records changed?

The primary model proposes electron moves from the atom-mapped starting and final molecules. It ranks previously observed patterns using the bonds and charges that change and the local surroundings. The control chooses a frequent compatible pattern. The alternative chooses a pattern using local surroundings alone. Each receives the same training pool.

Start with the first row. In S3, 547 test annotations had a linked center in that fold’s training pool. The model recovered 341 of them. After we removed related examples from training it recovered 159. Both columns score exactly the same test records.

| Training exposure in S3 | Test rows | S3 first-choice hits | After removing related centers | Net change |
|---|---:|---:|---:|---:|
| Related center available | 547 | 341 | 159 | −182 |
| No related center available | 1,377 | 350 | 344 | −6 |
| All eligible annotations | 1,924 | 691 | 503 | −188 |

Across the full set, 195 correct answers became misses and seven misses became correct answers. The net change was −9.77 percentage points. The pointwise 95% interval ran from −11.96 to −7.69 points. An independent repeat produced identical predictions for all three methods.

## Training and comparison rules

The release contains 1,926 records. The original two diagnostic references stay excluded. We used the same five folds as S3. Within each fold, all S3 training groups that connect to a test group through either recorded center identifier are removed. We follow transitive links across endpoint groups, reaction centers (`rc_group`) and mechanism centers (`mc_group`). Those identifiers are used exclusively for defining groups and measuring overlap. Template counts are recomputed on the retained training rows.

The additional size check was chosen after seeing the first result. For each fold, we drew three separate training sets without replacement, matching the exact number of retained endpoint groups of every size. Seeds 17, 29 and 43 select the groups. The test rows remain fixed. The random selection allows shared centers. The training ID hashes in the report describe the reconstructed allocation. Every saved template source ID is checked against its permitted allocation.

We average the three size-matched scores at the record level. We then resample all 1,506 connected groups with replacement 2,000 times, keeping each group together across methods and settings. The intervals describe variation over these test groups conditional on the fitted predictions and three sampled subsets. They do not describe variation over all possible training samples. These comparisons are exploratory and cannot isolate a causal effect of exposure.

## How much does the smaller training set explain?

The model recovered **33.63%** of the paths on average when we removed training groups at random. Removing related groups brought recovery down to **26.14%** with the same quantity of training data. The gap was **7.48 percentage points**. The 95% interval for the drop was 5.42 to 9.62 points. All differences use unrounded scores.

| Training examples kept | Correct first guesses out of 1,924 | Recovery |
|---|---:|---:|
| Original S3 training set | 691 | 35.91% |
| Random subset, seed 17 | 645 | 33.52% |
| Random subset, seed 29 | 641 | 33.32% |
| Random subset, seed 43 | 655 | 34.04% |
| Only groups unrelated to the test centers | 503 | 26.14% |

Random removal cost 2.29 percentage points on average relative to S3. Each random subset still had related training examples for 510 to 519 test records. The larger loss after excluding those links suggests that familiarity with the reaction center matters for this method.

## Can a replay check select a better guess?

For each method, we examined the saved guesses in the order offered, up to five per input. We selected the first path accepted by strict chemical replay. A missing or invalid path scores zero. The replay policy is taken from the recorded reference metadata. This is a retrospective check. It would require access to the same policy on new data.

| Table | Eligible | First guess correct | First replayable path correct | Any match among five |
|---|---:|---:|---:|---:|
| SynEPD | 1,924 | 691 | 832 | 856 |
| M-CSA | 78 | 9 | 9 | 9 |

The proposed method gained 141 correct SynEPD answers, or 7.33 points, with a 95% interval of 6.19 to 8.53. The last column uses the known answer to detect any match and serves as an upper bound. M-CSA remains **Check first**. Its 78 proposals are the eligible subset of 278. There is no comparable pair of center identifiers for that table. Its study covers replay selection only.

## Reproduction

Use the repository root and Python 3.12 with the [S4 mechanism dependencies](requirements-centers.txt), the SynRXN 1.5.0 release, and both S3 prediction files for each table. The reference runs used SynKit 1.7.0, RDKit 2026.9.3, NumPy 2.5.5, PyArrow 26.0.1 and SciPy 1.18.1. Use a new private output folder.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42
code=dashboard/s4/expanded
out=.cache/my-s4/centers
python3 -B "$code/centers.py" "$out/first"
python3 -B "$code/centers.py" "$out/repeat"
for seed in 17 29 43
do
  python3 -B "$code/centers.py" "$out/random-$seed" --random "$seed"
done
python3 -B "$code/mechanisms.py" --s3 .cache/s3-93/mech2 --centers "$out"
```

The last command verifies the public summary. Add `--write` to replace it after a new run. The [detailed results](mechanisms.json) include every fold count, all three methods, scores under each rule, repeated output hashes, and results for the two exposure groups.
