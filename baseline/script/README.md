# SynRXN S3 baseline comparison

Scripts and detailed notes for the 93 evaluations and 114 scores in [../result](../result/). Here S3 means this baseline comparison. S4 means the separate follow-up studies, which are not in this folder.

Each `records.json` in the result folder holds the full records of that task. For a fresh checkout, start with [rebuilding the three corrected tables](#rebuild-the-inputs-for-seven-evaluations). You can [rerun the seven affected evaluations](#rerun-only-the-seven-affected-evaluations) separately.

## Where the code is

`common/` holds what every task uses: training and scoring helpers, the bootstrap intervals, the checks and the launcher `run_suite.py`. Each other folder is `family/task` and holds the scripts that produce that task's scores. A script that serves several tasks sits with its main task.

| Task | Scripts |
|---|---|
| `conditions/condition_recovery` | `retrieval.py`, `text_retrieval.py`, `nearest.cpp` |
| `conditions/condition_ranking` | `screens.py`, which also scores `outcomes/reaction_success` and `design/new_reactivity_discovery` |
| `conditions/sequential_optimization` | `policies.py`, which also scores `selectivity/product_distribution` |
| `outcomes/yield_conversion` | `encode.py`, `responses.py`, `compare_yield.py`, `provisional.py` (HiTEA, and `design/reaction_component_design`) |
| `physics/activation_barrier` | `physics.py`, which also scores `reaction_energetics` and `reaction_rates` |
| `mechanisms/ts_geometry` | `numeric.py`, `geometry_sensitivity.py`. `numeric.py` also scores `biocatalysis/enzyme_kinetic_parameters` |
| `selectivity/enantioselectivity` | `selectivity.py` |
| `selectivity/regioselectivity` | `sites.py` |
| `transformations/forward_prediction` | `templates.py`, `synthesis_source.py`, `search.cpp`, which also score `retrosynthesis` |
| `transformations/reaction_center` | `center_pairs.py` |
| `representation/atom_mapping` | its own guide and run script |
| `representation/reaction_classification` | its own guide and run script, shared with `reaction_clustering` |
| `representation/reaction_balancing` | its own guide |
| `mechanisms/mechanistic_prediction` | its own guide |

The results are in [../result](../result/), in the same `family/task` folders.

## Current scope

All **93 evaluations** have a comparison between three methods and an independent repeat. The original 63 were verified from their archived run files. The 30 additions ran locally after the account reached its cluster job limit. Results below include the corrected atom-mapping checks. No source tables or task-selection decisions were changed in this benchmark pass.

| Status | Evaluations | Scores | Ahead / behind / mixed or tied vs control | Ahead / behind / mixed or tied vs alternative |
|---|---:|---:|---:|---:|
| Main comparisons | 71 | 91 | 62 / 8 / 1 | 55 / 14 / 2 |
| Limited | 6 | 6 | 5 / 1 / 0 | 5 / 1 / 0 |
| Check first | 16 | 17 | 15 / 1 / 0 | 13 / 2 / 1 |

“Ahead” means the primary method scored better on every reported endpoint for that evaluation. All 30 additions beat their controls. The alternative beat SynRBL on table 91. That table has 3,218 misses that differ only in how a hydrogen halide is written. The exact completion score remains 48.51%, even though every SynRBL answer conserves elements and charge.

Across all 114 endpoints, 65 repeated all three numerical scores exactly. The remaining 49 retained the same ordering against both comparators. Only 54 had identical recorded outputs. On table 92 two prediction changes offset one another. On the separate sensitivity check with seeds 17, 29 and 43, two of 73 endpoints changed ordering against the control and nine changed ordering against the alternative. Among the 38 new endpoints all scores repeated exactly. The first ECReact clustering level reversed against its alternative at seeds 29 and 43.

The main comparisons exclude the six limited cases. These cover missing patent identifiers on table 8, atom order in geometry on 32 and 33, incomplete publication identities on 63 and 64, and reference selection involving mapper results on 71. The 16 “Check first” entries also remain outside the main comparisons. A score alone cannot resolve their source or design limitations.

The task decisions cover 125 evaluations on 91 tables. It keeps 93 evaluations and removes 32. The seven evaluations on tables 6, 11, 19, 20, 22, 87 and 89 are excluded from both S3 and S4. The 93 span 62 tables, 24 task types and nine families. Each evaluation is one task on its assigned data. Several evaluations use multiple scores, for example three levels of enzyme classification. The complete scope contains 114 separate scores. The [task proposal](common/review/tasks.html) lists 74 proposals, three external panels and 16 entries requiring further checks.

Use the `stage` column of the CSV to choose rows. Use **Compared** for the primary analysis. **Limited** identifies a specific constraint on interpretation. **Check first** results are diagnostics. **Pending** means a full comparison and repeat have yet to pass the checks. The [scored CSV](../result/) has one row per completed score and includes the model, control, alternative, task-specific rule, denominator, comparisons, 95% intervals, repeat and available seed results. The [source manifest](../result/shared/sources.json) lists file digests and use terms for all 62 tables. The nine workbook entries on shared records include one involving table 21, which lies outside this selection.

Each source row must be accounted for. Only held-out examples, eligible references or task-specific pools enter the reported score. The same scored inputs are used for the three methods. A failed prediction stays in the denominator. Some mapping tables have reference-quality exclusions. The mapping panels report the task plan’s agreement among valid predictions and coverage separately from agreement on a common denominator. No universal mapping control was specified. We added the simple element-order rule as a diagnostic.

| Added evaluations | Baseline in the plan | Control | Alternative | Main score |
|---|---|---|---|---|
| [9 atom mapping](representation/atom_mapping/README.md) | RXNMapper | First unused atom with the same element and isotope | Assignment using neighboring atoms | Symmetry-aware heavy-atom agreement and coverage |
| [8 classification](representation/reaction_classification/README.md) | SynRFP and a neural classifier | Most common training class | Nearest class centroid | Macro F1 at each label level |
| [8 clustering](representation/reaction_classification/README.md) | SynRFP and k-means | Randomized group assignments at the same cluster count | K-means on projected character features | Adjusted Rand index at each label level |
| [3 balancing](representation/reaction_balancing/README.md) | SynRBL | Return the incomplete input | Learn edits by element and charge deficit | Exact completion, plus a separate conservation check |
| [2 electron flow](mechanisms/mechanistic_prediction/README.md) | Mapped template transfer and strict replay | Frequent applicable template | Retrieve by local environment | Top-1 path recovery |

For example, table 1 has 3,138 BRENDA-derived inputs. SynKit generated the reference maps. The pilot compared 3,133 inputs. Checking the full atom and bond correspondence recovered five additional references where equivalent rings print differently. RXNMapper matched 1,665 of 3,078 valid outputs (54.09%). Across all 3,138 comparable inputs, it matched 53.06%. The second percentage includes the 60 inputs above the model length limit. A match measures agreement with SynKit.

The [study protocol](../../Data/metadata/reconstruction/study_protocol.json) calls for validation-only selection, comparisons on common test data and task-specific metrics. The paired intervals use resampling of groups, keeping related observations together. They describe variation in the observed data. No hypothesis tests, rankings across unrelated metrics or claims of family-wide significance are made. Where the per-table plan specifies a different baseline from the family example, the table takes precedence. For example, the aldol panels use ExtraTrees as primary and the neural model as the alternative.

An [overlap audit](../result/shared/overlap.json) found 1,387 distinct EnzymeMap inputs also present in BRENDA, EHreact or ECReact. The overlap affects 1,404 of the 47,974 EnzymeMap rows. Matching strings do not establish identical assays. Do not treat these as independent studies.

## Verify or regenerate the results

From the project root, this command checks the saved scores, the result tables and the leaderboard. It needs only the standard library.

```sh
python3 -B baseline/script/common/verify_results.py
```

For a fresh run follow the four guides in the table above. Each uses a separate working directory under the same parent, for example `.cache/my-s3/{mapping9,class16,balance3,mech2}`. Python and package versions differ across methods. The guides describe which input IDs, outputs and training settings to verify. Raw predictions stay in the private run directories. Each group scorer writes its own `results.json`. To rebuild the result files after verifying the original S3 runs, use the following commands.

```sh
python3 -B baseline/script/common/extend.py --runs .cache/my-s3 --export
python3 -B baseline/script/common/extend.py --runs .cache/my-s3
```

During a new run, `--partial --export --watch` refreshes the result files when a group publishes a result. It refuses to remove completed evaluations and stops after the complete inventory passes. The default check rejects any pending entry. Scope changes or additions do not change the historical pilot. The public snapshots contain summary scores and file fingerprints. Recalculating predictions requires the data, dependencies and [rebuilt inputs](#rebuild-the-inputs-for-seven-evaluations) described below.

---

## Original 63 evaluations

The remainder of this guide describes the first batch, including its original qualification counts, limitations, archived files and exact reproduction commands.

The green selection covers 19 task types in 8 of the project's 12 families. One evaluation is a specific task on its assigned data. Some tables support several tasks. One evaluation can yield several scores. The source and scope decisions stay fixed. The [task plan](common/review/tasks.html) lists 49 proposed evaluations and 3 external panels among the 63 green entries. All 52 now have a control, the requested method and a second method. The [study protocol](../../Data/metadata/reconstruction/study_protocol.json) asks for results per task, measured in the task's own units. No score is averaged across unrelated tasks.

The 52 break down into 43 pilots with different features, methods or selection rules, 2 related approaches and 7 in the same model family. This is a method comparison. It does not tell us which model wins. In the 47 comparisons without a separate evidence limit, 38 primary methods beat their control on all reported endpoints, 8 trailed and one had mixed results. Table 13 yield improved on six of its eight source cohorts.

Five results have specific limits. Table 8 lacks patent identifiers for enforcing independent patents. Tables 32 and 33 use proper rotations and ordered atoms. Without approved equivalent-atom permutations their geometry errors are upper bounds. Tables 63 and 64 lack publication identifiers for ruling out shared publications. Their canonical substrate pairs were excluded from training and validation.

The other 11 green entries carry the author's **Check first** status. All have new diagnostics. They cover table 9, both table 14 tasks, table 25, both table 60 tasks, both table 94 tasks and all three table 95 tasks. Diagnostic scores stay outside the 47 comparisons. The five limited evaluations also stay separate.

The original batch contributed 47 of the 71 main comparisons. It also contributed five limited evaluations and 11 diagnostics. The 63 evaluations describe this green selection only. The [input preparation steps](#rebuild-the-inputs-for-seven-evaluations) rebuild the corrections used for tables 14, 94 and 95.

[Full result table](../result/) has one row for each of 76 distinct scores. Filter by `stage` before counting wins. [Source records](../result/shared/sources.json) list file digests, source attribution, recorded terms and the seven relevant shared-record entries from the project workbook. Table 61 supplies the training data for three external evaluations. Tables 29 and 53–56 share measurements, and table 58 overlaps the training data on 9. Separate models were fit for the tasks. Counts of tasks do not measure the number of independent studies.

| Family | Green evaluations | Compared | Limited | Check first | Scores within Compared |
|---|---:|---:|---:|---:|---:|
| Biocatalysis | 2 | 2 | 0 | 0 | 2 |
| Conditions | 18 | 14 | 1 | 3 | 14 |
| Design | 2 | 1 | 0 | 1 | 1 |
| Mechanisms | 2 | 0 | 2 | 0 | 0 |
| Outcomes | 11 | 10 | 0 | 1 | 17 |
| Physics | 14 | 14 | 0 | 0 | 17 |
| Selectivity | 9 | 6 | 2 | 1 | 8 |
| Transformations | 5 | 0 | 0 | 5 | 0 |
| **Total** | **63** | **47** | **5** | **11** | **59** |

## What a score can support

Within the 47 compared tasks there are 59 separate scores. Of these, 34 have an interval entirely favoring the primary method over the simple control. Thirteen intervals include zero and 12 were withheld. None is wholly on the control side. The comparison with a second method is a separate question. Check both columns of gains before attributing a benefit to a particular model. A positive gain favors the primary model even for errors, where lower scores are better.

For table 15, the neural network's mean absolute error was 18.5285 percentage points across 26,403 reactions. The training median gave 21.2895. The difference was 2.7610 points in favor of the network. The middle 95% of paired group resamples ran from 2.6102 to 2.9114 points. On Minot the model's 7.5162 points were worse than the training median's 5.5087. Those 574 wells cover only nine held-out substrates. Cernak's 19,956 wells cover just two held-out substrate pairs. Neither result has a group interval.

`publication.py` re-scores each endpoint using its released measurements, recorded selections, references, predictions or per-query hits. The `evidence` column identifies which was available. Scores from saved hit flags do not independently reconstruct the candidates. `paired.py` draws whole groups with replacement, evaluates every method on the same draw and takes the 2.5th and 97.5th percentiles of their differences. The random seed is derived from the task and endpoint. F1 pools counts within a draw. Average precision preserves ties. For multiple cohorts the score preserves the specified weights. Trials starting from different initial wells are averaged within their experiment, never counted as new experiments.

We use 2,000 draws and withhold an interval below ten groups or if any required cohort has fewer than 95% valid draws. The ten-group cutoff is a reporting choice. Test groups describe the variation we can measure. They cannot rule out unknown common patents or publications. The intervals condition on the fitted models. They do not capture every source of uncertainty. These checks were added after the pilot. The comparisons are descriptive, with no claim of advance registration, adjusted significance or a single best method across tasks.

## What the fresh repeat reproduced

A clean Linux run (Slurm job 7858) finished in 45 minutes 49 seconds with no failed steps. It covered the original 58 evaluations. Fresh local runs repeated the five synthesis diagnostics. The two final OpenExp runs used the corrected text exclusion described below and supersede the Linux result on that task.

| Group | Separate scores | All three scores exactly equal | All saved comparison outputs equal | Changed ordering vs either comparator |
|---|---:|---:|---:|---:|
| Compared | 59 | 17 | 9 | 0 |
| Limited | 5 | 3 | 1 | 0 |
| Check first | 12 | 7 | 7 | 0 |
| **Total** | **76** | **27** | **17** | **0** |

“Exactly equal” compares the stored numbers before rounding. Output equality compares prediction files, candidate lists or saved selection histories. An aggregate can match despite different predictions. Both original and repeat scores remain available. In particular, the provisional HiTEA UV area error changed from 20.0885 to 21.9097, still worse than its 14.1352 median control. Different environments and numerical libraries can change the fits. These results establish agreement in ordering on this repeat. They do not establish byte-identical training across machines.

For 67 scores we matched test IDs directly. HiTEA ranking reuses the matched assay IDs and has the same panel count. Six selection scores use the same panel keys and candidate counts, one uses the same held-out ramps, and one uses the same campaign size. We also re-scored the selection histories from the measured data. A campaign size alone cannot prove identical membership. The original pilot lacks comparable per-record evidence, so this repeat concerns the current S3 models.

### Source checks that affect interpretation

- **Table 8.** The pinned OpenExp archive contains 274,439 records. The source and action texts match the release for every row. There is no patent ID field. After lowercasing and normalizing whitespace, 61 test procedures also occurred in the original training data. We removed 132 training records that matched either validation or test procedures. The revised gallery contains 219,526 training rows and the same 27,118 test records. No retrieved training text repeats its test procedure. The primary normalized edit distance moved from 0.78283 to 0.78395. The corrected control scored 0.90711 and character retrieval scored 0.80141. Lower is better. Both corrected runs agreed exactly.
- **Tables 63–65.** No external substrate pair overlaps training or validation. The first two panels contain 24 and 17 records but only one and four different substrate pairs. All 41 records lack publication IDs. Table 65 supplies publication IDs on all 81 records. None matches a retained development publication.
- **Table 25.** No complete reactant, product or reagent component matched the recorded catalyst on the 49,876 rows checked. The result concerns recorded choices only. Unmeasured alternatives have unknown performance.
- **Tables 32 and 33.** Estimated permutations changed the midpoint error on 30 of 1,968 and 7 of 287 held-out structures. Mean errors moved from 0.40409 to 0.40269 Å and from 0.43734 to 0.43315 Å. The ordering stayed the same. We retain the source-order limitation.

## Do the results depend on the training seed?

For 23 scores with existing multi-seed fits, the records keep each original seed. We ran 26 more scores with seeds 17, 29 and 43. These cover 16 evaluations on yield, condition ranking, site selection and product distribution. A deterministic comparator keeps the same value for each seed. Extra runs on macOS also differ from some original runs in platform or CPU thread count. Differences relative to the original cannot always be attributed solely to the training seed.

For 47 of the 49 scores, each seed placed the primary method on the same side of the control as the original result. Two condition-ranking results changed. Regret measures the response lost by choosing the predicted best condition instead of the best measured condition in the same panel. Lower is better.

| Table | Original | Random control | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|---:|
| 55 · Minot | 28.60 | 38.08 | 33.10 | 38.60 | 29.10 |
| 58 · Cernak | 86.06 | 85.84 | 84.36 | 78.34 | 78.42 |

On table 55 the choice of training seed changed the ordering. On table 58 all three additional fits outperformed the control, while the original fit trailed it. Only four panels contribute to that score. We retained the original values and report these differences separately.

## How to read the numbers

Use the table-specific baseline as the primary method where the family guide offers another option. For example, tables 61–65 use chirality-aware neighborhood features with ExtraTrees, a collection of randomized decision trees. The alternative is an MLP, a neural network with one hidden layer. Both use the same filtered training data. For tables 53–56 sequential selection the greedy policy is primary. It chooses the highest predicted response, while the alternative also rewards uncertainty.

The pilot column is a historical record from the 63 Keep rows in the previous results CSV, frozen in `pilot.json`. Repeated records, validation groups, available features or controls can differ between stages. The four yield tasks use the pilot's split recipes and counts. The old files did not supply prediction-level IDs for proving every historical comparison. Compare scores within S3 first.

| Table | Pilot MAE | Proposed MLP | Linear ridge | Training median | Eligible test rows |
|---|---:|---:|---:|---:|---:|
| 13 · BH, equal weight per cohort | 14.8653 | 14.0673 | 14.8820 | 19.8262 | 2,453 |
| 15 · USPTO | 19.9346 | 18.5285 | 19.6403 | 21.2895 | 26,403 |
| 53–56 · Minot | 19.0714 | 7.5162 | 15.8721 | 5.5087 | 574 |
| 58 · Cernak | 3.8342 | 4.1881 | 4.4862 | 3.4790 | 19,956 |

MAE is the mean absolute error in percentage points. Lower is better. Use the expanded rows to inspect cohort errors, per-pair results, excluded rows, checkpoint choices and the score for each seed where applicable. All four yield comparisons passed the original scorers and an independent check of every test ID, MAE and root mean squared error. Minot excludes 873 literature entries and 24 unencodable wells. USPTO excludes 19 parser failures and Cernak excludes 20 measurements above 100%.

## Implementation choices

- `encode.py`, `responses.py` and `compare_yield.py` use the original [yield](common/review/yield-benchmarks.md) and [Minot](common/review/minot-benchmark.md) preparation and scoring functions. WL fingerprints record patterns of neighboring atoms. All four benchmarks use 2,048 bits, a 512-unit hidden layer, seed 42, training-only target scaling, Adam, a batch size of 256 and a maximum of 200 epochs. The checkpoint with the lowest validation loss wins, with patience 15. Scores use unrounded predictions. The linear comparator uses the same features and test records.
- `physics.py` keeps reversal pairs together. It retains supplied splits where present and purges overlaps from lower-priority splits. Test records have first priority. Other tables use a deterministic group hash with about 70% train, 10% validation and 20% test. It separates the three energy quantities on 35 and the two molecularities on 83. On 85 a stereo descriptor unused by WL was disabled so all 31,923 rows could be encoded. On 84 the input is the substrate and enzyme identity, and the primary model is ridge. The target is absorbance.
- `selectivity.py` removes shared substrate pairs, including validation pairs, and known external publication IDs before fitting. Table 61 supplies the same frozen fits to 63–65. Table 62 is trained independently. Physics and selectivity summaries average errors for seeds 17, 29 and 43. Seeds are never chosen by test error.
- `numeric.py` compares geometric midpoint, fitted interpolation and reactant coordinates. Its kinetic models use three-residue sequence fragments and substrate fingerprints. Choose the ridge penalty from four candidates by validation error. `sites.py` handles full site sets on 12 and alternative product identities on 57.
- `screens.py` uses grouped predictions, native hit labels and the training hit fraction for each fold. Minot and Cernak ranking reserve a second fold for validation. Each informative panel contributes equally after averaging repeated settings. Table 13 omits ambiguous recipe triples. Table 29 starts from pre-AL, selects 50 wells per round and reveals outcomes only after each choice. `policies.py` compares paired acquisition histories with seeds 42–61. The first two wells of five, first five points of 25, or first ramp of five are shared by each policy and its random control. Table 60 uses whole experiment numbers and the reviewed solvent correction on 31 rows.
- `retrieval.py` and `nearest.cpp` search the training set using exact binary Tanimoto similarity, the fraction of shared fingerprint bits among all present bits. `text_retrieval.py` compares character overlap on a prefix and suffix shortlist. Every eligible labeled test record counts separately. Table 9 masks the internal standard. For 8 the output is an action sequence and lower edit distance is better.
- `provisional.py` masks catalyst information on 25. Table 14 uses only the verified repair artifact, holds connected screens together and omits missing wavelengths or endpoints, missing catalyst loadings and 42 unencodable rows. The recorded response is UV area. No response values or release files were rewritten.

- `synthesis_source.py` checks every repaired record against the pinned release. For 95 it also verifies reference pairs against changes in mapped bonds. `templates.py` preserves test rows and removes development rows with unresolved patent links, shared patents or identical inputs in the direction being predicted. Rules are extracted only from training rows for that direction. The model looks up 32 neighboring training inputs, tries applicable templates and limits each to 64 outcomes. It takes the first valid template and breaks within-template ties by canonical string. Empty results count as misses. For 95, 1,192 examples in the union of training rows exceeded 36 disappearing atoms and remain indexed without an extracted rule. The test denominator is unchanged.
- The forward task compares against the nearest example and a template frequency rule. The reverse task compares against a uniform choice among applicable rules and direct precursor transfer. An exact answer must match one recorded canonical set, preserving repeated components. Table 94 ignores stereochemistry. Table 95 retains stereochemistry. The reverse metric requires the full recorded precursor set, including spectators. It does not test whether another route would work.
- `center_pairs.py` scores every unordered reactant atom pair, including pairs without a bond. Maps identify labels only. It compares a decision tree, an empirical frequency model and the empty set. Each trained method selects its threshold on validation F1. All 479,035 corrected center records agree with the mapped bond changes. For 23,833 of 40,000 test records on table 95 there is no unique patent match, so cross-patent independence remains unverified.
- `geometry_sensitivity.py` checks every held-out structure using alternative atom assignments. A candidate permutation preserves elements and estimated adjacency at both endpoints, using 1.15 and 1.30 times the sum of covalent radii as cutoffs. The check includes proper rotations, disallows reflections and uses the same fitted interpolation weight. No case hit the 65,536 permutation limit. Estimated adjacency cannot establish chemical equivalence. The ordered score remains the reported upper bound.

## Reproduction

The source checkout used for this run was SynRXN `7fdc79e60860ddac208ef64c73f0cee90547ab8d`. Release files are checked against the repository registry. The original Minot guide names SynRFP `a37c2e19bc26228f2808d2c6a0e50bb3738c2fa4`. The remote rejected that revision. This run pins the author's public regression-preset implementation `2c0d45154db390e9a68e3992c22f4c50948070d4`. Equivalence to the unavailable historical revision is unverified.

[Cluster dependencies](common/requirements-cluster.txt) describe the Linux CPU environment with Python 3.11.16. [Local dependencies](common/requirements-local.txt) describe Python 3.12.16 on macOS arm64. Both files pin the direct packages. Transitive packages and operating system libraries can differ. Use a C++17 compiler with standard threads. The launcher uses `c++` by default. Set `CXX` to override it. The extended synthesis tests also need RDChiral 1.1.0. Use an isolated environment and run from the checkout root.

### Inspect the distributed results

```sh
python3 -B baseline/script/common/check.py --paper
```

This checks the saved scores, repeat results, aggregate evidence and CSV. Aggregate checks alone cannot verify hidden raw predictions.

### Repeat the main evaluations

```sh
python -m pip install -r baseline/script/common/requirements-cluster.txt
python -B baseline/script/common/run_suite.py .cache/s3-new --jobs 4
python -B baseline/script/common/check.py --runs .cache/s3-new --complete
```

Use a fresh directory on every run. The default run attempts 56 evaluations. Its completeness check requires the 52 proposed and external evaluations, including the five limited evaluations. To require all 63, use the prepared inputs and publication check below. The launcher writes attempts, errors, predictions, validation histories and checkpoints to the work directory. It checks the 10 GB reserve before each subprocess, continues after individual model failures, and returns a failing exit code for any unsuccessful step. `cluster.sh` is a Slurm wrapper. Set `SYN_ROOT` and `PY` to the checkout and interpreter and create the logs folder before submitting a job.

### Rebuild the inputs for seven evaluations

The benchmark used reviewed versions of tables 14, 94 and 95. To reconstruct them on a fresh checkout, run the following commands at the repository root with Python 3.11 or 3.12. This preparation uses only the standard library. It leaves the 1.5.0 release untouched.

```sh
python3 -B baseline/script/common/prepare_repairs.py .cache/s3-inputs --fetch
python3 -B baseline/script/common/prepare_repairs.py .cache/s3-inputs --check
```

The first command downloads three original files into `.cache/sources`, verifies their SHA-256 checksums, and reads all 568,597 rows from the three release tables. It only publishes the prepared directory after all checks pass. The second command checks an existing directory offline. Both should finish with `PASS · 568,597 rows and patent groups`. A changed or incomplete file stops preparation. If a source is unavailable on the cluster, place the three files below in a directory you can read and replace `--fetch` with `--sources /path/to/originals`. The code checks the same file versions in both modes.

| Table and original file | How the input is reconstructed | Evaluations |
| --- | --- | --- |
| 14 · [8_SEPT_APPROVED_full_dataset.csv](https://raw.githubusercontent.com/emmaking-smith/HiTEA/ccc8cce274e70429498be829dd3bc57754f62265/data/8_SEPT_APPROVED_full_dataset.csv) | Match 39,546 source reaction IDs in release order. Restore four catalyst fields and the recorded amounts. Preserve sample IDs, reaction structures and measured responses. | UV area prediction and condition ranking |
| 94 · [gln-uspto50k.zip](https://ndownloader.figshare.com/files/45206101) | Align 50,016 records by split, row ID and patent. Restore the original mapping for 10,309 records where stereochemistry changed. | Forward prediction and retrosynthesis |
| 95 · [jin2017-uspto.zip](https://raw.githubusercontent.com/wengong-jin/nips17-rexgen/fb7dea369b0721b88cd0133a7d66348d244f65d3/USPTO/data.zip) | Align 479,035 records by ID, split and original reaction center. Restore source atom numbers, apply 37 reviewed edits and update 25 center labels. | Forward prediction, retrosynthesis and reaction center prediction |

The [correction files](common/repairs/) include row positions, compact edits and anonymous patent group numbers. The original datasets and generated CSV files stay in the local work directory. The checks compare decompressed contents with the original benchmark inputs, allowing the timestamp in a gzip header to change.

Table 95 uses [frozen patent groups](common/repairs/mit_groups.jsonl.gz) to prevent training and test examples from sharing a candidate patent. Each line corresponds to one release row and lists its possible patent groups. The same number denotes the same patent throughout. The 858,612 links cover 100,645 groups. Empty and ambiguous groups are preserved. A match is evidence of possible overlap and does not establish a unique patent of origin. The [group exporter](common/repairs/patents.py) assigns numbers in order of first appearance after combining strict matches from the two reviewed Lowe crosswalks. Those historical match reports are needed only to regenerate the group list from scratch. The included list is sufficient to reproduce the benchmark splits.

### Rerun only the seven affected evaluations

Use the model environment described above with RDChiral 1.1.0 installed, a C++17 compiler and a new run directory. Use the [local dependency list](common/requirements-local.txt) on macOS or install [the cluster dependencies](common/requirements-cluster.txt) and RDChiral on Linux.

```sh
python -B baseline/script/common/run_suite.py .cache/s3-seven --jobs 4 \
  --prepared .cache/s3-inputs --only-repaired
```

This trains and scores all seven evaluations, checks their test populations and prints the three new and archived scores for each task. It checks every saved split fingerprint available in the original report, the number of scored items and the number of evaluation groups. For HiTEA ranking the code reconstructs the panels from the same held-out prediction IDs and recorded settings. A changed population stops the run. The final count shows how many of the 21 numerical comparisons agree within relative tolerance `1e-7` or absolute tolerance `1e-8`. Inspect any differences in `publication/hitea.json` and `publication/transformations.json` inside the run directory. The seven evaluations retain their **Check first** status.

### Repeat the original 63 and the extended checks

Use the prepared inputs above. The full first run checks all 63 original evaluations and their 76 scores. The additional 30 use the [four separate guides](#current-scope) and their own package versions. The original pilot scripts are unnecessary.

```sh
python -B baseline/script/common/run_suite.py .cache/s3-first --jobs 4 --publication --seeds \
  --prepared .cache/s3-inputs
python -B baseline/script/common/run_suite.py .cache/s3-second --jobs 4 \
  --prepared .cache/s3-inputs
python -B baseline/script/common/repeat.py .cache/s3-first --repeat .cache/s3-second
```

For the separate OpenExp source audit, append `--openexp /path/to/archive` to the first run using [the original archive](https://osf.io/download/3dv4k/). Ordinary training reads the checked release. Historical run owners can still use `--hitea-fields` and `--repair-root` together in place of `--prepared`.

Use a fresh working directory for each launch. Keep the published snapshots unchanged when comparing a fresh run. The `--export` option on `check.py` replaces the S3 snapshot and changes the file digest used by S4. The `--paper` option checks the original run records, including their metadata.

For the regression tests, run the following from the checkout root.

```sh
repo="$PWD"
mkdir -p .cache/s3-tests
(cd .cache/s3-tests && PYTHONPATH="$repo:$repo/baseline/script/common/review" python -B "$repo/baseline/script/common/test_s3.py")
```

Some imports create empty work folders. The tests cover split leakage, score direction, matching test IDs, repeated seeds, validation, budget, tied scores, group resampling, geometry and atom identifiers.

### Which files take priority

`results` contains the first fits. `corrected` takes precedence for the complete table 85 run, the table 58 temperature and time correction, and table 8's procedure overlap removal. `directional` contains the synthesis tasks. Earlier attempts using joint input and output exclusion made direct transfer impossible by design and are excluded. `replay` contains same-configuration repeats. Other working files include per-row predictions, templates and saved trial choices. They stay outside Git.

For the full 93 evaluations, the registry marks commercial use false on tables 70, 73, 74, 78, 79, 83, 84 and 94. Consult the recorded terms and original sources before redistributing any data. No record-level reaction strings, private repair dictionaries or model weights are needed to read these results.
