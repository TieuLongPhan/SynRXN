# SynRXN S4 | What changes the conclusion?

**The split made the largest difference in the HiTEA study.** With random rows, the forest missed the measured response by 8.31 points on average. When related experiments stayed together, its error rose to 24.08. Giving the same model richer experimental details improved its choice of conditions. That benefit did not carry over to prediction error.

This note covers the December 23, 2026 study and the December 25 and 29 follow-ups. Read the [two-page brief](brief.pdf) or open the [dashboard](index.html) for filters and original scores or the [reproduction guide](README.md) for input checks, model settings and limitations. These are exploratory results on previously recorded reactions.

## 1. Related experiments in training change the question

Both splits use all 39,354 eligible HiTEA records and 21 original preparation fields. We calculate the mean absolute error (MAE) in each connected group, then average the 285 group errors. Smaller numbers mean closer predictions. The row split put at least one related record in training for **39,350 of 39,354** held-out rows. Of these, 3,276 even shared a recorded input cell with a training example. The grouped test had zero overlaps across the five specified links. Related records can share a screen, notebook, transformation, duplicate group or reactants, including through indirect connections.

Using identical source fields, forest error was 8.31 points with the row split and 24.08 with the grouped split. The gap is 15.77 points in this setting, with a descriptive paired 95% interval from 13.91 to 17.65. This comparison changes which training information is available. It cannot isolate a universal penalty for data leakage.

| Model | Random rows | Related experiments grouped |
| --- | ---: | ---: |
| Training median | 21.05 | 21.05 |
| Nearest neighbors | 9.48 | 24.92 |
| Ridge | 11.56 | 25.93 |
| Forest | 8.31 | 24.08 |
| Chemprop | 10.53 | 21.45 |

All four predictive methods had lower error than the median under row splitting. None had a lower error than the median on the grouped split. This is a comparison of the measured scores. The individual interval for Chemprop versus the median includes zero.

### Did tuning explain the difference?

In the original comparison, each split selected its own settings on a separate validation fold. To check how much that mattered, we held each of the eight ridge configurations fixed across both splits and all five test folds. **Grouped error was 12.99 to 17.64 points higher in every configuration.** All 80 validation scores and the ten sets of selected test predictions matched the original runs within 0.000001 point. We designed this check after seeing the original scores. It supports the split finding for ridge and leaves the effects of individual shared features open.

For the forest, 266 of 285 groups had higher error under grouped splitting, 16 had lower error and three tied. The 95% interval for its 15.77-point increase widens to 13.34–18.21 when we account for the four models together. This adjustment was also a follow-up. See the [paper figure](split-figure.pdf), [all settings](split-comparisons.csv) and [LaTeX text](results.tex).

**Reporting decision.** Use the grouped estimate for new experimental groups. Show random rows as a separate diagnostic. Avoid ranking a panel with scores from different fitted models.

## 2. A favorable comparison can depend on the baseline

The comparison covers 71 main evaluations from 46 tables. The [dashboard](index.html#suite) also shows six Limited and 16 Check first evaluations. Together they cover 93 evaluations on 62 tables. A task with several outputs counts as ahead only if the main model beats its comparator on every output. Lower is better for errors and higher is better for recovery and precision.

| Family | Tasks | Ahead of simple control | Ahead of second model | Ahead of both |
| --- | ---: | ---: | ---: | ---: |
| Biocatalysis | 2 | 2 | 2 | 2 |
| Conditions | 14 | 12 | 9 | 9 |
| Design | 1 | 0 | 1 | 0 |
| Mechanisms | 1 | 1 | 1 | 1 |
| Outcomes | 10 | 6 | 7 | 5 |
| Physics | 14 | 14 | 12 | 12 |
| Representation | 23 | 23 | 22 | 22 |
| Selectivity | 6 | 4 | 1 | 1 |
| **Total** | **71** | **62** | **55** | **52** |

Nine main models beat the simple control and lost to the second model. The cases are tables 13 (reaction success), 55 (sequential choices), 56 (condition ranking), 57 (regioselectivity), 59 (product distribution), 61 (enantioselectivity), 83 (reaction rates), 88 (activation barrier) and 91 (reaction balancing). Table 53 condition ranking beat the control and tied the second model.

For example, on table 88 the main neural model had an average absolute error of **3.85 kcal/mol**. That looks strong against the control at **10.09**. A simple ridge model reached **3.56**, improving on the network by 0.29 kcal/mol. The paired 95% interval for that improvement was 0.13 to 0.44. This is one comparison among many. The 71 main results are descriptive. Several tasks reuse the same data, and nine lack a paired interval for at least one comparison with the second model.

**Recommendation.** Retain the control and the second model in the paper. Report each task in its original units. Selectivity is a useful example of a family where the conclusion depends on the comparator.

### Four tests on the 30 additions

- **[Electron flow, 2 evaluations](expanded/mechanisms.md).** On the same 1,924 SynEPD test records, first-choice recovery fell from 691 correct paths (35.91%) to 503 (26.14%) after excluding related reaction centers from training. Three random subsets of the same size averaged 33.63%. Excluding related centers cost an extra 7.48 percentage points in this exploratory check. Separately, selecting the first replayable path from the original five guesses increased recovery to 832. M-CSA stayed at 9 of 78 and remains diagnostic.
- **[Classification and clustering, 16 evaluations](expanded/views.md).** For the template pair, the balanced representation improved the adjusted Rand index by 0.09210 but reduced macro F1 by 0.00414. On USPTO-50K the clustering gain was 0.08161, while the classification difference was close to zero. The Schneider comparison includes a diagnostic table.
- **[Balancing, 3 evaluations](expanded/balance.md).** On table 91 the simple training edit beat SynRBL by 51.416 percentage points under the exact rule. Crediting equivalent hydrogen halide forms reduced its lead to 2.144 points. Checking conservation alone put SynRBL ahead by a single equation. The interval includes a tie.
- **[Mapping, 9 evaluations](expanded/maps.md).** RXNMapper led on all nine tables under six scoring rules, including rules that retain invalid predictions as misses. The results quantify agreement with reference maps. The two FlowER tables remain diagnostic and USPTO3k remains limited.

## 3. A change in inputs can affect choice and prediction differently

HiTEA measures an ultraviolet detector response. The score is on the recorded 0–100 scale. It cannot establish isolated yield. All 39,546 IDs and targets matched the source. We set aside 192 rows missing reactants. Every remaining row received a prediction in a fold where it was held out from training.

For prediction we take the mean absolute error (MAE) within each connected group and then average the 285 groups. For selection we ask how far the model's first choice fell below the measured best, averaged over 429 panels. Both scores are in percentage points. Lower is better.

| Model | MAE with 6 fields | MAE with 21 fields | First-choice loss with 6 fields | First-choice loss with 21 fields |
| --- | ---: | ---: | ---: | ---: |
| Training median | 21.05 | 21.05 | 29.51 | 29.51 |
| Nearest neighbors | 26.45 | 24.92 | 28.76 | 27.89 |
| Ridge | 25.67 | 25.93 | 28.44 | 27.55 |
| Forest | 23.25 | 24.08 | 29.20 | 26.97 |
| Chemprop | 21.27 | 21.45 | 29.50 | 28.78 |

The constant median had the lowest group MAE. It gives every condition the same score, so choosing among those tied scores performs like uniform random selection in expectation. The forest had the smallest first-choice loss with the original fields. These are observed rankings. The eight planned comparisons address input changes within each model, so they do not establish a single best model.

Only the forest's first-choice improvement had an interval wholly above zero after accounting for all eight tests. The gain was **2.24 points** using unrounded scores, with a simultaneous 95% interval from **0.21 to 4.27**. Its group MAE increased by 0.83 points, and that change was uncertain. The selection gain falls short of the five-point planning reference. That reference was never validated as a chemical tolerance.

- The original fields helped the forest on 150 panels and hurt on 128. Another 151 tied after averaging three seed scores. Mean loss fell in every test fold. The gain ranged from 0.21 to 3.52 points across folds.
- The source representation required a training-median fallback for 1,397 records. Of those, 1,347 had a reactant slot the parser could not read and 50 had a catalyst slot it could not read. No such row was silently dropped from scoring.
- Restricting the comparison to 398 panels where all three input formats worked gave first-choice losses of 28.91 with flat fields and 26.45 with original fields. This descriptive check preserves the direction of the main result.
- Separately correcting three catalyst lookups changed 20,878 retained condition records. With groups fixed, ridge MAE moved from 25.45 to 25.44 and first-choice loss from 27.68 to 27.90. The source correction preserves information. This experiment gives little reason to expect a large improvement in these ridge scores.

### Follow one held-out reaction panel

Look for the panel beginning **036d0882** on test fold 3 in the dashboard. Its 192 measurements describe 160 different settings. Ridge saw the reactants, product and 21 original fields. It predicted **19.53** for candidate 13, its highest prediction. The two readings for this setting were **97** and **96**. Their median was **96.5**. At least one other setting reached **100**.

The model underestimated the selected setting's median by almost 77 points. Its first-choice loss was only **100 − 96.5 = 3.5 points**. An inaccurate numeric prediction can still point to a good experiment.

## 4. Performance changes with the held-out source

We removed HiTEA-labeled rows and overlapping reactant or transformation keys. Their union removed 2,632 rows from 27,438. For each test, we trained on the other six available sources. The columns report average error per connected group. Read across a single source.

| Held-out source | Rows | Groups | Median | Ridge | Forest |
| --- | ---: | ---: | ---: | ---: | ---: |
| JNJ HTE 2024 | 11,276 | 888 | 29.63 | 41.46 | 28.25 |
| Merck 2025 | 4,204 | 4,204 | 17.66 | 20.07 | 17.82 |
| Dreher–Doyle 2018 | 4,312 | 15 | 30.19 | 26.26 | 26.25 |

The forest improved over the median on JNJ and Dreher–Doyle. The median was slightly better on Merck. The Dreher–Doyle result comes from just 15 connected groups. The release combines multiple measurement types under a single label. These sources should remain separate in the results.

## 5. Minot tests whether accuracy translates into useful choices

The four phases contain 5,968 measured screening wells across 93 substrates. A substrate is the starting molecule for a set of candidate experiments. We verified the 24 additional screening records excluded by the parser and separated 873 literature records. S4 compares models on held-out substrates in each phase. Each method begins with the same two measured wells, then gets three more choices. Lower scores are better.

| Phase | Substrates | Median MAE | Network MAE | Ridge MAE | Network loss after 5 | Ridge loss after 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-AL, #56 | 43 | 10.41 | 16.73 | 17.22 | 7.01 | 6.00 |
| AL1, #53 | 30 | 1.68 | 2.87 | 3.00 | 8.42 | 6.62 |
| AL2, #54 | 10 | 2.56 | 4.45 | 4.89 | 13.86 | 13.86 |
| AL3, #55 | 10 | 7.82 | 10.27 | 10.43 | 16.75 | 18.34 |

The network had lower MAE than ridge in all four phases. The median did better on MAE in every phase but gave no way to rank the wells. With five observations the network was ahead once, tied once and behind twice. Every paired 95% interval for the network versus ridge after five choices included zero. The evidence does not establish a consistent winner.

Thirty-one substrates gave identical recorded results for every well. Restricting the analysis to the 62 substrates with meaningful choices preserved the direction in every phase. Switching the ridge input to four separate Morgan fingerprint blocks changed prediction error but left the mean five-observation loss unchanged in all four phases.

S3 recipe ranking and S4 well selection use different denominators. For example, the first phase had 1,147 wells but 1,143 unique substrate and recipe combinations. S3 averaged repeated recipes and scored 24 varying substrates. S4 retained all 43 for the main replay. The original recipe scores and all 5,580 saved selection histories were reproduced. An early draft read network fractions as percentages. The table above uses the corrected units, verified against all 20 network checkpoints.

## What the evidence supports

For this release, the strongest practical case for a richer source representation is the forest's choice among measured HiTEA settings. The split and comparator deserve equal prominence. Accuracy, first-choice quality and performance after a fixed budget answer different questions.

HiTEA still requires human judgment about which readings are physically comparable. The 669 panel cards include a random sample of 200 and a separate set of 60 difficult cases. No reviewer approval is claimed. These models have access to the recorded product. The analysis cannot establish performance for unseen products, untested conditions or future laboratory experiments.
