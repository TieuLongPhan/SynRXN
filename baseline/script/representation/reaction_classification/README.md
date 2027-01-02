# S3 reaction classification and clustering

These eight classification datasets each support two evaluations. Tables 72 and 75 have three label levels apiece. The 16 evaluations therefore contain 24 primary scores. A row contributes to every level of its task. Balanced and unbalanced views share examples and should never be counted as independent replications.

## Run the comparison

Install the [S3 local dependencies](../../common/requirements-local.txt) into an isolated Python 3.12 environment. Keep the registry, source-review snapshot and SynRXN 1.5.0 data in place. Run from the repository root with a fresh output directory.

```sh
export PY="$(command -v python3)"
export SLURM_CPUS_PER_TASK=3
bash baseline/script/representation/reaction_classification/run.sh .cache/my-s3/class16
```

The number of CPUs above controls feature preparation. Each model uses one CPU thread. The script stops before a step if less than 11 GiB remain. The optional Slurm wrapper also accepts the fresh output directory and requires an absolute checkout path in `SYN_ROOT` and an absolute interpreter path in `PY`. The delivered results were computed locally.

The script starts with four checks. They compare weighted scores to direct scoring of repeated examples, verify grouping across paired views, test dense and sparse clustering on known points and compare the optimized fingerprint encoder against SynRFP. The final scorer refuses an incomplete set of fits. The intermediate option `score16.py --partial` publishes only tasks with both seed-42 fits and all three additional seeds.

## Follow one evaluation

For table 73 the source assigns 40,000 reactions to test. Of the other 10,000 rows, 1,928 share a group with the test set, 799 are reserved for validation and 7,273 enter training. Every test reaction is scored. A prediction is an integer class from 0 to 49. The classifier's primary score is the mean of the 50 class-specific F1 values. F1 is the harmonic mean of precision and recall. Classes absent from both references and predictions contribute zero, as in the pilot.

The clusterer sees the same 40,000 test reactions, without their labels. It receives 50 as the number of clusters. Only after clustering do we compare which pairs were grouped together against the reference classes, adjusting for chance using the adjusted Rand index. A score of one means perfect agreement and zero is the chance baseline. Smaller values, including negative values, are possible.

### Why table 75 gives two very different scores

At the finest SynTemp level, a separately trained classifier reached macro F1 of 0.8430. Clustering at the same level gave adjusted Rand index 0.0086. The classifier saw examples of the source labels during training. The clusterer had only the reaction vectors and the requested count of 680 clusters.

One reference label, code 679, contains 3,640 of 8,538 held-out rows. The largest fitted cluster contains only 70 rows. The reactions with label 679 fall into 572 different fitted clusters. The source review also found that code 679 spans 352 parent codes. This helps explain why recovering the source partition is difficult for this model. It does not tell us whether the source label represents one mechanism.

## Inputs and held-out records

- `features16.py` verifies each input file against the release registry before reading all rows. `split16.py` checks all paired IDs and labels. Each row has a split-qualified identifier because a source identifier can recur in another partition.
- The test cohort is the released test set except on table 75. There the first byte of a 16-byte BLAKE2b digest of the sorted reaction participants must be below 51, giving approximately 20 percent of groups. This follows the pilot.
- Group matching sorts the molecules on either side of the reaction independently. On paired tables 73/74, 76/77 and 78/79, transitive links across either view stay together. No group in a supervised test set is present in training or validation. Different SMILES strings for the same structure can still cross groups.
- The classifier selects an epoch on a deterministic validation subset of about 10 percent of remaining groups, using the first byte of the SHA-256 digest of the representative split-qualified ID with a fixed prefix. All three methods use identical training and test rows. Validation labels only select an epoch for the neural network. Clustering sees only test inputs. Its unused rows lie outside that evaluation population.
- `fast_graph.py` implements the signed 2,048-bit SynRFP 0.0.4 classification preset with two rounds of neighborhood labels, using the package token hash and parity folding. It caches molecule fragments and checks the first successfully encoded chunk leader against the public encoder. A parsing failure retries the public encoder. If both fail, that input receives an all-zero fingerprint. All such records remain in the denominator. See the feature evidence for their counts.

## Models and controls

- `fit16.py` trains a multilayer perceptron with 64 hidden units and a rectified linear activation. It uses Adam with learning rate 0.005 and 1,024 examples per batch for up to 12 epochs. Validation cross-entropy selects the best epoch. Training stops after three epochs without improvement. `independent16.py` runs this training from scratch **separately for every level** of tables 72 and 75. No other level's labels enter a fit. The control predicts the most common training class. The alternative chooses the closest normalized training-class centroid by cosine similarity.
- `cluster16.py` runs up to 12 full Lloyd updates on normalized SynRFP vectors, stopping if group assignments do not change. It represents repeated test inputs once, weighting updates by the row count. The control randomly permutes assignments between unique inputs, preserving cluster sizes in groups. The alternative clusters projected character n-gram differences between products and reactants using the same initial input IDs. Character lengths are 3 through 5, with 8,192 hash bins projected to 96 dimensions using a fixed Gaussian matrix.
- The declared cluster counts are 8, 63 and 176 on table 72, 50 on 73 and 74, 143, 356 and 680 on 75, 1,000 on 76 and 77, and 10 on 78 and 79. Empty centers retain their previous values. Fewer clusters can have members. Evidence records both the requested count and the number used. Published task results use seed 42. Stability is the average pairwise adjusted Rand index of the assignments at seeds 42, 17, 29 and 43.

## Evidence and interpretation

The output `results.json` contains row counts, hashes, parameters, seed-level scores and intervals. Every record in `work/*-classification-*.npz` and `work/*-clustering-*.npz` contains held-out IDs, reference labels, resampling groups and predictions arranged by level, method and row. The method order is primary, control and alternative. The matching JSON files contain fit histories. The saved manifests and feature arrays are reused for repeated model fits. The repeat tests the fitted methods and saved predictions on fixed inputs. It does not test changes in machines or package versions.

`score16.py` verifies that every saved identifier, label and group matches the held-out manifest. The scorer independently recomputes the primary metrics and compares them with scikit-learn. For each endpoint, 2,000 paired draws resample whole reaction groups and recompute the score of each method on exactly those rows. The percentile interval describes the score difference for fixed predictions. It does not refit clusters or models. Both tasks are evaluated against source labels. Agreement with these labels alone does not establish experimental success.
