# S4 exploratory follow-up on reaction representations

**The two tasks did not consistently move in the same direction.** On both main datasets the balanced view gave better clustering. For classification it performed worse on template classes and the difference was inconclusive on USPTO-50K. These results describe two particular representations of each reaction. They do not establish that adding missing molecules generally improves prediction.

## How to read the comparisons

The same reactions have two versions. One version includes computed additions to balance the equation. The other retains the unbalanced representation. A positive difference means the balanced version scored higher. Classification uses macro F1, the average F1 across all declared classes. Clustering uses the adjusted Rand index, which measures agreement between two partitions after adjusting for chance. Higher scores are better in both columns. Their magnitudes are on different scales.

| Main comparison | Matched test rows | Groups | Difference in macro F1 [95% interval] | Difference in adjusted Rand index [95% interval] |
|---|---:|---:|---:|---:|
| Template classes, 76 vs 77 | 44,511 | 44,509 | −0.00414 [−0.00735, −0.00116] | +0.09210 [+0.08657, +0.09520] |
| USPTO-50K, 78 vs 79 | 5,002 | 4,997 | +0.00021 [−0.00800, +0.00652] | +0.08161 [+0.07158, +0.09150] |

For example, the classifier assigned one of 1,000 template labels to each of the 44,511 test reactions. Its macro F1 was 0.92459 for the balanced inputs and 0.92873 for their unbalanced counterparts. The balanced version lost 0.00414. The clustering method received 1,000 as the number of clusters and saw the same test inputs with their labels hidden. Its adjusted Rand index rose from 0.15485 to 0.24695.

**Schneider diagnostic, tables 73 and 74.** Table 74 requires a separate check because of historical duplication and the reviewed iodine correction. The 40,000 matched test rows formed 35,590 groups. The classification difference was −0.01853 [−0.02090, −0.01604]. The clustering difference was +0.10694 [+0.09771, +0.11537]. This pair is outside the main comparisons.

These comparisons include input quality differences. SynRFP could not encode seven test rows on table 76 and one on 77, 17 on table 78 and none on 79, and 19 on table 73 and none on 74. S3 kept each as a zero vector. The source review also records eight product-preservation issues across table 76. The comparison measures the complete released versions.

The direction of every paired difference held at seeds 42, 17, 29 and 43. USPTO-50K still has an interval spanning zero for classification. Changing the model seed and resampling test groups answer different questions.

## Results by label level

ECReact and SynTemp have no paired balanced and unbalanced views here. For each level we compared the original S3 primary method with its alternative on the same held-out inputs. The neural classifier is compared with the nearest class centroid. K-means on SynRFP reaction fingerprints is compared with k-means on short character sequences. The [complete results](views.json) report the two scores and their difference per seed.

- **ECReact, table 72.** All three classification advantages and two of three clustering advantages held across seeds. At level EC1 the clustering difference was +0.00824 at seed 42 and +0.05580 at 17. It reversed at 29 and 43, reaching −0.01691 and −0.04347.
- **SynTemp, table 75.** The primary method led at all three levels in both tasks across all seeds. Absolute clustering agreement remained close to chance at the finest level. The adjusted Rand indices were 0.00858 and 0.00302 at seed 42. A consistent advantage can be small.

## Verification and limits

The analysis read 80 saved prediction archives for 16 S3 evaluations. It verified fingerprints, split assignments, IDs, labels and groups, then recomputed 360 scores covering all 24 endpoints, three methods and five runs. Both seed-42 fits matched exactly. There was no new training.

Each interval uses the central 95% of 2,000 draws with replacement from the groups common to both representations. Rows from a repeated group move together. Both tasks and both views receive the same sampled groups. Each draw recomputes the metrics with fixed seed-42 predictions, retaining failed encodings as in S3. The intervals describe this test population and do not include refitting uncertainty. These questions followed inspection of S3 results.

From the repository root, the first command checks the public comparisons using Python 3.10 or later. The second also needs the private S3 work folder, NumPy and scikit-learn. It recomputes all intervals and checks them against the published values.

```sh
python3 -B dashboard/s4/expanded/views.py
python3 -B dashboard/s4/expanded/views.py --work .cache/s3-93/class16/work
```

To regenerate the aggregate file after a verified S3 update, add `--write` to the second command. Row identifiers and individual predictions stay in the private work folder.
