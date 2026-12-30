# S4 | Does the scoring rule change which method wins?

Only table 91 changes its leader. The training edit wins on exact agreement
and after allowing separate hydrogen and halide ions. If the only objective
is balancing atoms and net charge, SynRBL leads by one equation out of 6,531.
The uncertainty interval reaches a tie. That small lead does not establish
that SynRBL recovers the intended participants more accurately.

## First launch

Each entry below is the SynRBL score minus the training edit score, in
percentage points. Positive values favor SynRBL. Brackets are descriptive
95% paired bootstrap intervals. The unchanged input scored zero throughout.

| Table | Distinct test inputs | Exact agreement | Also allow hydrogen halide form | Conservation alone |
| --- | ---: | ---: | ---: | ---: |
| 90, missing on both sides | 103 | +0.971 [0, 2.913] | +0.971 [0, 2.913] | +0.971 [0, 2.913] |
| 91, missing non-carbon species | 6,531 | −51.416 [−52.626, −50.160] | −2.144 [−2.496, −1.807] | +0.015 [0, 0.046] |
| 92, missing on one side | 2,485 | +3.541 [2.696, 4.386] | +9.819 [8.571, 11.107] | +0.322 [0.040, 0.644] |

For example, table 91 row `mnc_32` is missing a byproduct. SynRBL writes
separate ions `[H+].[Cl-]`. The recorded answer writes the neutral molecule
`Cl`, which represents HCl. Exact scoring rejects that output. The second
rule accepts the difference only if all other participants and counts match
on each side. The third rule accepts any output that preserves the counts
of each element and the net charge. Empty predictions always score zero.

This second rule credits 3,218 extra SynRBL answers on table 91 and 156 on
table 92. The same test adds no hits for either comparison method. It is
an exploratory sensitivity check chosen after inspecting S3 errors. It does
not replace the original exact scores or establish chemical interchangeability.

## Repeat and verification

Both S3 launches tested the same 9,119 distinct queries, covering 9,121
held-out source rows. Two pairs on table 91 each give one query after
sorting components. Each of 2,000 draws resamples whole queries within one
table. The same sampled queries are used for every method, rule and launch.
The exact scores and their first-launch intervals are checked against S3.

Only two predictions changed. On table 92, `mos_441` gained an extra ammonia
molecule on both sides and lost its exact match. `mos_6451` changed from
unsolved to exact. Each launch had 2,317 exact SynRBL matches. Conservation
increased from 2,482 to 2,483 out of 2,485. The lead over the training edit
rose from +0.322 to +0.362 points. The ordering was unchanged.

From the repository root, run `python dashboard/s4/expanded/balance.py --check`
with NumPy 2.3.5, RDKit 2026.3.6 and the original S3 prediction files in
`.cache/s3-93/balance3`. Use `--root` to point to another copy of those files.
The script checks the published S3 hashes, query membership, recorded scores,
intervals and repeat changes before comparing the regenerated snapshot.
Omit `--check` to regenerate only `dashboard/s4/expanded/balance.json`.
