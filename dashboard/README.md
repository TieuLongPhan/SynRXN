# SynRXN review dashboard

## Review the December 29 benchmark results

Start with **[S4 findings](s4/findings.md)** for the conclusions. To use the interactive pages, check out the repository and open the HTML files in a browser. They work offline. Keep the folders together so the pages can load their data and open the matching evaluation in another view.

| Open locally | What to check |
| --- | --- |
| [Task decisions](task-decisions.html) | Why each of 125 candidates on 91 tables was kept or removed. The benchmark uses **93 Keep and 32 Remove**. The editable review counter starts with 37 prefilled choices and tracks your own changes in this browser. |
| [S3 baseline results](s3/index.html) | Compare each proposed method with a simple control and an alternative on the same test examples. The 93 retained evaluations cover 62 tables and produce 114 scores because some tasks have multiple outputs. |
| [S4 follow-up studies](s4/index.html) | Check whether the conclusion changes with a different comparison model, scoring rule or set of training reactions. Select **Added 30** for the four new studies. |

Use the [93 evaluations](s4/expanded/evaluations.csv) to count tasks. Use the [114 comparisons](s4/expanded/comparisons.csv) for individual scores and the [S3 export](s3/all-results.csv) for repeat scores. Only **71 Compared** evaluations enter the main comparison. Six have limited evidence and 16 are marked **Check first**. The S4 studies are exploratory. HiTEA still needs independent human review of which experiments are physically comparable.

For an example, find table 91 in S3. A simple edit learned from training performs better than SynRBL under exact matching. In S4, choose **Added 30** then **Balancing**. Giving credit for equivalent ways to write hydrogen halides shrinks that lead from 51.42 to 2.14 percentage points. S3 keeps the original scoring rule.

### Check the shared results

Run this from the repository root with Python 3.12. It uses only the standard library and the files in this checkout.

```sh
python3 -B dashboard/verify_results.py
```

The check reads the release files for the 62 tables, verifies saved summaries, runs the S3 and S4 tests and compares all 114 scores across both exports. A successful run ends with `PASS · 93 evaluations and 114 scores agree across S3 and S4`. It does not retrain models. To [rebuild the corrected data for seven evaluations](s3/README.md#rebuild-the-inputs-for-seven-evaluations), review training environments or check individual predictions, see the [S3 guide](s3/README.md) and [S4 guide](s4/README.md). The preparation code and split metadata are included. Downloaded originals, generated tables, predictions and trained model weights stay local.

## Earlier task plan and source review

Open the [2.0.0 benchmark explorer](review/tasks.html) to review the inputs, outputs and scoring plan for 115 candidate evaluations. It works offline and leaves the 1.5.0 manual review state unchanged.

A static dashboard for manually reviewing the 95 primary source tables in the
1.5.0 release. Seven overlapping companion views are excluded from totals.
The dashboard tracks 133 table–task pairs across 12 families.

On a fresh checkout, generate the inventory from the parent repository first:

```sh
python3 dashboard/build_inventory.py
```

Then open `dashboard/dist/index.html` directly or serve `dashboard/dist/` with
any static HTTP server. No third-party dependencies are required. All assets
are local. The generated inventory is ignored by Git to avoid commits caused
only by changing repository commit IDs. Dashboard source assets remain tracked;
local Sites configuration and review exports are ignored.

Review progress is saved in browser local storage, separately for each origin.
Use **Export review** regularly; **Import review** restores a backup and
rechecks queue eligibility. This version does not synchronize across users or
run baseline commands. Commands are stored as text. **Export run queue** creates
run specifications for a future execution worker.

Each review records source locators, record correspondence, benchmark usability,
reviewer, blockers, and optional confirmed v1.0 membership. Each table–task pair
has its own family rationale, author benchmark and metrics, SynRXN target and
scoring protocol, split/leakage controls, eligibility, and baseline specification.
Only qualified tasks may be queued; changing their source evidence or protocol
invalidates their queued specification. Excluded tasks need an exclusion reason.

Inventory provenance is embedded in `dist/inventory.js`, including the repository
commit and the v1.0.0 tag commit. The 67 unmatched v1.0 keys are candidates for
manual comparison, not confirmed missing datasets. The old tag's manifest
internally calls itself 0.0.8. Renames and source overlap require manual review.
No table is marked verified by inventory import.

From the parent SynRXN checkout, refresh inventory with:

```sh
python3 dashboard/build_inventory.py
```

Run the focused workflow checks from this directory:

```sh
node test_workflow.cjs
```

The inventory builder expects the parent SynRXN repository; it is not required
for serving the dashboard. Hosted source uses a separate Sites checkout.
