# SynRXN review dashboard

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
