# SynRXN 1.5.0 source review

Start with the [decision register](../source-review-1.5.0.md). After checking out this branch, open [index.html](index.html) in a browser. It works offline without a server or a generated inventory. This is a read-only snapshot dated 14 December 2026. The separate manual workbench in `dashboard/dist` keeps its own browser state.

Select **Excluded from benchmarking** to see the two OrgAIcat tables. Open a table for the decision, current scope, task rationale, author methods and metrics, initial findings and file fingerprints. A fingerprint is a SHA-256 digest that identifies the exact file bytes. Table numbers and the 43-case review numbers are separate.

## Review questions

- Tables 66 and 67 are excluded from benchmarking. All 148 rows remain in the release.
- The other 93 tables cover 131 task assignments. Both FlowER tables (4 and 5) remain in scope for manual repair.
- Tables 87 and 89 will stay in the release. Both source reviews remain incomplete, and benchmark eligibility is still open.
- Do the assigned tasks and reference answers support the intended evaluation? Review the 19 accepted limitations before proposing a score. Catalog metrics are the release options. The source review did not run models or approve an evaluation protocol.

The [yield and conversion baselines](yield-benchmarks.md) cover seven source assignments across four benchmarks, including the combined Minot conversion benchmark.

The [review of 68 task-specific input entries](task-specific-inputs.md) records which entries to keep, hold before scoring, or use as supporting data or controls.

## Explore the 2.0.0 proposal

The [baseline plan](tasks.html#view=baselines) groups all 115 entries by 35 task types in 11 scientific families. Eight types have published references for every entry, 15 have partial coverage and [12 have no matching reference](tasks.html#view=baselines&coverage=none). A source method may have used a different test set or endpoint. Select a protocol for the dataset-specific methods, controls, metrics and review status.

The [table commands](tasks.html#view=baselines&localChoice=command) cover ten entries. Run `python3 -B dashboard/review/plan_controls.py --check` to validate the local inputs without scoring. To run a particular statistical control, use `python3 -B dashboard/review/plan_controls.py --table 16` with the appropriate table number. The yield controls use the four locally prepared datasets linked below, with 53 for the merged Minot conversion task. Other controls use the 1.5.0 release files. The script requires PyArrow and uses scikit-learn for average precision and adjusted Rand index. Generic controls in SynRXN have separate software tests and may still need dataset-specific preparation.

Open [tasks.html](tasks.html) directly in a browser to compare all 115 entries across 81 tables. Search for a dataset, table number, input, output or metric. Open a row for the allowed fields, scoring rule, baseline and source evidence. Use the left and right arrow keys to step through the filtered results. The address retains the selection. **Export CSV** saves the current results.

Every evaluation includes an expanded example with source identifiers and actual values. The [BH yield example](tasks.html#task=13-yield_conversion) shows the components of a JNJ experiment and its recorded response. The [Minot conversion](tasks.html#task=53-yield_conversion) and [regioisomer](tasks.html#task=57-regioselectivity) examples illustrate separate targets for the same substrate. Ranking examples compare two settings. Experiment selection examples show the feedback available after a choice. The four FCC support entries carry diagnostic metrics only. See the [metric register](benchmark-metrics.md) and [scope workbook](SynRXN-2.0.0-scope.xlsx) for the full proposal.

The page embeds the task data and runs offline. Links to the detailed 1.5.0 evidence use the adjacent source review. After changing the workbook or the input and target descriptions in `build_tasks.py`, run `python3 -B dashboard/review/build_tasks.py` from the repository root with openpyxl installed. Add `--check` to verify the embedded data without rewriting the page.

To re-extract the examples with `task_examples.py`, add `--refresh-examples`. This requires PyArrow, RDKit, h5py, the 1.5.0 release files and the local `archive/datasets/raw/coverage/physics/Transition1x.h5` asset for table 34. Use both flags together to compare the displayed examples with those files. Ordinary workbook refreshes preserve the embedded examples.

## Check the release

Run from the repository root with Python 3.11 or newer. These commands use the standard library and files in this checkout.

```sh
python3 -B dashboard/review/verify.py
python3 -B dashboard/review/test_review.py
```

The verifier reads the snapshot as JSON without executing JavaScript. It checks primary table membership, task IDs, family assignments, catalog metrics, decision totals, benchmark fields and recorded evidence counts. It verifies the size and SHA-256 of all 97 files for the 95 primary tables against [tables.json](../../Data/releases/1.5.0/tables.json). Seven overlapping views are outside these counts. Three tables use compressed CSV storage, so the stored file hashes and the original input hash are recorded separately.

For an independent row count, install PyArrow in a suitable Python environment. To also compare original Excel and CatDRX files, install openpyxl and RDKit. The tested versions were PyArrow 26.0.1, openpyxl 3.1.5 and RDKit 2026.09.3 on Python 3.12.

```sh
python3 -m pip install pyarrow openpyxl rdkit
python3 -B dashboard/review/verify.py --rows
```

Expect 95 tables, 5,474,352 stored rows, 133 task assignments and 12 families. The verifier exits with an error if a check fails. The tests include altered labels, missing rows, a duplicate row index, changed status assignments and missing published metrics.

## Recheck four direct source files

The repository contains the prepared release. To repeat a direct comparison, get the matching author file using the link below. Save each file in a directory of your choice and replace `/path/to/sources` with that directory. The comparator checks the source and release hashes before reading the rows. It fails on differences in row content, order, counts or column membership. Numeric cell comparisons allow absolute roundoff up to 1e-12.

| Table | Author file | Expected match | Fields checked |
|---|---|---:|---|
| 25 | [catdrx-ord.csv](https://raw.githubusercontent.com/ohuelab/CatDRX/f8952497761b0bf44cde4b48f8df3a8d40098f91/dataset/ord.csv) | 49,876 | Catalyst masking, recorded yield and interval, time, split, grouping and provenance |
| 66 | [validation_new_literature_michael.xlsx](https://raw.githubusercontent.com/DeepSynthesis/orgaicat/9ba285de6e2c5dfe0373e2815b90cd8b7a166632/data/validation_data/validation_new_literature_michael.xlsx) | 109 | All workbook fields, IDs, source grouping, split, input and target fields |
| 67 | [validation_virtual_chemist.xlsx](https://raw.githubusercontent.com/DeepSynthesis/orgaicat/9ba285de6e2c5dfe0373e2815b90cd8b7a166632/data/validation_data/validation_virtual_chemist.xlsx) | 39 | All workbook fields, IDs, campaign grouping, split, input and target fields |
| 75 | [Syntemp_cluster.csv.gz](https://raw.githubusercontent.com/phuocchung123/SynCat/e0c42120385e9086858996e493e4d254133d7b26/Data/raw/Syntemp_cluster.csv.gz) | 43,441 | Reaction, source ID and ordinal, and three SynCat labels |

```sh
src=/path/to/sources
python3 -B dashboard/review/compare_sources.py 25 "$src/catdrx-ord.csv"
python3 -B dashboard/review/compare_sources.py 66 "$src/validation_new_literature_michael.xlsx"
python3 -B dashboard/review/compare_sources.py 67 "$src/validation_virtual_chemist.xlsx"
python3 -B dashboard/review/compare_sources.py 75 "$src/Syntemp_cluster.csv.gz"
```

For example, table 67 checks all 39 workbook records. The comparator reconstructs each prepared row from Sheet1, including the original cells and the derived fields. The 11 publication questions concern experimental attribution. A workbook match alone cannot settle those questions. The CatDRX check applies the published release preparation rules to the 52,448 author rows. It does not reconstruct the earlier ORD measurement averages. SynTemp uses the direct SynCat export as its reference.

## Evidence boundaries

The dashboard includes decisions, source references, file hashes and log summaries. The reviewed local repair files, full raw datasets, original comparison programs and row logs are outside this branch. For 91 tables, repeating the full upstream scientific comparison requires additional source material and the original workflow. The standard verifier checks the release and consistency of recorded evidence. A matching hash confirms file identity only.

The export checked 95 initial comparison logs. Of those, 24 contained all rows and 71 contained only exceptions after storage cleanup. A zero-row exceptions file can occur when the original review found no discrepancies. The exporter also verified 41 complete follow-up logs and the associated reviewed files. Some logs predate a final decision. Original flags remain in the history even when a later review accepted the source. The initial author-benchmark records include 57 reported, 74 without a matching published benchmark and 2 pending. Shared-download keys and local paths are omitted.

With separately supplied evidence, check any source file or a saved comparison log. The source index starts at 1 in the dashboard source list. The phase is `initial` or `followup`.

```sh
python3 -B dashboard/review/verify.py --source 67 1 "$src/validation_virtual_chemist.xlsx"
python3 -B dashboard/review/verify.py --log 67 initial "$src/row-comparison.jsonl"
```

The log checker verifies the saved SHA-256, unique row indices, allowed statuses and row totals. A complete log must cover every index. An exceptions log must contain only discrepancies. No source script is executed.

## Maintainer export

`export_review.py` rebuilds `data.js` from the retained review workspace. It needs the local classification, inventory, decisions, original logs, retention records, repair files and the notes in the decision register. Reviewers can use the checked-in snapshot without this workspace. The export reads several gigabytes of evidence and must use the storage guard in the original workspace. It does not modify the release or send files. For later snapshots, review the dated inputs and expected totals in the verifier and tests.

