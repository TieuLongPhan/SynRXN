"""S4 exploratory comparison of paired reaction representations and label levels.

No refits. Without --work the public check verifies aggregate results against S3.
With --work the check also verifies the private ledgers and repeats the bootstrap.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
S3 = HERE.parents[1] / "s3/extension.js"
OUTPUT = HERE / "views.json"
SEEDS = {"primary": 42, "repeat": 42, "17": 17, "29": 29, "43": 43}
TASKS = {"classification": "Macro F1", "clustering": "Adjusted Rand index"}
PAIRS = [(73, 74, "Schneider"), (76, 77, "Template classes"), (78, 79, "USPTO-50K")]
LEVELS = {72: ("ECReact", ["ec1", "ec2", "ec3"]),
          75: ("SynTemp", ["label_0", "label_1", "label_2"])}
DRAWS = 2000


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def manifest():
    text = S3.read_text(encoding="utf-8").removeprefix("window.S3Extra = ").rstrip(";\n")
    rows = {r["id"]: r for r in json.loads(text)["added"] if r["batch"] == "class16"}
    check(len(rows) == 16, "Expected 16 S3 evaluations")
    return rows


def get(rows, n, task):
    row = rows[f"{n}-reaction_{task}"]
    check(row["stage"] == ("Check first" if n == 74 else "Compared"), "S3 status changed")
    return row


def expected(score, trial):
    if trial == "primary":
        return [score[k] for k in ("model", "control", "alt")]
    if trial == "repeat":
        return score["replication"]["repeat"]
    return [score["seeds"][k][trial] for k in ("models", "controls", "alternatives")]


def delta_summary(deltas):
    sign = lambda v: (v > 0) - (v < 0)
    return dict(delta=deltas["42"], seed_deltas=deltas,
                stable=len({sign(x) for x in deltas.values()}) == 1)


def table_info(rows, n):
    row = get(rows, n, "classification")
    d = row["details"][0]
    e = d["evidence"]
    return dict(table=n, records=d["records"], test=d["test"], groups=e["test_groups"],
                invalid_test=e["feature"]["invalid_test"], split_sha256=e["split_sha256"],
                test_sha256=e["test_sha256"])


def load_table(rows, n, work):
    """Read and verify all released split assignments and all five fits for both tasks."""
    info = table_info(rows, n)
    path = work / f"{n}-split.npz"
    check(digest(path.read_bytes()) == info["split_sha256"], f"Changed split for table {n}")
    with np.load(path, allow_pickle=False) as archive:
        d = {name: archive[name] for name in ("ids", "roots", "y", "train", "valid", "test", "overlap")}
    ids, roots, y, test = d["ids"], d["roots"], d["y"], d["test"]
    check(len(ids) == info["records"] and len(test) == info["test"], "Wrong split counts")
    check(len(np.unique(ids)) == len(ids), "Duplicate split-qualified ID")
    parts = np.empty(len(ids), dtype=np.int8)
    assigned = np.zeros(len(ids), dtype=np.int8)
    for code, name in enumerate(("train", "valid", "test", "overlap")):
        parts[d[name]] = code
        np.add.at(assigned, d[name], 1)
    check((assigned == 1).all(), "Rows missing from, or duplicated across, splits")
    check(len(np.unique(roots[test])) == info["groups"], "Wrong group count")
    # Overlaps belong to a held-out group, but never enter any fit or score.
    check(np.isin(roots[d["overlap"]], roots[test]).all(), "Invalid overlap exclusion")
    coarse = np.minimum(parts, 2)
    check(np.array_equal(coarse, coarse[roots]), "Training and holdout groups overlap")
    out = dict(ids=ids, roots=roots, y=y, parts=parts, test=test)
    for task in TASKS:
        row = get(rows, n, task)
        e = row["details"][0]["evidence"]
        check(e["trial_seeds"] == SEEDS and e["split_sha256"] == info["split_sha256"], "Unmatched fits")
        check(e["test_sha256"] == info["test_sha256"] == e["repeat_test_sha256"], "Unmatched IDs")
        check(e["test_groups"] == info["groups"] and e["test_rows"] == len(test), "Wrong test membership")
        labels = LEVELS[n][1] if n in LEVELS else ["label"]
        check(len(labels) == len(row["scores"]) == y.shape[1], "Wrong number of levels")
        for trial, seed in SEEDS.items():
            base = work / f"{n}-{task}-{trial}"
            fingerprints = e["outputs"][trial]
            meta = json.loads(base.with_suffix(".json").read_text())
            check(meta == e["settings"][trial] and meta["seed"] == seed, "Wrong fit or seed")
            history = {k: v for k, v in meta.items() if k not in ("trial", "job")}
            check(digest(json.dumps(history, sort_keys=True).encode()) == fingerprints["fit_history"],
                  "Changed fit history")
            path = base.with_suffix(".npz")
            check(digest(path.read_bytes()) == fingerprints["predictions.npz"], f"Changed predictions in {path.name}")
            with np.load(path, allow_pickle=False) as archive:
                for name in ("ids", "roots", "y"):
                    check(np.array_equal(archive[name], d[name][test]), f"Incorrect {name} in {path.name}")
                check(digest(archive["ids"].tobytes()) == info["test_sha256"] == fingerprints["test_ids"],
                      "Test ID digest mismatch")
                pred = archive["pred"]
            check(pred.shape == (len(labels), 3, len(test)), "Prediction count differs")
            for j, (label, score) in enumerate(zip(labels, row["scores"])):
                check(score["label"].split()[0] == label, "Changed label order")
                k = e["metrics"][label]["k"]
                check(((pred[j] >= 0) & (pred[j] < k)).all(), "Invalid predicted label")
                values = [float(adjusted_rand_score(y[test, j], p)) if task == "clustering" else
                          float(f1_score(y[test, j], p, labels=range(k), average="macro", zero_division=0))
                          for p in pred[j]]
                check(np.allclose(values, expected(score, trial), rtol=0, atol=1e-12), "S3 rescore mismatch")
            if trial == "primary":
                out[task] = pred[:, 0, :].copy()
            elif trial == "repeat":
                check(fingerprints == e["outputs"]["primary"], "Repeat evidence changed")
                check(np.array_equal(out[task], pred[:, 0, :]), "Repeat assignment changed")
        print("Verified", row["id"], len(test), "test rows and five trials", flush=True)
    return out


def align(a, b):
    """Match IDs before checking label, split and whole partition equality."""
    def ordered(d):
        order = np.argsort(d["ids"])
        _, first, inv = np.unique(d["roots"][order], return_index=True, return_inverse=True)
        return d["ids"][order], d["y"][order], d["parts"][order], first[inv]
    for name, x, y in zip(("IDs", "labels", "splits", "groups"), ordered(a), ordered(b)):
        check(np.array_equal(x, y), f"Paired source {name} differ")
    ia, ib = [np.argsort(d["ids"][d["test"]]) for d in (a, b)]
    check(np.array_equal(a["ids"][a["test"]][ia], b["ids"][b["test"]][ib]), "Unmatched held-out IDs")
    return ia, ib


def estimator(y, a, b, k):
    """Return weighted differences in macro F1 and ARI on the same resampled rows."""
    y = y.astype(np.intp)
    cls, clu = [[p.astype(np.intp) for p in (a[t], b[t])] for t in TASKS]
    cells = [np.unique(y * k + p, return_inverse=True)[1] for p in clu]
    correct = [p == y for p in cls]

    def ordered_pairs(counts):
        return np.sum(counts * (counts - 1.))

    def calculate(weights):
        classes = np.bincount(y, weights, minlength=k)
        n = classes.sum()
        total = n * (n - 1)
        positives = ordered_pairs(classes)
        f1 = []
        ari = []
        for i in range(2):
            tp = np.bincount(y, weights * correct[i], minlength=k)
            denominator = classes + np.bincount(cls[i], weights, minlength=k)
            f1.append(np.mean(2 * tp / np.maximum(denominator, 1)))
            same_cluster = ordered_pairs(np.bincount(clu[i], weights))
            same_both = ordered_pairs(np.bincount(cells[i], weights))
            chance = positives * same_cluster / total
            denominator = (positives + same_cluster) * .5 - chance
            ari.append((same_both - chance) / denominator if denominator else 1.)
        return f1[0] - f1[1], ari[0] - ari[1]

    return calculate


def bootstrap(pair, a, b):
    ia, ib = align(a, b)
    indices = a["test"][ia]
    group = np.unique(a["roots"][indices], return_inverse=True)[1]
    n = pair["groups"]
    check(n == group.max() + 1, "Wrong bootstrap group count")
    calculate = estimator(a["y"][indices, 0],
                          {t: a[t][0, ia] for t in TASKS}, {t: b[t][0, ib] for t in TASKS}, pair["k"])
    check(np.allclose(calculate(np.ones(len(indices))), [pair[t]["delta"] for t in TASKS],
                      rtol=0, atol=1e-12), "Weighted estimator disagrees with S3")
    rng = np.random.default_rng(pair["bootstrap_seed"])
    draws = np.empty((DRAWS, 2))
    for i in range(DRAWS):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        weights = counts[group].astype(float)
        draws[i] = calculate(weights)
        if i == 0:
            # Check the grouped counting shortcut independently on a fully expanded draw.
            take = np.repeat(np.arange(len(group)), weights.astype(int))
            y = a["y"][indices, 0][take]
            def direct(x, order):
                return np.array([f1_score(y, x["classification"][0, order[take]], labels=range(pair["k"]),
                                          average="macro", zero_division=0),
                                 adjusted_rand_score(y, x["clustering"][0, order[take]])])
            check(np.allclose(draws[i], direct(a, ia) - direct(b, ib), rtol=0, atol=1e-12),
                  "Grouped bootstrap differs from direct row expansion")
    check(np.isfinite(draws).all(), "Invalid bootstrap draw")
    return np.quantile(draws, [.025, .975], axis=0).T.tolist()


def repeat_matches(score):
    rep = score["replication"]
    check(rep["population"] == "Same test IDs" and rep["equal_scores"] and rep["all_files_equal"]
          and rep["original_evidence"] == rep["repeat_evidence"]
          and expected(score, "primary") == expected(score, "repeat"), "Unmatched seed 42 repeat")
    return True


def build(rows, work=None, saved=None):
    tables = {n: table_info(rows, n) for n in range(72, 80)}
    levels = []
    for n, (name, labels) in LEVELS.items():
        if work:
            load_table(rows, n, work)
        for task, metric in TASKS.items():
            row = get(rows, n, task)
            alternative = row["details"][0]["alternative"]
            for label, score in zip(labels, row["scores"], strict=True):
                deltas = {str(seed): expected(score, t)[0] - expected(score, t)[2]
                          for t, seed in SEEDS.items() if t != "repeat"}
                levels.append(dict(table=n, dataset=name, level=label, task=task, metric=metric,
                                   test=score["count"], model=score["model"], alternative=score["alt"],
                                   alternative_name=alternative, repeat_equal=repeat_matches(score),
                                   **delta_summary(deltas)))
    pairs = []
    for i, (left, right, name) in enumerate(PAIRS):
        a, b = tables[left], tables[right]
        check(all(a[x] == b[x] for x in ("records", "test", "groups")), "Mismatched cohorts")
        pair = dict(balanced=left, unbalanced=right, dataset=name, records=a["records"],
                    stage="Check first" if right == 74 else "Compared", test=a["test"], groups=a["groups"],
                    bootstrap_seed=42000 + left, draws=DRAWS)
        for task, metric in TASKS.items():
            first, second = (get(rows, n, task) for n in (left, right))
            k = first["details"][0]["evidence"]["metrics"]["label"]["k"]
            check(k == second["details"][0]["evidence"]["metrics"]["label"]["k"] == pair.setdefault("k", k),
                  "Different label vocabularies")
            x, y = first["scores"][0], second["scores"][0]
            deltas = {str(seed): expected(x, t)[0] - expected(y, t)[0]
                      for t, seed in SEEDS.items() if t != "repeat"}
            pair[task] = dict(metric=metric, balanced=x["model"], unbalanced=y["model"],
                              repeat_equal=repeat_matches(x) and repeat_matches(y), **delta_summary(deltas))
        pair["same_direction"] = pair["classification"]["delta"] * pair["clustering"]["delta"] > 0
        if work:
            intervals = bootstrap(pair, load_table(rows, left, work), load_table(rows, right, work))
        else:
            intervals = [saved["pairs"][i][t]["interval"] for t in TASKS]
        for task, interval in zip(TASKS, intervals, strict=True):
            limit = 1 if task == "classification" else 2
            check(len(interval) == 2 and all(math.isfinite(v) for v in interval)
                  and -limit <= interval[0] <= interval[1] <= limit, "Invalid bootstrap interval")
            pair[task]["interval"] = interval
        pairs.append(pair)

    evidence = dict(
        evaluations=16, levels_scored=24, trials_per_evaluation=5, prediction_files=80,
        scores_recomputed=360, input_sha256=digest(json.dumps(rows, sort_keys=True).encode()),
        tables=list(tables.values()), script_sha256=digest(Path(__file__).read_bytes()),
        verification="Compare split, output, test-ID and fit-history hashes to S3. Recompute every "
                     "primary, control and alternative score for seed 42, its repeat, and seeds 17, 29 and 43."
    )
    return dict(
        question="Does balancing the recorded reaction change classification and clustering in the same direction?",
        exploratory=True, pairs=pairs, levels=levels, evidence=evidence,
        interpretation=[
            "Positive paired differences favor the balanced view. The level comparisons on tables 72 "
            "and 75 instead subtract the S3 alternative from the primary model on that same level.",
            "The neural classifier learns from labeled training data. K-means clusters the test inputs "
            "without their labels and receives the declared class count. Compare directions, not score magnitudes.",
            "All paired test IDs, labels, group membership and split assignments match. Each 95% interval "
            "uses 2,000 paired draws of complete groups at seed 42, with the fitted predictions fixed.",
            "Stable means the difference has the same sign at seeds 42, 17, 29 and 43. A seed repeat "
            "measures reproducibility separately from sensitivity to other seeds.",
            "Schneider is diagnostic because table 74 requires a check. Its repeated reactions and "
            "reviewed iodine correction limit interpretation. No claim of general benefit or causality follows."
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Class16 work folder containing the saved S3 split and prediction files")
    parser.add_argument("--write", action="store_true", help="Publish a fully rescored views.json")
    args = parser.parse_args()
    if args.write and not args.work:
        parser.error("--write requires --work")
    if args.work:
        global np, f1_score, adjusted_rand_score
        import numpy as np
        from sklearn.metrics import adjusted_rand_score, f1_score
        check(shutil.disk_usage(HERE).free > 10 * 1024**3, "Preserve 10 GiB of free storage")
    saved = None if args.write else json.loads(OUTPUT.read_text(encoding="utf-8"))
    result = build(manifest(), args.work, saved)
    if args.write:
        check(shutil.disk_usage(HERE).free > 10 * 1024**3, "Preserve 10 GiB of free storage")
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
        saved = json.loads(OUTPUT.read_text(encoding="utf-8"))
    check(result == saved, "Stored analysis differs from the calculated report")
    print("Private row-level verification and paired bootstrap passed." if args.work else
          "Public S3 comparison passed. Recomputing the intervals requires --work.")
    for pair in result["pairs"]:
        print(pair["dataset"], pair["stage"], {t: (pair[t]["delta"], pair[t]["interval"]) for t in TASKS})


if __name__ == "__main__":
    main()
