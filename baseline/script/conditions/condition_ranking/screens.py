"""Out-of-group ranking, native hit classification and chronological acquisition."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import defaultdict
import csv
import gzip
import json
from random import Random

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from engine import fit, predictions, require, save, sources
from responses import load


def labels(n):
    path, = sources(n)
    if n == 13:
        with gzip.open(path, "rt") as stream:
            return {r["sample_id"]: (int(json.loads(r["source_metadata_json"])["upstream_labels"]),
                                     tuple(r[k] for k in ("catalyst", "base", "solvent")))
                    for r in csv.DictReader(stream)}
    data = pq.read_table(path, columns=["record_id", "inputs_json", "targets_json"])
    return {r["record_id"]: (json.loads(r["targets_json"]).get("binary"), r["inputs_json"])
            for r in data.to_pylist()}


def cernak_conditions(frame, x):
    path, = sources(58)
    rows = pq.read_table(path, columns=["record_id", "inputs_json"])
    settings = {}
    for row in rows.to_pylist():
        a = json.loads(row["inputs_json"])
        temp = a["conditions"]["temperature"]["setpoint"]
        time = a["reaction_time"][0]
        settings[row["record_id"]] = (temp["value"]/50, time["value"]/12)
    return np.column_stack([x, [settings[k] for k in frame.record_id]]).astype("f")


def folds(n, frame):
    if n == 13:
        for name, d in frame.groupby("cohort"):
            yield name, [d.index[d.split == part].to_numpy() for part in ("train", "validation", "test")]
        return
    groups = sorted(set(frame.group_id))
    Random(42).shuffle(groups)
    k = min(5, len(groups))
    for i in range(k):
        # Rotate a second disjoint group fold for validation.
        te = frame.group_id.isin(groups[i::k])
        va = frame.group_id.isin(groups[(i+1) % k::k])
        yield str(i), [np.flatnonzero(mask) for mask in (~(te | va), va, te)]


def ranking(n, ids, groups, settings, y, scores):
    panels = defaultdict(lambda: defaultdict(list))
    for i in ids:
        panels[groups[i]][settings[i]].append(i)
    out, skipped = {}, {}
    for panel, recipes in panels.items():
        if n == 13 and any(len(rs) > 1 for rs in recipes.values()):
            skipped[panel] = "repeated triple"
            continue
        rows = [recipes[r] for r in sorted(recipes)]
        actual = np.array([y[r].mean() for r in rows])
        if len(rows) < 2 or not np.ptp(actual):
            skipped[panel] = "flat or singleton"
            continue
        result = {"control": actual.max() - actual.mean()}
        for name, pred in scores.items():
            best = np.argmax([pred[r].mean() for r in rows])
            result[name] = actual.max() - actual[best]
        out[panel] = dict(regret=result, settings=len(rows), wells=sum(map(len, rows)),
                          tied_best=int((actual == actual.max()).sum()))
    require(bool(out), "No informative panels")
    return {m: np.mean([p["regret"][m] for p in out.values()]) for m in ["control", *scores]}, out, skipped


def evaluate(n, frame, x, seed=42):
    frame = frame.reset_index(drop=True)
    if n == 58:
        x = cernak_conditions(frame, x)
    refs = labels(n)
    ids = frame.record_id.to_numpy()
    groups = frame.group_id.to_numpy()
    y = frame.target_fraction.to_numpy() * 100
    binary, settings = zip(*(refs[i] for i in ids))
    binary = np.array(binary)
    rank, success, history = {}, {}, {}
    s = {m: np.full(len(y), np.nan) for m in ("model", "ridge")}
    h = {m: np.full(len(y), np.nan) for m in ("model", "ridge", "control")}
    for fold, (tr, va, te) in folds(n, frame):
        require(set(groups[te]).isdisjoint(groups[tr]) and set(groups[va]).isdisjoint(groups[tr]),
                "Leaking panel")
        s["model"][te], history[fold] = fit(x, tr, y[tr]/100, va, y[va]/100, te, f"ranking-{n}-{fold}", seed)
        s["ridge"][te] = Ridge(alpha=10, solver="lsqr").fit(x[tr], y[tr]).predict(x[te])
        rank[fold] = dict(train=len(tr), validation=len(va), test=len(te))
        if n == 58:
            continue
        # The native binary fit has no validation-dependent parameters.
        learn = tr if n == 13 else np.concatenate((tr, va))
        if len(np.unique(binary[learn])) < 2 or (n == 13 and len(np.unique(binary[te])) < 2):
            success[fold] = dict(skip="one class", test=len(te))
            continue
        h["model"][te] = LogisticRegression(max_iter=1000).fit(
            x[learn], binary[learn]).predict_proba(x[te])[:, 1]
        h["ridge"][te] = Ridge(alpha=10, solver="lsqr").fit(x[learn], binary[learn]).predict(x[te])
        h["control"][te] = binary[learn].mean()
        success[fold] = dict(train=len(learn), test=len(te), positives=int(binary[te].sum()))
        if n == 13:
            success[fold]["ap"] = {m: average_precision_score(binary[te], p[te]) for m, p in h.items()}
    mask = np.flatnonzero(np.isfinite(s["model"]))
    require(len(mask) == (2453 if n == 13 else len(ids)), "Incomplete predictions")
    score, panels, skipped = ranking(n, mask, groups, settings, y, s)
    key = f"{n}-condition_ranking"
    proof = predictions(key, ids[mask], **{m: p[mask] for m, p in s.items()})
    save(key, dict(method="Rank by SynRFP + MLP response" + (" with temperature and time" if n == 58 else ""),
                   scores=score, control="Uniform expected regret",
                   folds=rank, panels=panels, skipped=skipped, **proof, fits=history))
    if n != 58:
        key = f"{n}-reaction_success"
        mask = np.flatnonzero(np.isfinite(h["model"]))
        if n == 13:
            score = {m: np.mean([v["ap"][m] for v in success.values() if "ap" in v]) for m in h}
        else:
            require(len(mask) == len(ids), "Missing out-of-fold predictions")
            score = {m: average_precision_score(binary, p) for m, p in h.items()}
        proof = predictions(key, ids[mask], **{m: p[mask] for m, p in h.items()})
        save(key, dict(method="WL + logistic regression", control="Training hit fraction per fold",
                       folds=success, scores=score, **proof))


def discover(frame, x):
    rows = pq.read_table(sources(29)[0], columns=["source_record_id", "targets_json"]).to_pylist()
    ref = {r["source_record_id"]: json.loads(r["targets_json"])["native_hit_label"] for r in rows}
    y = np.array([ref[k] for k in frame.record_id])
    groups = frame.group_id.to_numpy()
    phases = frame.source_table.to_numpy()
    positive = set(groups[(phases != 56) & (y == 1)])
    require(set(groups[phases == 56]).isdisjoint(groups[phases != 56]), "Seed overlaps acquisition")
    def acquire(method, seed):
        rng = np.random.default_rng(seed)
        training = list(np.flatnonzero(phases == 56))
        known, picks = set(), []
        for phase in (53, 54, 55):
            pool = np.flatnonzero(phases == phase)
            if method == "control":
                order = rng.permutation(pool)
            else:
                learner = LogisticRegression(max_iter=1000) if method == "model" else Ridge(
                    alpha=10, solver="lsqr")
                learner.fit(x[training], y[training])
                pred = (learner.predict_proba(x[pool])[:, 1] if method == "model"
                        else learner.predict(x[pool]))
                order = pool[np.argsort(-pred, kind="stable")]
            for i in order:
                if groups[i] in known:
                    continue
                training.append(i)
                picks.append(frame.record_id.iloc[i])
                if y[i]:
                    known.add(groups[i])
                if len(picks) % 50 == 0:
                    break
        require(len(set(picks)) == 150, "Incorrect budget")
        return dict(recovery=100*len(known)/len(positive), picks=picks)
    trials = {m: [acquire(m, s) for s in (range(42, 62) if m == "control" else [42])]
              for m in ("control", "model", "ridge")}
    save("29-new_reactivity_discovery", dict(method="WL + logistic hit ranking", trials=trials,
        scores={m: np.mean([t["recovery"] for t in v]) for m, v in trials.items()},
        control="Random acquisition, 20 seeds", test=int((phases != 56).sum()), positives=len(positive)))


if __name__ == "__main__":
    _, frame, x = load("minot")
    discover(frame, x)
    for n in (53, 54, 55, 56):
        mask = frame.source_table == n
        evaluate(n, frame[mask], x[mask])
    for n, name in [(13, "bh"), (58, "cernak")]:
        _, frame, x = load(name)
        evaluate(n, frame, x)
