"""Compare acquisition policies with identical initial observations and budgets."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import defaultdict
from functools import lru_cache
import json
from random import Random
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from engine import error, predictions, require, save, sources
from responses import load
from screens import cernak_conditions

SEEDS = list(range(42, 62))
METHODS = ("model", "greedy", "control")


def replay(kernel, y, budget, start, seed, policy):
    """Only y[picked] is visible while choosing the next experiment."""
    order = np.random.default_rng(seed).permutation(len(y))
    picked = list(order[:start])
    while len(picked) < budget:
        if policy == "control":
            picked.append(order[len(picked)])
            continue
        cross = kernel[picked]
        weights = np.linalg.solve(cross[:, picked] + .03*np.eye(len(picked)), cross)
        obs = y[picked]
        score = (obs-obs.mean()) @ weights
        if policy == "model":
            std = np.sqrt(np.maximum(0, 1-(cross * weights).sum(0)))
            score += 1.96*max(obs.std(), .01)*std
        score[picked] = -np.inf
        picked.append(int(score.argmax()))
    require(len(set(picked)) == budget, "Repeated acquisition")
    return np.maximum.accumulate(y[picked]), picked


def campaign(n, x, y, groups):
    budget, start = (25, 5) if n == 59 else (5, 2)
    details = {}
    for g in sorted(set(groups)):
        ix = np.flatnonzero(groups == g)
        require(len(ix) >= budget, "Insufficient candidate pool")
        z = np.column_stack([np.ones(len(ix)), x[ix]]).astype("f")
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        # Lazy dot products avoid a quadratic allocation on the largest panels.
        class Kernel:
            def __getitem__(self, picked):
                return (z[picked] @ z.T).astype(float)
        trials = []
        for seed in SEEDS:
            values = {}
            for m in METHODS:
                curve, sel = replay(Kernel(), y[ix], budget, start, seed, m)
                values[m] = dict(curve=curve if n == 59 else y[ix].max()-curve, picks=ix[sel])
            require(all(np.array_equal(v["picks"][:start], values["control"]["picks"][:start])
                        for v in values.values()), "Unpaired start")
            trials.append(values)
        details[str(g)] = trials
    summary = {m: np.mean([[trial[m]["curve"][-1] for trial in group]
                            for group in details.values()], axis=0) for m in METHODS}
    save(f"{n}-sequential_optimization", dict(method="Adaptive upper confidence bound",
        control="Random acquisition", scores={k: v.mean() for k, v in summary.items()},
        paired=summary, seeds=SEEDS, panels=len(details), test=len(y), budget=budget,
        start=start, trials=details, alternative="Greedy posterior mean"))


@lru_cache(None)
def solvent(s):
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=64).GetFingerprintAsNumPy(
        Chem.MolFromSmiles(s)).astype(float)


def flow(n, seed=42):
    columns = ["SM", "Product 2", "Product 3"] if n == 59 else ["SM", "Product"]
    data = pq.read_table(sources(n)[0], columns=["record_id", "inputs_json", "targets_json",
                                                "context_json", "native_json"]).to_pylist()
    recipes = defaultdict(list)
    features, targets, ids, groups = [], [], [], []
    repaired = 0
    for i, row in enumerate(data):
        a, t, c = [json.loads(row[k + "_json"]) for k in ("inputs", "targets", "context")]
        if n == 60 and c["experiment"] == 6:
            source = json.loads(row["native_json"])
            require(source["SOLVENT B NAME"] == "Cyclohexane" and a["SOLVENT B SMILES"] == "CC(O)C",
                    "Unexpected solvent")
            a["SOLVENT B SMILES"] = "C1CCCCC1"
            repaired += 1
        f, temp, rt = a["SolventB%"], (a["temperature_c"]-175)/50, a["residence_time_min"]
        require(0 <= f <= 1, "Solvent proportion")
        a1, a2 = (a["SOLVENT " + letter + " SMILES"] for letter in ("A", "B"))
        mix = (1-f)*solvent(a1) + f*solvent(a2)
        features.append(np.r_[mix, temp*mix, rt/15*mix, temp, rt/15, temp**2, (rt/15)**2, f*(1-f)])
        targets.append([t[k] for k in columns])
        groups.append(c["experiment"])
        recipes[(a1, a2, f, temp, round(rt, 1))].append(i)
        ids.append(row["record_id"])
    require(repaired == (31 if n == 60 else 0), "Unexpected correction count")
    x, y, g = np.stack(features), np.array(targets), np.array(groups)
    units = sorted(set(g))
    Random(42).shuffle(units)
    output = {k: np.full_like(y, np.nan) for k in ("model", "control", "trees")}
    folds = []
    for j in range(5):
        te = np.isin(g, units[j::5])
        held = set(map(tuple, x[te].round(7)))
        tr = np.array([tuple(r) not in held for r in x.round(7)])
        require(not np.any(te & tr), "Shared setting")
        output["model"][te] = Ridge(alpha=2).fit(x[tr], y[tr]).predict(x[te])
        output["trees"][te] = ExtraTreesRegressor(n_estimators=100, random_state=seed).fit(
            x[tr], y[tr]).predict(x[te])
        output["control"][te] = np.median(y[tr], axis=0)
        folds.append(dict(test_groups=units[j::5], train=int(tr.sum()), test=int(te.sum())))
    key = f"{n}-product_distribution"
    proof = predictions(key, ids, **{f"{m}-{k}": p[:, i] for m, p in output.items()
                                      for i, k in enumerate(columns)})
    scores = {k: {m: error(y[:, i], p[:, i])["mae"] for m, p in output.items()}
              for i, k in enumerate(columns)}
    save(key, dict(method="Solvent features + ridge", control="Training component median",
                   scores=scores, folds=folds, corrected=repaired, **proof))
    if n == 59:
        require(len(recipes) == 810, "Unexpected setting count")
        xx, yy = [], []
        for rec, rows in sorted(recipes.items()):
            temp, rt = rec[-2:]
            _, p2, p3 = y[rows].mean(0)
            total = p2+p3
            yy.append(5*total + (p2/total if total else 0) - 3*temp - .05*rt)
            v = x[rows].mean(0)
            v[128:192] = v[:64]*rt/15
            v[193], v[195] = rt/15, (rt/15)**2
            xx.append(v)
        campaign(n, np.stack(xx), np.array(yy), np.zeros(len(xx), dtype=int))
    else:
        ramps(x, y[:, 1], g, units)


def ramps(x, y, groups, order):
    te = np.isin(groups, order[:2])
    z = np.column_stack([np.ones(len(x)), x])
    trials = []
    for seed in SEEDS:
        pool = list(np.random.default_rng(seed).permutation(order[3:]))
        trial = {}
        for policy in METHODS:
            chosen = [order[2]]
            curve = []
            for i in range(5):
                tr = np.isin(groups, chosen)
                require(not np.any(te & tr), "Acquired a test ramp")
                covariance = np.linalg.inv(z[tr].T @ z[tr] + 2*np.eye(z.shape[1]))
                pred = z @ covariance @ z[tr].T @ y[tr]
                curve.append(float(np.mean((pred[te]-y[te])**2)))
                if i == 4:
                    break
                values = ((z @ covariance)*z).sum(1) if policy == "model" else pred
                options = [j for j in pool if j not in chosen]
                chosen.append(options[0] if policy == "control" else
                              max(sorted(options), key=lambda k: values[groups == k].mean()))
            trial[policy] = dict(curve=curve, picks=chosen)
        trials.append(trial)
    save("60-sequential_optimization", dict(method="Adaptive ramp variance", control="Random ramps",
        scores={m: np.mean([t[m]["curve"][-1] for t in trials]) for m in METHODS}, trials=trials,
        seeds=SEEDS, held_out=order[:2], budget=5, start=1, test=int(te.sum())))


if __name__ == "__main__":
    flow(59)
    flow(60)
    for name in ("minot", "cernak"):
        _, df, x = load(name)
        if name == "cernak":
            x = cernak_conditions(df, x)
        for n in ([58] if name == "cernak" else [53, 54, 55, 56]):
            keep = np.ones(len(df), bool) if n == 58 else df.source_table == n
            campaign(n, x[keep], 100*df.target_fraction.to_numpy()[keep], df.group_id.to_numpy()[keep])
