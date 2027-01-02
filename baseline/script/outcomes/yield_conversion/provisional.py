"""Additional diagnostics for the author's 'Check first' entries. Never promote them here."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import json
import os
import sys

from repairs import hitea as hitea_inputs
from pathlib import Path
from random import Random

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.feature_extraction.text import HashingVectorizer

from engine import (error, fit, partition, predictions, require, save, sources)
from yield_benchmarks import fingerprint


def design():
    rows = pq.read_table(sources(25)[0], columns=["inputs_json", "targets_json"]).to_pylist()
    tests = defaultdict(set)
    training = []
    groups = set()
    excluded = Counter()
    @lru_cache(50000)
    def canonical(text):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            return None
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(molecule)

    with rdBase.BlockLogs():
        for r in rows:
            a = json.loads(r["inputs_json"])
            target = json.loads(r["targets_json"])["catalyst_smiles"]
            left, right = [canonical(a[k]) for k in ("reactants", "products")]
            catalyst = canonical(target) if target else None
            if not (left and right and catalyst):
                excluded["missing or unparseable"] += 1
                continue
            if any(catalyst == canonical(v) for v in (a["reagents"] or "").split(".") if v):
                excluded["explicit catalyst in context"] += 1
                continue
            pair = left + ">>" + right
            query = json.dumps([pair, a["reagents"], a["time_h"], a["desired_response_pct_interval"]])
            if partition(pair) == "test":
                tests[query].add(catalyst)
            else:
                groups.add(pair)
                training.append((query, catalyst))
    require(all(json.loads(k)[0] not in groups for k in tests), "Repeated transformation")
    vec = HashingVectorizer(analyzer="char", ngram_range=(3, 5), alternate_sign=False,
                            n_features=65536, lowercase=False, binary=True, dtype=np.float32)
    x = vec.transform([q for q, _ in training])
    gallery = [c for c, _ in Counter(t for _, t in training).most_common()]
    queries = list(tests)
    rng = np.random.default_rng(42)
    hits = defaultdict(list)
    for start in range(0, len(queries), 64):
        block = queries[start:start+64]
        sim = (vec.transform(block) @ x.T).toarray()
        for q, row in zip(block, sim):
            found = set()
            for j in np.argsort(-row, kind="stable"):
                found.add(training[j][1])
                if len(found) == 5:
                    break
            for name, guess in (("model", found), ("frequency", set(gallery[:5])),
                                ("control", {gallery[i] for i in rng.choice(len(gallery), 5, replace=False)})):
                hits[name].append(int(bool(tests[q] & guess)))
    key = "25-reaction_component_design"
    save(key, dict(method="Masked context, nearest training catalysts", control="Uniform candidate order",
                   scores={k: 100*np.mean(v) for k, v in hits.items()}, train=len(training),
                   excluded=dict(excluded), gallery=len(gallery), **predictions(key, queries, **hits),
                   caveat="Top five distinct training catalysts. Recovery of recorded choices only."))


def screen_groups(rows):
    parent = {}
    def root(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for r in rows:
        for k in ("notebook_id", "chemical_split_group", "duplicate_group", "reactants"):
            if r[k]:
                parent[root((k, r[k]))] = root(("screen", r["screen_id"]))
    ids = [root(("screen", r["screen_id"])) for r in rows]
    counts = Counter(ids)
    keys = sorted(counts)
    Random(42).shuffle(keys)
    sizes = [0]*5
    folds = {}
    for k in sorted(keys, key=counts.get, reverse=True):
        i = sizes.index(min(sizes))
        folds[k] = i
        sizes[i] += counts[k]
    return [folds[k] for k in ids]


def hitea(seed=42):
    path = Path(os.environ.get("HITEA_FIELDS", "../assays_hitea.json.gz"))
    aux = hitea_inputs.validate(path)
    with gzip.open(sources(14)[0], "rt") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(aux) == 39546, "HiTEA size")
    features, conditions, groups, targets, ids, splits, settings = [], [], [], [], [], [], []
    excluded = Counter()
    @lru_cache(None)
    def encode(left, right, catalysts):
        return fingerprint(left, catalysts, right)
    for r, fold in zip(rows, screen_groups(rows)):
        wave = json.loads(r["source_metadata_json"]).get("uv_wavelength_nm")
        raw = aux[r["sample_id"]]
        if not r["reactants"] or not r["products"] or not wave:
            excluded["missing endpoint or wavelength"] += 1
            continue
        if any(any(k.startswith(prefix) and not k.endswith("_eq") for k in raw)
               and not raw.get(prefix + "_eq") for prefix in ("catalyst_1", "catalyst_2")):
            excluded["unknown loading"] += 1
            continue
        catalysts = ".".join(sorted(set(s for k, s in raw.items() if k.endswith("_smiles") and s)))
        try:
            bits = encode(r["reactants"], r["products"], catalysts)
        except (ValueError, RuntimeError, AssertionError):
            excluded["graph parse"] += 1
            continue
        features.append(bits)
        factors = {k: str(v) for k,v in raw.items() if not k.endswith("_smiles")}
        conditions.append(dict(factors, wavelength=str(wave), reagent=r["reagents"]))
        splits.append(fold)
        ids.append(r["sample_id"])
        groups.append((r["screen_id"], r["chemical_split_group"], r["yield_measurement_type"], wave))
        settings.append(json.dumps(raw, sort_keys=True))
        targets.append(float(r["yield_pct"]))
    tr, va, te = [np.flatnonzero(mask) for mask in (np.array(splits)>1, np.array(splits)==1, np.array(splits)==0)]
    vec = DictVectorizer(dtype=np.float32)
    vec.fit([conditions[i] for i in tr])
    x = np.column_stack([np.stack(features), vec.transform(conditions).toarray()])
    y, ids = np.asarray(targets), np.array(ids)
    key = "14-yield_conversion"
    p, info = fit(x, tr, y[tr], va, y[va], te, key, seed)
    estimates = dict(model=p, ridge=Ridge(alpha=10, solver="lsqr").fit(x[tr], y[tr]).predict(x[te]),
                     control=np.full(len(te), np.median(y[tr])))
    scores = {m: error(y[te], out) for m, out in estimates.items()}
    by_wave = {}
    for wave in sorted(set(groups[i][-1] for i in te)):
        mask = [groups[i][-1] == wave for i in te]
        by_wave[str(wave)] = {k: error(y[te][mask], v[mask]) for k,v in estimates.items()}
    save(key, dict(method="SynRFP + recorded settings + MLP", control="Training median",
                   scores=scores, by_wave=by_wave, excluded=dict(excluded), fits=[info],
                   **predictions(key, ids[te], **estimates)))
    panels = defaultdict(lambda: defaultdict(list))
    for j, i in enumerate(te):
        panels[groups[i]][settings[i]].append(j)
    regrets = defaultdict(list)
    skip = Counter()
    for table in panels.values():
        ix = [table[s] for s in sorted(table)]
        measured = np.array([np.mean(y[te][a]) for a in ix])
        if len(ix) < 5 or not np.ptp(measured):
            skip["flat" if not np.ptp(measured) else "under five"] += 1
            continue
        regrets["control"].append(measured.max()-measured.mean())
        for name in ("model", "ridge"):
            choice = np.argmax([np.mean(estimates[name][a]) for a in ix])
            regrets[name].append(measured.max()-measured[choice])
    save("14-condition_ranking", dict(method="Rank by predicted UV area", control="Uniform expected regret",
        test=len(te), panels=len(regrets["model"]), skipped=dict(skip), excluded=dict(excluded),
        scores={k: np.mean(v) for k, v in regrets.items()}, paired=regrets))


if __name__ == "__main__":
    if sys.argv[1:] != ["design"]:
        hitea()
    if sys.argv[1:] != ["hitea"]:
        design()
