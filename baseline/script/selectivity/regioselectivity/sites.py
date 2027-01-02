"""Rank observed sites and candidate products separately. Keep every eligible test query."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import defaultdict
import csv
import gzip
import json
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier

from engine import partition, predictions, require, save, sources
from selectivity import neighborhoods


def products(mol):
    pin = Chem.MolFromSmiles("B1OC(C)(C)C(C)(C)O1")
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.GetTotalNumHs() < 1:
            continue
        idx = atom.GetIdx()
        candidate = Chem.RWMol(Chem.CombineMols(mol, pin))
        if atom.GetNumExplicitHs():
            candidate.GetAtomWithIdx(idx).SetNumExplicitHs(atom.GetNumExplicitHs()-1)
        candidate.AddBond(idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)
        try:
            Chem.SanitizeMol(candidate)
        except ValueError:
            continue
        yield idx, Chem.MolToSmiles(candidate)


def queries(n):
    if n == 12:
        with gzip.open(sources(n)[0], "rt") as f:
            for r in csv.DictReader(f):
                part = "test" if partition(r["chemical_split_group"]) == "test" else "train"
                sites = [int(v) for v in r["candidate_site_indices"].split(";")]
                truth = set(map(int, r["observed_site_indices"].split(";")))
                yield part, r["sample_id"], Chem.MolFromSmiles(r["substrate_smiles"]), sites, sites, truth
        return
    groups = defaultdict(set)
    split = {}
    data = pq.read_table(sources(n)[0], columns=["split", "inputs_json", "targets_json"])
    for r in data.to_pylist():
        p = json.loads(r["targets_json"])["product_smiles"]
        if not p:
            continue
        k = Chem.CanonSmiles(json.loads(r["inputs_json"])["substrate_smiles"])
        groups[k].add(Chem.CanonSmiles(p))
        if k not in split or r["split"] == "test" or (r["split"] == "validation" and split[k] != "test"):
            split[k] = r["split"]
    for k, truth in groups.items():
        mol = Chem.MolFromSmiles(k)
        with rdBase.BlockLogs():
            pairs = list(products(mol))
        yield split[k], k, mol, [i for i, _ in pairs], [p for _, p in pairs], truth


def features(mol, sites):
    blocks = list(neighborhoods(mol))
    x = np.zeros((len(sites), 1028))
    for j, idx in enumerate(sites):
        atom = mol.GetAtomWithIdx(idx)
        for labels in blocks:
            x[j, int.from_bytes(labels[idx], "big") % 1024] = 1
        x[j, -4:] = [atom.GetIsAromatic(), atom.GetDegree(), atom.GetTotalNumHs(),
                      sum(b.GetAtomicNum() != 6 for b in atom.GetNeighbors())]
    return x


def run(n, seed=42):
    train, labels, tests = [], [], []
    miss = 0
    for part, key, mol, sites, choices, truth in queries(n):
        x = features(mol, sites)
        if part == "train":
            if not set(choices) & truth:
                miss += 1
                continue
            train.extend(x)
            labels.extend(int(c in truth) for c in choices)
        elif part == "test":
            tests.append((key, mol, x, choices, truth))
    models = dict(model=LogisticRegression(max_iter=500, solver="liblinear", random_state=seed),
                  trees=ExtraTreesClassifier(n_estimators=100, random_state=seed))
    for m in models.values():
        m.fit(train, labels)
    hits = {name: [] for name in [*models, "control"]}
    for key, mol, x, options, truth in tests:
        if not len(options):
            for v in hits.values():
                v.append(0.)
            continue
        if n == 12:
            matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=100000)
            require(len(matches) < 100000, "Symmetry enumeration capped")
            answers = {frozenset(perm[i] for i in truth) for perm in matches}
        else:
            answers = {frozenset([p]) for p in truth}
        # A random top-one choice uses no knowledge of the true number of sites.
        hits["control"].append(np.mean([frozenset([c]) in answers for c in options]))
        for name, model in models.items():
            scores = model.predict_proba(x)[:, 1]
            guess = {c for c, p in zip(options, scores) if p >= .5} if n == 12 else set()
            hits[name].append(int(frozenset(guess or {options[int(scores.argmax())]}) in answers))
    key = f"{n}-regioselectivity"
    proof = predictions(key, [t[0] for t in tests], **hits)
    save(key, dict(method="Local WL atom logistic regression", control="Uniform eligible site, top one",
                   scores={k: 100*np.mean(v) for k, v in hits.items()}, training_candidates=len(train),
                   unsupported_training=miss, **proof,
                   caveat="CSV contains per-query hits and exact random expectations. Blank labels omitted."))


if __name__ == "__main__":
    run(12)
    run(57)
