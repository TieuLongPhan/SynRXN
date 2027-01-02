"""Independent aldol and Michael models. Freeze the aldol fits across all external tests."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import Counter
from functools import lru_cache
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from sklearn.ensemble import ExtraTreesRegressor

from engine import (SEEDS, error, fit, ids_digest, predictions, require, save, sources)


def digest(value):
    return hashlib.blake2b(repr(value).encode(), digest_size=8).digest()


def neighborhoods(mol):
    # WL refinement with absolute stereochemistry and bond types in the labels.
    atoms = list(mol.GetAtoms())
    labels = [digest((a.GetAtomicNum(), a.GetFormalCharge(), a.GetDegree(), a.GetIsAromatic(),
                      a.GetTotalNumHs(), a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else ""))
              for a in atoms]
    yield labels
    for _ in range(2):
        labels = [digest((labels[a.GetIdx()], sorted(
            (b.GetBondTypeAsDouble(), int(b.GetStereo()), labels[b.GetOtherAtomIdx(a.GetIdx())])
            for b in a.GetBonds()))) for a in atoms]
        yield labels


@lru_cache(None)
def block(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    bits = np.zeros(512, dtype="f")
    for labels in neighborhoods(mol):
        for v in labels:
            bits[int.from_bytes(v, "big") % 512] = 1
    return Chem.MolToSmiles(mol), bits


def read(n):
    path, = sources(n)
    data = pq.read_table(path, columns=["record_id", "split", "inputs_json", "context_json", "targets_json"])
    for row in data.to_pylist():
        inp = json.loads(row["inputs_json"])
        # Do not read product structure, energy estimates or publication ID as features.
        materials = [inp[k] for k in ("reactant_1_canonical_smiles", "reactant_2_canonical_smiles",
                                       "cat_1_canonical_smiles")]
        settings = sorted(str(v) for k, v in inp.items() if v and
                          k.lower().startswith(("solvent", "additive", "s12_a12_smiles")))
        with rdBase.BlockLogs():
            fields = [block(x) for x in materials + [".".join(settings)]]
        require(all(fields[:3]), f"Invalid core input {row['record_id']}")
        pair = tuple(sorted(f[0] for f in fields[:2]))
        doi = (json.loads(row["context_json"]).get("doi") or "").strip().lower()
        missing = fields[-1] is None
        x = np.concatenate([f[1] if f else np.zeros(512) for f in fields] +
                           [[(float(inp["temperature"])-25)/50, int(missing)]]).astype("f")
        y = abs(float(json.loads(row["targets_json"])["abs_ee" if n == 61 else "p1_ee"]))
        part = row["split"] if n < 63 else f"external-{n}"
        yield row["record_id"], part, pair, doi, x, y, missing


def run(n):
    data = list(read(n))
    if n == 61:
        for panel in (63, 64, 65):
            data.extend(read(panel))
    tests = [r for r in data if r[1] not in ("train", "validation")]
    pairs = {r[2] for r in tests}
    publications = {r[3] for r in tests if r[1].startswith("external") and r[3]}
    dev = [r for r in data if r[1] in ("train", "validation") and r[2] not in pairs and
           r[3] not in publications]
    valid_pairs = {r[2] for r in dev if r[1] == "validation"}
    keep = [r for r in dev if r[1] != "train" or r[2] not in valid_pairs] + tests
    ids, parts, groups, dois, x, y, missing = zip(*keep)
    x, y, ids = np.stack(x), np.asarray(y), np.asarray(ids)
    tr, va = [np.flatnonzero(np.array(parts) == p) for p in ("train", "validation")]
    te = np.arange(len(keep)-len(tests), len(keep))
    require(set(groups[i] for i in tr).isdisjoint(valid_pairs | pairs), "Pair crosses splits")
    print(n, Counter(parts), "removed", len(data)-len(keep))
    models, fits = {"control": np.full(len(te), np.median(y[tr]))}, {}
    for seed in SEEDS:
        models[str(seed)], fits[seed] = fit(x, tr, y[tr], va, y[va], te, f"ee-{n}", seed)
        trees = ExtraTreesRegressor(n_estimators=100, random_state=seed, max_features=.15)
        models[f"trees-{seed}"] = trees.fit(x[tr], y[tr]).predict(x[te])
    for panel in sorted(set(parts[i] for i in te)):
        mask = np.array(parts)[te] == panel
        target = n if panel == "test" else int(panel.split("-")[-1])
        key = f"{target}-enantioselectivity"
        scores = {m: error(y[te][mask], p[mask]) for m, p in models.items()}
        proof = predictions(key, ids[te][mask], **{k: p[mask] for k, p in models.items()})
        save(key, dict(method="Chirality-aware WL + MLP", control="Training median",
                       scores=scores, fits=fits, **proof, source_model=n, train_sha256=ids_digest(ids[tr]),
                       validation_sha256=ids_digest(ids[va]), removed=len(data)-len(keep),
                       unknown_publications=sum(not dois[i] for i in te[mask]),
                       masked_settings=sum(missing), split="Release test, jointly purged by substrate pair and known external DOI"))


if __name__ == "__main__":
    run(61)
    run(62)
