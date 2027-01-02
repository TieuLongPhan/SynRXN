"""Comparable controls for geometry and kinetics."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import csv
from functools import lru_cache
import json
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from engine import error, partition, predictions, require, save, sources, split_groups
from synrxn.metrics.primitives import geometry


def align(a, b):
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return a @ u @ vt


def midpoint(n):
    train = set()
    hold = []
    num = den = 0.
    with sources(n)[0].open() as stream:
        for r in csv.DictReader(stream):
            g = r.get("endpoint_group") or r["formula"]
            split = r.get("native_split") or ("test" if partition(g) == "test" else "train")
            if split not in ("train", "test"):
                continue
            a, b, t = [np.array(json.loads(r[k + "_positions_A"])) for k in ("reactant", "product", "ts")]
            require(a.shape == b.shape == t.shape and np.isfinite([a,b,t]).all(), "Invalid coordinates")
            a, b, t = [v - v.mean(0) for v in (a, b, t)]
            v = align(b, a) - a
            if split == "train":
                train.add(g)
                num += np.mean((align(t, a)-a)*v)
                den += np.mean(v*v)
            else:
                hold.append((g, r["source_record_id"], a, v, t))
    require(train.isdisjoint(r[0] for r in hold), "Repeated endpoints")
    w = float(np.clip(num/den, 0, 1))
    weights = {"model": .5, "control": 0., "fitted": w}
    truth = [r[-1] for r in hold]
    errors = {k: geometry(truth, [a + c*v for _, _, a, v, _ in hold],
                          unit="Å")["per_case_rmsd"] for k, c in weights.items()}
    key = f"{n}-ts_geometry"
    proof = predictions(key, [r[1] for r in hold], **errors)
    save(key, dict(method="Aligned endpoint midpoint", control="Aligned reactant", fitted_weight=w,
                   scores={k: float(np.mean(e)) for k, e in errors.items()}, **proof,
                   caveat="Ordered-atom RMSD. No validated permutation list supplied. CSV contains per-case errors."))


def kinetics(n):
    cols = ["derived_split", "source_record_id", "enzyme_sequence", "substrate_smiles",
            "target_log10_brenda_record", "native_cluster_40"]
    df = pq.read_table(sources(n)[0], columns=cols).to_pandas()
    split_groups(df.native_cluster_40, df.derived_split)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=True)

    @lru_cache(None)
    def mol(s):
        return gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype("f")

    tr, va, te = [np.flatnonzero(df.derived_split == part) for part in ("train", "validation", "test")]
    y = df.target_log10_brenda_record.to_numpy()
    vec = CountVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False, dtype=np.float32)
    vec.fit(df.enzyme_sequence.iloc[tr])
    seq = normalize(vec.transform(df.enzyme_sequence))
    x = hstack([normalize(csr_matrix(np.stack([mol(s) for s in df.substrate_smiles]))), seq], format="csr")
    trials = []
    best = float("inf")
    for alpha in (.1, 1., 10., 100.):
        ridge = Ridge(alpha=alpha, solver="lsqr", tol=1e-5, max_iter=150).fit(x[tr], y[tr])
        loss = error(y[va], ridge.predict(x[va]))["mae"]
        trials.append(dict(alpha=alpha, validation_mae=loss))
        if loss < best:
            best, selected, chosen = loss, ridge, alpha
    neighbors = []
    for start in range(0, len(te), 128):
        similarity = (x[te[start:start+128]] @ x[tr].T).toarray()
        idx = np.argsort(-similarity, kind="stable")[:, :5]
        neighbors.extend(y[tr][idx].mean(1))
    p = dict(model=selected.predict(x[te]), control=np.full(len(te), np.median(y[tr])), knn=neighbors)
    key = f"{n}-enzyme_kinetic_parameters"
    proof = predictions(key, df.source_record_id.iloc[te].tolist(), **p)
    save(key, dict(method="Protein trigrams + Morgan counts + ridge", control="Training median",
                   scores={k: error(y[te], v) for k, v in p.items()}, trials=trials,
                   alpha=chosen, train=len(tr), validation=len(va), **proof,
                   split="Release 40% sequence clusters. No pH or temperature. Retained log targets."))


if __name__ == "__main__":
    for number in (32, 33):
        midpoint(number)
    for number in (16, 18):
        kinetics(number)
