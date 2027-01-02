"""Independently recalculate release scores, then add a linear fit on identical inputs."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.linear_model import Ridge
from engine import OUT, error, ids_digest, predictions, require, save, sha
from responses import load


def check(root, name, number):
    key = f"{number}-yield_conversion"
    report = json.loads((root / f"{key}.json").read_text())
    path = root / f"{key}.csv"
    require(sha(path) == report["predictions_sha256"], "Changed predictions")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    p = {r["record_id"]: float(r["prediction"]) for r in rows}
    _, df, bits = load(name)
    ids = df.record_id[df.split == "test"].tolist()
    require(len(rows) == len(ids) and set(p) == set(ids) and
            ids_digest(ids) == report["test_sha256"], "Wrong held-out population")
    y = 100*df.target_fraction.to_numpy()
    x = vstack([csr_matrix(chunk.astype(np.float32)) for chunk in
                np.array_split(bits, 1 + len(bits)//4096)], format="csr")
    del bits
    scores = {}
    pred = {}
    for label, cohort in df.groupby("cohort"):
        tr, te = [cohort.index[cohort.split == part].to_numpy() for part in ("train", "test")]
        outputs = [p[k]*100 for k in cohort.loc[te, "record_id"]]
        for method, guesses in [("model", outputs), ("control", np.median(y[tr]))]:
            actual = error(y[te], guesses)
            old = report["scores"][label][method]
            require(actual["count"] == old["count"] and
                    all(abs(actual[k]-old[k]) < 1e-8 for k in ("mae", "rmse")), "Mismatch")
        model = Ridge(alpha=10, solver="lsqr", max_iter=120, tol=1e-5).fit(x[tr], y[tr])
        values = model.predict(x[te])
        pred.update(zip(cohort.loc[te, "record_id"], values, strict=True))
        scores[label] = error(y[te], values)
    suffix = key + "-comparison"
    proof = predictions(suffix, ids, prediction=[pred[k]/100 for k in ids])
    save(suffix, dict(method="SynRFP + ridge", task_id=key, scores=scores,
                      verified=report["predictions_sha256"], **proof))


if __name__ == "__main__":
    for group, table in [("minot", 53), ("bh", 13), ("cernak", 58), ("uspto", 15)]:
        check(Path(sys.argv[1]), group, table)
