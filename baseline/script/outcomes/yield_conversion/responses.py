"""Run the four prepared yield benchmarks through the original scorers."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from contextlib import redirect_stdout
import io
import json
import sys

import numpy as np
import pyarrow.parquet as pq

from engine import WORK, OUT, fit, predictions, require, save, error, split_groups
import yield_benchmarks as guide
import minot_benchmark as minot


def load(name):
    combined = name == "minot"
    path = WORK / ("minot.parquet" if combined else name + "-yield-clean.parquet")
    frame = pq.read_table(path).to_pandas()
    if combined:
        bits = np.frombuffer(b"".join(frame.pop("wl_bits")), dtype=np.uint8).reshape(-1, 256)
        frame["cohort"] = "Minot"
        frame = frame.rename(columns={"random_split": "split", "conversion_fraction": "target_fraction",
                                      "substrate_group": "group_id"})
    else:
        bits = np.load(WORK / (name + ".npy"))
    require(bits.shape == (len(frame), 256), "Missing fingerprints")
    split_groups(frame.group_id, frame.split)
    return path, frame, np.unpackbits(bits, axis=1)


def run(name, seed=42):
    path, frame, x = load(name)
    combined = name == "minot"
    key = str(53 if combined else guide.TABLE_NUMBERS[name]) + "-yield_conversion"
    scores, fits, by_pair = {}, {}, {}
    pred = np.full(len(frame), np.nan)
    y = frame.target_fraction.to_numpy()
    for i, (group, cohort) in enumerate(frame.groupby("cohort", sort=True)):
        tr, va, te = [cohort.index[cohort.split == split].to_numpy()
                      for split in ("train", "validation", "test")]
        pred[te], fits[group] = fit(x, tr, y[tr], va, y[va], te, f"{key}-{i}", seed)
        scores[group] = dict(model=error(y[te]*100, pred[te]*100),
                             control=error(y[te]*100, np.median(y[tr])*100))
        print(name, group, scores[group])
        if name == "cernak":
            for pair, sub in cohort.loc[te].groupby("group_id"):
                ids = sub.index
                by_pair[pair] = dict(model=error(y[ids]*100, pred[ids]*100),
                                     control=error(y[ids]*100, np.median(y[tr])*100))
    mask = (frame.split == "test").to_numpy()
    evidence = predictions(key, frame.record_id[mask].tolist(), prediction=pred[mask])
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        if combined:
            minot.score(path, OUT / (key + ".csv"), "random_split")
        else:
            guide.score(path, OUT / (key + ".csv"))
    original = json.loads(buffer.getvalue())
    for group, values in scores.items():
        check = original if combined else original[group]
        for label, ref in [("model", "model"), ("control", "training_median")]:
            for metric in ("mae", "rmse"):
                require(np.isclose(values[label][metric], check[ref][metric]), "Scorer mismatch")
    save(key, dict(method="SynRFP + MLP", scores=scores, fits=fits, original=original,
                   by_pair=by_pair, **evidence, coverage=1., population=len(y),
                   split="Release guide, separate fits per cohort", control="Training median",
                   caveat="SynRFP 2c0d4515. Historical Minot fingerprint revision unavailable."))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(arg)
