"""Shared S3 training, prediction records and run manifests. No test targets in fit()."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import csv
import hashlib
import json
import os
from pathlib import Path
from importlib.metadata import version

import numpy as np
from evidence import require, sha
from verify import RELEASE, registry, snapshot

WORK = Path("work")
OUT = Path(os.getenv("S3_OUT", "results")) / os.getenv("SLURM_JOB_ID", "local")
OUT.mkdir(exist_ok=True, parents=True)
SEEDS = (17, 29, 43)


def sources(number):
    item = snapshot()["tables"][number - 1]
    paths = []
    for entry in registry()[0][item["id"]]["files"]:
        path = RELEASE / entry["path"]
        require(sha(path) == entry["sha256"], f"Wrong source for #{number}")
        paths.append(path)
    return paths


def save(key, data):
    data = dict(data, job=OUT.name, id=key, versions={p: version(p) for p in
                ("numpy", "torch", "scikit-learn", "rdkit", "pyarrow", "synkit", "synrfp")},
                scripts={str(p.relative_to(_SCRIPT)): sha(p) for p in sorted(_SCRIPT.rglob("*.py"))})
    path = OUT / (key + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda v: v.tolist()))
    tmp.replace(path)
    print(key, data["scores"])


def ids_digest(ids):
    return hashlib.sha256(json.dumps(sorted(map(str, ids))).encode()).hexdigest()


def predictions(key, ids, **outputs):
    require(len(set(ids)) == len(ids) > 0, "Missing or repeated IDs")
    path = OUT / (key + ".csv")
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", *outputs])
        for k, *row in zip(ids, *outputs.values(), strict=True):
            require(np.isfinite(row).all(), "Invalid prediction")
            writer.writerow([k, *row])
    return dict(test=len(ids), test_sha256=ids_digest(ids), predictions_sha256=sha(path))


def split_groups(groups, split):
    seen = {}
    for g, part in zip(groups, split, strict=True):
        require(seen.setdefault(g, part) == part, "Group crosses partitions")
    require(set(split) == {"train", "test", "validation"}, "Incomplete split")


def partition(group):
    # Retain the pilot's hash test fifth. Reserve a disjoint tenth for validation.
    k = int(hashlib.sha256(("42:" + group).encode()).hexdigest()[:12], 16) % 10
    return "test" if k % 5 == 0 else "validation" if k == 1 else "train"


def fit(x, train, y_train, valid, y_valid, test, name, seed=42):
    """Select only by validation MSE. Batch inputs to bound host memory."""
    import torch
    from torch import nn
    torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", 1))))
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    tr, va, te = (np.array(i, dtype=int, copy=True) for i in (train, valid, test))
    require(min(map(len, (tr, va, te))) > 0 and
            len(set(np.concatenate([tr, va, te]))) == len(tr)+len(va)+len(te), "Split overlap")
    mu, sd = float(y_train.mean()), float(y_train.std()) or 1.
    y = torch.tensor((y_train - mu) / sd, dtype=torch.float32)
    target = torch.tensor((y_valid - mu) / sd, dtype=torch.float32)
    features = torch.from_numpy(np.ascontiguousarray(x))
    net = nn.Sequential(nn.Linear(x.shape[1], 512), nn.ReLU(), nn.Linear(512, 1))
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.0001)
    history = []
    best = float("inf")

    @torch.no_grad()
    def predict(indices):
        net.eval()
        return torch.cat([net(features[j].float()).flatten()
                          for j in torch.as_tensor(indices).split(2048)])

    for epoch in range(1, 201):
        net.train()
        for batch in torch.randperm(len(tr)).split(256):
            opt.zero_grad(set_to_none=True)
            pred = net(features[torch.as_tensor(tr)[batch]].float()).flatten()
            loss = nn.functional.mse_loss(pred, y[batch])
            loss.backward()
            opt.step()
        val = float(nn.functional.mse_loss(predict(va), target))
        require(np.isfinite(val), "Nonfinite validation MSE")
        history.append(val)
        if val < best:
            best, chosen = val, epoch
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - chosen >= 15:
            break
    net.load_state_dict(state)
    path = OUT / f"{name}-{seed}.pt"
    torch.save(dict(weights=state, mean=mu, std=sd), path)
    info = dict(seed=seed, chosen=chosen, validation_mse=history, mean=mu, std=sd,
                train=len(tr), validation=len(va), test=len(te), checkpoint=sha(path))
    return predict(te).numpy().astype(float) * sd + mu, info


def error(y, p):
    return dict(mae=float(np.abs(y-p).mean()), rmse=float(np.sqrt(np.mean((y-p)**2))),
                count=len(y))
