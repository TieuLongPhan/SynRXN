"""One fit per physical quantity. Never use sibling targets as inputs."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import gzip
import json
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger
from sklearn.linear_model import Ridge
from yield_benchmarks import fingerprint
from engine import (SEEDS, error, fit, ids_digest, partition, predictions, require, save,
                    sources, split_groups)

RDLogger.DisableLog("rdApp.*")
TARGETS = {
    35: ["barrier", "deltaHrxn", "deltaHrxn298", "deltaGrxn298", "log10_k_298"],
    51: ["activation_free_energy_kcal_mol", "reaction_free_energy_kcal_mol"],
    52: ["activation_free_energy_kcal_mol"], 80: ["ea", "dh"], 83: ["lograte"],
    84: ["Conversion"], 85: ["dh"],
}


def task(col):
    if col in ("ea", "activation_free_energy_kcal_mol", "barrier"):
        return "activation_barrier"
    if col in ("lograte", "log10_k_298"):
        return "reaction_rates"
    return "yield_conversion" if col == "Conversion" else "reaction_energetics"


@lru_cache(8192)
def canonical(text):
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


@lru_cache(2048)
def bits(left, right):
    return np.packbits(fingerprint(left, "", right))


@lru_cache(8192)
def graph_tokens(smiles):
    # Some double-bond radicals cannot be assigned a stereo descriptor.
    # Default WL labels do not read that optional descriptor.
    from synkit.IO.chem_converter import smiles_to_graph
    from synrfp.graph.molecule import Molecule
    from synrfp.tokenizers.wl import WLTokenizer
    tok = WLTokenizer()
    require(tok.node_attrs == ["element", "aromatic", "charge", "hcount"]
            and tok.edge_attrs == ["order"], "Unexpected WL labels")
    graph = smiles_to_graph(smiles, include_stereo_descriptors=False)
    require(graph is not None, "Missing molecular graph")
    return tok.tokens_graph(Molecule.from_nx_graph(graph), 2)


def encode(item):
    n, raw = item
    a, b = raw.split(">>")
    left = canonical(a)
    right = "" if n == 84 else canonical(b)
    if not left or right is None:
        return None
    try:
        if n == 85:
            from synrfp.encode.core import fingerprint_from_tokens
            packed = np.packbits(fingerprint_from_tokens(
                graph_tokens(left), graph_tokens(right), preset="regression"))
        else:
            packed = bits(left, right)
    except (ValueError, RuntimeError, AssertionError):
        return None
    group = left if n == 84 else ">>".join(sorted([left, right]))
    return group, left.count(".")+1, packed


def data(n):
    path, = sources(n)
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        rows = list(csv.DictReader(f))
    raw = [(n, r.get("reaction_smiles") or r["aam"]) for r in rows]
    pairs = list(dict.fromkeys(raw))
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 3))) as pool:
        cache = dict(zip(pairs, pool.map(encode, pairs, chunksize=256), strict=True))
    idx, grouped, rejected = [], [], []
    for row, pair in zip(rows, raw):
        i = row.get("source_record_id") or row["r_id"]
        if cache[pair] is None:
            rejected.append(i)
            continue
        signature, count, packed = cache[pair]
        g = row.get("reactant_pair_group") or row.get("reaction_group") or signature
        part = row.get("proposed_split") or row.get("split") or partition(g)
        part = "validation" if part == "val" else part
        idx.append(i)
        grouped.append((row, signature, count, packed, g, part))
    # If a repeated pair crosses release partitions, preserve test then validation.
    # Connect full source groups to both directions before removing any overlap.
    parent = {}

    def root(k):
        while parent.setdefault(k, k) != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for _, sig, _, _, g, _ in grouped:
        parent[root(("pair", sig))] = root(("group", g))
    components = [root(("group", r[4])) for r in grouped]
    priority = {"train": 0, "validation": 1, "test": 2}
    highest = {}
    for g, r in zip(components, grouped):
        highest[g] = max(highest.get(g, 0), priority[r[-1]])
    use = [j for j, (g, r) in enumerate(zip(components, grouped)) if highest[g] == priority[r[-1]]]
    info = dict(total=len(rows), parse_exclusions=rejected,
                overlap_exclusions=[idx[j] for j in sorted(set(range(len(idx))) - set(use))],
                split="release" if n in (35, 51, 52, 81, 86, 88) else "seed 42 grouped hash 70/10/20")
    split = np.array([grouped[j][-1] for j in use])
    split_groups([components[j] for j in use], split)
    x = np.unpackbits(np.stack([grouped[j][3] for j in use]), axis=1)
    d = [grouped[j][0] for j in use]
    if n in (51, 52):
        solvents = sorted({r["solvent"] for r, s in zip(d, split) if s == "train"})
        x = np.column_stack([x, [[int(r["solvent"] == v) for v in solvents] +
                                  [(float(r["temperature_K"])-298.15)/20] for r in d]]).astype("f")
        info["solvents"] = solvents
    if n == 84:
        x = np.column_stack([x, [json.loads(r["onehot"]) for r in d]]).astype("f")
    print(n, Counter(split), "parse", len(rejected), "purged", len(idx)-len(use))
    return (np.array(idx)[use], x, split, d, np.array([grouped[j][2] for j in use]), info)


def run(n):
    ids, x, split, rows, order, info = data(n)
    for col in TARGETS.get(n, ["ea"]):
        key = f"{n}-{task(col)}"
        y = np.array([float(r[col]) for r in rows])
        if n == 35 and task(col) == "reaction_rates":
            require(len({(r["rate_unit"], r["temperature_K"]) for r in rows}) == 1, "Mixed rates")
        for count in sorted(set(order)) if n == 83 else [None]:
            mask = order == count if count else np.ones(len(rows), dtype=bool)
            tr, va, te = [np.flatnonzero(mask & (split == p)) for p in ("train", "validation", "test")]
            tag = col if count is None else f"{count}-molecule"
            name = key + "-" + tag
            models = {}
            extra = {}
            models["control"] = np.full(len(te), np.median(y[tr]))
            models["ridge"] = Ridge(alpha=10, solver="lsqr", max_iter=120, tol=1e-5).fit(
                x[tr].astype("f"), y[tr]).predict(x[te].astype("f"))
            for seed in SEEDS:
                models[str(seed)], extra[seed] = fit(x, tr, y[tr], va, y[va], te, name, seed)
            proof = predictions(name, ids[te], **models)
            scores = {m: error(y[te], p) for m, p in models.items()}
            save(name, dict(method="SynRFP + MLP", task_id=key, target=tag, scores=scores,
                            control="Training median", fits=extra, **proof, **info,
                            train_sha256=ids_digest(ids[tr]), validation_sha256=ids_digest(ids[va])))


if __name__ == "__main__":
    for number in map(int, sys.argv[1:]):
        run(number)
