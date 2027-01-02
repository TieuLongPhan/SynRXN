"""Evaluate SynRXN template-transfer baselines on SynElectra's 7 SynEPD splits."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

REPO = Path("/home/lolo/Documents/TACsy/SynEco/SynRXN")
SYNELECTRA = Path("/home/lolo/Documents/TACsy/SynEco/SynElectra")
OUT = Path("/home/lolo/.gemini/antigravity-cli/brain/06baed7a-fd68-47e4-b878-d0c08c3191bb/scratch/synepd_multisplit_results.json")

sys.path[:0] = [
    str(REPO),
    str(REPO / "baseline/script/common/review"),
    str(REPO / "baseline/script/common"),
    str(REPO / "baseline/script/mechanisms/mechanistic_prediction"),
]
import paths as P  # noqa: E402
from verify import RELEASE, registry, snapshot  # noqa: E402


def load_mapped_rows():
    """Map SynElectra synepd:<id> to SynRXN Table 10 row index."""
    entry, = registry()[0][snapshot()["tables"][9]["id"]]["files"]
    with gzip.open(RELEASE / entry["path"], "rt") as f:
        raw = list(csv.DictReader(f))
    by_src = {r["source_record_id"]: i for i, r in enumerate(raw)}
    se = json.loads((SYNELECTRA / "data/processed/synepd.json").read_text())
    id_to_row = {}
    id_to_centre = {}
    for rec in se:
        src = str(rec["source_id"])
        assert src in by_src, f"Missing {src}"
        id_to_row[rec["id"]] = by_src[src]
        id_to_centre[rec["id"]] = rec["mc_class"]
    return raw, id_to_row, id_to_centre


def load_splits():
    base = SYNELECTRA / "data/benchmark/synepd"
    splits = {}
    for name in ("random", "reaction_center"):
        folds = []
        for k in range(1, 6):
            d = json.loads((base / name / f"fold_{k}.json").read_text())
            folds.append((f"fold_{k}", d["train"], d["val"], d["test"]))
        splits[name] = folds
    for name in ("center_length", "step_junction", "primitive_arrow", "transient", "arrow_composition"):
        d = json.loads((base / f"{name}.json").read_text())
        splits[name] = [("fixed", d["train"], d["val"], d["test"])]
    return splits


def load_chrimp_scores():
    archive = SYNELECTRA / "results/synepd/2026-12-18/archives/comparator-score-details.tar.gz"
    split_map = {
        "random": "random",
        "reaction-centre": "reaction_center",
        "centre-length": "center_length",
        "step-junction": "step_junction",
        "primitive-arrow": "primitive_arrow",
        "transient": "transient",
        "arrow-composition": "arrow_composition",
    }
    by_split_seed = defaultdict(list)
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf.getmembers():
            if not (m.name.endswith("/arrows/rows.jsonl") and "synepd_selected_scores" in m.name):
                continue
            parts = m.name.split("/")
            seed = parts[3]
            if parts[4] == "fixed":
                sname, fold = split_map[parts[5]], "fixed"
            else:
                sname, fold = split_map[parts[5]], parts[4]
            rows = [json.loads(line) for line in tf.extractfile(m)]
            ord_hits = [1.0 if 1 in r["pools"]["exact_native_arrow_order"]["hits"] else 0.0 for r in rows]
            bag_hits = [1.0 if 1 in r["pools"]["exact_typed_arrow_multiset"]["hits"] else 0.0 for r in rows]
            pth_hits = [1.0 if 1 in r["pools"]["exact_derived_intermediate_pathway"]["hits"] else 0.0 for r in rows]
            by_c_ord = defaultdict(list)
            by_c_bag = defaultdict(list)
            by_c_pth = defaultdict(list)
            for r, oh, bh, ph in zip(rows, ord_hits, bag_hits, pth_hits):
                c = r["reaction_centre"]
                by_c_ord[c].append(oh)
                by_c_bag[c].append(bh)
                by_c_pth[c].append(ph)
            by_split_seed[(sname, seed)].append({
                "fold": fold,
                "n": len(rows),
                "n_centres": len(by_c_ord),
                "order1_micro": 100.0 * float(np.mean(ord_hits)),
                "order1_macro": 100.0 * float(np.mean([np.mean(v) for v in by_c_ord.values()])),
                "bag1_micro": 100.0 * float(np.mean(bag_hits)),
                "bag1_macro": 100.0 * float(np.mean([np.mean(v) for v in by_c_bag.values()])),
                "path1_micro_replayed": 100.0 * float(np.mean(pth_hits)),
                "path1_macro_replayed": 100.0 * float(np.mean([np.mean(v) for v in by_c_pth.values()])),
            })

    summary = {}
    for sname in split_map.values():
        seeds = {}
        for seed in ("seed40", "seed41", "seed42"):
            vals = by_split_seed[(sname, seed)]
            seeds[seed] = {
                k: float(np.mean([v[k] for v in vals]))
                for k in ("order1_micro", "order1_macro", "bag1_micro", "bag1_macro",
                          "path1_micro_replayed", "path1_macro_replayed")
            }
        # Also read native molecular Path@1 from comparator/summary.csv
        summary[sname] = {
            "seeds": seeds,
            "mean": {k: float(np.mean([seeds[s][k] for s in seeds])) for k in next(iter(seeds.values()))},
            "sd": {k: float(np.std([seeds[s][k] for s in seeds], ddof=1)) for k in next(iter(seeds.values()))},
        }
    return summary


def main():
    raw, id_to_row, id_to_centre = load_mapped_rows()
    splits = load_splits()
    # Restrict feature/similarity computation to the 1,540 SynElectra rows (plus index mapping).
    se_ids = sorted(id_to_row)
    se_pos = {sid: k for k, sid in enumerate(se_ids)}
    rows = [raw[id_to_row[sid]] for sid in se_ids]
    levels = Counter(r["verification_level"] for r in rows)
    print(f"Loaded {len(rows)} rows; verification levels: {dict(levels)}", flush=True)

    # Note: 2 DELTA_CONSISTENT rows exist in the 1,540 subset (excluded diagnostics in Table 10).
    # Keep them out of templates and score them as misses (same eligibility as paths.py).
    eligible = [r["verification_level"] in P.LEVELS for r in rows]

    rec_type, player, equiv = P._backend()
    replay = player(validation="strict", repair=False, verify_stereo="stepwise")

    print("Computing features & similarities...", flush=True)
    meta = [P.features(r["reaction_smiles"]) for r in rows]
    edits = P.similarities([Counter(x[:4] for x in a.values() if x[3] or x[1] != x[2]) for a in meta])
    context = P.similarities([Counter((x[0], x[1], x[4]) for x in a.values()) for a in meta])
    ref = [json.loads(r["mechanism_record_json"]) for r in rows]
    patterns = [P.extract(r, f) if eligible[i] else None for i, (r, f) in enumerate(zip(ref, meta))]

    alternative = defaultdict(list)
    for i, (r, record) in enumerate(zip(rows, ref)):
        if eligible[i]:
            alternative[(r["reaction_smiles"], r["verification_level"])].append(record)

    # Precompute validated references & signatures for every eligible row.
    val_refs = {}
    for i in range(len(rows)):
        if not eligible[i]:
            continue
        r = rows[i]
        truth, policy = P._validated_references(
            alternative[(r["reaction_smiles"], r["verification_level"])],
            rec_type, replay, P.LEVELS, r["sample_id"],
        )
        val_refs[i] = ([(obj, P.signatures(obj)) for obj in truth], policy)

    # Precompute flat arrow order (ignoring step boundaries) comparison helper.
    def flat_events(obj):
        seq = []
        for s in obj.steps:
            step_moves = []
            for g in s.groups:
                for m in g.moves:
                    step_moves.append((
                        m.source.kind, tuple(sorted(m.source.atom_maps)),
                        m.target.kind, tuple(sorted(m.target.atom_maps)),
                        m.arrow_type, m.electron_count,
                    ))
            seq.extend(step_moves)
        return seq

    def flat_bag(obj):
        return Counter(flat_events(obj))

    def eval_pred(i, pred):
        refs, policy = val_refs[i]
        try:
            obj = P._apply_policy(P._record(pred, rec_type), policy)
            cert = replay.replay(obj).certificate
        except (ValueError, TypeError, IndexError, KeyError, RuntimeError):
            return {"valid": 0, "traj": 0, "order": 0, "bag": 0}
        if cert.status != "VALID" or cert.verification_level not in P.LEVELS:
            return {"valid": 0, "traj": 0, "order": 0, "bag": 0}
        direct, roles, _ = P.signatures(obj)
        p_bag = flat_bag(obj)
        p_seq = flat_events(obj)
        traj = 0
        order = 0
        bag = 0
        for r_obj, (truth, inv, _) in refs:
            if direct == truth or (roles == inv and equiv(r_obj, obj, level="trajectory")):
                traj = 1
                order = 1
                bag = 1
                break
            if p_seq == flat_events(r_obj):
                order = 1
            if p_bag == flat_bag(r_obj):
                bag = 1
        return {"valid": 1, "traj": traj, "order": order, "bag": bag}

    # Cache evaluation of (test_row_idx, canonical_steps) across folds/splits.
    eval_cache = {}
    results = {}

    for sname, folds in splits.items():
        print(f"Running split: {sname} ({len(folds)} fold(s))", flush=True)
        fold_results = []
        for fname, train_ids, val_ids, test_ids in folds:
            tr = [se_pos[sid] for sid in train_ids if eligible[se_pos[sid]]]
            counts = Counter(patterns[j][0] for j in tr)
            train = [(j, counts[patterns[j][0]], *patterns[j], meta[j], ref[j]) for j in tr]
            arm_records = {0: [], 1: [], 2: []}
            for sid in test_ids:
                i = se_pos[sid]
                centre = id_to_centre[sid]
                if not eligible[i]:
                    for mode in (0, 1, 2):
                        arm_records[mode].append((centre, {"valid": 0, "traj": 0, "order": 0, "bag": 0, "top5_traj": 0}))
                    continue
                sm = rows[i]["reaction_smiles"]
                for mode in (0, 1, 2):
                    cands = list(P.predict(sm, meta[i], train, edits[i], context[i], mode))
                    if not cands:
                        arm_records[mode].append((centre, {"valid": 0, "traj": 0, "order": 0, "bag": 0, "top5_traj": 0}))
                        continue
                    ev_list = []
                    for _, p in cands:
                        key = (i, P.canonical(p["steps"]))
                        if key not in eval_cache:
                            eval_cache[key] = eval_pred(i, p)
                        ev_list.append(eval_cache[key])
                    top1 = dict(ev_list[0])
                    top1["top5_traj"] = int(any(e["traj"] for e in ev_list[:5]))
                    arm_records[mode].append((centre, top1))
            fres = {"fold": fname, "n_train": len(train_ids), "n_val": len(val_ids), "n_test": len(test_ids), "arms": {}}
            for mode, label in enumerate(P.METHODS):
                recs = arm_records[mode]
                by_c = defaultdict(list)
                for c, e in recs:
                    by_c[c].append(e)
                n_centres = len(by_c)
                d = {"n_centres": n_centres}
                for k in ("valid", "traj", "order", "bag", "top5_traj"):
                    d[f"{k}_micro"] = 100.0 * float(np.mean([e[k] for _, e in recs]))
                    d[f"{k}_macro"] = 100.0 * float(np.mean([np.mean([e[k] for e in v]) for v in by_c.values()]))
                d["traj_hits"] = int(sum(e["traj"] for _, e in recs))
                d["valid_hits"] = int(sum(e["valid"] for _, e in recs))
                fres["arms"][label] = d
            fold_results.append(fres)
            print(f"  {sname}/{fname} done (n_test={len(test_ids)})", flush=True)

        # Aggregate across folds
        agg = {"n_folds": len(folds), "n_test_total": sum(f["n_test"] for f in fold_results), "folds": fold_results, "arms": {}}
        for label in P.METHODS:
            agg["arms"][label] = {
                k: float(np.mean([f["arms"][label][k] for f in fold_results]))
                for k in ("valid_micro", "traj_micro", "traj_macro", "order_micro", "order_macro", "bag_micro", "bag_macro", "top5_traj_micro", "top5_traj_macro")
            }
            agg["arms"][label]["traj_hits_total"] = int(sum(f["arms"][label]["traj_hits"] for f in fold_results))
        results[sname] = agg

    print("Loading ChRIMP scores from SynElectra archive...", flush=True)
    chrimp = load_chrimp_scores()
    payload = {"template_baselines": results, "chrimp": chrimp}
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"Saved {OUT}", flush=True)

    print("\n=== SUMMARY (Top-1 Trajectory / Order@1 Micro & Macro %) ===")
    for sname in ("random", "reaction_center", "center_length", "step_junction", "primitive_arrow", "transient", "arrow_composition"):
        print(f"\nSplit: {sname} (n_test={results[sname]['n_test_total']}, folds={results[sname]['n_folds']})")
        for label in P.METHODS:
            a = results[sname]["arms"][label]
            print(f"  {label:36s} traj={a['traj_micro']:5.2f} (ma {a['traj_macro']:5.2f}) | ord={a['order_micro']:5.2f} (ma {a['order_macro']:5.2f}) | bag={a['bag_micro']:5.2f} | valid={a['valid_micro']:5.2f} | top5={a['top5_traj_micro']:5.2f}")
        cm = chrimp[sname]["mean"]
        cs = chrimp[sname]["sd"]
        print(f"  {'ChRIMP (3-seed mean ± SD)':36s} ord={cm['order1_micro']:5.2f}±{cs['order1_micro']:4.2f} (ma {cm['order1_macro']:5.2f}±{cs['order1_macro']:4.2f}) | bag={cm['bag1_micro']:5.2f}±{cs['bag1_micro']:4.2f}")


if __name__ == "__main__":
    main()
