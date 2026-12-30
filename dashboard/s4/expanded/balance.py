"""S4 sensitivity to the scoring rule, using both frozen S3 equation completion runs.

From the repository root, run python dashboard/s4/expanded/balance.py.
Add --check to reproduce the snapshot in memory and verify equality.
Dependencies are NumPy 2.3.5 and RDKit 2026.3.6. No fitting or S3 writes.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from rdkit import Chem, RDLogger, __version__ as rdkit_version

RDLogger.DisableLog("rdApp.warning")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
S3 = ROOT / "dashboard/s3/extension.js"
RUNS = ("first", "repeat")
METHODS = ("model", "control", "alt")
RULES = ("exact", "halide", "conservation")
DRAWS = 2000
HALIDES = {f"[{x}-]": x for x in ("F", "Cl", "Br", "I")}


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(data):
    return sha256(data).hexdigest()


@lru_cache(maxsize=90000)
def composition(fragment):
    """Count atoms including implicit H, plus formal charge under key zero."""
    mol = Chem.MolFromSmiles(fragment)
    require(mol is not None and mol.GetNumAtoms() > 0, "Invalid component")
    tally = Counter()
    for atom in mol.GetAtoms():
        tally[atom.GetAtomicNum()] += 1
        tally[1] += atom.GetTotalNumHs()
        tally[0] += atom.GetFormalCharge()
    return tally


def conserved(equation):
    if not equation:
        return False
    lhs, rhs = equation.split(">>")
    total = Counter()
    for fragment in lhs.split("."):
        total.update(composition(fragment))
    for fragment in rhs.split("."):
        total.subtract(composition(fragment))
    return not any(total.values())


def paired_halides(ions, neutral):
    """Only HX molecules against the same X- counts and exactly one H+ per X-."""
    if not neutral or set(neutral) - set(HALIDES.values()):
        return False
    expected = Counter({"[H+]": sum(neutral.values())})
    expected.update({ion: neutral[x] for ion, x in HALIDES.items() if neutral[x]})
    return ions == expected


def halide_only(x, y):
    """Require all other components identical, including side, charge and multiplicity."""
    if not x or not y or x == y:
        return False
    changed = False
    for p, q in zip(x.split(">>"), y.split(">>"), strict=True):
        a, b = Counter(p.split(".")), Counter(q.split("."))
        if a == b:
            continue
        if not (paired_halides(a-b, b-a) or paired_halides(b-a, a-b)):
            return False
        changed = True
    return changed


def flags(prediction, accepted):
    exact = prediction in accepted
    valid = conserved(prediction)
    require(not exact or valid, "Unbalanced S3 reference match")
    diagnostic = exact or (valid and any(halide_only(prediction, y) for y in accepted))
    return int(exact), int(diagnostic), int(valid)


def ledger(root, row, run):
    """Read all rows, cross-check against the published S3 file hashes and flags."""
    n = row["number"]
    score, = row["scores"]
    label = "original" if run == "first" else "repeat"
    hashes = score["replication"][label + "_evidence"]
    folder = root / run
    data, audit = f"{n}.jsonl", f"{n}-scores.csv"
    for name in (data, audit):
        require(digest((folder/name).read_bytes()) == hashes[name], f"Changed S3 {run}/{name}")
    records = {}
    source_ids = set()
    with (folder/data).open() as lines, (folder/audit).open() as evaluated:
        for line, saved in zip(lines, csv.DictReader(evaluated), strict=True):
            case = json.loads(line)
            uid, refs = case["key"], case["accepted"]
            require(uid == saved["id"] == digest(case["query"].encode()) and uid not in records,
                    "Repeated or misassigned query")
            require(len(case["source_ids"]) == int(saved["source_count"]), "Source row count changed")
            require(not source_ids.intersection(case["source_ids"]), "Repeated source ID")
            source_ids.update(case["source_ids"])
            require(refs and all(conserved(y) for y in refs), "Invalid reference set")
            # S3 JSONL encodes SynRBL, a supplemental global edit, and the training edit.
            # The registered control is the unchanged query.
            model, _, alt = case["predictions"]
            preds = (model, case["query"], alt)
            values = []
            for method, pred in zip(METHODS, preds, strict=True):
                result = flags(pred, refs)
                require((result[0], result[2], int(bool(pred))) == tuple(
                    int(saved[f"{method}_{name}"]) for name in ("exact", "conserved", "returned")),
                    "S3 exact, conservation or returned flags changed")
                values.append(result)
            records[uid] = (case["source_ids"], refs, preds, values)
    original = row["details"][0]
    metadata = original["evidence"]
    queries = [v[2][1] for v in records.values()]
    require(digest(json.dumps(sorted(queries)).encode()) == metadata["test_sha256"], "Test inputs changed")
    require(len(records) == original["test"] == score["count"] and
            len(source_ids) == metadata["test_rows"], "Incomplete test records")
    return records


def bootstrap(values, task, label):
    """Use the same S3 input order and 2,000 draws across runs, methods and rules."""
    n = len(values)
    key = (task + "/" + label).encode()
    rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "big"))
    samples = np.empty((DRAWS, *values.shape[1:]))
    for start in range(0, DRAWS, 32):
        indices = rng.integers(n, size=(min(32, DRAWS-start), n))
        samples[start:start+len(indices)] = 100 * values[indices].sum(axis=1) / n
    return samples


def interval(v):
    return np.quantile(v, [.025, .975], axis=0).T.tolist()


def summarize(values, samples):
    counts = values.sum(axis=0)
    scores = 100 * counts / len(values)
    gaps = scores[:, 0] - scores[:, 2]
    gap_draws = samples[:, :, 0] - samples[:, :, 2]
    result = {}
    for k, rule in enumerate(RULES):
        result[rule] = dict(
            scores=scores[k].tolist(), counts=counts[k].tolist(),
            gain=float(gaps[k]), interval=interval(gap_draws[:, k]),
            control_gain=float(scores[k, 0]-scores[k, 1]),
            control_interval=interval(samples[:, k, 0]-samples[:, k, 1]),
            extra_hits=(counts[k]-counts[0]).tolist(),
            shift=(scores[k]-scores[0]).tolist(),
            shift_intervals=interval(samples[:, k]-samples[:, 0]),
            gap_shift=float(gaps[k]-gaps[0]),
            gap_shift_interval=interval(gap_draws[:, k]-gap_draws[:, 0]),
            leader="SynRBL" if gaps[k]>0 else "Training edit" if gaps[k]<0 else "Tie",
            ranking_changed=bool(np.sign(gaps[k]) != np.sign(gaps[0])),
            model_only=int(np.count_nonzero(values[:, k, 0] > values[:, k, 2])),
            edit_only=int(np.count_nonzero(values[:, k, 0] < values[:, k, 2])))
    return result


def analyze(root, row):
    score, = row["scores"]
    detail, = row["details"]
    require(score["label"] == "Exact completion match" and detail["control"] == "Unchanged input",
            "Unexpected S3 protocol")
    original, repeated = [ledger(root, row, run) for run in RUNS]
    require(original.keys() == repeated.keys(), "Unmatched inputs")
    ids = sorted(original)
    changes = []
    for uid in ids:
        a, b = original[uid], repeated[uid]
        require(a[:2] == b[:2] and a[2][1:] == b[2][1:], "Input, answer, control or training edit changed")
        if a[2][0] != b[2][0]:
            for source_id in a[0]:
                changes.append(dict(source_id=source_id, first=list(a[3][0]), repeat=list(b[3][0])))
    changes.sort(key=lambda c: c["source_id"])
    changed_ids = [c["source_id"] for c in changes]
    require(changed_ids == sorted(detail["evidence"]["repeat_differences"]["changed_source_ids"]),
            "Repeat changes differ from S3")
    # Axes are input, run, scoring rule, method.
    values = np.array([[original[k][3], repeated[k][3]] for k in ids], dtype=np.int8).swapaxes(2, 3)
    samples = bootstrap(values, row["id"], score["label"])
    result = dict(id=row["id"], number=int(row["number"]), dataset=row["dataset"],
                  test=len(ids), source_rows=detail["evidence"]["test_rows"], records=detail["records"],
                  changed_ids=changed_ids, changes=changes, test_sha256=detail["evidence"]["test_sha256"])
    for i, run in enumerate(RUNS):
        data = summarize(values[:, i], samples[:, i])
        s3 = "original" if i == 0 else "repeat"
        require(data["exact"]["scores"] == score["replication"][s3], "Exact scores differ from S3")
        if i == 0:
            for prefix, field in (("", "alternative"), ("control_", "control")):
                require(np.allclose(data["exact"][prefix+"interval"], score["paired"][field]["interval"],
                                    rtol=0, atol=1e-10), "Original S3 interval changed")
        data["evidence"] = score["replication"][s3+"_evidence"]
        result[run] = data
    return result


def tests():
    x, y = "CCCl>>C=C.Cl", "CCCl>>C=C.[Cl-].[H+]"
    require(flags(x, [x]) == (1, 1, 1) and flags(y, [x]) == flags(x, [y]) == (0, 1, 1), "HX direction")
    require(flags("", [x]) == (0, 0, 0), "Empty prediction")
    require(flags("CCCl.N>>C=C.Cl.N", [x]) == (0, 0, 1), "Spectator cancellation disallowed")
    require(halide_only("C>>Cl.Cl", "C>>[Cl-].[Cl-].[H+].[H+]"), "Repeated HX molecules")
    for bad in ("C>>[Cl-]", "C>>[Br-].[H+]", "C>>[Cl-].[H+].[H+]", "C.[Cl-].[H+]>>N"):
        require(not halide_only("C>>Cl", bad), "Ambiguous or unmatched ion pair")


def build(root):
    tests()
    added = json.loads(S3.read_text().removeprefix("window.S3Extra = ").rstrip(";\n"))["added"]
    selected = sorted((r for r in added if r["task"]=="reaction_balancing"), key=lambda r:int(r["number"]))
    require([int(r["number"]) for r in selected] == [90, 91, 92], "S3 balancing scope changed")
    tables = [analyze(root, row) for row in selected]
    require(sum(t["test"] for t in tables) == 9119, "Incomplete test population")
    return dict(methods=["SynRBL", "Unchanged input", "Training edit"], draws=DRAWS,
                rules=list(RULES), tables=tables, exploratory=True,
                versions=dict(numpy=np.__version__, rdkit=rdkit_version),
                script_sha256=digest(Path(__file__).read_bytes()),
                notes=[
                    "Scores are percentages. Gains are SynRBL minus the training edit in percentage points.",
                    "Exact scores use the original S3 reference matches. Missing predictions score zero.",
                    "The hydrogen halide diagnostic additionally credits a neutral HF, HCl, HBr or HI against "
                    "its corresponding separate ions on the same side. Every other molecule and count must match.",
                    "Conservation counts agreement of element totals and net charge between the predicted sides. "
                    "It does not require the proposed molecules to match a reference.",
                    "Intervals are descriptive 95% bootstrap intervals. Each draw resamples the same unique "
                    "incomplete equations for both runs, all three methods and all three rules. The runs share "
                    "inputs and are never pooled. The diagnostic was chosen after inspecting S3 errors.",
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT/".cache/s3-93/balance3")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = build(args.root)
    snapshot = HERE/"balance.json"
    if args.check:
        require(json.loads(snapshot.read_text()) == result, "Snapshot does not reproduce")
        print("PASS snapshot, membership, S3 file hashes, exact scores and intervals")
    else:
        snapshot.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for table in result["tables"]:
        for run in RUNS:
            print(table["number"], run, [(r, table[run][r]["counts"]) for r in RULES])
