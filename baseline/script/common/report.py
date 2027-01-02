"""Build the offline S3 comparison matrix from the plan, pilot and saved run records."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import defaultdict, Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
RESULT = HERE.parents[1] / "result"
SHARED = RESULT / "shared"
GUIDE = (HERE / "review/tasks.html").read_text()
CACHE = HERE.parents[2] / ".cache/green63-20261219"
YIELD = {13, 15, 53, 58}


def embedded(name):
    return json.loads(GUIDE.split(f'<script id="{name}" type="application/json">')[1].split("</script>")[0])


def planned():
    # Freeze the pilot inputs on first export so a clean checkout can rebuild the page.
    path = SHARED / "pilot.json"
    if path.exists():
        return json.loads(path.read_text())
    data = {}
    keys = ["model", "scores", "test", "train", "split", "limitations", "job", "decision"]
    with (CACHE / "benchmark-results.csv").open() as f:
        for r in csv.DictReader(f):
            if r["decision"] != "Keep":
                continue
            item = {k: r[k] for k in keys}
            item["scores"] = json.loads(item["scores"])
            data[r["id"]] = item
    if len(data) != 63:
        raise ValueError("Green pilot inventory changed")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


def run_paths(root):
    out = {}
    for folder in ("results", "corrected", "directional"):
        for path in sorted((root/folder).glob("*/*.json")):
            if path.stem.startswith(("94-", "95-")) and folder != "directional":
                continue
            if path.stem in out and out[path.stem].parents[1] == path.parents[1]:
                raise ValueError(f"Ambiguous attempt {path.stem}")
            out[path.stem] = path
    return out


def artifacts(paths, keys):
    checks = {}
    for k in keys:
        original = paths[k]
        for suffix in (".json", ".csv", ".jsonl.gz"):
            p = original.with_suffix(suffix)
            if p.exists():
                checks[p.name] = sha256(p.read_bytes()).hexdigest()
    return checks


def load(root):
    return read_runs(run_paths(root))


def read_runs(paths):
    found = {}
    for path in paths.values():
        d = json.loads(path.read_text())
        if d["id"] != path.stem or d["test"] <= 0:
            raise ValueError(f"Invalid metadata {path}")
        if d.get("test_sha256"):
            p = path.with_suffix(".csv")
            if d.get("predictions_sha256") and sha256(p.read_bytes()).hexdigest() != d["predictions_sha256"]:
                raise ValueError(f"Changed predictions {path}")
            with p.open() as f:
                ids = [r["record_id"] for r in csv.DictReader(f)]
            if len(set(ids)) != len(ids) or len(ids) != d["test"] or (
                sha256(json.dumps(sorted(ids)).encode()).hexdigest() != d["test_sha256"]
            ):
                raise ValueError(f"Invalid prediction IDs {path}")
        found[d["id"]] = d
    # Old partial coverage may not replace a complete score.
    if "85-reaction_energetics-dh" in found and found["85-reaction_energetics-dh"]["parse_exclusions"]:
        del found["85-reaction_energetics-dh"]
    return found


def num(v):
    return v["mae"] if isinstance(v, dict) else v


def line(label, model, control, alt, name, count):
    if not all(math.isfinite(v) for v in (model, control, alt) if v is not None):
        raise ValueError("Nonfinite score")
    return dict(label=label, model=model, control=control, alt=alt, other=name, count=count)


def lines(t, runs, comparison):
    n, task = t["tables"][0], t["task"]
    for r in runs:
        s = r["scores"]
        if task == "yield_conversion" and n in YIELD:
            if comparison and (comparison["verified"] != r["predictions_sha256"]
                               or comparison["test_sha256"] != r["test_sha256"]):
                raise ValueError("Different test predictions")
            for label, entry in s.items():
                extra = comparison["scores"][label]["mae"] if comparison else None
                yield line(label, num(entry["model"]), num(entry["control"]), extra, "Ridge", entry["model"]["count"])
        elif task in ("condition_recovery", "procedure_generation") and comparison:
            if comparison["test_sha256"] != r["test_sha256"] or comparison["train"] != r["train"]:
                raise ValueError(f"Different retrieval populations on {n}")
            yield line(t["metric"], s["model"], s["control"], comparison["scores"]["text"],
                       "Character Dice", r["test"])
        elif task == "product_distribution":
            for label, v in s.items():
                yield line(label, v["model"], v["control"], v["trees"], "ExtraTrees", r["test"])
        elif "17" in s:
            avg = mean(num(s[k]) for k in ("17", "29", "43"))
            if "trees-17" in s:
                trees = mean(num(s["trees-"+k]) for k in ("17", "29", "43"))
                yield line(t["metric"], trees, num(s["control"]), avg, "WL + MLP", r["test"])
            elif n == 84:
                yield line(r["target"], num(s["ridge"]), num(s["control"]), avg, "SynRFP + MLP", r["test"])
            else:
                yield line(r["target"], avg, num(s["control"]), num(s["ridge"]), "Ridge", r["test"])
        else:
            main = "model"
            alt = next((k for k in s if k not in ("model", "control")), None)
            if task == "sequential_optimization" and n in (53, 54, 55, 56):
                main, alt = "greedy", "model"
            label = {"model": "Upper confidence bound", "greedy": "Greedy", "fitted": "Fitted interpolation",
                     "knn": "Five neighbors", "ridge": "Ridge", "trees": "ExtraTrees",
                     "direct":"Nearest product transfer", "empirical":"Empirical pair frequency",
                     "frequency": "Template frequency" if n in (94,95) else "Frequency"}.get(alt, "—")
            yield line(t["metric"], num(s[main]), num(s["control"]), num(s[alt]) if alt else None,
                       label, r["test"])


def change(t):
    task, n = t["task"], t["tables"][0]
    if task == "sequential_optimization" and n in (53, 54, 55, 56):
        return "Different policy", "The plan specifies a greedy choice. The pilot added an uncertainty bonus."
    if n == 58 and task == "condition_ranking":
        return "Different features", "Use SynRFP plus temperature and time to score the held-out pairs."
    if n in (61, 62, 63, 64, 65):
        return "Different model", "Use chirality-aware features and ExtraTrees. Freeze one aldol fit per seed for all external panels."
    if n in (32, 33):
        return "Different method", "The pilot learned an interpolation weight. The proposal fixes it at one half."
    if task in ("activation_barrier", "reaction_energetics", "reaction_rates"):
        return "Different features", "Replace Morgan fingerprints with SynRFP. Keep distinct quantities and molecularities separate."
    if task in ("yield_conversion", "reaction_success") and n != 84:
        return "Different model", "Use the proposed graph fingerprints and model on the task’s own target."
    if task == "condition_recovery":
        return "Different features", "Use exact SynRFP retrieval. Score every labeled test row, preserving multiplicity and masking missing roles."
    if n == 29:
        return "Different model", "Replace Morgan ridge with WL hit ranking. Select 50 wells per round using earlier observations only."
    if n in (94, 95):
        return "Check first", "Apply training templates after checking the corrected release, grouping repeated queries and excluding shared candidate patents." if task != "reaction_center" else "Verify the source atom identifiers and train a scorer for all pairs, including non-bonded atoms."
    if task == "condition_ranking":
        return "Different features", "Use the matching response model and a uniform-choice control on informative panels."
    if n in (8, 25, 57):
        return "Related method", "Repeat retrieval or enumeration with the specified inputs, grouping and control."
    return "Same family", "Keep the intended model family and add a matched comparison or a stricter split check."


def notes(t, runs):
    n, task = t["tables"][0], t["task"]
    result = []
    if n == 94:
        result.append("Corrected source view, stereo-free evaluation. Retain all 5,007 original test records, grouped by query.")
    if n == 95:
        result.append("All 479,035 corrected center references match raw bond changes. Of 40,000 test records, 23,833 lack a unique patent match. Patent independence remains unverified.")
        if task=="retrosynthesis":
            result.append("Success requires the full recorded precursor set, including spectators. Other plausible routes may be unrecorded.")
        if task!="reaction_center":
            result.append("Training examples with over 36 disappearing atoms remain in the index without an extracted template. Every test query counts.")
    if n == 8:
        result.append("The source has no patent identifiers. Removing overlapping endpoints and repeated procedure text cannot establish patent independence.")
    if n in (32, 33):
        result.append("Ordered atom alignment only. The release supplies no approved equivalent-atom permutations. Treat these errors as upper bounds.")
    if n in (63, 64):
        result.append("No publication IDs for this panel. Substrate-pair exclusion was checked.")
    if n == 14:
        result.append("UV area only. Excludes missing endpoints, wavelengths, unknown loadings and unencodable structures.")
    if n == 9:
        result.append("Mask the affected internal standard. Includes the Cernak population. No pooled result across sources.")
    if task == "condition_recovery":
        result.append("The pilot credited the best recorded alternative. New scores use every test record and release splits.")
    if task == "yield_conversion" and n in YIELD:
        result.append("Release scorer on all eligible test IDs. SynRFP revision 2c0d4515 supplies the documented preset. The older Minot revision was unavailable.")
        if n == 13:
            result.append("The summary gives each of eight cohorts equal weight. Read individual errors below.")
    if task == "sequential_optimization":
        result.append("20 paired trials with the same initial observations for each policy. The pilot headline used one trial.")
    if task == "reaction_success" and n != 13:
        result.append("The control uses each training fold’s positive fraction. Its pooled precision can differ from a global constant.")
    if n in (81, 86, 88):
        result.append("Use the release split. Remove overlapping pairs from training or validation, preserving test rows.")
    if n in (61, 62, 63, 64, 65):
        result.append("The table plan lists ExtraTrees. The family guide also specifies a neural network. Both use the same permitted inputs.")
    if n == 85:
        result.append("All 31,923 rows included. Disabling unused stereo descriptors restored 2,836 radical reactions.")
    for r in runs:
        for v in (r.get("caveat"), r.get("split")):
            if v and v not in result:
                result.append(v)
    return result


def attach_evidence(root, rows, groups, found):
    folder = root/"publication"
    if not folder.exists():
        return
    paths = run_paths(root)
    records = {}
    for p in sorted(folder.glob("*.json")):
        for entry in json.loads(p.read_text()):
            key = (entry["id"],entry["label"])
            if key in records:
                raise ValueError(f"Repeated verification {key}")
            records[key] = entry
    for r in rows:
        key = r["id"]
        for score in r["scores"]:
            label = score["label"]
            entry = records.pop((key,label),None)
            if not entry:
                raise ValueError(f"Missing verification for {key} {label}")
            # Separate targets can share a task, but their evidence cannot be interchanged.
            matches = [run["id"] for run in groups[key] if len(groups[key])==1 or run.get("target")==label]
            if len(matches)!=1:
                raise ValueError(f"Ambiguous target {key} {label}")
            if key+"-comparison" in found:
                matches.append(key+"-comparison")
            if entry["evidence"] != artifacts(paths,matches):
                raise ValueError(f"Evidence changed for {key} {label}. Recalculate from the records.")
            score["paired"] = entry
    if records:
        raise ValueError(f"Unexpected verification {list(records)}")


def build(root):
    pilot, plan = planned(), embedded("protocols")
    found = load(root)
    groups = defaultdict(list)
    for key, d in found.items():
        if not key.endswith("-comparison"):
            groups[d.get("task_id", key)].append(d)
    rows = []
    for t in embedded("tasks"):
        key = t["id"]
        if key not in pilot:
            continue
        n, task = t["tables"][0], t["task"]
        runs = groups[key]
        scores = list(lines(t, runs, found.get(key+"-comparison")))
        status = "Check first" if t["status"] == "Check first" else "Compared"
        if status == "Compared" and n in (8, 32, 33, 63, 64):
            status = "Limited"
        if status != "Check first" and (not scores or
                (key == "35-reaction_energetics" and len(scores) != 3)):
            status = "Pending"
        if status == "Compared" and any(s["alt"] is None for s in scores):
            status = "One model"
        sign = 1 if t["better"] == "Higher" else -1
        gains = [(s["model"]-s["control"])*sign for s in scores]
        verdict = ("No score" if not gains else "Ahead" if min(gains) > 0 else
                   "Behind" if max(gains) < 0 else "Mixed or tied")
        method = runs[0]["method"] if runs else "Awaiting planned method"
        if task == "enantioselectivity":
            method = "Chirality-aware WL + ExtraTrees"
        if n == 84:
            method = "Substrate fingerprint + enzyme identity + ridge"
        if task == "sequential_optimization" and n in (53, 54, 55, 56):
            method = "Greedy response model"
        details = []
        for r in runs:
            brief = {k: v for k,v in r.items() if k not in ("trials", "scripts", "panels", "fits",
                     "paired", "parse_exclusions", "overlap_exclusions", "skipped", "original")}
            for k in ("parse_exclusions", "overlap_exclusions", "skipped", "panels"):
                if k in r:
                    brief[k] = len(r[k]) if isinstance(r[k], (list,dict)) else r[k]
            if isinstance(r.get("skipped"),dict):
                raw = r["skipped"]
                counts = raw if all(isinstance(v,int) for v in raw.values()) else dict(Counter(raw.values()))
                brief["skip_reasons"] = counts
                brief["skipped"] = sum(counts.values())
            if r.get("by_pair"):
                brief["by_pair"] = {f"pair {j}":v for j,v in enumerate(r["by_pair"].values(),1)}
            if isinstance(r.get("fits"), dict):
                brief["fits"] = {k: {a:b for a,b in v.items() if a != "validation_mse"}
                                 for k,v in r["fits"].items()}
            if "original" in r and n == 53:
                brief["substrate_macro_mae"] = r["original"]["model"]["substrate_macro_mae"]
            if r.get("paired") and "seeds" in r:
                brief["paired"] = r["paired"]
            details.append(brief)
        rows.append(dict(**{k:t[k] for k in ("id","number","dataset","name","task","family","status",
            "inputs","targets","protocol","baseline","metric","rule","better","unit")}, plan=plan[task],
            pilot=pilot[key], gap=list(change(t)), stage=status, scores=scores, method=method,
            outcome=verdict, notes=notes(t,runs), details=details))
    if len(rows) != 63 or Counter(r["status"] for r in rows) != {"Proposed":49, "External":3, "Check first":11}:
        raise ValueError("Unexpected plan or decision set")
    print(Counter(r["stage"] for r in rows), Counter(r["outcome"] for r in rows))
    attach_evidence(root,rows,groups,found)
    return rows


def read_records(ids=None):
    """Read the evaluation records saved in result/<family>/<task>/records.json.

    :param ids: Optional collection of evaluation identifiers to keep.
    :return: The records in table order.
    """
    rows = [r for f in RESULT.glob("*/*/records.json") for r in json.loads(f.read_text())]
    rows = [r for r in rows if ids is None or r["id"] in ids]
    return sorted(rows, key=lambda r: (int(r["id"].split("-")[0]), r["id"]))


def write_records(rows):
    """Replace the saved records that have these identifiers and keep all others."""
    ids = {r["id"] for r in rows}
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"], r["task"]].append(r)
    for (family, task), new in groups.items():
        path = RESULT / family / task / "records.json"
        old = [r for r in json.loads(path.read_text()) if r["id"] not in ids] if path.exists() else []
        merged = sorted(old + new, key=lambda r: (int(r["id"].split("-")[0]), r["id"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        tmp.replace(path)


export = write_records


if __name__ == "__main__":
    raise SystemExit("Use check.py --runs DIRECTORY --export to validate before updating the dashboard.")
