"""Measure a clean repeat and fixed-seed sensitivity without selecting a test winner."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import gzip
import argparse
from hashlib import sha256
import json
from pathlib import Path

from check import check, check_fits
from report import embedded, planned, lines, run_paths, read_runs

SEEDS = (17,29,43)
SCOPE = {t["id"]:t for t in embedded("tasks") if t["id"] in planned()}
FIELDS = ("model","control","alt")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def population(a,b):
    fields = ("test","train","training","train_sha256","validation_sha256","test_sha256",
              "held_out","budget","start","split_counts","method","control")
    for f in fields:
        check(a.get(f)==b.get(f),f"{a['id']} changed {f}")
    if "test_sha256" in a:
        return "Same test IDs"
    if a["id"]=="14-condition_ranking":
        check(a["panels"]==b["panels"],"Different panel counts")
        return "Same panel count only"
    if isinstance(a.get("trials"),dict) and "seeds" in a:
        check(a["trials"].keys()==b["trials"].keys(),"Different campaign groups")
        return "Same panel keys and pool size"
    return "Same held-out ramps" if "held_out" in a else "Same campaign size"


def contrast(task, values, field):
    x = (values["model"]-values[field])*(1 if task["better"]=="Higher" else -1)
    return 1 if x>0 else -1 if x<0 else 0


def index(paths):
    runs = read_runs(paths)
    out = {}
    for k,run in runs.items():
        check_fits(run)
        if k.endswith("-comparison"):
            continue
        task = run.get("task_id",k)
        for s in lines(SCOPE[task],[run],runs.get(task+"-comparison")):
            key = (task,s["label"])
            check(key not in out,"Duplicate result")
            out[key] = (k,s)
    return runs,out


def representations(paths,runs,k):
    result = {}
    for name in (k,k+"-comparison"):
        if name not in runs:
            continue
        p = paths[name].with_suffix(".csv")
        if p.exists():
            result[name] = digest(p)
            candidates = p.with_suffix(".jsonl.gz")
            if candidates.exists():
                with gzip.open(candidates,"rb") as f:
                    result[name+"-candidates"] = sha256(f.read()).hexdigest()
        else:
            # A policy saves all selections and trajectories. HiTEA ranking saves per-panel regret.
            data = runs[name]
            histories = data.get("trials",data.get("paired"))
            check(histories is not None,"Missing replay evidence "+name)
            result[name] = sha256(json.dumps(histories,sort_keys=True).encode()).hexdigest()
    return result


def compare(original, repeats, partial=False):
    a,first = index(original)
    b,second = index(repeats)
    if not partial:
        check(a.keys()==b.keys() and first.keys()==second.keys(),"Repeat inventory mismatch")
        check(len(first)==76,"Missing endpoints")
    result = []
    for (task,label),(name,new) in sorted(second.items()):
        if new["alt"] is None:
            continue
        source,old = first[task,label]
        check(name==source and new["count"]==old["count"],"Different denominator")
        matched = population(a[name],b[name])
        if name=="14-condition_ranking":
            population(a["14-yield_conversion"],b["14-yield_conversion"])
            matched = "Same assay IDs and panel count"
        if name+"-comparison" in a:
            population(a[name+"-comparison"],b[name+"-comparison"])
        original_files = representations(original,a,name)
        repeated_files = representations(repeats,b,name)
        changed = [f for f in ("control","alt") if
                   contrast(SCOPE[task],old,f)!=contrast(SCOPE[task],new,f)]
        result.append(dict(id=task,label=label,population=matched,
            primary_file_equal=original_files[name]==repeated_files[name],
            all_files_equal=original_files==repeated_files,
            equal_scores=all(old[f]==new[f] for f in FIELDS),changed_order=changed,
            original=[old[f] for f in FIELDS],repeat=[new[f] for f in FIELDS],
            original_evidence=original_files,repeat_evidence=repeated_files,
            job=b[name]["job"],versions=b[name]["versions"]))
    return result


def sensitivity(root, original):
    a,first = index(original)
    records = {}
    for seed in SEEDS:
        paths = {}
        for p in (root/"sensitivity"/str(seed)).glob("*/*.json"):
            check(p.stem not in paths,"Ambiguous seed file")
            paths[p.stem]=p
        runs,variant = index(paths)
        for (task,label),(k,s) in variant.items():
            if SCOPE[task]["task"] in ("sequential_optimization","reaction_success"):
                continue
            orig,ref = first[task,label]
            check(orig==k and ref["count"]==s["count"],"Different test population")
            population(a[k],runs[k])
            if k=="14-condition_ranking":
                population(a["14-yield_conversion"],runs["14-yield_conversion"])
            check(ref["control"]==s["control"],"Control changed for "+k)
            fits = runs[k].get("fits",[])
            for fit in fits.values() if isinstance(fits,dict) else fits:
                check(fit["seed"]==seed,"Wrong model seed")
            key = (task,label)
            item = records.setdefault(key,dict(id=task,label=label,models={},alternatives={},
                                               reference=[ref[f] for f in FIELDS],evidence={}))
            item["models"][str(seed)] = s["model"]
            item["alternatives"][str(seed)] = ref["alt"] if s["alt"] is None else s["alt"]
            item["evidence"][str(seed)] = digest(paths[k])
    for item in records.values():
        check(len(item["models"])==3,"Missing seed for "+item["id"])
    check(len(records)==26 and len({k for k,_ in records})==16,"Incomplete seed grid")
    for (task,label),(key,s) in first.items():
        r = a[key]
        values = r["scores"]
        if "17" not in values:
            continue
        seeds = [str(seed) for seed in SEEDS]
        require_paired = list(map(int,sorted(str(i["seed"]) for i in r["fits"].values())))
        check(require_paired==list(SEEDS),"Missing fit for "+task)
        mlp = {i:values[i]["mae"] for i in seeds}
        model,other = mlp,dict.fromkeys(seeds,s["alt"])
        if "trees-17" in values:
            model,other = {i:values["trees-"+i]["mae"] for i in seeds},mlp
        elif task=="84-yield_conversion":
            model,other = dict.fromkeys(seeds,s["model"]),mlp
        records[task,label] = dict(id=task,label=label,models=model,alternatives=other,
                                    reference=[s[f] for f in FIELDS],original_fits=True,
                                    evidence=dict.fromkeys(seeds,digest(original[key])))
    check(len(records)==49,"Incomplete combined seed records")
    return list(records.values())


def store(root,name,data):
    target = root/(name+".json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(target)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--repeat",nargs="+",type=Path)
    p.add_argument("--seeds",action="store_true")
    p.add_argument("--preview",action="store_true",help="Report partial results without saving")
    args = p.parse_args()
    files = run_paths(args.root)
    if args.seeds:
        grid = sensitivity(args.root,files)
        if not args.preview:
            store(args.root,"training-seeds",grid)
        print("Seed checks",len(grid))
    if args.repeat:
        repeats = {}
        for folder in args.repeat:
            extra = run_paths(folder)
            check(not (extra.keys() & repeats.keys()),"Overlapping repeats")
            repeats.update(extra)
        values = compare(files,repeats,args.preview)
        print("Scores",len(values),"exact",sum(v["equal_scores"] for v in values),
              "matching outputs",sum(v["all_files_equal"] for v in values))
        print("Rank changes",[(v["id"],v["label"],v["changed_order"]) for v in values if v["changed_order"]])
        if not args.preview:
            store(args.root,"replication",values)
