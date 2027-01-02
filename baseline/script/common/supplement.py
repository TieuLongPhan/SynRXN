"""Guard links from the public results to repeated runs, then write a flat result table."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import csv
import json
from hashlib import sha256
import math

from report import RESULT


def require(ok,what):
    if not ok:
        raise ValueError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def order(v):
    return 1 if v>0 else -1 if v<0 else 0


def seed_state(item):
    if not item:
        return ""
    _,ctrl,_ = item["reference"]
    signs = {order(x-item.get("controls",{}).get(k,ctrl)) for k,x in item["models"].items()}
    if len(signs)>1:
        return "Ordering varies across seeds"
    if order(item["reference"][0]-ctrl) not in signs:
        return "All seeds differ from original ordering"
    return "Same ordering"


def inspect(row,score):
    name = row["id"]
    current = [score[m] for m in ("model","control","alt")]
    for tag in ("replication","seeds"):
        if tag not in score:
            continue
        record = score[tag]
        require((record["id"],record["label"])==(name,score["label"]), "Misassigned evidence")
        if tag=="replication":
            require(current==record["original"],"Repeat linked to different scores")
            other = record["repeat"]
            require(len(other)==3 and all(math.isfinite(v) for v in other),"Bad repeat score")
            require(record["equal_scores"]==(current==other),"Wrong repeat verdict")
            require(record["all_files_equal"]==(record["original_evidence"]==record["repeat_evidence"]),
                    "Wrong output comparison")
            changed = [k for i,k in enumerate(("control","alt"),1) if
                       order(current[0]-current[i])!=order(other[0]-other[i])]
            require(record["changed_order"]==changed,"Wrong ordering verdict")
            for key,h in record["original_evidence"].items():
                if key+".csv" in score["paired"]["evidence"]:
                    require(h==score["paired"]["evidence"][key+".csv"],"Changed original predictions")
        else:
            require(current==record["reference"],"Seed grid refers to different scores")
            for key in ("models","alternatives","evidence"):
                require(set(record[key])=={"17","29","43"},"Bad training seeds")
            if "controls" in record:
                require(set(record["controls"])=={"17","29","43"} and
                        all(math.isfinite(v) for m in ("models","alternatives","controls")
                            for v in record[m].values()),"Missing seed-specific comparator")
    if "geometry" in score:
        item = score["geometry"]
        require(item["id"]==name and item["rows"]==score["count"] and item["capped"]==0,
                "Incomplete atom matching")
        require(all(abs(x-y)<1e-8 for x,y in zip(current,item["ordered"],strict=True)),
                "Changed ordered coordinates")
        require(all(0<=x<=y+1e-8 for x,y in zip(item["sensitivity"],current,strict=True)),
                "Invalid atom matching")


def additional_checks(root, rows):
    audit = root/"coverage-audit.json"
    if not audit.exists():
        return
    data = json.loads(audit.read_text())
    for row in rows:
        n = int(row["id"].split("-")[0])
        if n==8:
            d = data["openexp"]
            require(d["all_rows"]==274439 and d["test"]==row["scores"][0]["count"] and
                    not any(d["identical_prose"].values()),"Shared procedure in final predictions")
            row["notes"].append(f"All {d['all_rows']:,} procedure and action texts match OpenExp. "
                f"{d['test_text_in_original_train']} test procedures appeared in the original training set. "
                "After removing training matches, none of the retrieved examples repeats the test procedure text.")
        elif n in (63,64,65):
            d = data["external"][str(n)]
            require(d["rows"]==row["scores"][0]["count"] and
                    not d["shared_pairs"] and not d["shared_known_publications"],"External overlap")
            row["notes"].append(f"{d['rows']} test rows cover {d['distinct_pairs']} distinct substrate pairs. "
                f"No pair overlaps development data. {d['missing_publication']} test rows lack a publication ID.")
        elif n==25:
            d = data["masking"]
            require(d["rows"]==49876 and not any(d[c] for c in ("reactants","products","reagents")),
                    "Exposed catalyst component")
            row["notes"].append("Checked all 49,876 rows. No target catalyst matched a complete reactant, product or reagent component after removing atom maps. This test cannot rule out indirect clues.")
        else:
            continue
        row["audit"] = d


def attach(root, rows):
    additional_checks(root,rows)
    entries = {(r["id"],s["label"]):(r,s) for r in rows for s in r["scores"]}
    for tag,filename,count in (("geometry","geometry-sensitivity",2), ("seeds","training-seeds",49),
                               ("replication","replication",76)):
        path = root/(filename+".json")
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        require(len(data)==count,"Incomplete "+tag)
        for record in data:
            k = record["id"]
            if tag=="geometry":
                r,s = next(v for key,v in entries.items() if key[0]==k)
                require(digest(root/"geometry"/(k+".csv"))==record["evidence"] and
                        record["reference"]==s["paired"]["evidence"][k+".json"],"Changed atom matches")
            else:
                r,s = entries[k,record["label"]]
            if tag=="seeds" and record.get("original_fits"):
                for h in record["evidence"].values():
                    require(h in s["paired"]["evidence"].values(),"Unlinked original fit")
            elif tag=="seeds":
                for seed,h in record["evidence"].items():
                    p, = (root/"sensitivity"/seed).glob("*/"+k+".json")
                    require(digest(p)==h, "Changed seed result "+k)
                    if k!="14-condition_ranking":
                        require(digest(p.with_suffix(".csv"))==json.loads(p.read_text())["predictions_sha256"],
                                "Changed seed predictions "+k)
            require(tag not in s,"Repeated supplemental entry")
            s[tag] = record
            inspect(r,s)


def flat(rows):
    for r in rows:
        for s in r["scores"]:
            e = s["paired"]
            d = dict(task=r["id"],dataset=r["dataset"],stage=r["stage"],proposal=r["status"],
                     metric=r["metric"],endpoint=s["label"],unit=r["unit"],better=r["better"],
                     test_or_pool=s["count"],items=e["items"],groups=e["groups"],group_unit=e["grouping"],
                     primary=r["method"],score=s["model"],control=r["details"][0].get("control",r["plan"]["control"]),
                     control_score=s["control"],other=s["other"],other_score=s["alt"],draws=e["replicates"])
            for method in ("control","alternative"):
                comparison = e[method]
                d["gain_vs_"+method] = comparison["gain"]
                d["lower_vs_"+method],d["upper_vs_"+method] = comparison["interval"] or (None,None)
            rep = s.get("replication",{})
            d["repeat_primary"],d["repeat_control"],d["repeat_other"] = rep.get("repeat",[None]*3)
            d["population_check"] = rep.get("population")
            d["equal_scores"] = rep.get("equal_scores")
            d["equal_outputs"] = rep.get("all_files_equal")
            d["changed_order"] = ",".join(rep.get("changed_order",[]))
            d["seed_comparison"] = seed_state(s.get("seeds"))
            d["seed_basis"] = ("Original fits" if s["seeds"].get("original_fits") else
                               "Additional fits") if "seeds" in s else ""
            for seed in ("17","29","43"):
                d["primary_seed_"+seed]=s.get("seeds",{}).get("models",{}).get(seed)
                d["other_seed_"+seed]=s.get("seeds",{}).get("alternatives",{}).get(seed)
            d["evidence"] = e["basis"]
            d["notes"] = " ".join(r["notes"])
            yield d
