"""Offline integrity checks for collaborators. Only Python's standard library is required."""
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from evidence_s4 import check_code, cross_family, require

HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a,b):
    require(math.isfinite(a) and math.isclose(a,b,abs_tol=1e-8),f"Different values {a} and {b}")


def snapshot(file="data.js",prefix="window.S4 = "):
    s=(HERE/file).read_text()
    require(s.startswith(prefix),"Unexpected data format")
    return json.loads(s[len(prefix):].rstrip(";\n"))


def read_csv(name):
    with (HERE/name).open(newline="") as f:
        return list(csv.DictReader(f))


def exact_csv(name,rows):
    actual=read_csv(name)
    require(len(actual)==len(rows) and actual,name)
    require(set(actual[0])==set().union(*(r.keys() for r in rows)),name+" columns")
    for record,original in zip(actual,rows,strict=True):
        for k,value in record.items():
            v=original.get(k,"")
            if isinstance(v,(list,dict)):
                require(v==json.loads(value),name+" "+k)
            else:
                require(str(v)==value,name+" "+k)


def check_runs(d,plan):
    counts=Counter((x["job"],x["model"]) for x in d["ledger"])
    require(len(d["ledger"])==114 and len(counts)==24,"Unexpected model grid")
    exact_csv("runs.csv",d["ledger"])
    grid={"median":[[]]}
    for item,key in zip(plan["models"][1:],("knn","ridge","forest","mpnn"),strict=True):
        grid[key]=[list(c) for c in itertools.product(*item["search"].values())]
    slots=set()
    trials=read_csv("trials.csv")
    by_key=defaultdict(list)
    for r in trials:
        key=r["job"],int(r["fold"]),r["model"]
        by_key[key].append(r)
    require(len(trials)==831 and len(by_key)==114,"Incomplete trial records")
    playback=d["replay"]
    require(playback["script"]==digest(HERE/"replay.py"),"Replay changed")
    reproduced=playback["records"]
    require(len(reproduced)==60 and sum(v["rows"] for v in reproduced)==472248,"Neural replay count")
    require(all(max(v["max_difference"],v["validation_difference"])<.01 for v in reproduced),"Neural difference")
    require({(v["checkpoint"],v["predictions"]) for v in reproduced}==
            {(h,r["saved_predictions"]) for r in d["ledger"] for h in r["checkpoint_hashes"]},"Neural outputs")
    denominators={}
    for r in d["ledger"]:
        j,i,m=r["job"],r["fold"],r["model"]
        key=j,i,m
        require(j in ("flat","retained","source","corrected","row","bh"),"Unexpected setting")
        require(m in (["ridge"] if j=="corrected" else ["median","ridge","forest"] if j=="bh" else grid),"Model")
        require(0<=i<(3 if j=="bh" else 5) and key not in slots,"Fold")
        slots.add(key)
        check_code(m,r["code"])
        denom=("bh" if j=="bh" else "row" if j=="row" else "main",i)
        require(denominators.setdefault(denom,r["denominator"])==r["denominator"],"Mismatched test sets")
        if j!="bh":
            require(r["training"]+r["validation_rows"]+r["test"]==39354,"HiTEA population")
        seeds=[17,29,43] if j!="bh" and m in ("forest","mpnn") else [17]
        require(r["seeds"]==seeds,"Seeds")
        require(len(r["checkpoint_hashes"])==(3 if m=="mpnn" else 0),"Missing neural model")
        a=by_key[key]
        t=len(grid[m])
        require(len(a)==r["n_trials"]==t+len(seeds)-1,"Trial count")
        require([json.loads(x["config"]) for x in a[:t]]==grid[m],"Grid identity")
        best=min(a[:t],key=lambda x:float(x["validation"]))
        compare(float(best["validation"]),r["validation"])
        require(r["config"]==json.loads(best["config"]),"Selection")
        for n,x in enumerate(a):
            require(int(x["trial"])==n+1 and int(x["seed"])==(17 if n<t else seeds[n-t+1]),"Trial identity")
            require(math.isfinite(float(x["validation"])) and float(x["seconds"])>=0,"Trial values")
            use=json.loads(x["config"])==r["config"]
            require((n<t or use) and str(use)==x["selected"],"Additional seed selection")
            if m=="mpnn":
                h=json.loads(x["history"])
                ix=h.index(min(h))
                require(all(math.isfinite(v) for v in h) and ix==int(x["chosen"]) and len(h)==min(100,ix+16),"Epoch selection")
                compare(min(h),float(x["validation"]))
        compare(sum(float(x["seconds"]) for x in a),r["seconds"])
    require(len(slots)==114 and len(set(denominators.values()))==13,"Test identities")


def check_hi(d):
    a=d["audit"]
    require(a["source"]["exact_id_and_target_matches"]==39546 and a["source"]["excluded_rows"]==192,"Source count")
    require(sum(a["outer_fold_rows"].values())==39354 and sum(a["ranking_panels_by_fold"].values())==429,"Folds")
    require(not any(a["grouped_fold_relation_overlaps"].values()),"Leakage")
    require(len(d["panel_sizes"])==429 and min(d["panel_sizes"])>=5,"Ranking cohort")
    for j in ("source","row"):
        require(sum(f["test"] for f in d["exposure"][j])==39354,"Missing diagnostic")
    require(all(not any(v["shared"].values()) for v in d["exposure"]["source"]),"Exposure")
    r=d["results"]
    exact_csv("hiTea.csv",r["records"])
    exact_csv("contrasts.csv",r["primary"])
    exact_csv("panels.csv",r["sensitivity"])
    for s in r["sensitivity"]:
        compare(s["flat"]-s["source"],s["gain"])
        require(s["better"]+s["tied"]+s["worse"]==s["panels"],"Panel count")
    for m in ("forest","knn","ridge","mpnn"):
        v=[s for s in r["sensitivity"] if s["model"]==m]
        total=v[0]
        for subset in (v[2:4],v[4:]):
            require(sum(a["panels"] for a in subset)==429,"Panel strata")
            compare(sum(a["gain"]*a["panels"] for a in subset)/429,total["gain"])
    matrix={(x["job"],x["model"]):x for x in r["records"]}
    require(len(matrix)==len(r["records"])==21,"Missing metrics")
    for (j,m),x in matrix.items():
        require(x["rows"]==39354 and ("regret1" in x)==(j!="row"),"Metric coverage")
        require(x["fallback"]==(0 if m=="median" else r["categories"][j]["rows"]),"Fallback")
        for k in x["seeds"][0]:
            compare(mean(s[k] for s in x["seeds"]),x[k])
        if j!="row":
            require(0<=x["regret3"]<=x["regret1"]<=100 and 0<=x["within5"]<=100,"Invalid ranking")
    require(len(r["primary"])==8 and len(r["secondary"])==26,"Comparisons")
    for z in r["primary"]+r["secondary"]+r["controls"]:
        k={"component":"component_mae","row":"row_mae","regret1":"regret1"}[z["metric"]]
        m=z["model"]
        ref=("source","median") if z in r["controls"] else (z.get("first","flat"),m)
        compare(matrix[ref][k]-matrix[z.get("second","source"),m][k],z["gain"])
        if "simultaneous" in z:
            compare(mean(z["simultaneous"]),z["gain"])
    x=d["panel"]
    require(len(x["choices"])==x["candidates"] and sum(v["rows"] for v in x["choices"])==x["rows"],"Example panel")
    for v in x["choices"]:
        compare(median(v["measurements"]),v["measured"])
    vals=x["choices"]
    compare(max(v["measured"] for v in vals)-mean(v["measured"] for v in vals if v["prediction"]==max(t["prediction"] for t in vals)),x["regret"])
    exact_csv("transfer.csv",[dict(source=t["source"],rows=t["rows"],groups=t["groups"],method=m,**s)
               for t in d["bh"] for m,s in t["models"].items()])
    for t in d["bh"]:
        require(t["training"]+t["validation"]+t["removed"]+t["rows"]==24806,"Transfer exclusions")
        for m in ("ridge","forest"):
            q=t["models"]
            compare(q["median"]["component_mae"]-q[m]["component_mae"],q[m]["vs_median"]["gain"])


def check_bridge(b):
    rows=b["s3"]["rows"]
    require(len({r["id"] for r in rows})==63 and Counter(r["stage"] for r in rows)==
            {"Compared":47,"Limited":5,"Check first":11},"S3 scope")
    original=HERE.parent/"s3/data.js"
    if original.exists():
        require(digest(original)==b["s3"]["source_hash"],"S3 has changed")
        source={v["id"]:v for v in snapshot("../s3/data.js","window.S3 = ")}
        for r in rows:
            s=source[r["id"]]
            require(s["outcome"].lower()==r["versus_control"] and s["stage"]==r["stage"],"S3 status")
            for v,t in zip(r["endpoints"],s["scores"],strict=True):
                compare(v["primary"],t["model"])
                compare(v["control"],t["control"])
                compare(v["other"],t["alt"])
                compare(v["gain"],t["paired"]["alternative"]["gain"])
    require(b["families"]==cross_family(rows),"S3 counts")
    exact_csv("families.csv",b["families"])
    phases=b["panels"]
    require([p["table"] for p in phases]==[56,53,54,55] and sum(p["rows"] for p in phases)==5968,"Minot wells")
    require(sum(p["groups"] for p in phases)==93 and sum(p["informative"] for p in phases)==62,"Minot groups")
    for p in phases:
        require(p["unit"]=="percentage points" and p["replayed_checkpoints"]==5,"Prediction units")
        for a in (p,p["varying"]):
            curves=a["curves"]
            for method,v in curves.items():
                y=v["mean"]
                require(len(y)==5 and all(x+1e-8>=z for x,z in zip(y,y[1:])),"Best so far")
                for i in range(2):
                    compare(y[i],curves["control"]["mean"][i])
                compare(curves["control"]["mean"][-1]-y[-1],v["vs_random"]["mean"])
                compare(p["curves"][method]["mean"][-1]*p["groups"],
                        p["varying"]["curves"][method]["mean"][-1]*p["informative"])
            for v in a["paired"]:
                for key in ("mae","regret"):
                    compare(a["methods"][v["b"]][key]["mean"]-a["methods"][v["a"]][key]["mean"],v[key]["mean"])
                compare(curves[v["b"]]["mean"][-1]-curves[v["a"]]["mean"][-1],v["after5"]["mean"])
    exact_csv("minot.csv",[dict(table=p["table"],rows=p["rows"],substrates=p["groups"],method=m,
              **{f"pick{i+1}":x for i,x in enumerate(v["mean"])},gain=v["vs_random"]["mean"],
              interval=v["vs_random"]["interval"]) for p in phases for m,v in p["curves"].items()])


if __name__=="__main__":
    data=snapshot()
    path=HERE.parents[1]/"Data/metadata/reconstruction/case_studies/hitea_protocol.json"
    require(digest(path)==data["inputs"]["protocol"] and digest(HERE/"design.json")==data["inputs"]["plan"],"Plan changed")
    require(digest(HERE/"bridge.py")==data["bridge"]["script"],"Minot script changed")
    check_runs(data,json.loads(path.read_text()))
    check_hi(data)
    check_bridge(data["bridge"])
    print("PASS · original S4 study, 114 runs, 831 trial records, 8 primary effects, 3 source tests and 4 Minot replays")
    from expanded.suite import check as check_expanded
    check_expanded()
