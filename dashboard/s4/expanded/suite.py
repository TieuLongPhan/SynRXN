"""Build and verify the S4 extension without changing the archived S4 experiment."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
S4=HERE.parent
S3=S4.parent/"s3"
sys.path.insert(0,str(S4))
from evidence_s4 import cross_family,require


def read(path):
    return json.loads(path.read_text())


def snapshot(path,name):
    data=path.read_text()
    prefix="window."+name+" = "
    require(data.startswith(prefix) and data.endswith(";\n"),"Snapshot format "+path.name)
    return json.loads(data[len(prefix):-2])


def same(a,b):
    require(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),f"Score mismatch {a}, {b}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verdict(gains):
    if min(gains)>0:
        return "ahead"
    if max(gains)<0:
        return "behind"
    return "mixed"


def sign(x):
    return int(x>0)-int(x<0)


def process(r,tables,batch):
    key=r["id"]
    endpoints=[]
    for s in r["scores"]:
        rep=s["replication"]
        e=s["paired"]
        require((key,s["label"])==(rep["id"],rep["label"])==(e["id"],e["label"]),"Mismatched endpoint")
        values=[s[t] for t in ("model","control","alt")]
        require(len(e["scores"])==3 and rep["original"]==values and e["evidence"],"Unlinked scores")
        require(rep["equal_scores"]==(rep["repeat"]==values) and
                rep["all_files_equal"]==(rep["original_evidence"]==rep["repeat_evidence"]),"Repeat mismatch")
        require(r["better"] in ("Higher","Lower"),"Missing direction")
        direction=1 if r["better"]=="Higher" else -1
        for x,y in zip(e["scores"],values,strict=True):
            require(math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-8),"Incorrect primary score")
        grid=s.get("seeds")
        changes={}
        for j,method in enumerate(("control","alternative"),1):
            difference=e[method]
            same(difference["gain"],direction*(e["scores"][0]-e["scores"][j]))
            bounds=difference["interval"]
            require((not e["replicates"] and bounds is None) or
                    (1900<=e["replicates"]<=2000 and len(bounds)==2 and bounds[0]<=bounds[1]),"Invalid interval")
            require(sign(values[0]-values[j])==sign(rep["repeat"][0]-rep["repeat"][j]),
                    "Repeat ordering changed. Review the archived conclusion.")
            if grid:
                require(set(grid["models"])=={"17","29","43"},"Incomplete sensitivity grid")
                compare=grid.get("controls",{}) if j==1 else grid["alternatives"]
                changes[method]=[k for k,x in grid["models"].items()
                                 if sign(x-compare.get(k,values[j]))!=sign(values[0]-values[j])]
        endpoints.append(dict(name=s["label"],primary=s["model"],control=s["control"],other=s["alt"],
            gain=e["alternative"]["gain"],interval=e["alternative"]["interval"],
            control_gain=e["control"]["gain"],control_interval=e["control"]["interval"],
            test=s["count"],groups=e["groups"],group_unit=e["grouping"],draws=e["replicates"],
            repeat_equal=rep["equal_scores"],outputs_equal=rep["all_files_equal"],
            population_check=rep["population"],seed_changes=changes))
    require(endpoints and len({s["name"] for s in endpoints})==len(endpoints),"Missing or duplicate score")
    against_control=verdict([s["control_gain"] for s in endpoints])
    require(against_control==r["outcome"].lower().split()[0],"S3 control verdict changed")
    return dict(id=key,family=r["family"],task=r["name"],type=r["task"],number=r["number"],
                dataset=r["dataset"],stage=r["stage"],batch=batch,tables=sorted(tables),
                versus_control=r["outcome"].lower(),versus_other=verdict([s["gain"] for s in endpoints]),
                primary=r["method"],control=r["details"][0].get("control",r["plan"]["control"]),
                other=r["scores"][0]["other"],unit=r["unit"],better=r["better"],endpoints=endpoints)


def inventory():
    initial=snapshot(S3/"data.js","S3")
    added=snapshot(S3/"extension.js","S3Extra")["added"]
    legacy=snapshot(S4/"data.js","S4")["bridge"]["s3"]
    require(legacy["source_hash"]==digest(S3/"data.js"),"Original S3 snapshot changed")
    old={r["id"]:r for r in legacy["rows"]}
    require(len(initial)==len(old)==63 and len(added)==30,"Changed evaluation batches")
    table_ids=defaultdict(set)
    for t in read(S3/"all-sources.json")["tables"]:
        for k in t["evaluations"]:
            table_ids[k].add(t["number"])
    result=[]
    for r in initial+added:
        k=r["id"]
        require(k in table_ids and table_ids[k],"Missing source "+k)
        row=process(r,table_ids[k],"Original 63" if k in old else "Added 30")
        if row["batch"]=="Original 63":
            for field,x in old[k].items():
                if field=="endpoints":
                    for a,b in zip(row[field],x,strict=True):
                        require(all(a[c]==v for c,v in b.items()),"Original S4 endpoint changed "+k)
                else:
                    require(row[field]==x,"Original S4 comparison changed "+k)
        result.append(row)
    require(len({r["id"] for r in result})==len(result)==len(table_ids)==93,"Wrong scope")
    require(Counter(r["stage"] for r in result)=={"Compared":71,"Limited":6,"Check first":16},"Status drift")
    require(len({r["family"] for r in result})==9 and len({r["type"] for r in result})==24,"Family drift")
    require(sum(len(r["endpoints"]) for r in result)==114,"Missing endpoint")
    return sorted(result,key=lambda r:(min(r["tables"]),r["id"]))


def summary(rows):
    scores=[s for r in rows for s in r["endpoints"]]
    paired=[s for s in scores if s["seed_changes"]]
    return dict(tasks=len(rows),tables=len({n for r in rows for n in r["tables"]}),scores=len(scores),
        ahead_control=sum(r["versus_control"]=="ahead" for r in rows),
        ahead_other=sum(r["versus_other"]=="ahead" for r in rows),
        both=sum(r["versus_control"]==r["versus_other"]=="ahead" for r in rows),
        reversals=[r["id"] for r in rows if r["versus_control"]=="ahead" and r["versus_other"]=="behind"],
        mixed=[r["id"] for r in rows if r["versus_control"]=="ahead" and r["versus_other"]=="mixed"],
        withheld=sum(any(not s["interval"] for s in r["endpoints"]) for r in rows),
        exact_scores=sum(s["repeat_equal"] for s in scores),identical_outputs=sum(s["outputs_equal"] for s in scores),
        seed_checks=len(paired),changed_control=sum(bool(s["seed_changes"]["control"]) for s in paired),
        changed_alternative=sum(bool(s["seed_changes"]["alternative"]) for s in paired))


def verify_studies(rows,studies):
    """Require one follow-up per added evaluation, including each separate label level."""
    pool={r["id"]:r for r in rows if r["batch"]=="Added 30"}
    used=set()
    def bind(key,test,label=None):
        r=pool[key]
        pts=r["endpoints"]
        if label is not None:
            pts=[p for p in pts if p["name"].split()[0]==label]
        require(len(pts)==1 and pts[0]["test"]==test,"Unmatched test set "+key)
        tag=key,pts[0]["name"]
        require(tag not in used,"Duplicated analysis "+key)
        used.add(tag)
        return pts[0]
    def match(e,values):
        for k,v in zip(("primary","control","other"),values,strict=True):
            same(e[k],v)
    for m in studies["maps"]["rows"]:
        e=bind(m["id"],m["test"])
        match(e,m["scenarios"]["distinct"]["scores"])
        require(m["stage"]==pool[m["id"]]["stage"] and len(m["scenarios"])==6,"Wrong mapping analysis")
        for v in m["scenarios"].values():
            for h,n,x in zip(v["hits"],v["denominators"],v["scores"],strict=True):
                same(100*h/n,x)
    for b in studies["balance"]["tables"]:
        e=bind(b["id"],b["test"])
        for run in ("first","repeat"):
            match(e,b[run]["exact"]["scores"])
            for rule in ("exact","halide","conservation"):
                a=b[run][rule]
                same(a["gain"],a["scores"][0]-a["scores"][2])
                for h,x in zip(a["counts"],a["scores"],strict=True):
                    same(x,100*h/b["test"])
    for p in studies["views"]["pairs"]:
        for task in ("classification","clustering"):
            v=p[task]
            for side in ("balanced","unbalanced"):
                e=bind(f"{p[side]}-reaction_{task}",p["test"])
                same(e["primary"],v[side])
            same(v["delta"],v["balanced"]-v["unbalanced"])
            require(v["repeat_equal"] and p["draws"]==2000,"Pair repeat or interval missing")
    for t in studies["views"]["levels"]:
        e=bind(f"{t['table']}-reaction_{t['task']}",t["test"],t["level"])
        same(e["primary"],t["model"])
        same(e["other"],t["alternative"])
        same(t["delta"],t["model"]-t["alternative"])
    for r in studies["mechanisms"]["rows"]:
        e=bind(r["id"],r["test"])
        match(e,[100*h/r["test"] for h in r["counts"]["top1"]])
        for i,v in enumerate(r["counts"]["screened"]):
            require(r["counts"]["top1"][i]<=v<=r["counts"]["top5"][i],"Impossible ranking")
            same(r["screening"]["gain"][i],100*(v-r["counts"]["top1"][i])/r["test"])
        if r["number"]==10:
            a=r["restricted"]
            require(a["repeat_equal"] and len(a["folds"])==5 and
                    sum(f["test"] for f in a["folds"])==a["matched_test_ids"]==r["test"],"Incomplete refit")
            for f in a["folds"]:
                require(0<f["restricted_train"]<f["original_train"]==r["test"]-f["test"],"Wrong fold")
            control=r["size_control"]
            require([t["seed"] for t in control["runs"]]==[17,29,43] and
                    len({t["training_ids"] for t in control["runs"]})==3 and
                    all(t["train_sizes"]==[f["restricted_train"] for f in a["folds"]]
                        for t in control["runs"]),"Mismatched training sizes")
            for i,h in enumerate(a["counts"]["top1"]):
                old=r["counts"]["top1"][i]
                mean=100*sum(t["counts"]["top1"][i] for t in control["runs"])/(3*r["test"])
                same(mean,control["mean"][i])
                same(100*h/r["test"]-mean,control["restricted_minus_random"]["gain"][i])
                same(mean-100*old/r["test"],control["random_minus_original"]["gain"][i])
                same(a["effect"]["gain"][i],100*(h-old)/r["test"])
                require(h-old==a["gained"][i]-a["lost"][i],"Wrong changed prediction count")
    require(used=={(k,s["name"]) for k,r in pool.items() for s in r["endpoints"]} and len(used)==38,
            "Missing added follow-up")


def build():
    rows=inventory()
    studies={k:read(HERE/(k+".json")) for k in ("maps","views","balance","mechanisms")}
    verify_studies(rows,studies)
    main=[r for r in rows if r["stage"]=="Compared"]
    families=cross_family(rows)
    for f in families:
        f["tables"]=len({n for r in main if r["family"]==f["family"] for n in r["tables"]})
    files=[S3/"data.js",S3/"extension.js",S3/"all-sources.json",S4/"data.js",S4/"design.json",
           S4/"evidence_s4.py",*sorted(HERE.glob("*.py")),*sorted(HERE.glob("*.json"))]
    return dict(rows=rows,summary=summary(rows),main=summary(main),families=families,
                studies=studies,hashes={str(p.relative_to(S4.parent)):digest(p) for p in files})


def csv_string(rows):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    return buf.getvalue()


def outputs(data):
    tasks=[]
    scores=[]
    for row in data["rows"]:
        base={k:v for k,v in row.items() if k!="endpoints"}
        tasks.append(dict(**base,scores=len(row["endpoints"])))
        for s in row["endpoints"]:
            scores.append(dict(**base,endpoint=s["name"],test=s["test"],primary_score=s["primary"],
                control_score=s["control"],other_score=s["other"],gain_vs_control=s["control_gain"],
                interval_vs_control=s["control_interval"],gain_vs_other=s["gain"],interval_vs_other=s["interval"],
                **{k:s[k] for k in ("groups","group_unit","draws","repeat_equal","outputs_equal","population_check","seed_changes")}))
    return {"suite.js":"window.S4Expanded = "+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+";\n",
            "families.csv":csv_string(data["families"]),"evaluations.csv":csv_string(tasks),
            "comparisons.csv":csv_string(scores)}


def check(write=False):
    data=build()
    for name,text in outputs(data).items():
        path=HERE/name
        if write:
            require(shutil.disk_usage(HERE).free>10*1024**3,"Low storage")
            tmp=path.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(path)
        require(path.read_text()==text,"Stale S4 file "+name)
    print("PASS · 93 evaluations, 114 scores, 30 follow-ups covering 38 new endpoints, 71 main comparisons")
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    check(args.write)
