"""Recalculate each reported S3 endpoint and estimate paired test-set uncertainty.

Run from the private S3 results directory. Only aggregate statistics leave it.
"""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

from repairs import hitea as hitea_inputs

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from engine import sources, require, sha, ids_digest, partition
from paired import paired, average_precision, summarize
from report import embedded, planned, run_paths, lines, artifacts

RDLogger.DisableLog("rdApp.*")
RUN = Path.cwd()
SCOPE = {t["id"]: t for t in embedded("tasks") if t["id"] in planned()}
FILES = run_paths(RUN)
RUNS = {}
SEEDS = ["17","29","43"]


def meta(k):
    if k not in RUNS:
        RUNS[k] = json.loads(FILES[k].read_text())
    return RUNS[k]


def predictions(k, expected=None):
    info = meta(k)
    path = FILES[k].with_suffix(".csv")
    if info.get("predictions_sha256"):
        require(sha(path)==info["predictions_sha256"],"Changed predictions "+k)
    df = pd.read_csv(path,index_col="record_id",keep_default_na=False, float_precision="round_trip")
    require(df.index.is_unique and len(df)==info["test"] and ids_digest(df.index)==info["test_sha256"],
            "Bad test population "+k)
    if expected is not None:
        require(len(df)==len(expected) and set(df.index)==set(expected), "Missing eligible IDs "+k)
        df = df.loc[list(expected)]
    return df


def verify(result, k, second=None):
    key = result["id"]
    comparison = meta(second) if second else None
    reported = list(lines(SCOPE[key], [meta(k)], comparison))
    match, = [r for r in reported if r["label"]==result["label"]]
    expected = [match[v] for v in ("model","control","alt")]
    require(np.allclose(result["scores"],expected,rtol=1e-7,atol=1e-8),
            f"Score mismatch {key}: {result['scores']} vs {expected}")
    result["evidence"] = artifacts(FILES, [s for s in (k,second) if s])
    print(key,result["label"],result["items"],result["groups"],result["replicates"])
    return result


def metric(k):
    return SCOPE[k]["metric"]


def mae(k, target, frame, groups, unit, model, other, label=None):
    def residuals(columns):
        return np.mean([np.abs(frame[c].to_numpy()-target) for c in columns],axis=0)
    values = np.column_stack([residuals(model), residuals(["control"]),residuals(other)])
    return paired(k,label or metric(k),groups,values,unit)


def numerical():
    from physics import canonical, TARGETS, task
    for n in (35,51,52,80,81,82,83,84,85,86,88):
        p, = sources(n)
        entries = {}
        with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:
            for r in csv.DictReader(f):
                part = r.get("proposed_split") or r.get("split")
                if part and part!="test":
                    continue
                key = r.get("source_record_id") or r["r_id"]
                group = r.get("reactant_pair_group") or r.get("reaction_group")
                count = 0
                if not group:
                    left,right = r["aam"].split(">>")
                    a = canonical(left)
                    b = canonical(right) if n!=84 else ""
                    group = a if n==84 else ">>".join(sorted([a,b]))
                    count = a.count(".")+1
                if (part or partition(group))=="test":
                    require(key not in entries, "Repeated physical measurement")
                    entries[key] = (group,r,count)
        for col in TARGETS.get(n,["ea"]):
            k = f"{n}-{task(col)}"
            for order in ([1,2] if n==83 else [None]):
                label = col if not order else f"{order}-molecule"
                name = f"{k}-{label}"
                ids = [s for s,v in entries.items() if not order or v[2]==order]
                df = predictions(name,ids)
                y = np.array([float(entries[s][1][col]) for s in ids])
                group = [entries[s][0] for s in ids]
                unit = "substrate" if n==84 else "reactant pair" if n==35 else "reaction group"
                primary,other = (["ridge"],SEEDS) if n==84 else (SEEDS,["ridge"])
                yield verify(mae(k,y,df,group,unit,primary,other,label),name)
    for n in (16,18):
        k = f"{n}-enzyme_kinetic_parameters"
        table = pq.read_table(sources(n)[0],columns=["source_record_id","native_cluster_40",
                "derived_split","target_log10_brenda_record"]).to_pandas()
        test = table[table.derived_split=="test"]
        train = table[table.derived_split=="train"]
        require(set(train.native_cluster_40).isdisjoint(test.native_cluster_40),"Sequence overlap")
        df = predictions(k,test.source_record_id)
        require(np.allclose(df.control,train.target_log10_brenda_record.median()),"Kinetic control")
        yield verify(mae(k,test.target_log10_brenda_record.to_numpy(),df,test.native_cluster_40,
                         "40% sequence cluster",["model"],["knn"]),k)
    for n in range(61,66):
        k = f"{n}-enantioselectivity"
        table = pq.read_table(sources(n)[0],columns=["record_id","inputs_json","targets_json","split"])
        groups, response, ids = [], [], []
        for r in table.to_pylist():
            if n<63 and r["split"]!="test":
                continue
            a = json.loads(r["inputs_json"])
            groups.append(tuple(sorted(Chem.CanonSmiles(a[f"reactant_{j}_canonical_smiles"]) for j in (1,2))))
            response.append(abs(float(json.loads(r["targets_json"])["abs_ee" if n==61 else "p1_ee"])))
            ids.append(r["record_id"])
        df = predictions(k,ids)
        yield verify(mae(k,np.array(response),df,groups,"substrate pair",
                         ["trees-"+s for s in SEEDS],SEEDS),k)
    for n in (59,60):
        k = f"{n}-product_distribution"
        table = pq.read_table(sources(n)[0],columns=["record_id","context_json","targets_json"]).to_pylist()
        groups = [json.loads(r["context_json"])["experiment"] for r in table]
        df = predictions(k,[r["record_id"] for r in table])
        for name in meta(k)["scores"]:
            y = np.array([json.loads(r["targets_json"])[name] for r in table])
            v = np.column_stack([abs(df[m+"-"+name].to_numpy()-y) for m in ("model","control","trees")])
            yield verify(paired(k,name,groups,v,"experiment"),k)


def yield_sets():
    for n,name in ((53,"minot"),(13,"bh"),(58,"cernak"),(15,"uspto")):
        k = f"{n}-yield_conversion"
        extra = k+"-comparison"
        if n == 53:
            data = pq.read_table("work/minot.parquet").to_pandas().rename(columns={
                "random_split":"split","conversion_fraction":"target_fraction","substrate_group":"group_id"})
            data["cohort"] = "Minot"
        else:
            data = pq.read_table(f"work/{name}-yield-clean.parquet",
                   columns=["record_id","group_id","split","target_fraction","cohort"]).to_pandas()
        test = data[data.split=="test"]
        require(set(test.group_id).isdisjoint(data[data.split!="test"].group_id),"Chemical split overlap")
        primary = predictions(k,test.record_id)
        ridge = predictions(extra,test.record_id)
        for label, section in test.groupby("cohort"):
            train = data[(data.cohort==label) & (data.split=="train")]
            y = section.target_fraction.to_numpy()
            v = np.column_stack([np.abs(primary.loc[section.record_id,"prediction"].to_numpy()-y),
                                 np.abs(train.target_fraction.median()-y),
                                 np.abs(ridge.loc[section.record_id,"prediction"].to_numpy()-y)])*100
            unit = "substrate" if n==53 else "substrate pair" if n==58 else "transformation"
            yield verify(paired(k,label,section.group_id,v,unit,basis="release scorer and independent MAE"),k,extra)


def small_tasks():
    for n in (32,33):
        k = f"{n}-ts_geometry"
        ids, groups, scores = [], [], []
        weight = meta(k)["fitted_weight"]
        def align(x,target):
            u,_,vt = np.linalg.svd(x.T @ target)
            return x @ u @ np.diag([1,1,np.sign(np.linalg.det(u@vt))]) @ vt
        with sources(n)[0].open() as f:
            for row in csv.DictReader(f):
                g = row.get("endpoint_group") or row["formula"]
                if (row.get("native_split") or partition(g))!="test":
                    continue
                a,b,t = (np.asarray(json.loads(row[x+"_positions_A"])) for x in ("reactant","product","ts"))
                a,b,t = (v-v.mean(0) for v in (a,b,t))
                delta = align(b,a)-a
                scores.append([np.sqrt(np.mean(np.sum((align(a+alpha*delta,t)-t)**2,axis=1)))
                               for alpha in (.5,0.,weight)])
                groups.append(g)
                ids.append(row["source_record_id"])
        df = predictions(k,ids)
        require(np.allclose(df[["model","control","fitted"]],scores,atol=1e-7),"RMSD disagreement")
        yield verify(paired(k,metric(k),groups,scores,"endpoint group" if n==32 else "formula",
                            basis="ordered coordinates and fitted weight"),k)
    for n in (12,57,25):
        k = f"{n}-" + ("reaction_component_design" if n==25 else "regioselectivity")
        frame = predictions(k)
        if n==12:
            with gzip.open(sources(n)[0],"rt") as f:
                labels = {r["sample_id"]:r["chemical_split_group"] for r in csv.DictReader(f)
                          if partition(r["chemical_split_group"])=="test"}
            require(set(labels)==set(frame.index),"Site IDs changed")
            group = [labels[k] for k in frame.index]
        elif n==25:
            group = [json.loads(v)[0] for v in frame.index]
        else:
            group = frame.index.to_list()
        vals = 100*frame[["model","control","frequency" if n==25 else "trees"]].to_numpy()
        require(((vals>=0)&(vals<=100)).all(),"Hit outside range")
        yield verify(paired(k,metric(k),group,vals,"transformation" if n==25 else "substrate",
                            True,basis="archived per-query hits"),k)


def run(sections):
    folder = RUN/"publication"
    folder.mkdir(exist_ok=True)
    for section in sections:
        records = list(globals()[section]())
        target = folder/f"{section}.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(records,indent=2,allow_nan=False))
        temp.replace(target)



def retrieval():
    from retrieval import records,distance,shared_procedures
    from text_retrieval import canonical
    for n in (93,9,8,7):
        k = f"{n}-" + ("procedure_generation" if n==8 else "condition_recovery")
        extra = k+"-comparison"
        pred = predictions(k)
        pred["character"] = predictions(extra,pred.index).neighbor
        ids = set(pred.index)
        wanted = {x for seq in pred.to_numpy() for x in seq}
        require(ids.isdisjoint(wanted),"Self retrieval")
        if n==8:
            require(wanted.isdisjoint(shared_procedures()),"Shared procedure text in training")
        train, test = {}, {}
        candidate_count = 0
        for key,part,pair,tgt in records(n):
            if part=="test" and all(pair) and tgt:
                candidate_count += 1
            if key in wanted:
                require(part == "train" and key not in train,"Invalid neighbor")
                train[key] = tgt
            if key in ids:
                require(part == "test" and key not in test,"Unexpected test row")
                test[key] = (pair,tgt)
        require(len(test)==len(ids) and len(train)==len(wanted),"Missing released records")
        require(candidate_count==len(ids),"Test records silently dropped")
        canonical_groups = {}
        groups, stats = [], []
        for key, *neighbors in pred.itertuples():
            pair,truth = test[key]
            if pair not in canonical_groups:
                canonical_groups[pair] = canonical(pair)
            groups.append(canonical_groups[pair])
            if n==8:
                stats.append([distance(train[s],truth) for s in neighbors])
            else:
                observed = set(x[0] for x in truth)
                ref = Counter(truth)
                def counts(s):
                    predicted = Counter(x for x in train[s] if x[0] in observed)
                    return (200*sum((predicted & ref).values()),len(truth)+sum(predicted.values()))
                stats.append([counts(s) for s in neighbors])
        require(None not in groups,"Missing canonical group")
        yield verify(paired(k,metric(k),groups,stats,"endpoint pair",n!=8,n!=8),k,extra)


def transformations():
    from synthesis_source import rows,pinned
    from templates import split
    from ast import literal_eval
    for n in (94,95):
        for task in ("forward_prediction","retrosynthesis"):
            k = f"{n}-{task}"
            retro = task=="retrosynthesis"
            assignments = split(n,retro)
            require(Counter(assignments.values())==meta(k)["split_counts"] and
                    ids_digest(i for i,p in assignments.items() if p=="train")==meta(k)["train_sha256"],
                    "Different synthesis training cohort")
            if n==95 and not retro:
                center = meta("95-reaction_center")
                for part,col in (("train","train_sha256"),("valid","validation_sha256"),("test","test_sha256")):
                    require(ids_digest(i for i,p in assignments.items() if p==part)==center[col],
                            "Changed atom-pair split")
            answers = defaultdict(set)
            for key,part,left,right,docs,ok in rows(n):
                if part=="test":
                    answers[right if retro else left].add(left if retro else right)
            df = predictions(k,answers)
            columns = ["model","control","direct" if retro else "frequency"]
            with gzip.open(FILES[k].with_suffix(".jsonl.gz"),"rt") as stream:
                for (q,truth,best,direct,choices), (key,model,control,alt) in zip(
                        map(json.loads,stream),df[columns].itertuples(),strict=True):
                    require(q==key and set(truth)==answers[q],"Different synthesis references")
                    require(best == (choices[0] if choices else None) and model==int(best in truth),"Top-1 error")
                    if retro:
                        require(np.isclose(control,sum(v in truth for v in choices)/max(1,len(choices)))
                                and alt==int(direct in truth),"Wrong reverse control")
                    else:
                        require(control==int(direct in truth),"Wrong transfer")
            yield verify(paired(k,metric(k),df.index,100*df[columns].to_numpy(),
                                "canonical query",True,basis="corrected targets and archived candidate lists"),k)
    k = "95-reaction_center"
    with gzip.open(pinned(95),"rt") as stream:
        target = {r["r_id"]:set(tuple(sorted(p)) for p in literal_eval(r["rc"]))
                  for r in csv.DictReader(stream) if r["split"]=="test"}
    df = predictions(k,target)
    stats = []
    groups = {key:left for key,part,left,right,docs,ok in rows(95) if part=="test"}
    with gzip.open(FILES[k].with_suffix(".jsonl.gz"),"rt") as stream:
        for (key,best,other), row in zip(map(json.loads,stream),df.itertuples(),strict=True):
            require(row.Index==key and len(target[key])==row.reference,"Center reference mismatch")
            def score(guesses):
                p = set(map(tuple,guesses))
                return [200*len(target[key] & p),len(target[key])+len(p)]
            stats.append([score(best),score([]),score(other)])
    yield verify(paired(k,metric(k),[groups[key] for key in df.index],stats,
                        "canonical reactant set",True,True,basis="repaired changed-pair sets"),k)



def panel_values(panel, y, methods, bh=False, min_size=2):
    stats = {}
    for group,recipes in panel.items():
        if len(recipes)<min_size or (bh and any(len(ids)>1 for ids in recipes.values())):
            continue
        bins = [recipes[r] for r in sorted(recipes)]
        actual = np.array([y[b].mean() for b in bins])
        if np.ptp(actual)==0:
            continue
        best = actual.max()
        def regret(p):
            return best-actual[np.argmax([p[b].mean() for b in bins])]
        stats[group] = [regret(methods[0]),best-actual.mean(),regret(methods[1])]
    return stats


def campaigns():
    from screens import labels
    for n in (13,53,54,55,56,58):
        k = f"{n}-condition_ranking"
        if n in (13,58):
            path = "work/bh-yield-clean.parquet" if n==13 else "work/cernak-yield-clean.parquet"
            df = pq.read_table(path).to_pandas()
            if n==13:
                df = df[df.split=="test"]
        else:
            df = pq.read_table("work/minot.parquet").to_pandas()
            df = df[df.source_table==n].rename(columns={"substrate_group":"group_id",
                "conversion_fraction":"target_fraction"})
            df["cohort"] = str(n)
        p = predictions(k,df.record_id)
        truth = labels(n)
        panel = defaultdict(lambda:defaultdict(list))
        for j,(row,g) in enumerate(zip(df.record_id,df.group_id)):
            panel[g][truth[row][1]].append(j)
        stats = panel_values(panel,100*df.target_fraction.to_numpy(),[p.model.to_numpy(),p.ridge.to_numpy()],n==13)
        require(set(stats)==set(meta(k)["panels"]),"Different informative panels")
        yield verify(paired(k,metric(k),list(stats),list(stats.values()),"informative panel"),k)
        if n==58:
            continue
        k = f"{n}-reaction_success"
        if n==13:
            skip = [a for a,b in meta(k)["folds"].items() if b.get("skip")]
            df = df[~df.cohort.isin(skip)]
        p = predictions(k,df.record_id)
        strata = []
        for cohort, d in df.groupby("cohort"):
            ref = [truth[j][0] for j in d.record_id]
            methods = [p.loc[d.record_id,a].to_numpy() for a in ("model","control","ridge")]
            strata.append(average_precision(ref,methods,d.group_id,k+cohort))
        point = np.mean([s[0] for s in strata],axis=0)
        # A cohort with insufficient independent groups prevents a pooled interval.
        draws = None
        if all(s[1] is not None for s in strata):
            size = min(len(s[1]) for s in strata)
            draws = np.mean([s[1][:size] for s in strata],axis=0)
        yield verify(summarize(k,metric(k),"substrate within cohort",sum(v[2] for v in strata),
                      len(df),point,draws,True,"native binary labels and tied scores"),k)


def hitea():
    k = "14-yield_conversion"
    if k not in FILES:
        return
    p = predictions(k)
    with gzip.open(sources(14)[0],"rt") as stream:
        rows = {r["sample_id"]:r for r in csv.DictReader(stream) if r["sample_id"] in p.index}
    require(set(rows)==set(p.index),"Missing HiTEA data")
    y = np.array([float(rows[s]["yield_pct"]) for s in p.index])
    groups = [rows[s]["notebook_id"] or rows[s]["screen_id"] for s in p.index]
    yield verify(mae(k,y,p,groups,"notebook or screen",["model"],["ridge"]),k)
    k = "14-condition_ranking"
    repair = Path(__import__("os").getenv("HITEA_FIELDS","../assays_hitea.json.gz"))
    details = hitea_inputs.validate(repair)
    panel = defaultdict(lambda:defaultdict(list))
    for j, sample in enumerate(p.index):
        r = rows[sample]
        wave = json.loads(r["source_metadata_json"])["uv_wavelength_nm"]
        group = (r["screen_id"],r["chemical_split_group"],r["yield_measurement_type"],wave)
        panel[group][json.dumps(details[sample],sort_keys=True)].append(j)
    scores = panel_values(panel,y,[p.model.to_numpy(),p.ridge.to_numpy()],min_size=5)
    yield verify(paired(k,metric(k),[g[0] for g in scores],list(scores.values()),"screen"),k)


def check_flow(n, data):
    """Rebuild the observed objective or the held-out error from released measurements."""
    from random import Random
    from policies import solvent
    table = pq.read_table(sources(n)[0],columns=["inputs_json","targets_json","context_json","native_json"])
    settings, features, groups, product = defaultdict(list),[],[],[]
    for r in table.to_pylist():
        inp = json.loads(r["inputs_json"])
        tgt = json.loads(r["targets_json"])
        ramp = json.loads(r["context_json"])["experiment"]
        a,b = inp["SOLVENT A SMILES"],inp["SOLVENT B SMILES"]
        fraction = inp["SolventB%"]
        temp,time = (inp["temperature_c"]-175)/50,inp["residence_time_min"]
        if n==59:
            settings[a,b,fraction,temp,round(time,1)].append([tgt["Product 2"],tgt["Product 3"]])
        else:
            if ramp==6:
                require(json.loads(r["native_json"])["SOLVENT B NAME"]=="Cyclohexane","Wrong solvent")
                b = "C1CCCCC1"
            mix = solvent(a)*(1-fraction)+solvent(b)*fraction
            t = time/15
            features.append(np.r_[1,mix,mix*temp,mix*t,temp,t,temp*temp,t*t,fraction*(1-fraction)])
            groups.append(ramp)
            product.append(tgt["Product"])
    if n==59:
        require(len(settings)==data["test"]==810,"Changed point pool")
        rewards = []
        for key in sorted(settings):
            p2,p3 = np.mean(settings[key],axis=0)
            y = p2+p3
            rewards.append(5*y+(p2/y if y else 0)-3*key[-2]-.05*key[-1])
        return lambda picks: np.maximum.accumulate(np.array(rewards)[picks])
    order = sorted(set(groups))
    Random(42).shuffle(order)
    require(order[:2]==data["held_out"],"Wrong test ramps")
    te = np.isin(groups,order[:2])
    x,y = np.stack(features),np.array(product)
    require(te.sum()==data["test"],"Wrong ramp denominator")

    def errors(picks):
        require(picks[0]==order[2] and set(picks)<=set(order[2:]),"Held-out ramp acquired")
        out = []
        for stop in range(1,len(picks)+1):
            tr = np.isin(groups,picks[:stop])
            # Independent dual ridge solve, with the same penalized constant.
            gram = x[tr]@x[tr].T + 2*np.eye(tr.sum())
            p = x[te]@x[tr].T@np.linalg.solve(gram,y[tr])
            out.append(np.mean((p-y[te])**2))
        return out
    return errors


def acquisition():
    # Use panel means across paired seeds. A seed is not an independent chemical replicate.
    for n in (53,54,55,56,58,59,60):
        k = f"{n}-sequential_optimization"
        d = meta(k)
        batches = d["trials"] if n!=60 else {"fixed held-out ramps":d["trials"]}
        methods = ["model","control","greedy"] if n>=58 else ["greedy","control","model"]
        data = []
        if n<59:
            if n==58:
                frame = pq.read_table("work/cernak-yield-clean.parquet").to_pandas()
            else:
                frame = pq.read_table("work/minot.parquet").to_pandas()
                frame = frame[frame.source_table==n].rename(columns={"substrate_group":"group_id",
                    "conversion_fraction":"target_fraction"})
            g,y = frame.group_id.to_numpy(),100*frame.target_fraction.to_numpy()
            require(set(g)==set(batches),"Missing test panel")
        flow = check_flow(n,d) if n>=59 else None
        for group, trials in batches.items():
            require(len(trials)==20,"Missing paired acquisition")
            values = []
            for t in trials:
                estimates = []
                for m in methods:
                    sel = t[m]["picks"]
                    require(sel[:d["start"]]==t["control"]["picks"][:d["start"]] and
                            len(sel)==len(set(sel))==d["budget"],"Unpaired selection")
                    if n<59:
                        require((g[sel]==group).all(),"Out-of-panel pick")
                        expected = np.max(y[g==group])-np.maximum.accumulate(y[sel])
                        require(np.allclose(expected,t[m]["curve"]),"Wrong regret curve")
                    else:
                        require(np.allclose(flow(sel),t[m]["curve"],rtol=1e-8,atol=1e-10),
                                "Flow score does not match released measurements")
                    estimates.append(t[m]["curve"][-1])
                values.append(estimates)
            data.append(np.mean(values,axis=0))
        yield verify(paired(k,metric(k),list(batches),data,"campaign" if n>=59 else "panel",n==59,
                            basis="released flow measurements and selected IDs" if n>=59 else "measured outcomes and selected IDs"),k)
    k = "29-new_reactivity_discovery"
    frame = pq.read_table("work/minot.parquet").to_pandas()
    source = pq.read_table(sources(29)[0],columns=["source_record_id","targets_json"]).to_pylist()
    hits = {r["source_record_id"]:json.loads(r["targets_json"])["native_hit_label"] for r in source}
    groups = dict(zip(frame.record_id,frame.substrate_group))
    phase = dict(zip(frame.record_id,frame.source_table))
    positive = {groups[i] for i in groups if phase[i]!=56 and hits[i]}
    values = []
    for m in ("model","control","ridge"):
        results = []
        for trial in meta(k)["trials"][m]:
            specs = trial["picks"]
            require(len(set(specs)) == len(specs)==150,"Wrong budget")
            require([phase[i] for i in specs]==[53]*50+[54]*50+[55]*50,"Wrong chronology")
            success = {groups[i] for i in specs if hits[i]}
            results.append(100*len(success)/len(positive))
        values.append(np.mean(results))
    yield verify(paired(k,metric(k),["campaign"],[values],"campaign",True,
                        basis="chronological selections and native hits"),k)


if __name__=="__main__":
    available = ("yield_sets", "numerical", "small_tasks", "retrieval", "campaigns",
                 "acquisition", "hitea", "transformations")
    require(set(sys.argv[1:]) <= set(available), "Unknown scoring section")
    run(sys.argv[1:] or available)
