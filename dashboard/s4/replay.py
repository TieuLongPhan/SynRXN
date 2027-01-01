"""Check each saved Chemprop state on CPU against every held-out prediction and validation loss."""
from pathlib import Path
import json
import numpy as np
import torch
from experiment import folder, make_loss, fill
from features import features, reserve, save, check, sha, HERE
import neural


def verify_one(job,f):
    root=folder(job,f,"mpnn")
    record=json.loads((root/"done.json").read_text())
    d=features(job,f)
    check(record["info"]==d["info"],"Inputs changed")
    check(record["predictions"]==sha(root/"test.npz"),"Prediction file changed")
    val=make_loss(d)
    results=[]
    batches=neural.load_batches(d,"cpu")
    tr,va,w,y,center,scale=batches
    with np.load(root/"test.npz") as archive:
        for seed in record["seeds"]:
            file=root/f"selected-{seed}.pt"
            state=torch.load(file,map_location="cpu",weights_only=True)
            choice=record["selected"] if seed==17 else next(t for t in record["attempts"] if t["seed"]==seed)
            config=choice["config"]
            net=neural.Model(d["z"].shape[1],*config)
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                vp=net(*va).numpy().astype(float)*scale+center
            gap=abs(val(vp)-choice["validation"])
            p=neural.predict(d,config,state,batches,"cpu")
            test=fill(d,d["te"],p)
            delta=abs(test-archive["seed"+str(seed)])
            check(np.isfinite(delta).all() and delta.max()<.01 and gap<.01,"Checkpoint replay difference")
            results.append(dict(job=job,fold=f,seed=seed,checkpoint=sha(file),predictions=record["predictions"],
                                validation_difference=gap,rows=len(test),max_difference=float(delta.max())))
    return results


def main():
    torch.set_num_threads(1)
    results=[]
    for job in ("flat","retained","source","row"):
        for f in range(5):
            reserve()
            path=Path("replay")/job/f"{f}.json"
            path.parent.mkdir(exist_ok=True,parents=True)
            if not path.exists():
                save(path,verify_one(job,f))
            v=json.loads(path.read_text())
            for item in v:
                root=folder(job,f,"mpnn")
                check(sha(root/f"selected-{item['seed']}.pt")==item["checkpoint"] and
                      sha(root/"test.npz")==item["predictions"],"Stale replay")
            results.extend(v)
            print(job,f,len(results),max(r["max_difference"] for r in v),flush=True)
    check(len(results)==60 and sum(r["rows"] for r in results)==39354*12,"Checkpoint coverage")
    save("replayed.json",dict(script=sha(HERE/"replay.py"),records=results))


if __name__=="__main__":
    main()
