"""Encode all original reaction strings with the signed SynRFP classification preset."""
import csv, gzip, json, os, time, sys, hashlib, shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from verify import RELEASE,registry,snapshot

COUNT = {72:185734,73:50000,74:50000,75:43441,76:445115,77:445115,78:50016,79:50016}
WORK=Path("work")

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def source(n):
    ref=snapshot()['tables'][n-1]
    entry,=registry()[0][ref["id"]]["files"]
    p=RELEASE/entry["path"]
    assert sha(p)==entry["sha256"]
    return p,entry["sha256"]

def read(n):
    p,_=source(n)
    with gzip.open(p,"rt") as f:
        yield from csv.DictReader(f)

@lru_cache(maxsize=3072)
def component(smiles):
    from synkit.IO.chem_converter import smiles_to_graph
    from synrfp.graph.molecule import Molecule
    from synrfp.tokenizers.wl import WLTokenizer
    g=smiles_to_graph(smiles)
    if g is None:
        raise ValueError("invalid graph")
    return WLTokenizer().tokens_graph(Molecule.from_nx_graph(g),2)

def side(s):
    tokens=Counter()
    for fragment in s.split('.'):
        tokens.update(component(fragment))
    return tokens

def batch(xs):
    from synrfp.encode.core import fingerprint_from_tokens,synrfp
    out=np.zeros((len(xs),256),dtype=np.uint8)
    skipped=[]
    checks=0
    for i,x in enumerate(xs):
        try:
            a,b=x.split(">>")
            f=fingerprint_from_tokens(side(a),side(b),preset="classification")
        except ValueError:
            try:
                f=synrfp(x,preset="classification")
            except ValueError:
                skipped.append(i)
                continue
        if i==0 and x.count(">")==2:
            direct=synrfp(x,preset="classification")
            if not np.array_equal(direct,f):
                raise ValueError("Component cache differs from full SynRFP encoding")
            checks+=1
        out[i]=np.packbits(f)
    return out,skipped,checks

def prepare(n):
    started=time.time()
    grouped={}
    ids=[]
    for row in read(n):
        key='>>'.join('.'.join(sorted(side.split('.'))) for side in row['rxn'].split('>>'))
        ids.append(grouped.setdefault(key,len(grouped)))
    assert len(ids)==COUNT[n]
    rx=list(grouped)
    x=np.zeros((len(rx),256),dtype=np.uint8)
    errors=[]
    offset=checks=0
    print("unique",n,len(rx),"rows",len(ids))
    chunks=(rx[i:i+256] for i in range(0,len(rx),256))
    from fast_graph import fast_batch
    encode=batch if os.environ.get("SYN_FULL_ENCODER") else fast_batch
    if shutil.disk_usage(WORK).free < 11*1024**3:
        raise RuntimeError("Less than 11 GiB free")
    with ProcessPoolExecutor(max_workers=int(os.environ.get('SLURM_CPUS_PER_TASK',1))) as pool:
        for chunk,bad,verified in pool.map(encode,chunks):
            x[offset:offset+len(chunk)]=chunk
            errors.extend(offset+i for i in bad)
            checks+=verified
            offset+=len(chunk)
            if offset%10240==0:
                print(n,offset,len(rx),round(time.time()-started,2),len(errors))
    assert offset==len(rx)
    path=WORK/f'{n}.npy'
    if path.exists():
        previous=np.load(path,mmap_mode='r')
        assert previous.shape==(len(ids),256)
        for j in range(0,len(ids),1024):
            assert np.array_equal(previous[j:j+1024],x[ids[j:j+1024]])
        print("Existing features reproduced bit for bit",n)
    else:
        np.save(path,x[ids])
    meta=dict(adapter=encode.__name__,adapter_sha256=sha(Path(__file__).with_name("fast_graph.py")),source=source(n)[1],records=len(ids),unique=len(rx),checks=checks,
              failed=np.flatnonzero(np.isin(ids,errors)).tolist(),feature_sha256=sha(path),
              feature_version=sha(Path(__file__)),job=os.environ.get("SLURM_JOB_ID"))
    print(n,"complete",len(errors),"failed",checks,"checks",round(time.time()-started,2))
    (WORK/f'{n}.json').write_text(json.dumps(meta))

if __name__=="__main__":
    WORK.mkdir(exist_ok=True)
    for n in map(int,sys.argv[1:]):
        prepare(n)
