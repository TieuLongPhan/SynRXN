"""Run the original RXNMapper weights in fixed length bins, on released inputs alone.

Compute layer 10 head 5 once per forward pass, transfer the batch to the host
in one operation, and decode on the CPU. No reaction canonicalization or
truncation. Model failures are retained explicitly. No labels enter prediction.
"""
import argparse
import collections
import csv
import ctypes as ct
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from importlib.metadata import version

import numpy as np
from rdkit import Chem, RDLogger
import torch
from rxnmapper import RXNMapper
from rxnmapper.attention import AttentionScorer
from rxnmapper.smiles_utils import is_atom

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('SYN_ROOT', HERE.parents[3])) / 'Data/releases/1.5.0'
SOURCES = json.loads((HERE/'sources.json').read_text())
RDLogger.DisableLog('rdApp.*')
logging.getLogger('transformers').setLevel(logging.ERROR)
torch.set_num_threads(1)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ensure_space():
    if shutil.disk_usage('.').free < 10 * 1024**3:
        raise OSError('Less than 10 GiB free')


def inputs(n):
    spec = SOURCES[n]
    path = DATA/spec['path']
    assert sha(path.read_bytes()) == spec['sha256']
    keys = {}
    with gzip.open(path,'rt') as stream:
        for row in csv.DictReader(stream):
            q = row.get('rxn') or row['reactions']
            assert '>>' in q and not re.search(r':\d+\]',q)
            keys[q] = sha(q.encode())
    assert len(keys) == len(set(keys.values()))
    return keys


def decode(q, tokens, att, native, compare):
    split = tokens.index('>>')
    a,b = map(lambda x: Chem.MolFromSmiles(x.replace('~','.'),sanitize=False),q.split('>>'))
    if a is None or b is None:
        return 'invalid_graph'
    l = [i for i in range(1,split) if is_atom(tokens[i])]
    r = [i for i in range(split+1,len(tokens)-1) if is_atom(tokens[i])]
    if len(l)!=a.GetNumAtoms() or len(r)!=b.GetNumAtoms() or not l or not r:
        return 'token_alignment'
    lt = np.array([i.GetAtomicNum() for i in a.GetAtoms()])
    rt = np.array([i.GetAtomicNum() for i in b.GetAtoms()])
    base = att[np.ix_(r,l)]+att[np.ix_(l,r)].T
    base = np.ascontiguousarray(base*(lt==rt[:,None]),dtype=np.float64)
    if not np.isfinite(base).all():
        raise ValueError('Non-finite attention')
    prod,react = (np.ascontiguousarray(Chem.GetAdjacencyMatrix(x),dtype=np.int32) for x in [b,a])
    out = np.empty(len(r),dtype=np.int32)
    native(len(r),len(l),*(ct.c_void_p(v.ctypes.data) for v in (base,prod,react,out)))
    if compare:
        ref = AttentionScorer(q,tokens,att)
        expect = ref.generate_attention_guided_pxr_atom_mapping()['pxr_mapping_vector']
        if out.tolist()!=expect:
            raise ValueError('RXNMapper native decoder parity failed')
    ordinal = {j:i for i,j in enumerate(np.flatnonzero(lt!=1))}
    return [ordinal.get(j,-1) for j in out[rt!=1]]


def attention(model,model_in):
    """Drop superseded hidden states and attention heads immediately.

    This is the ALBERT 4.49.0 encoder loop up to the required head. All tensor
    operations use original modules in the original dtype. Verify bit equality
    against the normal model call before using this path in each pass.
    """
    assert model.config.num_hidden_groups==model.config.inner_group_num==1
    assert model.config.num_hidden_layers==12
    emb=model.embeddings(model_in['input_ids'],token_type_ids=model_in.get('token_type_ids'))
    mask=model_in['attention_mask'].unsqueeze(1).unsqueeze(2).to(dtype=model.dtype)
    mask=(1.-mask)*torch.finfo(model.dtype).min
    hidden=model.encoder.embedding_hidden_mapping_in(emb)
    group=model.encoder.albert_layer_groups[0]
    for i in range(11):
        output=group(hidden,mask,[None]*12,True,False)
        hidden=output[0]
        if i==10:
            return output[-1][0][:,5].contiguous()
        del output


def run(mapper,n,repeat,lib,standard=False):
    ensure_space()
    batchdir=Path('rxn')/str(repeat)/str(n)
    batchdir.mkdir(parents=True, exist_ok=True)
    digest=sha(Path(__file__).read_bytes()+(HERE/'decode.cpp').read_bytes())
    meta=dict(model_sha256=sha((Path(mapper.model_path)/'pytorch_model.bin').read_bytes()),
              source=SOURCES[n],engine='full' if standard else 'stream',code_sha256=digest,device=str(mapper.device),repeat=repeat,table=n,
              versions={k:version(k) for k in ['rxnmapper','torch','transformers','numpy','rdkit']})
    info=batchdir/'meta.json'
    if info.exists():
        saved=json.loads(info.read_text())
        if saved.get('code_sha256')=='b10469aadd38ff23dce786e2a3005ce75b9434ca85bbb8b10a4bae623637cdcb':
            # Existing standard forward-pass shards precede the compact encoder.
            assert saved=={**{k:v for k,v in meta.items() if k!='engine'},'code_sha256':saved['code_sha256']}
            if (batchdir/'done').exists():
                return
            continuation=batchdir/'continuation.json'
            if not continuation.exists():
                continuation.write_text(json.dumps(dict(new=meta,old_shards=sorted(p.name for p in batchdir.glob('*.jsonl.gz'))),indent=2))
            assert json.loads(continuation.read_text())['new']==meta
        else:
            assert saved==meta
    else:
        info.write_text(json.dumps(meta,indent=2))
    items=inputs(n)
    stamp=time.monotonic()
    native=lib.decode
    native.restype=None
    tok=mapper.tokenizer
    rows=list(items)
    print('start',n,repeat,len(rows),flush=True)
    mapper.model.eval()
    checked=False
    for j in range(0,len(rows),4096):
        ensure_space()
        out=batchdir/f'{j:07d}.jsonl.gz'
        if out.exists():continue
        tmp=out.with_suffix('.tmp')
        pairs={}
        groups=collections.defaultdict(list)
        for q in rows[j:j+4096]:
            t=mapper.tokenize_for_model(q)
            if ''.join(t[1:-1])!=q:pairs[q]='unsupported_token'
            elif len(t)>mapper.model.config.max_position_embeddings:pairs[q]='overlength'
            else: groups[32*((len(t)+31)//32)].append((q,t))
        for width,values in sorted(groups.items()):
            step=max(1,min(128,1_300_000//(width*width)))
            for k in range(0,len(values),step):
                batch=values[k:k+step]
                seq=tok.batch_encode_plus([q for q,t in batch],padding='max_length',max_length=width,return_tensors='pt')
                assert seq['attention_mask'].sum(1).tolist()==[len(t) for q,t in batch]
                with torch.inference_mode():
                    model_in={key:arr.to(mapper.device) for key,arr in seq.items()}
                    if standard:
                        a=mapper.model(**model_in)[2][10][:,5].contiguous().cpu().numpy()
                    else:
                        head=attention(mapper.model,model_in)
                        if not checked:
                            original=mapper.model(**model_in)[2][10][:,5].contiguous()
                            assert torch.equal(head,original)
                            print('exact head match',n,repeat,flush=True)
                            del original
                            checked=True
                        a=head.cpu().numpy()
                        del head
                if mapper.device.type=='mps' and torch.mps.driver_allocated_memory()>750*2**20:
                    torch.mps.empty_cache()
                for (q,t),mat in zip(batch,a,strict=True):
                    pairs[q]=decode(q,t,mat[:len(t),:len(t)],native,len(pairs)<12)
        with gzip.open(tmp,'wt',compresslevel=2) as f:
            for q in rows[j:j+4096]:
                f.write(json.dumps([items[q],pairs[q]],separators=(',',':'))+'\n')
        assert len(pairs)==len(rows[j:j+4096])
        tmp.replace(out)
        print(n,repeat,min(j+4096,len(rows)),round(time.monotonic()-stamp,1),collections.Counter(v for v in pairs.values() if isinstance(v,str)),flush=True)
    (batchdir/'done').write_text(str(len(items))+'\n')


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--device',default='mps')
    args.add_argument('--tables',nargs='+',default=list(SOURCES))
    args.add_argument('--repeat',nargs='+',default=['1','2'])
    args.add_argument('--standard',action='store_true')
    opts=args.parse_args()
    lib=ct.CDLL(str(Path('decode.so').resolve()))
    for number in opts.tables:
        for repeat in opts.repeat:
            mapper=RXNMapper()
            mapper.device=torch.device(opts.device)
            mapper.model.to(mapper.device)
            assert mapper.layers==[10] and mapper.head==5 and mapper.attention_multiplier==90.
            run(mapper,number,repeat,lib,opts.standard)
            del mapper
