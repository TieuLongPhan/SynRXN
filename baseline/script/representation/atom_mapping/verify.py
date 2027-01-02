"""Reconcile every completed query ledger to its immutable released source."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import os
from collect import lines, SOURCES, HERE, summarize, sha

DATA = Path(os.environ.get('SYN_ROOT', HERE.parents[3])) / 'Data/releases/1.5.0'


def verify(row,pilot):
    n=row['id'].split('-',1)[0]
    spec=SOURCES[n]
    source=DATA/spec['path']
    if sha(source)!=spec['sha256'] or row['evidence']['source_sha256']!=spec['sha256']:
        raise ValueError('Incorrect source hash')
    queries=defaultdict(list)
    with gzip.open(source,'rt') as stream:
        for r in csv.DictReader(stream):
            text=r.get('rxn') or r['reactions']
            key=hashlib.sha256(text.encode()).hexdigest()
            queries[key].append((r['r_id'],r['original_id']))
    if sum(map(len,queries.values()))!=row['records']:
        raise ValueError('Incomplete release coverage')
    if len(queries)!=row['evidence']['distinct_inputs']:
        raise ValueError('Different number of distinct inputs')
    for repeat in ('1','2'):
        predicted=lines(Path('rxn')/repeat/n)
        scored=lines(Path('certified')/repeat/n)
        raw=lines(Path('scores')/repeat/n)
        prior=hashlib.sha256()
        changes=[]
        for (key,ids),p,s,before in zip(queries.items(),predicted,scored,raw,strict=True):
            qid,primary=json.loads(p)
            scored_id,vectors,valid,answers=json.loads(s)
            prior.update(before)
            prev_id,prev_vectors,prev_valid,prev_answers=json.loads(before)
            assert (prev_id,prev_vectors,prev_valid)==(scored_id,vectors,valid)
            for a,b in zip(prev_answers,answers,strict=True):
                assert a[:2]==b[:2]
                if a[2]!=b[2]:
                    changes.append(dict(repeat=int(repeat),input=key,row=a[0],source_id=a[1],
                                        before=a[2],after=b[2]))
            if qid!=key or scored_id!=key or vectors[0]!=primary:
                raise ValueError('Prediction mismatch on '+key)
            if [(rid,oid) for rid,oid,_ in answers]!=ids:
                raise ValueError('Source rows differ on '+key)
            if len(valid)!=3 or len(vectors)!=3:
                raise ValueError('Missing comparison method')
        certificate=row['evidence']['stereo_audit']
        assert prior.hexdigest()==certificate['raw_ledger_sha256'][int(repeat)-1]
        assert [d for d in certificate['changes'] if d['repeat']==int(repeat)]==changes
    recomputed=summarize(n)
    if recomputed!=row:
        raise ValueError('Recomputed comparison differs from results.json')
    previous=pilot[row['id']]
    populations=row['evidence']['reconciliation']['populations']
    common=populations['common']
    recovered=populations['recovered']
    assert common['inputs']+recovered['inputs']==row['test'] and not populations['removed']['inputs']
    if previous['test']!=common['inputs'] or abs(100*common['hits'][2]/common['inputs']-previous['scores']['Strict heavy-atom agreement by input'])>1e-9:
        raise ValueError('Pilot population or deterministic assignment score differs. Investigate before publishing.')
    print('Checked',n,row['records'],'rows,',len(queries),'inputs,',row['test'],'paired comparisons.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    rows=json.loads(Path('results.json').read_text())
    pilot=json.loads((HERE.parents[2]/'result/pilot-added.json').read_text())
    names={item['id'] for item in rows}
    expected={n+'-atom_mapping' for n in SOURCES}
    if len(names)!=len(rows) or not names<=expected or (not args.partial and names!=expected):
        raise ValueError('Expected one completed result per table')
    for item in rows:
        verify(item,pilot)
