"""Combine matched test IDs, repeat predictions and uncertainty for mapping tasks."""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from paired import paired
from reconcile import Populations

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE/'sources.json').read_text())
METHODS = ('model','control','alt')


def lines(directory):
    count=0
    for path in sorted(directory.glob('*.jsonl.gz')):
        assert int(path.name.split('.')[0])==count
        with gzip.open(path,'rb') as stream:
            for line in stream:
                count+=1
                yield line
    assert int((directory/'done').read_text())==count


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_entry(h,x):
    h.update(json.dumps(x,separators=(',',':')).encode()+b'\n')


class Groups:
    """Connected components of source paths sharing even one identical query."""
    def __init__(self):
        self.parents={}

    def find(self,key):
        while self.parents.setdefault(key,key)!=key:
            self.parents[key]=self.parents[self.parents[key]]
            key=self.parents[key]
        return key

    def join(self,keys):
        first=self.find(keys[0])
        for key in keys[1:]:
            self.parents[self.find(key)]=first
        return first


def summarize(n):
    key=n+'-atom_mapping'
    certificate=json.loads((Path('certified')/(n+'.json')).read_text())
    assert certificate['code_sha256']==sha(HERE/'stereo.py')
    assert certificate['source_sha256']==SOURCES[n]['sha256']
    populations=Populations(n,certificate)
    directories=[Path('certified')/s/n for s in ('1','2')]
    metadata=[json.loads((d/'meta.json').read_text()) for d in directories]
    for field in ('source','versions','model_sha256','score_code_sha256'):
        assert metadata[0][field]==metadata[1][field]
    assert metadata[0]['source']==SOURCES[n]
    logs=[{k:hashlib.sha256() for k in ('test_ids','query_ids','ledger',*METHODS)} for _ in directories]
    missing=collections.Counter()
    invalid=[collections.Counter() for _ in logs]
    valid_all=np.zeros((2,3),dtype=np.int64)
    valid_rows=valid_all.copy()
    valid_test=valid_all.copy()
    success=[]
    groups=Groups()
    group_keys=[]
    parents=collections.Counter()
    seen=set()
    records=0
    use_path=n in ('4','5')
    for lineset in zip(*map(lines,directories),strict=True):
        sample=[]
        qkey=None
        for k,line in enumerate(lineset):
            q,vectors,valid,rows=json.loads(line)
            if k==0:
                populations.add(q,rows)
                qkey=q
                assert q not in seen
                seen.add(q)
                records+=len(rows)
                if use_path:
                    parents.update(o.split(':',1)[0] for _,o,_ in rows)
                source=[(rid,oid,e if isinstance(e,str) else None) for rid,oid,e in rows]
                missing.update(e for rid,oid,e in source if e is not None)
            else:
                assert q==qkey
                assert source==[(rid,oid,e if isinstance(e,str) else None) for rid,oid,e in rows]
            log=logs[k]
            log['ledger'].update(line)
            digest_entry(log['query_ids'],q)
            for name,v in zip(METHODS,vectors,strict=True):
                digest_entry(log[name],[q,v])
            valid_all[k]+=valid
            valid_rows[k]+=len(rows)*np.array(valid)
            if not valid[0]:
                invalid[k][vectors[0] if isinstance(vectors[0],str) else 'invalid assignment']+=1
            qualified=[e for _,_,e in rows if isinstance(e,list)]
            if not qualified:
                continue
            digest_entry(log['test_ids'],q)
            valid_test[k]+=valid
            hits=list(map(max,zip(*qualified)))
            assert all(i<=j for i,j in zip(hits,valid))
            sample.append(hits)
        if sample:
            assert len(sample)==2
            success.append(sample)
            group_keys.append(groups.join([o.split(':',1)[0] for _,o,_ in rows]) if use_path else qkey)
    matched=[groups.find(k) for k in group_keys] if use_path else group_keys
    grouping='source path families linked by shared inputs' if use_path else 'distinct unmapped input'
    hits=np.asarray(success,dtype=np.int8)
    total=hits.sum(0)
    test=len(hits)
    rates=100*total/test
    label='Heavy-atom agreement on comparable inputs'
    panel=paired(key,label,matched,100.*hits[:,0,:],grouping,higher=True,
                 basis='All distinct reference-comparable inputs. Invalid model outputs count as misses.')
    assert np.allclose(panel['scores'],rates[0])
    digests=[{k:v.hexdigest() for k,v in s.items()} for s in logs]
    assert [d['ledger'] for d in digests]==certificate['checked_ledger_sha256']
    assert certificate['counts']['rows']==records and certificate['counts']['inputs']==len(seen)
    assert all(digests[0][k]==digests[1][k] for k in ('test_ids','query_ids'))
    replication=dict(original_evidence=digests[0],repeat_evidence=digests[1],population='Same test IDs',repeat=rates[1].tolist(),
                     all_files_equal=digests[0]==digests[1])
    score=dict(label=label,model=rates[0,0],control=rates[0,1],alt=rates[0,2],unit='%',
               paired=panel,replication=replication)
    notes=[
        f'{records:,} rows give {len(seen):,} distinct inputs. {sum(missing.values()):,} rows have no comparable reference. Each comparable input counts once and accepts any matching released answer.',
        'We require every product heavy atom to map to a different reactant atom of the same element and isotope. A match also requires a pair of chemically equivalent endpoint alignments, including stereochemistry. Hydrogen movements are outside this score.',
        'Invalid predictions count as misses in the primary score. The next rates are ordered as RXNMapper, control, alternative.',
        'Valid mapping coverage across all distinct inputs is '+', '.join(f'{100*i/len(seen):.2f}%' for i in valid_all[0])+'.',
        'Agreement among valid predictions with comparable references is '+', '.join(f'{100*i/j:.2f}%' if j else 'undefined' for i,j in zip(total[0],valid_test[0]))+'.',
        'The model is pretrained on about 2.8 million USPTO reactions. Overlap with its training set is unknown.'
    ]
    reconciliation=populations.details(key,certificate)
    populations=reconciliation['populations']
    assert populations['final']==dict(inputs=test,hits=total[0].tolist())
    recovered=populations['recovered']
    common=populations['common']
    assert populations['removed']['inputs']==0
    if recovered['inputs']:
        notes.append(f"The pilot had {reconciliation['pilot_inputs']:,} comparable inputs. A global graph check recovered {recovered['inputs']:,} more. We verified every recovered atom and bond and checked the orientation of mapped neighbors. Atom numbering alone can change how an equivalent ring prints.")
        notes.append(f"On the same {common['inputs']:,} pilot inputs, the methods matched "+', '.join(f'{i:,}' for i in common['hits'])+". On the recovered inputs they matched "+', '.join(f'{i:,}' for i in recovered['hits'])+". Counts follow RXNMapper, control, alternative.")
    if certificate['counts'].get('endpoints_with_map_only_stereo'):
        count=certificate['counts']['endpoints_with_map_only_stereo']
        notes.append(f'Removing atom numbers made some stereo labels chemically redundant on {count:,} endpoints. We reassigned stereochemistry on those unnumbered structures before testing each map.')
    if certificate['changes']:
        diffs={d['row'] for d in certificate['changes'] if isinstance(d['before'],list) and isinstance(d['after'],list)}
        if diffs:
            notes.append(f'The final stereo check changed the initial grades of {len(diffs):,} previously comparable rows. The predictions did not change.')
        if n=='3' and '15432' in diffs:
            notes.append('For EnzymeMap row 15432, source ID 134022, a different ring alignment preserves the atom orientations. Both RXNMapper and the assignment method reversed that orientation. Both count as misses.')
    if n in ('69','71'):
        notes.append('Product origins only. Unused reactant atoms are allowed.')
    if n=='2':
        notes.append('EHreact publishes mappings derived from the Reaction Decoder Tool (RDT) and author curation. This compares correspondence with those labels only.')
    if n=='3':
        notes.append('EnzymeMap computes correspondence labels and includes suggested reactions, inferred directions and intermediate steps.')
        notes.append('After sorting components within each side and preserving reaction direction, EnzymeMap shares 1,072 distinct inputs with BRENDA (1,086 EnzymeMap rows), 47 with EHreact (47 rows) and 311 with ECReact (314 EnzymeMap rows and 579 ECReact rows). Matching reaction strings cannot establish that the same assay was used.')
    if n=='68':
        notes.append('Nine references have unmatched proton labels only. Their heavy atoms remain comparable. Two ring alignments were recovered. One sulfur structure differs from its reference and remains excluded. The original reference curation tier is unknown.')
    if n=='69':
        notes.append('Published review identified disputed Golden references. This result measures agreement with the retained annotations, including their possible errors.')
    if n=='71':
        notes.append('Reference selection used mapper correctness flags. The source retained 2,853 historical GraphMapper answers and 147 historical LocalMapper answers. This limits independent comparison.')
    if n=='70':
        notes.append('Repeated reference IDs are equivalence classes. The partially labeled THRS reaction is excluded from agreement.')
    if n=='1':
        notes.append('The BRENDA maps are computational SynKit references.')
    if n in ('4','5'):
        category={k:v for k,v in parents.items() if not k.isdecimal()}
        numeric=len(parents)-len(category)
        assert (numeric,category)==((28410,{}) if n=='4' else (28936,{'RC':135,'PC':1649,'PM':294,'RS':323}))
        omitted=933 if n=='4' else 5793
        notes.append(f'The source audit found unchanged hydrogen species removed on both sides of {omitted:,} rows. This score checks only heavy atoms in the released structures.')
        notes.append(f'Resampling keeps {numeric:,} numeric source parents together and joins groups that share an input, leaving {panel["groups"]:,} groups.')
        if category:
            notes.append('For 2,401 rows, the release gives a category only (RC, PC, PM or RS). We grouped each category together because the individual parent paths are unknown.')
    if invalid[0]:
        notes.append('RXNMapper could not supply valid maps for '+', '.join(f'{v:,} inputs ({k})' for k,v in invalid[0].items())+'.')
    diagnostics=[]
    for k in range(2):
        metrics={}
        for j,m in enumerate(METHODS):
            v=int(valid_test[k,j])
            metrics[m]=dict(valid_rows=int(valid_rows[k,j]),coverage_rows=100.*valid_rows[k,j]/records,
                            valid_inputs=int(valid_all[k,j]),coverage_inputs=100.*valid_all[k,j]/len(seen),
                            valid_comparable=v,matched=int(total[k,j]),
                            agreement_if_valid=100.*total[k,j]/v if v else None)
        diagnostics.append(metrics)
    evidence=dict(reconciliation=reconciliation,stereo_verified=True,stereo_audit=certificate,original=digests[0],repeat=digests[1],source=SOURCES[n],source_sha256=SOURCES[n]["sha256"],distinct_inputs=len(seen),comparable_inputs=test,queries=len(seen),
                  comparable_queries=test,excluded_rows=dict(missing),duplicates=records-sum(missing.values())-test,
                  primary_failures=invalid,diagnostics=diagnostics,model_sha256=metadata[0]['model_sha256'],
                  predictor_sha256=[m['code_sha256'] for m in metadata],scorer_sha256=metadata[0]['score_code_sha256'],
                  collector_sha256=sha(Path(__file__)))
    if use_path:
        evidence.update(numeric_parents=numeric,category_only_rows=category,hydrogen_omissions=omitted)
    for k in ('1','2'):
        f=Path('rxn')/k/n/'continuation.json'
        if f.exists():
            evidence['continuation_'+k]=json.loads(f.read_text())
    return dict(id=key,limited=n=='71',method='RXNMapper v2',control='First unused atom of the same element and isotope',
                alternative='Iterative element-constrained linear assignment with neighbor conservation',
                split='No local training. All released unmapped inputs were attempted independently. No precomputed maps enter prediction.',
                records=records,train=0,test=test,excluded=sum(missing.values()),notes=notes,scores=[score],
                evidence=evidence,
                versions={**metadata[0]['versions'],'device':metadata[0]['device']})


def collect(wait):
    out=Path('results.json')
    done={}
    previous={item['id'].split('-',1)[0] for item in json.loads(out.read_text())} if out.is_file() else set()
    while True:
        changed=False
        for n in SOURCES:
            if n in done or not (Path('certified')/(n+'.json')).is_file():
                continue
            done[n]=summarize(n)
            changed=True
            r=done[n]
            print(n,r['test'],r['scores'][0]['paired']['scores'],r['scores'][0]['replication']['all_files_equal'],flush=True)
        if changed and previous<=done.keys():
            tmp=out.with_suffix('.tmp')
            tmp.write_text(json.dumps([done[k] for k in sorted(done,key=int)],indent=2,allow_nan=False)+'\n')
            tmp.replace(out)
        if not wait or len(done)==len(SOURCES):
            return
        time.sleep(10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    collect(parser.parse_args().wait)
