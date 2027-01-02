"""Verify input/output membership and recompute S3 metrics and paired intervals."""
from hashlib import sha256
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import platform
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score, matthews_corrcoef, normalized_mutual_info_score

from features16 import COUNT, WORK, sha, source
from paired import DRAWS, summarize
from split16 import LEVELS, SIZES, TWIN

TRIALS={'primary':42,'repeat':42,'17':17,'29':29,'43':43}
METHODS=['model','control','alternative']
VERSIONS={k:version(k) for k in ('torch','numpy','scipy','scikit-learn','synrfp','synkit','networkx','rdkit')}
VERSIONS.update(python=platform.python_version(),platform=platform.platform())


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def estimator(y,pred,k,cluster):
    """Weighted row counts reproduce the score of an expanded bootstrap sample."""
    y=y.astype(np.intp)
    pred=pred.astype(np.intp)
    if cluster:
        cells=[np.unique(y*k+p,return_inverse=True)[1] for p in pred]
        def pairs(counts):
            return np.sum(counts*(counts-1.))
        def statistic(w):
            total=w.sum()
            pairs_total=total*(total-1.)
            left=pairs(np.bincount(y,w))
            scores=[]
            for c,p in zip(cells,pred):
                shared=pairs(np.bincount(c,w))
                right=pairs(np.bincount(p,w))
                expected=left*right
                denom=.5*(left+right)*pairs_total-expected
                scores.append((shared*pairs_total-expected)/denom if denom else 1.)
            return scores
    else:
        matches=[p==y for p in pred]
        def statistic(w):
            support=np.bincount(y,w,minlength=k)
            scores=[]
            for p,correct in zip(pred,matches):
                den=support+np.bincount(p,w,minlength=k)
                tp=np.bincount(y,w*correct,minlength=k)
                scores.append(np.mean((2*tp)/np.maximum(den,1)))
            return scores
    return statistic


def comparison(key,label,k,cluster,primary,hashes,point):
    idx=np.unique(primary['roots'],return_inverse=True)[1]
    count=int(idx.max())+1
    score=estimator(primary['target'],primary['pred'],k,cluster)
    assert np.allclose(score(np.ones(len(idx))),point,rtol=0,atol=1e-12)
    seed=int.from_bytes(sha256((key+'/'+label).encode()).digest()[:8],'big')
    fingerprint=sha256(json.dumps([key,label,k,DRAWS,hashes,sha(Path(__file__))],sort_keys=True).encode()).hexdigest()
    cache=WORK/f'bootstrap-{fingerprint}.npy'
    if cache.exists():
        draws=np.load(cache)
    else:
        rng=np.random.default_rng(seed)
        draws=np.empty((DRAWS,3))
        for i in range(DRAWS):
            weights=np.bincount(rng.integers(count,size=count),minlength=count)[idx].astype(float)
            draws[i]=score(weights)
        np.save(cache,draws)
    assert draws.shape==(DRAWS,3) and np.isfinite(draws).all() and count>=10
    basis=('Fixed test-set cluster assignments against released labels. Groups resampled without refitting.'
           if cluster else 'Saved held-out predictions against released labels. Groups resampled without refitting.')
    result=summarize(key,label,'reaction group across available views',count,len(idx),point,draws,True,basis)
    result['seed']=seed
    result['evidence']=hashes
    return result


def results_at(y,pred,k,cluster):
    def metric(p):
        if cluster:
            return dict(score=float(adjusted_rand_score(y,p)),used_clusters=len(np.unique(p)),
                        nmi=float(normalized_mutual_info_score(y,p)))
        return dict(score=float(f1_score(y,p,labels=np.arange(k),average='macro',zero_division=0)),
                    accuracy=float(np.mean(y==p)),weighted_f1=float(f1_score(y,p,average='weighted')),
                    mcc=float(matthews_corrcoef(y,p)))
    return [metric(p) for p in pred]


def test_evidence(base,data,meta):
    # The npz includes test IDs, group IDs, true labels and predictions for every level.
    return {'predictions.npz':sha(base.with_suffix('.npz')),'test_ids':digest(data['ids']),
            'fit_history':sha256(json.dumps({k:v for k,v in meta.items() if k not in ('trial','job')},
                                              sort_keys=True).encode()).hexdigest()}


def load(n,kind,trial,d,feature,splithash):
    base=WORK/f'{n}-{kind}-{trial}'
    meta=json.loads(base.with_suffix('.json').read_text())
    data=dict(np.load(base.with_suffix('.npz')))
    assert meta['seed']==TRIALS[trial] and meta['trial']==trial
    assert meta['features_sha256']==feature and meta['split_sha256']==splithash
    for col in ('ids','roots','y'):
        assert np.array_equal(data[col],d[col][d['test']])
    assert data['pred'].shape==(len(SIZES[n]),3,len(d['test']))
    assert np.issubdtype(data['pred'].dtype,np.integer)
    for j,k in enumerate(SIZES[n]):
        assert (data['pred'][j]>=0).all() and (data['pred'][j]<k).all()
    return data,meta,test_evidence(base,data,meta)


def endpoint(key,level,j,k,cluster,d,values,evidence,alternative):
    label=level+(' adjusted Rand index' if cluster else ' macro F1')
    target=values['primary']['y'][:,j]
    scored={trial:results_at(target,v['pred'][j],k,cluster) for trial,v in values.items()}
    by_trial={trial:[row['score'] for row in metrics] for trial,metrics in scored.items()}
    orig,repeat=by_trial['primary'],by_trial['repeat']
    first,second=evidence['primary'],evidence['repeat']
    primary=dict(target=target,pred=values['primary']['pred'][j],roots=values['primary']['roots'])
    paired=comparison(key,label,k,cluster,primary,first,orig)
    changed=[('model','control','alt')[i] for i in (1,2) if np.sign(orig[0]-orig[i])!=np.sign(repeat[0]-repeat[i])]
    replicate=dict(id=key,label=label,population='Same test IDs',original=orig,repeat=repeat,
                   original_evidence=first,repeat_evidence=second,all_files_equal=first==second,
                   equal_scores=orig==repeat,primary_file_equal=first['predictions.npz']==second['predictions.npz'],
                   changed_order=changed)
    seed_trials=[t for t in values if t!='repeat']
    points=np.array([by_trial[t] for t in seed_trials])
    sensitivity=dict(seeds=[TRIALS[t] for t in seed_trials],scores=points.tolist(),
                     mean=points.mean(axis=0).tolist(),sd=points.std(axis=0).tolist())
    details=dict(k=k,labels_in_test=len(np.unique(target)),primary=scored['primary'],repeat=scored['repeat'],
                 sensitivity=sensitivity)
    if cluster:
        pairs=list(itertools.combinations(seed_trials,2))
        details['stability_mean_pairwise_ari']=[float(np.mean([
            adjusted_rand_score(values[a]['pred'][j,i],values[b]['pred'][j,i]) for a,b in pairs
        ])) for i in range(3)] if pairs else []
    else:
        train=d['y'][d['train'],j]
        details['train_classes']=len(np.unique(train))
        details['unseen_test_labels']=len(set(target)-set(train))
        details['unseen_test_rows']=int(np.count_nonzero(~np.isin(target,train)))
        assert np.all(primary['pred'][1]==np.bincount(train).argmax())
    score=dict(label=label,model=orig[0],control=orig[1],alt=orig[2],other=alternative,
               count=len(target),unit='index' if cluster else '0–1',paired=paired,replication=replicate,
               sensitivity=sensitivity)
    grid=('17','29','43')
    if all(t in values for t in grid):
        score['seeds']=dict(id=key,label=label,reference=orig,
                            models={t:by_trial[t][0] for t in grid},
                            controls={t:by_trial[t][1] for t in grid},
                            alternatives={t:by_trial[t][2] for t in grid},
                            evidence={t:evidence[t]['predictions.npz'] for t in grid})
    return score,details


def evaluate(n,kind,trials):
    cluster=kind=='clustering'
    key=f'{n}-reaction_{kind}'
    splitpath=WORK/f'{n}-split.npz'
    d=dict(np.load(splitpath))
    total=COUNT[n]
    parts=[d[name] for name in ('train','valid','test','overlap')]
    assert np.array_equal(np.sort(np.concatenate(parts)),np.arange(total))
    roots=[set(d['roots'][rows]) for rows in parts]
    assert roots[3]<=roots[2]
    assert not any(roots[i]&roots[j] for i,j in itertools.combinations(range(3),2))
    assert len(np.unique(d['ids']))==total
    feature=json.loads((WORK/f'{n}.json').read_text())
    fs=sha(WORK/f'{n}.npy')
    split_hash=sha(splitpath)
    assert fs==feature['feature_sha256'] and feature['source']==source(n)[1]
    assert feature['records']==total
    failures=feature.pop('failed')
    failed_test=int(np.isin(d['test'],failures).sum())
    feature.update(invalid_records=len(failures),invalid_test=failed_test)
    data={}
    meta={}
    hashes={}
    for trial in trials:
        data[trial],meta[trial],hashes[trial]=load(n,kind,trial,d,fs,split_hash)
    labels=LEVELS.get(n,('label',))
    if not cluster and n in LEVELS:
        for trial in trials:
            fit=meta[trial]
            assert fit.get('independent_levels') is True
            assert set(fit['levels'])==set(labels)
            for history in fit['levels'].values():
                assert history['best_epoch']==np.argmin(history['validation'])+1
    test=len(d['test'])
    unique=len(np.unique(d['groups'][d['test']]))
    split=('Deterministic hash holdout of about 20% of endpoint groups' if n==75 else 'Released test split')
    notes=[]
    if cluster:
        method='SynRFP + k-means'
        control='Shuffled group assignments'
        alternative='Projected character n-grams + k-means'
        split+='. Fit clusters on those inputs with labels hidden, then score all held-out rows.'
        train=valid=0
        excluded=total-test
        notes.append(f'{excluded:,} rows outside the test split are unused. Fit {unique:,} unique queries weighted by their counts across all {test:,} test rows.')
        notes.append('Use the declared class count for k at each level. Compare to shuffled group assignments and k-means on projected differences between product and reactant character sequences. The score is adjusted Rand index at seed 42. Negative values are possible.')
        notes.append('The pilot averaged three seeds with mini-batch updates. This comparison uses full Lloyd updates and reports seed sensitivity separately.')
    else:
        method='SynRFP + multilayer perceptron'
        control='Training majority class'
        alternative='SynRFP cosine class centroid'
        split+='. Remove training groups seen in test. Reserve about 10% of other groups for validation.'
        train,valid,excluded=map(len,(d['train'],d['valid'],d['overlap']))
        notes.append(f'Fit on {train:,} rows. Use {valid:,} only to select the lowest validation loss. Exclude {excluded:,} rows that share a test group. Score every one of the {test:,} test rows.')
        if n in LEVELS:
            notes.append('Train and select a separate network for each label level. No level shares weights or target labels with another.')
        notes.append('Macro F1 averages all declared classes equally. A class absent from both predictions and test labels contributes zero. The pilot had no separate validation split.')
    if n in TWIN:
        notes.append(f'Tables {n} and {TWIN[n]} are paired views of the same records. Group repeated reactant and product strings across both views, ignoring participant order.')
    else:
        notes.append('Group repeated reactant and product strings within this table, ignoring participant order.')
    notes.append('Different SMILES encodings of the same molecule can still fall in separate groups.')
    if failures:
        notes.append(f'SynRFP could not encode {len(failures):,} rows, including {failed_test:,} test rows. Retain these as zero vectors and score their predictions.')
    if n==72:
        notes.append('Retain all three released enzyme levels and the incomplete-annotation category. No fourth level is provided.')
    if n==75:
        notes.append('Score each template level separately. The source does not supply a common train/test split here. Two codes have more than one parent.')
    if n==76:
        notes.append('Eight balanced source strings have known product-preservation issues. They remain part of the released input.')
    if n in (73,74):
        notes.append('The released split assigns 40,000 of 50,000 rows to test. The label is the source reaction type.')
    scores=[]
    details={}
    for j,(label,k) in enumerate(zip(labels,SIZES[n])):
        score,extra=endpoint(key,label,j,k,cluster,d,data,hashes,alternative)
        group=d['groups'][d['test']].astype(np.int64)
        pair=np.unique(group*k+d['y'][d['test'],j])
        extra['ambiguous_test_groups']=int(np.sum(np.unique(pair//k,return_counts=True)[1]>1))
        scores.append(score)
        details[label]=extra
    assert train+valid+test+excluded==total
    evidence=dict(source_sha256=feature['source'],train_sha256=None if cluster else digest(d['ids'][d['train']]),
                  test_sha256=hashes['primary']['test_ids'],repeat_test_sha256=hashes['repeat']['test_ids'],
                  predictions_sha256=hashes['primary']['predictions.npz'],
                  repeat_predictions_sha256=hashes['repeat']['predictions.npz'],outputs=hashes,feature=feature,
                  split_sha256=split_hash,scorer_sha256=sha(Path(__file__)),
                  split_script_sha256=sha(Path(__file__).with_name('split16.py')),
                  paired_sha256=sha(Path(summarize.__code__.co_filename)),
                  settings=meta,metrics=details,method_order=METHODS,unique_test=unique,
                  test_groups=len(roots[2]),train_rows=train,valid_rows=valid,test_rows=test,
                  exclusions=excluded,trial_seeds={t:TRIALS[t] for t in trials})
    if n in LEVELS:
        evidence['independent_levels']=True
    if n==72:
        counts=', '.join(f"{level} {x['ambiguous_test_groups']:,}" for level,x in details.items())
        notes.append(f'Some identical test queries have different reference labels. Counts of such queries by level are {counts}.')
    if cluster:
        nominal=', '.join(f'{level} {k}' for level,k in zip(labels,SIZES[n]))
        notes.append(f'Fixed cluster counts are {nominal}. The repeat uses seed 42. Stability compares seeds 42, 17, 29 and 43.')
    return dict(id=key,method=method,control=control,alternative=alternative,better='Higher',
                records=total,train=train,valid=valid,test=test,excluded=excluded,notes=notes,split=split,
                scores=scores,evidence=evidence,versions=VERSIONS)


if __name__=='__main__':
    partial='--partial' in sys.argv
    output=Path('results.json')
    rows=[]
    for n in COUNT:
        for kind in ('classification','clustering'):
            trials=[t for t in TRIALS if (WORK/f'{n}-{kind}-{t}.json').exists()]
            if not partial and len(trials)!=len(TRIALS):
                raise RuntimeError(f'Incomplete trials for {n} {kind}')
            if len(trials)!=len(TRIALS):
                continue
            row=evaluate(n,kind,trials)
            print(row['id'],len(trials),[(round(s['model'],4),s['replication']['all_files_equal']) for s in row['scores']],flush=True)
            rows.append(row)
    if rows:
        output.with_suffix('.tmp').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        output.with_suffix('.tmp').replace(output)
