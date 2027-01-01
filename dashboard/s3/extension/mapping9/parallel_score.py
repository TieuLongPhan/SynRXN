"""Continue a table with multiple CPU workers and the unchanged scorer.

Stop serial scoring for this table before resuming. The two prediction workers
and the collector may continue independently. The check-only mode reads a
completed serial batch, recalculates every record and compares the raw bytes.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import time

from score import HERE, SOURCES, ensure_space, inputs, score, sha


def batch(n,step,repeat,items,check):
    ensure_space()
    raw=Path('rxn')/repeat/n/f'{step:07d}.jsonl.gz'
    out=Path('scores')/repeat/n/raw.name
    if out.exists()!=check:
        raise RuntimeError(f'Unexpected output state for {out}. Avoid concurrent scoring of the same batch.')
    data=bytearray()
    with gzip.open(raw,'rt') as stream:
        for (q,answers),line in zip(items,stream,strict=True):
            key,model=json.loads(line)
            assert key==sha(q.encode())
            record=score(n,q,model,answers)
            data.extend((json.dumps(record,separators=(',',':'))+'\n').encode())
    if check:
        with gzip.open(out,'rb') as stream:
            if data!=stream.read():
                raise ValueError('Serial and parallel output differ')
    else:
        tmp=out.with_suffix('.tmp')
        with gzip.open(tmp,'wb',compresslevel=1) as stream:
            stream.write(data)
        tmp.replace(out)
    return repeat,step,len(items),sha(data)


def run(n,workers,active,check):
    ensure_space()
    if not (0<active<=workers):
        raise ValueError('Invalid pool size')
    repeats=('1','2')
    dirs={k:Path('scores')/k/n for k in repeats}
    for k,d in dirs.items():
        meta=json.loads((d/'meta.json').read_text())
        if meta['source']!=SOURCES[n] or meta['repeat']!=k or meta['table']!=n:
            raise ValueError('Incompatible release or repeat')
        if meta['score_code_sha256']!=sha((HERE/'score.py').read_bytes()+(HERE/'assignment.py').read_bytes()):
            raise ValueError('The scorer has changed')
        if any(meta['versions'][name]!=version(name) for name in ('rdkit','numpy','scipy')):
            raise ValueError('Different packages')
    rows=inputs(n)
    keys=list(rows)
    jobs=[(k,j) for j in range(0,len(keys),4096) for k in repeats
          if (dirs[k]/f'{j:07d}.jsonl.gz').is_file()==check]
    if check:
        if not jobs:
            raise ValueError('No completed batch to check')
        jobs=jobs[:1]
    if not check:
        info=dict(table=n,workers=workers,while_predicting=active,remaining=jobs,
                  scheduler_sha256=sha(Path(__file__).read_bytes()))
        path=Path(f'pool-{n}-{time.time_ns()}.json')
        path.write_text(json.dumps(info,indent=2))
    start=time.monotonic()
    pending=set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or jobs:
            ensure_space()
            limit=workers if all((Path('rxn')/k/n/'done').exists() for k in repeats) else active
            for k,j in jobs.copy():
                if len(pending)>=limit:
                    break
                if not (Path('rxn')/k/n/f'{j:07d}.jsonl.gz').is_file():
                    continue
                items=[(q,rows[q]) for q in keys[j:j+4096]]
                pending.add(pool.submit(batch,n,j,k,items,check))
                jobs.remove((k,j))
            if not pending:
                time.sleep(3)
                continue
            finished,pending=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for task in finished:
                k,j,count,digest=task.result()
                print('checked' if check else 'scored',n,k,j+count,round(time.monotonic()-start,2),
                      'remaining',len(pending)+len(jobs),digest,flush=True)
    if check:
        return
    for k,d in dirs.items():
        assert all((d/f'{j:07d}.jsonl.gz').is_file() for j in range(0,len(keys),4096))
        temp=d/'done.tmp'
        temp.write_text(str(len(keys))+'\n')
        temp.replace(d/'done')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--table',required=True)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--while-predicting',type=int,default=3)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    run(args.table,args.workers,args.while_predicting,args.check_only)
