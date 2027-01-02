"""Inspect committed mapping batches without touching active worker files."""
import json
from pathlib import Path
import shutil

SIZES={'1':3138,'2':740,'3':47640,'4':38645,'5':178604,'68':220,'69':1758,'70':375,'71':3000}


def count(section,repeat,n):
    path=Path(section)/repeat/n
    total=0
    for f in sorted(path.glob('*.jsonl.gz')):
        start=int(f.name.split('.')[0])
        assert 0<=start<SIZES[n] and start%4096==0
        total+=min(4096,SIZES[n]-start)
    if (path/'done').is_file():
        assert total==SIZES[n]==int((path/'done').read_text())
    return total


if __name__=='__main__':
    out=Path('results.json')
    complete={item['id'].split('-')[0] for item in json.loads(out.read_text())} if out.exists() else set()
    print(' Table   Inputs  Predict 1  Predict 2    Score 1    Score 2    Report')
    for n,size in SIZES.items():
        done=[count(k,r,n) for k in ('rxn','scores') for r in ('1','2')]
        print(f'{n:>6} {size:>8,}',*(f'{v:>10,}' for v in done),'    ready' if n in complete else '  pending')
    print(f'{len(complete)} of {len(SIZES)} comparisons reported. {shutil.disk_usage(".").free/1024**3:.1f} GiB free.')
