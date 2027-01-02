"""Fast graph adapter for the fixed 2,048-bit SynRFP 0.0.4 classification preset.

WL token keys and parity folding use the original SynRFP functions. RDKit reads
matching attributes directly to avoid generating unrelated graph descriptors.
"""
from collections import Counter
from functools import lru_cache

from rdkit import Chem
from synrfp.tokenizers.utils import _h64
from synrfp.sketchers.parity_fold import ParityFold
from synrfp.encode.core import synrfp
import numpy as np

wl_hash=lru_cache(maxsize=40000)(_h64)
bit_index=lru_cache(maxsize=30000)(ParityFold(bits=2048,seed=1).bit_index)


@lru_cache(maxsize=4096)
def fragment(s):
    m=Chem.MolFromSmiles(s,sanitize=False)
    if m is None:
        raise ValueError('unparsed component')
    Chem.SanitizeMol(m)
    neighbors=[[] for _ in range(m.GetNumAtoms())]
    labels=[wl_hash(('a0',a.GetSymbol(),a.GetIsAromatic(),a.GetFormalCharge(),a.GetTotalNumHs(),a.GetDegree())) for a in m.GetAtoms()]
    for b in m.GetBonds():
        i=b.GetBeginAtomIdx()
        j=b.GetEndAtomIdx()
        edge=wl_hash(('b',b.GetBondTypeAsDouble()))
        neighbors[i].append((j,edge))
        neighbors[j].append((i,edge))
    all_labels=list(labels)
    for k in (1,2):
        labels=[wl_hash(('wl',k,v,tuple(sorted([(e,labels[j]) for j,e in ns])))) for v,ns in zip(labels,neighbors)]
        all_labels.extend(labels)
    return Counter(all_labels)


def optimized(x):
    a,b=x.split('>>')
    delta=Counter()
    for mol in b.split('.'):
        delta.update(fragment(mol))
    for mol in a.split('.'):
        delta.subtract(fragment(mol))
    out=bytearray(256)
    for token,v in delta.items():
        if v:
            bit=bit_index(2*token+(v<0))
            out[bit//8]^=128>>(bit%8)
    return bytes(out)


def fast_batch(xs):
    out=np.zeros((len(xs),256),dtype=np.uint8)
    skipped=[]
    checks=0
    for i,x in enumerate(xs):
        try:
            out[i]=np.frombuffer(optimized(x),dtype=np.uint8)
        except (ValueError,RuntimeError):
            try:
                out[i]=np.packbits(synrfp(x,preset="classification"))
            except (ValueError,RuntimeError):
                skipped.append(i)
                continue
        if i==0 and x.count(">")==2:
            direct=synrfp(x,preset="classification")
            if not np.array_equal(np.packbits(direct),out[i]):
                raise ValueError('Adapter mismatch for '+x)
            checks+=1
    return out,skipped,checks
