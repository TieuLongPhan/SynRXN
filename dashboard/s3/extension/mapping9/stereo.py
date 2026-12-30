"""Verify stereochemistry against globally unique atom identities.

For an input containing stereo markers, a canonical output order is only a
proposed alignment. Constrain a global graph match to the proposed permutation and require
all atom types and stereochemistry to match. Search for an alternative when needed.
The existing joint comparison then checks candidate maps against these
strictly aligned labels, including any further endpoint symmetries.
"""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

from rdkit import Chem
import score
from score import HERE, SOURCES, ensure_space, heavy, molecule, sha

STEREO=re.compile(r'[@/\\]')


def witness(query,target,order=None):
    """Use private matching properties, never chemical atom-map labels.

    RDKit may choose a different relative stereo convention for a newly
    labelled ring. Chemical map labels are therefore unsuitable for testing
    its orientation. A constrained graph match checks that exact permutation
    without changing the chemical stereo model.
    """
    if order is not None and list(order)==list(range(query.GetNumAtoms())) and query is target:
        return tuple(order)
    a=Chem.Mol(query)
    b=Chem.Mol(target)
    p=Chem.SubstructMatchParameters()
    p.useChirality=True
    p.useEnhancedStereo=True
    p.atomProperties=['mapping_type']
    p.bondProperties=['mapping_bond']
    for mol,perm in ((a,order),(b,None if order is None else range(b.GetNumAtoms()))):
        for atom in mol.GetAtoms():
            i=atom.GetIdx()
            atom.SetProp('mapping_type',str((None if perm is None else perm[i],
                         atom.GetAtomicNum(),atom.GetIsotope(),atom.GetFormalCharge(),
                         atom.GetTotalNumHs(),atom.GetNumRadicalElectrons(),atom.GetIsAromatic(),
                         bool(atom.GetChiralTag()))))
        for bond in mol.GetBonds():
            bond.SetProp('mapping_bond',str((int(bond.GetBondType()),bool(bond.GetStereo()))))
    match=b.GetSubstructMatch(a,p)
    if match and order is not None:
        assert list(match)==list(order)
    return match


def is_symmetry(m,order):
    return bool(witness(m,m,order))


def align(m,source,log):
    ref=molecule(source)
    labels=[]
    for atom in ref.GetAtoms():
        labels.append(atom.GetAtomMapNum())
        atom.SetAtomMapNum(0)
    # Mapping numbers can distinguish otherwise identical substituents.
    # Recompute stereo without those artificial labels, exactly as for the
    # unmapped query. Keep a count of removed map-only tags for the audit.
    def stereo_count(mol):
        return sum(bool(a.GetChiralTag()) for a in mol.GetAtoms()) + sum(
            bool(b.GetStereo()) for b in mol.GetBonds())
    before=stereo_count(ref)
    Chem.AssignStereochemistry(ref,cleanIt=True,force=True)
    removed=before-stereo_count(ref)
    if removed:
        log['demapped_stereo_tags_removed']+=removed
        log['endpoints_with_map_only_stereo']+=1
    if m.GetNumAtoms()!=ref.GetNumAtoms() or m.GetNumBonds()!=ref.GetNumBonds():
        return None
    if Chem.MolToSmiles(m)!=Chem.MolToSmiles(ref):
        return None
    def order(mol):
        return json.loads(mol.GetProp('_smilesAtomOutputOrder'))
    permutation=[None]*len(labels)
    for u,v in zip(order(m),order(ref),strict=True):
        permutation[u]=v
    assert sorted(permutation)==list(range(len(labels)))
    if not witness(m,ref,permutation):
        log['canonical_witness_failed']+=1
        permutation=witness(m,ref)
        if not permutation:
            log['no_stereo_alignment']+=1
            return None
        log['alternative_witness']+=1
    return [labels[v] for v in permutation]


def grade(n,q,answers,variants,counts):
    """Check both passes, sharing a reference alignment only within one query."""
    l,r=map(molecule,q.split('>>'))
    lh,rh=map(heavy,(l,r))
    proposals=[]
    where={}
    def index(v,valid):
        key=tuple(v) if valid else None
        if key not in where:
            where[key]=len(where)
            proposals.append({i:lh[j] for i,j in zip(rh,v,strict=True)} if valid else None)
        return where[key]
    take=[[index(v,good) for v,good in zip(vectors,flags,strict=True)] for vectors,flags in variants]
    result=[[],[]]
    # The unmodified mapping scorer supplies all comparison rules except
    # endpoint alignment. Resolve the latter through a checked witness here.
    original=score.aligned,score.tagged
    score.tagged=is_symmetry
    score.aligned=lambda m,s:align(m,s,counts)
    try:
        for rid,oid,ref in answers:
            hits=score.compare(n,l,r,lh,rh,proposals,ref,oid)
            for out,indices in zip(result,take,strict=True):
                out.append([rid,oid,hits if isinstance(hits,str) else [hits[i] for i in indices]])
    finally:
        score.aligned,score.tagged=original
    return result


def check_table(n):
    ensure_space()
    start=time.monotonic()
    root=Path('certified')
    out=[root/k/n for k in ('1','2')]
    raw=[Path('scores')/k/n for k in ('1','2')]
    marker=root/(n+'.json')
    digest=sha(Path(__file__).read_bytes())
    if marker.is_file():
        old=json.loads(marker.read_text())
        assert old['code_sha256']==digest and all((d/'done').is_file() for d in out)
        return
    rows=score.inputs(n)
    keys=list(rows)
    for d,f in zip(out,raw,strict=True):
        assert int((f/'done').read_text())==len(keys)
        d.mkdir(parents=True,exist_ok=True)
        (d/'meta.json').write_bytes((f/'meta.json').read_bytes())
    counts=collections.Counter()
    changes=[]
    before=[hashlib.sha256(),hashlib.sha256()]
    after=[hashlib.sha256(),hashlib.sha256()]
    for j in range(0,len(keys),4096):
        ensure_space()
        filename=f'{j:07d}.jsonl.gz'
        targets=[d/filename for d in out]
        streams=[gzip.open(f/filename,'rb') for f in raw]
        files=[gzip.open(f.with_suffix('.tmp'),'wb',compresslevel=1) for f in targets]
        try:
            for q,a,b in zip(keys[j:j+4096],*streams,strict=True):
                data=[json.loads(a),json.loads(b)]
                current=rows[q]
                counts['rows']+=len(current)
                counts['inputs']+=1
                for run,line in enumerate((a,b)):
                    before[run].update(line)
                    assert data[run][0]==sha(q.encode())
                    assert [(i,o) for i,o,hit in data[run][3]]==[(i,o) for i,o,ref in current]
                if STEREO.search(q) or any(STEREO.search(ref) for i,o,ref in current):
                    counts['stereo_rows']+=len(current)
                    fixed=grade(n,q,current,[(x[1],x[2]) for x in data],counts)
                    for run in range(2):
                        for original,new in zip(data[run][3],fixed[run],strict=True):
                            if original!=new:
                                changes.append(dict(repeat=run+1,input=data[run][0],row=original[0],
                                                    source_id=original[1],before=original[2],after=new[2]))
                        data[run][3]=fixed[run]
                for run,line in enumerate((a,b)):
                    final=(json.dumps(data[run],separators=(',',':'))+'\n').encode()
                    after[run].update(final)
                    files[run].write(final)
        finally:
            for f in streams+files:
                f.close()
        for f in targets:
            f.with_suffix('.tmp').replace(f)
        print(n,counts['rows'],len(changes),round(time.monotonic()-start,1),flush=True)
    payload=dict(source_sha256=SOURCES[n]['sha256'],code_sha256=digest,
                 comparison_code_sha256=sha((HERE/'score.py').read_bytes()+(HERE/'assignment.py').read_bytes()),
                 raw_ledger_sha256=[h.hexdigest() for h in before],
                 checked_ledger_sha256=[h.hexdigest() for h in after],
                 counts=counts,changes=changes)
    for d in out:
        (d/'done').write_text(str(len(keys))+'\n')
    temp=marker.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,indent=2)+'\n')
    temp.replace(marker)
    print('certified',n,counts,changes[:4],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--tables',nargs='+',default=list(SOURCES))
    args=parser.parse_args()
    for n in args.tables:
        while args.wait and not all((Path('scores')/k/n/'done').exists() for k in ('1','2')):
            time.sleep(5)
        if all((Path('scores')/k/n/'done').exists() for k in ('1','2')):
            check_table(n)
