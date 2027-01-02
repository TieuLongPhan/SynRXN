"""Score unmapped queries and rerun the ordinal and pilot methods independently.

Score a query against every matching released reference. No symmetry cap is
imposed. The same literal input counts once and accepts any comparable map.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from importlib.metadata import version

from rdkit import Chem
from assignment import atoms, heavy, molecule, propose

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('SYN_ROOT', HERE.parents[3])) / 'Data/releases/1.5.0'
SOURCES = json.loads((HERE/'sources.json').read_text())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ensure_space():
    if shutil.disk_usage('.').free < 10 * 1024**3:
        raise OSError('Less than 10 GiB free')


def inputs(n):
    spec = SOURCES[n]
    path = DATA/spec['path']
    assert sha(path.read_bytes()) == spec['sha256']
    items = collections.defaultdict(list)
    with gzip.open(path,'rt') as stream:
        for row in csv.DictReader(stream):
            q = row.get('rxn') or row['reactions']
            items[q].append((row['r_id'],row['original_id'],row['ground_truth']))
    return items


def aligned(m,source):
    """A canonical SMILES order gives a witness for endpoint equality."""
    ref=molecule(source)
    labels=[]
    for a in ref.GetAtoms():
        labels.append(a.GetAtomMapNum())
        a.SetAtomMapNum(0)
    if m.GetNumAtoms()!=ref.GetNumAtoms() or m.GetNumBonds()!=ref.GetNumBonds():
        return None
    if Chem.MolToSmiles(m)!=Chem.MolToSmiles(ref):
        return None
    out=[None]*len(labels)
    def order(mol):
        return json.loads(mol.GetProp('_smilesAtomOutputOrder'))
    for u,v in zip(order(m),order(ref),strict=True):
        out[u]=labels[v]
    assert None not in out
    return out


def tagged(mol,idx):
    temp=Chem.Mol(mol)
    for atom,i in zip(temp.GetAtoms(),idx,strict=True):
        atom.SetAtomMapNum(i+1)
    return Chem.MolToSmiles(temp)


def joint(l,r,cl,cr,mp,ref):
    """Exact joint graph check. Restore endpoint stereo for proposed witnesses.

    A cross edge joins the two atoms paired by the mapping. The side and atom
    class are fixed. A bijection of this graph is precisely a pair of endpoint
    symmetries preserving every such edge. Artificial cross edges never enter
    the final stereo test on the original molecules.
    """
    # Most differences are a single symmetry on one endpoint. A tagged
    # canonical string is an exact witness, including the original stereo.
    nl=l.GetNumAtoms()
    nr=r.GetNumAtoms()
    rev={j:i for i,j in ref.items()}
    if all(cl[j]==cl[ref[i]] for i,j in mp.items()):
        left=list(range(nl))
        for i,j in mp.items():
            left[j]=ref[i]
        if len(set(left))==nl and tagged(l,left)==tagged(l,range(nl)):
            return True
    if all(j in rev and cr[i]==cr[rev[j]] for i,j in mp.items()):
        right=list(range(nr))
        for i,j in mp.items():
            right[i]=rev[j]
        if tagged(r,right)==tagged(r,range(nr)):
            return True
    x=Chem.RWMol(Chem.CombineMols(l,r))
    Chem.RemoveStereochemistry(x)
    for i,c in enumerate(cl+cr):
        a=x.GetAtomWithIdx(i)
        a.SetAtomMapNum(1+(c if i<nl else nl+c))
        a.SetNoImplicit(True)
    for b in x.GetBonds():
        b.SetProp('bond_kind',str(b.GetBondType()))
    def graph(pairs):
        z=Chem.RWMol(x)
        for i,j in pairs.items():
            z.AddBond(i+nl,j,Chem.BondType.ZERO)
            z.GetBondWithIdx(z.GetNumBonds()-1).SetProp('bond_kind','cross')
        z.UpdatePropertyCache(False)
        return z
    params=Chem.SubstructMatchParameters()
    params.atomProperties=['molAtomMapNumber']
    params.bondProperties=['bond_kind']
    params.uniquify=False
    targets=[tagged(m,range(m.GetNumAtoms())) for m in (l,r)]
    def finalcheck(mol,order):
        if any(ref.get(order[i+nl]-nl)!=order[j] for i,j in mp.items()):
            return False
        return tagged(l,list(order)[:nl])==targets[0] and tagged(r,[i-nl for i in list(order)[nl:]])==targets[1]
    query,target=graph(mp),graph(ref)
    # Try a canonical witness before backtracking across repeated fragments.
    ranks=[]
    for mol in (query,target):
        Chem.FastFindRings(mol)
        ranks.append(list(Chem.CanonicalRankAtoms(mol,breakTies=True,includeChirality=False)))
    rev_order={rank:j for j,rank in enumerate(ranks[1])}
    order=[rev_order[i] for i in ranks[0]]
    if all((i<nl)==(j<nl) for i,j in enumerate(order)) and finalcheck(None,order):
        return True
    if Chem.MolToSmiles(query)!=Chem.MolToSmiles(target):
        return False
    params.setExtraFinalCheck(finalcheck)
    return target.HasSubstructMatch(query,params)


def repeated(l,r,cl,cr,mp,lm,rm):
    """Repeated IDs on Recon3D are equivalence labels.

    For each chemically admissible left symmetry ask whether a right symmetry
    exists that produces exactly the proposed equivalence labels.
    """
    allowed=collections.defaultdict(set)
    for j,c in enumerate(cl):
        allowed[c].add(lm[j])
    right=collections.defaultdict(set)
    for i,c in enumerate(cr):
        right[c].add(rm[i])
    if any(allowed[cl[j]].isdisjoint(right[cr[i]]) for i,j in mp.items()):
        return False
    def colored(mol,colors):
        out=Chem.Mol(mol)
        for atom,color in zip(out.GetAtoms(),colors,strict=True):
            atom.SetProp('class',str(color))
        return out
    def params():
        p=Chem.SubstructMatchParameters()
        p.atomProperties=['class']
        p.uniquify=False
        p.useChirality=True
        return p
    lp=params()
    rp=params()
    left=colored(l,cl)
    target=colored(r,[(c,rm[i] if i in mp else None) for i,c in enumerate(cr)])
    def rightwitness(_,order):
        labels=[(c,lm[order[mp[i]]] if i in mp else None) for i,c in enumerate(cr)]
        return target.HasSubstructMatch(colored(r,labels),rp)
    lp.setExtraFinalCheck(rightwitness)
    return left.HasSubstructMatch(left,lp)


def compare(n,l,r,lh,rh,proposals,source,oid):
    if n=='70' and 'THRS' in oid:
        return 'THRS partial reference'
    a,b=source.split('>>')
    lm=aligned(l,a)
    rm=aligned(r,b)
    if lm is None or rm is None:
        return 'endpoint mismatch'
    lc=collections.Counter(lm[i] for i in lh)
    rc=collections.Counter(rm[i] for i in rh)
    if 0 in rc or rc-lc or (n not in ('69','71') and lc!=rc):
        return 'incomplete labels'
    multiple=any(v>1 for k,v in lc.items() if k)
    assert not multiple or n=='70'
    cl=cr=None
    def ok(mp):
        nonlocal cl,cr
        if mp is None:
            return False
        if all(lm[j]==rm[i] for i,j in mp.items()):
            return True
        if cl is None:
            cl,cr=[list(Chem.CanonicalRankAtoms(m,breakTies=False,includeChirality=False,
                       includeIsotopes=True,includeAtomMaps=False)) for m in (l,r)]
        if multiple:
            return repeated(l,r,cl,cr,mp,lm,rm)
        inverse={lm[j]:j for j in lh if lm[j]}
        ref={i:inverse[rm[i]] for i in rh}
        def classes(mapping):
            return sorted((cl[j],cr[i]) for i,j in mapping.items())
        if classes(mp)!=classes(ref):
            return False
        return joint(l,r,cl,cr,mp,ref)
    return [int(ok(mp)) for mp in proposals]


def score(n,q,rxnmapper,answers):
    l,r=map(molecule,q.split('>>'))
    lh,rh=map(heavy,(l,r))
    left,right=map(atoms,(l,r))
    bins=collections.defaultdict(collections.deque)
    for i,j in enumerate(lh):
        bins[left[j]].append(i)
    plain=[bins[right[i]].popleft() if bins[right[i]] else -1 for i in rh]
    alt=propose(l,r)
    where={j:i for i,j in enumerate(lh)}
    alternative=[where[alt[i]] for i in rh] if alt else 'unmapped'
    vectors=[rxnmapper,plain,alternative]
    def valid(v):
        if isinstance(v,str) or not rh or len(rh)!=len(v) or len(set(v))!=len(v):
            return None
        if n not in ('69','71') and len(lh)!=len(rh):
            return None
        if any(j<0 or j>=len(lh) or right[i]!=left[lh[j]] for i,j in zip(rh,v)):
            return None
        return {i:lh[j] for i,j in zip(rh,v)}
    proposals=[valid(v) for v in vectors]
    rows=[(rid,oid,compare(n,l,r,lh,rh,proposals,ans,oid)) for rid,oid,ans in answers]
    return [sha(q.encode()),vectors,[int(mp is not None) for mp in proposals],rows]


def run(n,repeat,wait):
    ensure_space()
    directory=Path('rxn')/repeat/n
    outdir=Path('scores')/repeat/n
    outdir.mkdir(parents=True,exist_ok=True)
    while not (directory/'meta.json').is_file():
        if not wait:
            return
        time.sleep(2)
    meta=json.loads((directory/'meta.json').read_text())
    assert meta['source']==SOURCES[n] and meta['versions']['rdkit']==version('rdkit')
    meta.update(score_code_sha256=sha(Path(__file__).read_bytes()+(HERE/'assignment.py').read_bytes()))
    meta['versions'].update(scipy=version('scipy'))
    scope=outdir/'meta.json'
    if scope.exists():
        saved=json.loads(scope.read_text())
        if (outdir/'done').exists() and saved['score_code_sha256']=='b15fa603517f2bdb899db66397c34e1a6562f99531cc40b73eb494d0c67cbb92':
            assert saved=={**meta,'score_code_sha256':saved['score_code_sha256']}
            return
        assert saved==meta
    else:
        scope.write_text(json.dumps(meta,indent=2))
    if (outdir/'done').exists():
        return
    rows=inputs(n)
    keys=list(rows)
    start=time.monotonic()
    for j in range(0,len(keys),4096):
        ensure_space()
        filename=f'{j:07d}.jsonl.gz'
        path=directory/filename
        out=outdir/filename
        if out.is_file():
            continue
        while not path.is_file():
            if not wait:
                return
            time.sleep(2)
        tmp=out.with_suffix('.tmp')
        print('start',n,repeat,j,flush=True)
        with gzip.open(path,'rt') as f,gzip.open(tmp,'wt',compresslevel=1) as g:
            for k,(q,line) in enumerate(zip(keys[j:j+4096],f,strict=True)):
                key,model=json.loads(line)
                assert key==sha(q.encode())
                record=score(n,q,model,rows[q])
                g.write(json.dumps(record,separators=(',',':'))+'\n')
        tmp.replace(out)
        print('scored',n,repeat,j+k+1,round(time.monotonic()-start,1),flush=True)
    (outdir/'done').write_text(str(len(keys))+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tables',nargs='+',default=list(SOURCES))
    parser.add_argument('--repeat',nargs='+',default=['1','2'])
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    for n in args.tables:
        for repeat in args.repeat:
            run(n,repeat,args.wait)
