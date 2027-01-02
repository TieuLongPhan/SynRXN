"""Independently verify recovered endpoint identities and explain the test population."""
import itertools
import csv
import gzip
import hashlib
import json
from pathlib import Path

from rdkit import Chem
from score import DATA,SOURCES,molecule,sha
from stereo import witness


def equivalent_branches(mol,site,other=None):
    """Prove two branches interchangeable while all remaining stereo is fixed."""
    neighbors=[a.GetIdx() for a in mol.GetAtomWithIdx(site).GetNeighbors() if a.GetIdx()!=other]
    p=Chem.SubstructMatchParameters()
    p.useChirality=True
    p.atomProperties=['pinned']
    for i,j in itertools.combinations(neighbors,2):
        a=Chem.Mol(mol)
        b=Chem.Mol(mol)
        for m,branch in ((a,i),(b,j)):
            for atom in m.GetAtoms():
                atom.SetIntProp('pinned',0)
            m.GetAtomWithIdx(site).SetIntProp('pinned',1)
            m.GetAtomWithIdx(branch).SetIntProp('pinned',2)
            if other is not None:
                m.GetAtomWithIdx(other).SetIntProp('pinned',3)
        perm=b.GetSubstructMatch(a,p)
        if perm and witness(mol,mol,perm):
            assert perm[site]==site and perm[i]==j
            return dict(center=site,exchange=[i,j],other=other,
                        symmetry_sha256=sha(json.dumps(perm,separators=(',',':')).encode()))
    return None


def endpoint_check(q,answer):
    """Check every atom, bond and stereo descriptor against the *original* graphs.

    The tetrahedral test compares neighbor permutation parity with the input
    and target clockwise labels. This does not use canonical SMILES or the
    unspecified order of a symmetric ring.
    """
    x=molecule(q)
    y=molecule(answer)
    for atom in y.GetAtoms():
        atom.SetAtomMapNum(0)
    assert x.GetNumAtoms()==y.GetNumAtoms() and x.GetNumBonds()==y.GetNumBonds()
    redundant=[]
    perm=witness(x,y)
    if not perm:
        original=Chem.Mol(y)
        Chem.AssignStereochemistry(y,cleanIt=True,force=True)
        for atom in original.GetAtoms():
            i=atom.GetIdx()
            if atom.GetChiralTag() and not y.GetAtomWithIdx(i).GetChiralTag():
                redundant.append(equivalent_branches(y,i))
        for bond in original.GetBonds():
            i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
            if bond.GetStereo() and not y.GetBondBetweenAtoms(i,j).GetStereo():
                redundant.append(equivalent_branches(y,i,j) or equivalent_branches(y,j,i))
        assert redundant and all(redundant), 'No symmetry witness for redundant stereo tag'
        perm=witness(x,y)
    assert perm and sorted(perm)==list(range(x.GetNumAtoms())), 'Unverified endpoint alignment'
    tetra=doubles=0
    def signature(atom):
        return (atom.GetAtomicNum(),atom.GetIsotope(),atom.GetFormalCharge(),atom.GetTotalNumHs(),
                atom.GetIsAromatic(),atom.GetNumRadicalElectrons())
    for i,j in enumerate(perm):
        a=x.GetAtomWithIdx(i)
        b=y.GetAtomWithIdx(j)
        assert signature(a)==signature(b)
        left=[perm[n.GetIdx()] for n in a.GetNeighbors()]
        right=[n.GetIdx() for n in b.GetNeighbors()]
        assert sorted(left)==sorted(right)
        if a.GetChiralTag() or b.GetChiralTag():
            assert int(a.GetChiralTag()) in (1,2) and int(b.GetChiralTag()) in (1,2)
            ranks=[right.index(k) for k in left]
            swaps=sum(i>j for idx,j in enumerate(ranks) for i in ranks[:idx])
            assert (swaps%2)==(a.GetChiralTag()!=b.GetChiralTag()), 'Opposite tetrahedral orientation'
            tetra+=1
    def direction(bond):
        v=bond.GetStereo()
        assert v in (Chem.BondStereo.STEREOE,Chem.BondStereo.STEREOZ,
                     Chem.BondStereo.STEREOCIS,Chem.BondStereo.STEREOTRANS)
        return int(v in (Chem.BondStereo.STEREOE,Chem.BondStereo.STEREOTRANS))
    for a in x.GetBonds():
        i,j=perm[a.GetBeginAtomIdx()],perm[a.GetEndAtomIdx()]
        b=y.GetBondBetweenAtoms(i,j)
        assert b is not None and a.GetBondType()==b.GetBondType()
        if a.GetStereo() or b.GetStereo():
            v=[perm[i] for i in a.GetStereoAtoms()]
            w=list(b.GetStereoAtoms())
            if b.GetBeginAtomIdx()!=i:
                w.reverse()
            assert len(v)==len(w)==2
            assert (direction(a)^direction(b))==sum(i!=j for i,j in zip(v,w))%2
            doubles+=1
    return dict(redundant=redundant,atoms=x.GetNumAtoms(),bonds=x.GetNumBonds(),tetrahedral=tetra,double_bonds=doubles,
                permutation_sha256=sha(json.dumps(perm,separators=(',',':')).encode()))


def prove_recoveries(n,certificate):
    targets={c['row']:c for c in certificate['changes']
             if c['repeat']==1 and isinstance(c['before'],str) and isinstance(c['after'],list)}
    if not targets:
        return []
    evidence=[]
    with gzip.open(DATA/SOURCES[n]['path'],'rt') as stream:
        for row in csv.DictReader(stream):
            rid=row['r_id']
            if rid not in targets:
                continue
            q=row.get('rxn') or row['reactions']
            assert targets[rid]['input']==sha(q.encode())
            proof=[endpoint_check(m,s) for m,s in zip(q.split('>>'),row['ground_truth'].split('>>'),strict=True)]
            evidence.append(dict(row=rid,source_id=row['original_id'],sides=proof))
    assert len(evidence)==len(targets)
    return evidence


class Populations:
    """A query may have many answers. Count it once in each matched cohort."""
    def __init__(self,n,certificate):
        self.n=n
        self.before={c['row']:c['before'] for c in certificate['changes'] if c['repeat']==1}
        self.counts={k:dict(inputs=0,hits=[0,0,0]) for k in ('initial','common','recovered','removed','final')}
        self.initial_ids=hashlib.sha256()
        self.common_ids=hashlib.sha256()

    def add(self,q,rows):
        def hits(values):
            eligible=[r for r in values if isinstance(r,list)]
            return list(map(max,zip(*eligible))) if eligible else None
        initial=hits(self.before.get(i,v) for i,_,v in rows)
        final=hits(v for i,_,v in rows)
        def record(name,values):
            self.counts[name]['inputs']+=1
            self.counts[name]['hits']=[a+b for a,b in zip(self.counts[name]['hits'],values,strict=True)]
        if initial is not None:
            self.initial_ids.update((q+'\n').encode())
            record('initial',initial)
        if final is not None:
            record('final',final)
            if initial is not None:
                self.common_ids.update((q+'\n').encode())
                record('common',final)
            else:
                record('recovered',final)
        elif initial is not None:
            record('removed',initial)

    def details(self,key,certificate):
        old=json.loads((Path(__file__).resolve().parents[3]/'result/shared/pilot-added.json').read_text())[key]
        prior=round(old['test']*old['scores']['Strict heavy-atom agreement by input']/100)
        c=self.counts
        assert c['initial']['inputs']==old['test']
        assert c['initial']['inputs']==c['common']['inputs']+c['removed']['inputs']
        assert c['final']['inputs']==c['common']['inputs']+c['recovered']['inputs']
        assert all(x+y==z for x,y,z in zip(c['common']['hits'],c['recovered']['hits'],c['final']['hits']))
        proofs=prove_recoveries(self.n,certificate)
        return dict(pilot_inputs=old['test'],pilot_alt_hits=prior,methods=['RXNMapper','control','assignment'],
                    initial_ids_sha256=self.initial_ids.hexdigest(),common_ids_sha256=self.common_ids.hexdigest(),
                    populations=c,recovered_rows=proofs,verifier_sha256=sha(Path(__file__).read_bytes()))
