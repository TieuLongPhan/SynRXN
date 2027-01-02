"""Deterministic atom mapping. Prediction uses unmapped endpoints alone.
Only the scoring stage accesses deposited maps. Hydrogen scope is explicit in the result."""
import csv,gzip
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
def molecule(s):
 m=Chem.MolFromSmiles(s)
 if not m:raise ValueError('parse')
 return m
def atoms(m):
 return [(a.GetAtomicNum(),a.GetIsotope()) for a in m.GetAtoms()]
def heavy(m):
 return [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()!=1]
def propose(l,r):
 # Product -> reactant correspondences by equal element and isotope, refined by conserved neighboring pairs.
 def graph(m):
  neigh=[[] for _ in m.GetAtoms()]
  nums=atoms(m)
  for b in m.GetBonds():
   i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
   if 1 in (nums[i][0],nums[j][0]):continue
   o=b.GetBondTypeAsDouble()
   neigh[i].append((j,o));neigh[j].append((i,o))
  desc=[(a.GetFormalCharge(),a.GetIsAromatic(),a.IsInRing(),a.GetTotalNumHs(),tuple(sorted((nums[i],o) for i,o in q))) for a,q in zip(m.GetAtoms(),neigh)]
  expanded=[tuple(sorted(desc[j] for j,o in q)) for q in neigh]
  buckets=defaultdict(list)
  for i in heavy(m):buckets[nums[i]].append(i)
  return buckets,neigh,desc,expanded
 L,ln,ld,l2=graph(l);R,rn,rd,r2=graph(r)
 if any(len(L[k])<len(v) for k,v in R.items()) or not R:return None
 shape=(len(rd),len(ld))
 base=np.zeros(shape)
 for k in R:
  for i in R[k]:
   a=rd[i]
   for j in L[k]:
    b=ld[j]
    base[i,j]=4*(a==b)+2*(l2[j]==r2[i])+1.5*(a[4]==b[4])+(a[1]==b[1])+(a[2]==b[2])+.25*(a[0]==b[0])-.4*abs(len(rn[i])-len(ln[j]))-.2*abs(a[3]-b[3])
 mapping={};best=-np.inf;answer=None
 for _ in range(5):
  score=base.copy()
  for i,j in mapping.items():
   for u,bo in rn[i]:
    for v,bp in ln[j]:score[u,v]+=3+(bo==bp)
  new={}
  for k in R:
   a,b=R[k],L[k]
   ii,jj=linear_sum_assignment(score[np.ix_(a,b)],maximize=True)
   for i,j in zip(ii,jj):new[a[i]]=b[j]
  if new==mapping:break
  mapping=new
  value=sum(base[i,j]+sum(4+(bo==bp) for u,bo in rn[i] for v,bp in ln[j] if mapping[u]==v) for i,j in new.items())
  if value>best:best=value;answer=mapping
 return answer
