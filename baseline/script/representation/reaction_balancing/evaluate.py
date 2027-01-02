"""Full S3 grouped completion benchmark on the three retained equation tables."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from importlib.metadata import version
import csv
import gzip
import hashlib
import json
import os
import sys

from rdkit import Chem, RDLogger
from synrbl import Balancer

RDLogger.DisableLog('rdApp.*')
ROOT = Path(os.environ.get('SYN_ROOT', Path(__file__).resolve().parents[4]))
RELEASE = ROOT / "Data/releases/1.5.0"
# Pin the three source files, raw totals and registered grouped holdout sizes.
TABLES = {
    90: ('mbs', 'd7cb14f9604328dcc86bd0ab10503d7649ff50a3d823a45cb02fb874bca1bd1d', 491, 388, 103),
    91: ('mnc', 'ed66cd15303b63fd9e0e6ea0f0ad396bada423a36d5f290dec5ee7cdf447c6cf', 33147, 26610, 6531),
    92: ('mos', 'd8c6d663ad21cafba9dc64259ba435924926305af2b87a785795c289da39fc31', 12781, 10296, 2485)
}


@lru_cache(200000)
def formula(fragment):
    mol = Chem.MolFromSmiles(fragment)
    if not mol:
        raise ValueError("Unparseable fragment")
    tally = Counter()
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
        tally[atom.GetAtomicNum()] += 1
        tally[1] += atom.GetTotalNumHs()
        tally[0] += atom.GetFormalCharge()
    return Chem.MolToSmiles(mol), tally


def equation(s):
    before, after = s.split(">>")
    if not before or not after:
        raise ValueError("Missing equation side")
    return tuple(tuple(sorted(formula(f)[0] for f in side.split('.'))) for side in (before, after))


def smiles(pair):
    return '>>'.join('.'.join(side) for side in pair) if pair else ''


def deficit(pair):
    tally = Counter()
    for part in pair[0]:
        tally.update(formula(part)[1])
    for part in pair[1]:
        tally.subtract(formula(part)[1])
    return tuple(sorted((k, v) for k, v in tally.items() if v))


def delta(x, y):
    return tuple((tuple(sorted((Counter(b)-Counter(a)).elements())),
                  tuple(sorted((Counter(a)-Counter(b)).elements()))) for a, b in zip(x, y))


def apply_edit(x, op):
    result = []
    for side, (add, remove) in zip(x, op):
        available = Counter(side)
        if Counter(remove) - available:
            return None
        completed = tuple(sorted((available - Counter(remove) + Counter(add)).elements()))
        if not completed:
            return None
        result.append(completed)
    return tuple(result)


def predict_edit(x, conditional, overall):
    # Pilot alternative. Only training edits inform either lookup.
    for edit, _ in (conditional.get(deficit(x)) or overall).most_common(50):
        result = apply_edit(x, edit)
        if result and not deficit(result):
            return result
    return None


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_table(n):
    key, sha, total, tr, te = TABLES[n]
    path = RELEASE / ('tables/main/canonical/rbl/' + key + '/data.csv.gz')
    if digest(path.read_bytes()) != sha:
        raise ValueError('Release file mismatch')
    allowed, source_ids = defaultdict(set), defaultdict(list)
    ids = set()
    with gzip.open(path, 'rt') as stream:
        for r in csv.DictReader(stream):
            x, y = equation(r['rxn']), equation(r['ground_truth'])
            if deficit(y) or r['r_id'] in ids:
                raise ValueError('Unexpected reference or source ID')
            ids.add(r['r_id'])
            allowed[x].add(y)
            source_ids[x].append(r['r_id'])
    train, test = [], []
    for x in allowed:
        # This exact rule recovers the original pilot holdout.
        part = hashlib.sha256(('42:'+repr(x)).encode()).digest()[0]
        (test if part < 51 else train).append(x)
    if (len(ids), len(train), len(test)) != (total, tr, te) or set(train) & set(test):
        raise ValueError(f'Split changed: #{n} {len(ids)} {len(train)} {len(test)}')
    return train, test, allowed, source_ids


def run_batch(model, xs):
    raw = [smiles(x) for x in xs]
    out = model.rebalance(raw, output_dict=True)
    # SynRBL may omit an entire failed batch. Isolate that row and retain it as a miss.
    if len(out) != len(raw):
        if len(xs) == 1:
            return [(None, 'no output', '')]
        mid = len(xs)//2
        return run_batch(model, xs[:mid]) + run_batch(model, xs[mid:])
    predictions = []
    for s, r in zip(raw, out, strict=True):
        if r.get('input_reaction') != s:
            raise RuntimeError('SynRBL output reordered')
        raw_output = r.get('reaction', '')
        try:
            prediction = equation(raw_output) if r.get('solved') else None
        except ValueError:
            prediction = None
        predictions.append((prediction, r.get('solved_by') or 'unsolved', raw_output))
    return predictions


def evaluate(n, out):
    print('Reading', n, flush=True)
    train, test, answers, ids = read_table(n)
    print('Train/test', n, len(train), len(test), flush=True)
    conditional, overall = defaultdict(Counter), Counter()
    for x in train:
        for y in sorted(answers[x]):
            edit = delta(x, y)
            conditional[deficit(x)][edit] += 1
            overall[edit] += 1
    control = overall.most_common(1)[0][0]
    model = Balancer(n_jobs=1, cache=False, confidence_threshold=0)
    # Inputs are already canonical and unmapped. Avoid altering bracketed atoms.
    model.remove_aam = False
    out.mkdir(parents=True, exist_ok=True)
    ledger = out/f'{n}.jsonl'
    with ledger.with_suffix('.tmp').open('w') as stream:
        for a in range(0, len(test), 96):
            batch = test[a:a+96]
            predicted = run_batch(model, batch)
            for x, (pred, status, raw) in zip(batch, predicted, strict=True):
                trio = (pred, apply_edit(x, control), predict_edit(x, conditional, overall))
                row = dict(key=digest(smiles(x).encode()), source_ids=ids[x], query=smiles(x),
                           accepted=sorted(map(smiles, answers[x])),
                           predictions=list(map(smiles, trio)), synrbl_status=status, raw=raw)
                stream.write(json.dumps(row, sort_keys=True) + '\n')
            print('Scored', n, a+len(batch), 'of', len(test), flush=True)
    ledger.with_suffix('.tmp').replace(ledger)
    meta = dict(records=TABLES[n][2], train=len(train), test=len(test),
                source_sha256=TABLES[n][1], script_sha256=digest(Path(__file__).read_bytes()),
                train_sha256=digest(json.dumps(sorted(map(smiles, train))).encode()),
                test_sha256=digest(json.dumps(sorted(map(smiles, test))).encode()),
                predictions_sha256=digest(ledger.read_bytes()),
                versions={p:version(p) for p in ('numpy', 'pandas', 'rdkit', 'synrbl',
                                                'fgutils', 'xgboost', 'scikit-learn','synkit')})
    ledger.with_suffix('.json').write_text(json.dumps(meta, indent=2)+'\n')
    formula.cache_clear()


if __name__ == '__main__':
    for table in map(int, sys.argv[2:]):
        evaluate(table, Path(sys.argv[1]))
