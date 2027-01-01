"""Exploratory S4 mapping sensitivity. Python 3.12+ standard library only.

Read both S3 stereo-certified passes, verify the published fingerprints and
rescore every comparison. Never retrain, change S3 or export raw examples.
"""
import argparse
from collections import Counter
from hashlib import sha256
import gzip
import json
import math
from operator import add
from pathlib import Path
import random
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / '.cache/s3-93/mapping9'
OUT = HERE / 'maps.json'
S3 = ROOT / 'dashboard/s3/extension.js'
METHODS = ['RXNMapper', 'Element-order control', 'Neighbor assignment']
NAMES = ('model', 'control', 'alt')
DEFS = {
    'distinct': 'S3 counts each comparable input once. Any recorded answer can match. Invalid predictions count as misses.',
    'valid': 'Count only each method’s valid predictions. Its denominator can differ from its competitors.',
    'common_valid': 'Keep only inputs with a valid prediction from all three methods. Score any recorded answer once.',
    'rows_any': 'Give each input the weight of its comparable source rows, still accepting any recorded answer.',
    'rows': 'Score each comparable source row against its own answer. Invalid predictions count as misses.',
    'valid_rows': 'Score each source row against its own answer, conditional on each method returning a valid mapping.'
}
DRAWS = 2000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def percentages(numerators, denominators):
    return [100 * a / b for a, b in zip(numerators, denominators, strict=True)]


def s3_mapping():
    text = S3.read_text()
    marker = 'window.S3Extra = '
    require(text.startswith(marker), 'Unexpected S3 file format')
    published = json.loads(text[len(marker):].rstrip(';\n'))
    rows = [r for r in published['added'] if r['batch'] == 'mapping9']
    require(len(rows) == 9 and {int(r['number']) for r in rows} == {1,2,3,4,5,68,69,70,71}, 'Wrong scope')
    return sorted(rows, key=lambda r: int(r['number']))


def lines(path):
    n = 0
    for filename in sorted(path.glob('*.jsonl.gz')):
        require(int(filename.name.split('.')[0]) == n, 'Gap or duplicate in mapping batches')
        with gzip.open(filename, 'rb') as stream:
            for line in stream:
                n += 1
                yield line
    require(int((path/'done').read_text()) == n, 'Incomplete pass')


def put(digest, data):
    digest.update(json.dumps(data, separators=(',', ':')).encode()+b'\n')


class Components:
    """Union all FlowER parent IDs sharing the same query before resampling."""
    def __init__(self):
        self.parents = {}

    def root(self, key):
        p = self.parents
        while p.setdefault(key, key) != key:
            p[key] = p[p[key]]
            key = p[key]
        return key

    def join(self, rows):
        parents = [oid.split(':',1)[0] for _,oid,_ in rows]
        key = self.root(parents[0])
        for parent in parents[1:]:
            self.parents[self.root(parent)] = key
        return key


def sufficient(valid, answers):
    """One denominator per input and one per row. Keep all alternative labels."""
    n = len(answers)
    hit = list(map(max, zip(*answers)))
    individual = list(map(sum, zip(*answers)))
    common = int(all(valid))
    return [1,n,common] + valid + hit + [h*common for h in hit] + [h*n for h in hit] + individual + [v*n for v in valid]


def scenarios(t):
    # Hits on the valid-only subsets are unchanged because invalid maps
    # cannot match any reference. A shared-valid subset can change hits.
    return {
        'distinct': (t[6:9], [t[0]]*3),
        'valid': (t[6:9], t[3:6]),
        'common_valid': (t[9:12], [t[2]]*3),
        'rows_any': (t[12:15], [t[1]]*3),
        'rows': (t[15:18], [t[1]]*3),
        'valid_rows': (t[15:18], t[18:21])
    }


def rank(scores):
    return [METHODS[i] for i in sorted(range(3), key=lambda i: -scores[i])]


def signs(scores):
    return [int(x > y)-int(x < y) for i,x in enumerate(scores) for y in scores[i+1:]]


def interval(values):
    values.sort()
    def quantile(p):
        x = p * (len(values)-1)
        lo = int(x)
        return values[lo]+(x-lo)*(values[lo+1]-values[lo])
    return [quantile(.025), quantile(.975)]


def analyze(key, counts):
    """Resample independent groups by exact multinomial category counts.

    Groups with identical integer statistics are interchangeable. Sequential
    conditional binomial draws give the same distribution as drawing one
    group at a time with replacement. The same draws serve all methods.
    """
    groups = sum(counts.values())
    require(groups >= 10, 'Not enough resampling groups')
    categories = sorted(counts.items(), key=lambda item: (item[1], item[0]))
    def combine(multiplicities):
        t = [0]*21
        for (values,_), n in zip(categories, multiplicities, strict=True):
            if n:
                for j,x in enumerate(values):
                    t[j] += n*x
        return scenarios(t)
    exact = combine([n for _,n in categories])
    first = percentages(*exact['distinct'])
    result = {}
    values = {}
    for name,(hits,denominators) in exact.items():
        scores = percentages(hits,denominators)
        result[name] = dict(scores=scores, hits=hits, denominators=denominators,
                            delta=[a-b for a,b in zip(scores,first)],
                            order=rank(scores), rank_changed=signs(first)!=signs(scores),
                            margin=[scores[0]-x for x in scores[1:]])
        values[name] = [[] for _ in range(5)]
    rng = random.Random(int.from_bytes(sha256(('S4/maps/v1/'+key).encode()).digest()[:8], 'big'))
    fractions = []
    remaining = groups
    for _,n in categories[:-1]:
        fractions.append(n/remaining)
        remaining -= n
    for _ in range(DRAWS):
        left = groups
        multiplicities = []
        for p in fractions:
            count = rng.binomialvariate(left,p)
            left -= count
            multiplicities.append(count)
        multiplicities.append(left)
        trial = combine(multiplicities)
        base = percentages(*trial['distinct'])
        for name,stats in trial.items():
            scores = percentages(*stats)
            for j,x in enumerate(scores):
                values[name][j].append(x-base[j])
            for j,x in enumerate(scores[1:]):
                values[name][j+3].append(scores[0]-x)
    for name,estimates in values.items():
        result[name].update(delta_ci=list(map(interval,estimates[:3])),
                            margin_ci=list(map(interval,estimates[3:])))
    return result


def replay(entry, cache):
    n = int(entry['number'])
    key = entry['id']
    published, = entry['scores']
    details, = entry['details']
    evidence = details['evidence']
    rep = published['replication']
    require(evidence['stereo_verified'] and rep['all_files_equal'], 'Missing certified repeat for '+key)
    require(evidence['original'] == rep['original_evidence'] and evidence['repeat'] == rep['repeat_evidence'],
            'Detached S3 hashes for '+key)
    cert = json.loads((cache/'certified'/f'{n}.json').read_text())
    require(cert == evidence['stereo_audit'], 'Wrong stereo certificate for '+key)
    roots = [cache/'certified'/k/str(n) for k in ('1','2')]
    digests = [sha256(),sha256()]
    query = sha256()
    test = sha256()
    methods = [sha256() for _ in NAMES]
    unique = set()
    excluded = Counter()
    records = multiple = 0
    valid_inputs = [0]*3
    valid_rows = [0]*3
    conflicting = [0]*3
    groups = Components()
    paths = n in (4,5)
    grouped = []
    for left,right in zip(lines(roots[0]),lines(roots[1]),strict=True):
        digests[0].update(left)
        digests[1].update(right)
        require(left == right, 'Original and repeat differ for '+key)
        # Matching bytes prove that the repeat gives the identical
        # three decisions for every source row, before aggregating.
        q,vectors,valid,rows = json.loads(left)
        require(q not in unique and len(vectors)==len(valid)==3 and rows, 'Malformed input ledger')
        unique.add(q)
        put(query,q)
        for j,v in enumerate(vectors):
            put(methods[j],[q,v])
            require(valid[j] in (0,1), 'Invalid mapping indicator')
            valid_inputs[j] += valid[j]
            valid_rows[j] += valid[j]*len(rows)
        answers = []
        for rid,oid,decision in rows:
            records += 1
            if isinstance(decision,str):
                excluded[decision] += 1
                continue
            require(len(decision)==3 and all(h in (0,1) and h<=v for h,v in zip(decision,valid)),
                    'Invalid predictions must count as misses')
            answers.append(decision)
        if not answers:
            continue
        put(test,q)
        multiple += int(len(answers)>1)
        for j,vals in enumerate(zip(*answers)):
            conflicting[j] += int(min(vals)!=max(vals))
        grouped.append((groups.join(rows) if paths else q, sufficient(valid,answers)))
    fingerprints = dict(test_ids=test.hexdigest(),query_ids=query.hexdigest(),
                        **{m:h.hexdigest() for m,h in zip(NAMES,methods)})
    for k,run in enumerate(('original','repeat')):
        require({**fingerprints,'ledger':digests[k].hexdigest()} == evidence[run], 'S3 digest mismatch for '+key)
        require(digests[k].hexdigest()==cert['checked_ledger_sha256'][k], 'Different certificate ledger')
    require(records == details['records'] and len(unique)==evidence['distinct_inputs']
            and dict(excluded)==evidence['excluded_rows'] and len(grouped)==details['test'], 'S3 coverage mismatch')
    if paths:
        compact = {}
        for group,v in grouped:
            g = groups.root(group)
            compact[g] = list(map(add,compact[g],v)) if g in compact else v
        counts = Counter(tuple(v) for v in compact.values())
    else:
        counts = Counter(tuple(v) for _,v in grouped)
    require(sum(counts.values())==published['paired']['groups'], 'Wrong resampling groups')
    results = analyze(key,counts)
    primary = results['distinct']
    for j,m in enumerate(NAMES):
        d = evidence['diagnostics'][0][m]
        require(primary['hits'][j]==d['matched'] and results['valid']['denominators'][j]==d['valid_comparable']
                and valid_inputs[j]==d['valid_inputs'] and valid_rows[j]==d['valid_rows'], 'Diagnostics differ')
        require(math.isclose(primary['scores'][j],published[m],abs_tol=1e-10)
                and math.isclose(primary['scores'][j],rep['repeat'][j],abs_tol=1e-10), 'S3 score differs')
    comparable = records-sum(excluded.values())
    require(comparable==results['rows']['denominators'][0] and comparable-len(grouped)==evidence['duplicates'],
            'Wrong duplicate weights')
    return dict(id=key, number=n, dataset=entry['dataset'], stage=entry['stage'],
                records=records, inputs=len(unique), test=len(grouped), comparable_rows=comparable,
                excluded=sum(excluded.values()), exclusions=dict(excluded),duplicate_rows=comparable-len(grouped),
                multi_reference_inputs=multiple, conflicting_inputs=conflicting,
                groups=sum(counts.values()), grouping=published['paired']['grouping'],
                valid_inputs=valid_inputs, valid_rows=valid_rows,
                coverage=percentages(valid_inputs,[len(unique)]*3),
                row_coverage=percentages(valid_rows,[records]*3),
                test_coverage=percentages(results['valid']['denominators'],[len(grouped)]*3),
                scenarios=results, rank_changed=any(r['rank_changed'] for r in results.values()),
                hashes=dict(original=digests[0].hexdigest(),repeat=digests[1].hexdigest(),**fingerprints),
                limits=LIMITS.get(n,[]))


LIMITS = {
    1: ['BRENDA reference maps are computational SynKit answers.'],
    2: ['EHreact supplies RDT-derived mappings with author curation.'],
    3: ['EnzymeMap includes inferred reactions and generated maps. Some inputs overlap other tables.'],
    4: ['The release omits unchanged hydrogen species on 933 rows. This is a diagnostic.'],
    5: ['The release omits unchanged hydrogen species on 5,793 rows. Category-only records share one group per category. This is a diagnostic.'],
    68:['Proton-only differences do not change heavy-atom comparability. One sulfur mismatch remains.'],
    69:['Only product origins are required. Published review disputed some Golden labels.'],
    70:['Repeated labels define equivalence classes. THRS has incomplete references.'],
    71:['Only product origins are required. Historical mapper correctness flags influenced reference selection.']
}


def summary(rows):
    fields = ('records','inputs','test','comparable_rows','excluded','duplicate_rows','multi_reference_inputs')
    totals = {k:sum(r[k] for r in rows) for k in fields}
    totals.update(tables=len(rows), stages=dict(Counter(r['stage'] for r in rows)),
                  changed_tables=sum(r['rank_changed'] for r in rows))
    for field in ('valid_inputs','valid_rows','conflicting_inputs'):
        totals[field] = list(map(sum,zip(*(r[field] for r in rows))))
    totals['scenarios'] = {}
    for name in DEFS:
        values = [r['scenarios'][name] for r in rows]
        totals['scenarios'][name] = dict(
            hits=list(map(sum,zip(*(v['hits'] for v in values)))),
            denominators=list(map(sum,zip(*(v['denominators'] for v in values)))),
            rank_changes=sum(v['rank_changed'] for v in values),
            rxnmapper_first=sum(v['scores'][0]>max(v['scores'][1:]) for v in values),
            max_abs_delta=[max(abs(v['delta'][i]) for v in values) for i in range(3)])
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=CACHE)
    parser.add_argument('--write',action='store_true')
    opts = parser.parse_args()
    require(shutil.disk_usage(HERE).free >= 10*1024**3, 'Below 10 GiB free')
    results = []
    for entry in s3_mapping():
        item = replay(entry,opts.cache)
        results.append(item)
        print(item['number'],item['test'],item['rank_changed'],flush=True)
    data = dict(question='Does the treatment of failed predictions or repeated answers change the mapper ranking?',
                methods=METHODS,definitions=DEFS,totals=summary(results),rows=results,
                study='Exploratory follow-up on fixed S3 predictions. The outcome is agreement with released heavy-atom correspondence labels. It does not establish chemical truth.',
                uncertainty='Pointwise 95% percentile intervals use 2,000 paired bootstrap samples per table. Resample distinct inputs or the original linked FlowER parent groups. Methods, scoring rules and alternative answers stay together. The intervals exclude training variation and unknown dependence across studies.',
                draws=DRAWS,units='Scores and coverage are percentages. Changes and margins are percentage points. Margins compare RXNMapper with the control and assignment in that order.',
                verification='Both stereo-corrected ledgers were read completely and compared byte for byte. Input, test, prediction and ledger hashes and the S3 scores were checked for both runs.',
                code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if opts.write:
        temp = OUT.with_suffix('.tmp')
        temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        temp.replace(OUT)
    else:
        require(json.loads(OUT.read_text())==data, 'Snapshot differs from the certified replay')
    print('Written' if opts.write else 'Verified',OUT.name)


if __name__ == '__main__':
    main()
