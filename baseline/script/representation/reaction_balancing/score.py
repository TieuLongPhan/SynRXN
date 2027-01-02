"""Reconstruct every held-out reference, compare two launches, and export S3 evidence."""
from collections import Counter
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import csv
import json
import sys

import evaluate
import synrbl
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common'))
from paired import paired

METHODS = ('model', 'control', 'alt', 'global_edit')
LABEL = 'Exact completion match'
ALTERNATIVE = 'Most frequent training edit for the same element and charge deficit'


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=60000)
def explicit_formula(s):
    """Independent balance check, expanding hydrogens and tallying total charge."""
    mol = Chem.MolFromSmiles(s)
    require(mol is not None, 'Unparseable saved prediction')
    expanded = Chem.AddHs(mol)
    return Chem.GetFormalCharge(expanded), Counter(a.GetAtomicNum() for a in expanded.GetAtoms())


def conserved(s):
    return bool(s) and len(s.split('>>')) == 2 and explicit_formula(s.split('>>')[0]) == explicit_formula(s.split('>>')[1])


def differs_only_in_hydrogen_halide_form(prediction, reference):
    """Diagnostic only. Compare neutral HX and separated H+ and X- on each side."""
    if not prediction or reference == prediction:
        return False
    for a, b in zip(prediction.split('>>'), reference.split('>>'), strict=True):
        difference = Counter(a.split('.'))
        difference.subtract(b.split('.'))
        for atom in ('F', 'Cl', 'Br', 'I'):
            ions = difference.pop(f'[{atom}-]', 0)
            difference[atom] += ions
            difference['[H+]'] -= ions
        if any(difference.values()):
            return False
    return True


def sha(path):
    return evaluate.digest(path.read_bytes())


def packaged_files():
    package = Path(synrbl.__file__).parent
    return {str(f.relative_to(package)): sha(f) for f in sorted(package.rglob('*'))
            if f.suffix in ('.dump', '.json') and f.is_file()}


def net_change(equation):
    if not equation:
        return None
    left, right = equation.split('>>')
    counts = Counter(right.split('.'))
    counts.subtract(left.split('.'))
    return counts


def compare_outputs(root, n):
    """Keep a separate file of rerun differences. Never merge or choose predictions."""
    dest = root/f'{n}-changes.csv'
    changed = []
    equal_net = 0
    with (root/'first'/f'{n}.jsonl').open() as first, (root/'repeat'/f'{n}.jsonl').open() as repeat, \
            dest.open('w', newline='') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(['key','source_ids','first','repeat','exact_first','exact_repeat',
                    'conserved_first','conserved_repeat','same_net_change'])
        for line1, line2 in zip(first, repeat, strict=True):
            if line1 == line2:
                continue
            a, b = json.loads(line1), json.loads(line2)
            require(a['key']==b['key'] and a['query']==b['query'], 'Reordered inputs')
            require(a['predictions'][1:]==b['predictions'][1:], 'Deterministic training edits changed')
            x, y = a['predictions'][0], b['predictions'][0]
            if x != y:
                same = net_change(x)==net_change(y)
                equal_net += int(same)
                changed.extend(a['source_ids'])
                w.writerow([a['key'], ','.join(a['source_ids']), x, y,
                            int(x in a['accepted']), int(y in b['accepted']),
                            int(conserved(x)), int(conserved(y)), int(same)])
    return dict(changed_source_ids=changed, same_net_change=equal_net, changes_csv_sha256=sha(dest))


def review_run(folder, n, references, train_hash, test_hash):
    meta = json.loads((folder/f'{n}.json').read_text())
    ledger = folder/f'{n}.jsonl'
    require(sha(ledger) == meta['predictions_sha256'], 'Changed run file')
    require(sha(Path(evaluate.__file__)) == meta['script_sha256'], 'Changed fitting code')
    require(all(version(p)==v for p,v in meta['versions'].items()), 'Scoring runtime changed')
    require(meta['source_sha256'] == evaluate.TABLES[n][1], 'Changed input')
    require((train_hash, test_hash) == (meta['train_sha256'], meta['test_sha256']), 'Changed split')
    require(tuple(meta[k] for k in ('records','train','test')) == evaluate.TABLES[n][2:], 'Row counts changed')
    stats = {m:Counter() for m in METHODS}
    statuses = Counter()
    paired_values = {}
    with ledger.open() as stream, (folder/f'{n}-scores.csv').open('w', newline='') as per_query:
        w = csv.writer(per_query, lineterminator='\n')
        w.writerow(['id', 'source_count'] + [m+'_'+metric for m in METHODS
                   for metric in ('exact','conserved','returned')] + ['model_hydrogen_halide_form_only'])
        for line in stream:
            row = json.loads(line)
            uid, query = row['key'], row['query']
            require(uid == evaluate.digest(query.encode()) and uid not in paired_values, 'Bad or repeated query key')
            require((row['accepted'], row['source_ids']) == references[query], 'Released reference set changed')
            statuses[row['synrbl_status']] += 1
            # "Unchanged input" needs no fitting. Use the full query, including all multiplicities.
            synrbl, global_edit, alt = row['predictions']
            variants = (synrbl, query, alt, global_edit)
            canonical = row['accepted']
            if synrbl:
                require(evaluate.smiles(evaluate.equation(row['raw'])) == synrbl, 'Raw prediction differs')
            metrics = []
            for m, prediction in zip(METHODS, variants, strict=True):
                hit = int(prediction in canonical)
                valid = int(conserved(prediction))
                present = int(bool(prediction))
                require(hit <= valid <= present, 'Exact completion fails conservation')
                stats[m].update(exact=hit, conserved=valid, returned=present)
                metrics.extend([hit, valid, present])
            form_only = int(not metrics[0] and metrics[1] and
                            any(differs_only_in_hydrogen_halide_form(synrbl, ref) for ref in canonical))
            stats['model']['hydrogen_halide_form_only'] += form_only
            w.writerow([uid, len(row['source_ids']), *metrics, form_only])
            paired_values[uid] = [100 * m for m in metrics[:9:3]]
    require(len(paired_values) == len(references) == meta['test'], 'Incomplete prediction coverage')
    require(statuses['no output'] == 0, 'Empty SynRBL batch requires investigation')
    for counts in stats.values():
        counts.update({metric+'_pct': 100*counts[metric]/meta['test'] for metric in ('exact','conserved','returned')})
    meta['paired_csv_sha256'] = sha(folder/f'{n}-scores.csv')
    meta['synrbl_statuses'] = dict(statuses)
    return meta, stats, paired_values


def summarize(root, n):
    key = f'{n}-reaction_balancing'
    train, test, answers, ids = evaluate.read_table(n)
    refs = {evaluate.smiles(x): (sorted(map(evaluate.smiles, answers[x])),ids[x]) for x in test}
    tr = evaluate.digest(json.dumps(sorted(map(evaluate.smiles, train))).encode())
    te = evaluate.digest(json.dumps(sorted(refs)).encode())
    train_rows = sum(len(ids[x]) for x in train)
    test_rows = sum(len(ids[x]) for x in test)
    training_deficits = {evaluate.deficit(x) for x in train}
    seen_deficits = sum(evaluate.deficit(x) in training_deficits for x in test)
    repeated = sum(len(inputs)>1 for inputs in ids.values())
    multi_answer = sum(len(valid)>1 for valid in answers.values())
    del answers, ids, train, test
    evaluate.formula.cache_clear()
    main, stats, values = review_run(root/'first', n, refs, tr, te)
    repeat, stats2, other = review_run(root/'repeat', n, refs, tr, te)
    require(values.keys() == other.keys() and main['versions'] == repeat['versions'], 'Mismatch between runs')
    differences = compare_outputs(root, n)
    uid = sorted(values)
    p = paired(key, LABEL, uid, [values[k] for k in uid], 'canonical incomplete equation',
               higher=True, basis='Canonical predictions rescored against all valid references per held-out input')
    filekey = f'{n}.jsonl'
    files = {filekey:main['predictions_sha256'], f'{n}-scores.csv':main['paired_csv_sha256']}
    repeat_files = {filekey:repeat['predictions_sha256'], f'{n}-scores.csv':repeat['paired_csv_sha256']}
    p['evidence'] = files
    original = [stats[m]['exact_pct'] for m in METHODS[:3]]
    rerun = [stats2[m]['exact_pct'] for m in METHODS[:3]]
    require(original == p['scores'], 'Paired score mismatch')
    sign = lambda x: (x > 0) - (x < 0)
    changes = [m for i,m in enumerate(METHODS[1:3],1)
               if sign(original[0]-original[i]) != sign(rerun[0]-rerun[i])]
    replication = dict(id=key,label=LABEL,population='Same test IDs',original=original,repeat=rerun,
                       original_evidence=files,repeat_evidence=repeat_files,
                       primary_file_equal=files[filekey]==repeat_files[filekey],
                       all_files_equal=files==repeat_files,equal_scores=original==rerun,changed_order=changes)
    score = dict(label=LABEL,model=original[0],control=original[1],alt=original[2],
                 other=ALTERNATIVE,count=main['test'],unit='%',paired=p,replication=replication)
    evidence = dict(source_sha256=main['source_sha256'], train_sha256=tr, test_sha256=te,
                    predictions_sha256=files[filekey], repeat_predictions_sha256=repeat_files[filekey],
                    repeat_test_sha256=repeat['test_sha256'], script_sha256=main['script_sha256'],
                    scorer_sha256=sha(Path(__file__)),paired_sha256=sha(Path(paired.__code__.co_filename)),
                    packaged_files_at_scoring_sha256=packaged_files(),
                    train_rows=train_rows, test_rows=test_rows, unique_train=main['train'],unique_test=main['test'],
                    unique_with_alternatives=sum(len(a)>1 for a,_ in refs.values()), exclusions=0,
                    release_repeated_inputs=repeated,release_inputs_with_alternatives=multi_answer,
                    training_deficits=len(training_deficits),test_inputs_with_seen_deficit=seen_deficits,
                    metrics=stats, repeat_metrics=stats2, statuses=main['synrbl_statuses'],
                    repeat_statuses=repeat['synrbl_statuses'],
                    repeat_differences=differences,
                    changed_exact_flags={m:sum(values[k][i]!=other[k][i] for k in uid)
                                         for i,m in enumerate(METHODS[:3])})
    notes = [
        f"All {main['records']:,} rows were checked. The {test_rows:,} held-out rows give "
        f"{main['test']:,} distinct incomplete equations. Any recorded balanced answer counts.",
        "SynRBL uses its packaged rules and model. Only the alternative fits edits on the training split. "
        "The control returns each incomplete equation unchanged. Missing answers count as misses.",
        f"For {seen_deficits:,} of {main['test']:,} test inputs, the same imbalance in element counts "
        "and net charge occurred in training. The alternative can reuse edits for those imbalances.",
        "Element and net charge conservation across all test inputs was "
        + ', '.join(f"{stats[m]['conserved_pct']:.3f}%" for m in METHODS[:3])
        + " for SynRBL, the control and the alternative, respectively.",
        "SynRBL returned a solved equation for "
        f"{stats['model']['returned']:,} of {main['test']:,} inputs. "
        "These selected references do not establish accuracy on arbitrary patent reactions.",
        "SynRBL warned that its bundled confidence estimator was saved with older library versions. "
        "The confidence cutoff was zero. The run does not assess confidence calibration.",
    ]
    if stats['model']['hydrogen_halide_form_only']:
        notes.append(f"{stats['model']['hydrogen_halide_form_only']:,} SynRBL misses differ only in how a "
                     "hydrogen halide is written, for example HCl versus separate H+ and Cl− ions. "
                     "These conserve elements and charge but count as exact-match misses.")
    if n==91:
        notes.append(f"{repeated} MNC equations occur twice. The duplicate answers agree after "
                     "sorting components. The published MNC comparison used a different population "
                     "and canonicalization.")
    if differences['changed_source_ids']:
        ids_changed = differences['changed_source_ids']
        notes.append(f"The repeat changed {len(ids_changed):,} of {test_rows:,} SynRBL completions, "
                     f"including {ids_changed[0]}. The exact match verdict changed for "
                     f"{evidence['changed_exact_flags']['model']:,} of {main['test']:,} test inputs. "
                     "The control and training edit gave identical outputs across launches.")
        if differences['same_net_change']:
            notes.append(f"After cancelling identical molecules on both sides, "
                         f"{differences['same_net_change']:,} of the changes leave the net reaction intact. "
                         "The strict score keeps those molecules.")
    elif not replication['all_files_equal']:
        notes.append("The second launch returned different ledger bytes. Inspect the repeated scores and the saved outputs.")
    explicit_formula.cache_clear()
    return dict(id=key,method='SynRBL 1.0.6',control='Unchanged input',alternative=ALTERNATIVE,better='Higher',
                split='Canonical incomplete equations grouped before a fixed hash holdout of approximately 20% (seed 42).',
                records=main['records'],train=main['train'],test=main['test'],excluded=0,
                notes=notes,scores=[score],evidence=evidence,versions=main['versions'])


if __name__ == '__main__':
    root = Path(sys.argv[1])
    rows = [summarize(root, n) for n in evaluate.TABLES]
    dest = root/'results.json'
    dest.with_suffix('.tmp').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    dest.with_suffix('.tmp').replace(dest)
    for row in rows:
        r = row['scores'][0]['replication']
        print(row['id'], row['test'], r['original'], r['repeat'], r['all_files_equal'])
