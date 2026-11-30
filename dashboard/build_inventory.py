"""Build the review inventory from versioned repository metadata, without claiming review."""
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(__file__).parent / 'dist'

def read(path):
    return json.loads((ROOT / path).read_text())

release = read('Data/releases/1.5.0/tables.json')
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
v1_commit = subprocess.check_output(['git', 'rev-parse', 'v1.0.0'], cwd=ROOT, text=True).strip()
v1 = json.loads(subprocess.check_output(['git', 'show', 'v1.0.0:manifest.json'], cwd=ROOT, text=True))
v1_keys = {re.sub(r'\.(csv(\.gz)?|parquet|jsonl)$', '', x['key']) for x in v1['dataset']['files']}
families = [read(p.relative_to(ROOT))['family'] for p in sorted((ROOT / 'Data/families').glob('*/family.json'))]
tasks = {d['task']['id']: d['task'] for p in (ROOT / 'Data/families').glob('*/*/task.json') for d in [read(p.relative_to(ROOT))]}
metadata = {}
for p in sorted((ROOT / 'Data/families').glob('**/table.json')):
    d = read(p.relative_to(ROOT))
    metadata.setdefault((d['namespace'], d['key']), []).append((p.relative_to(ROOT).as_posix(), d))
bib = (ROOT / 'doc/refs.bib').read_text()
references = {}
for entry in re.split(r'(?m)^@', bib)[1:]:
    key = entry.split('{', 1)[1].split(',', 1)[0]
    doi = re.search(r'\bdoi\s*=\s*\{([^}]+)\}', entry, re.I)
    url = re.search(r'\burl\s*=\s*\{([^}]+)\}', entry, re.I)
    if doi or url:
        references[key] = 'https://doi.org/' + doi[1] if doi else url[1]
base = f'https://github.com/TieuLongPhan/SynRXN/blob/{commit}/'
result = []
companions = []
for item in release['tables']:
    bindings = metadata[(item['namespace'], item['key'])]
    path, d = bindings[0]
    if d['role'] != 'primary':
        companions.append({'key': item['key'], 'namespace': item['namespace'], 'title': d['title']})
        continue
    source = d.get('source', {})
    citations = source.get('citations', [])
    urls = list(dict.fromkeys(source.get('source_urls', []) + [references[c] for c in citations if c in references]))
    ts = []
    for task_id in item['task_ids']:
        t = tasks[task_id]
        bound = next((b for _, b in bindings if b['task_id'] == task_id), d)
        ts.append({'id': task_id, 'title': t['title'], 'family': t['family_id'], 'question': t.get('question', ''), 'metrics': t.get('metrics', []), 'qualification': t.get('qualification', ''), 'bindingQualification': bound.get('registry_binding', {}).get('qualification', ''), 'readiness': t.get('readiness', ''), 'metadataUrl': base + path.rsplit('/', 1)[0] + '/table.json'})
    result.append({'id': item['namespace'] + ':' + item['key'], 'key': item['key'], 'namespace': item['namespace'], 'title': d['title'], 'rows': item['rows'], 'unit': d.get('counting_unit', 'source-table row'), 'format': item['format'], 'license': item['license_expression'], 'sha256': item['source_file']['sha256'], 'path': d.get('stored_path', source.get('path')), 'metadataUrl': base + path, 'dataUrl': base + 'Data/releases/1.5.0/' + item['files'][0]['path'], 'citations': citations, 'sourceUrls': urls, 'tasks': ts, 'v1Candidate': 'matched' if item['namespace'] == 'canonical' and item['key'] in v1_keys else 'unmatched'})
result.sort(key=lambda x: (x['v1Candidate'] == 'matched', x['namespace'], x['key']))
assert len(result) == 95
assert len(families) == 12
payload = {'schema': 'synrxn-review-inventory-v1', 'release': release['version'], 'commit': commit, 'v1Commit': v1_commit, 'v1ManifestVersion': v1['dataset']['version'], 'provenance': 'Repository metadata only. No source records have been manually verified by this build.', 'tables': result, 'families': families, 'companions': companions}
OUT.mkdir(exist_ok=True)
(OUT / 'inventory.js').write_text('window.INVENTORY = ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';\n')
print(f"Built {len(result)} tables, {sum(len(t['tasks']) for t in result)} table-task pairs, {len(families)} families; {sum(t['v1Candidate']=='unmatched' for t in result)} unmatched v1 keys.")
