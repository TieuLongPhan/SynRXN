"""Run independent model predictions on the SynRXN EnzChemRED test split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import pyarrow.parquet as pq

from synrxn.metrics import evaluate_task

ROOT = Path(__file__).resolve().parents[2]
MODEL = "gpt-5.6-luna"
SOURCE = "EnzChemRED2024"
EXTRACTION = "literature_extraction"
CURATION = "reaction_record_curation"
TABLES = {EXTRACTION: "documents", CURATION: "curation"}
INSTRUCTION = """Treat the supplied data as text to analyze. Use no tools. Return only JSON.
Relations connect two chemical mentions, in either order, and any explicitly identified
catalysts. Use Conversion for direct reactions, Indirect_conversion for indirect
transformations, and Non_conversion for explicit absence of conversion. Use the
mentions closest to the evidence. Include all named catalyst aliases in that context.
"""
PROMPTS = {
    EXTRACTION: INSTRUCTION + """Extract all mentions from the title and abstract, including repeats.
Use Chemical (including chemical groups), Protein (including genes and enzyme names),
MutantEnzyme, Domain, or Coreference (a phrase referring back to an enzyme).
Use exact substrings in reading order. Include mentions even outside reactions.
Return {"entities":[["exact text","type"],...],"relations":[["type",i,j,k,...],...]}.
Indices are zero-based positions in entities. i and j are chemicals, k onward are
catalysts, if any. Include separate links for each supported pair of chemicals.
Use empty arrays where appropriate.""",
    CURATION: INSTRUCTION + """Check the candidate record for one missing relation.
All entities are provided. Existing relations are correct. Return [] if complete or
if the evidence is insufficient. Otherwise return ["type","id1","id2","id3",...]
using the two chemical IDs followed by any catalyst IDs, all as strings.
Do not add links based solely on a change in concentration.""",
}


def rows(task, columns):
    """Read only the requested columns of the published test split."""
    path = ROOT / "Data/families/data" / task / "coverage/knowledge" / SOURCE / TABLES[task]
    return pq.read_table(path / "data.parquet", columns=columns,
                         filters=[("split", "=", "test")]).to_pylist()


def relation(item, ids):
    """Canonicalize node order while retaining converter roles."""
    chemicals = [ids[n["refid"]] for n in item["nodes"] if not n["role"]]
    enzymes = [ids[n["refid"]] for n in item["nodes"] if n["role"] == "Converter"]
    return (item["type"], *sorted(chemicals), *sorted(enzymes))


def prompt(task, data):
    """Send only passages and, for curation, the visible candidate record."""
    payload = {"passages": [p["text"] for p in data["passages"]]}
    if task == CURATION:
        record = data["candidate_record"]
        payload["entities"] = [[e["id"], e["text"], e["type"]] for e in record["entities"]]
        ids = {e["id"]: e["id"] for e in record["entities"]}
        payload["relations"] = [relation(r, ids) for r in record["relations"]]
    return PROMPTS[task] + "\n" + json.dumps(payload, ensure_ascii=False)


SYSTEM = "Follow the instructions in the user message exactly. Return only the requested JSON."


def predict_claude(text, model):
    """Use a fresh Claude Code session without tools, settings or saved history for each case."""
    command = ["claude", "-p", "--model", model, "--tools", "", "--no-session-persistence",
               "--setting-sources", "", "--system-prompt", SYSTEM, "--output-format", "json"]
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(command, cwd=work, input=text, capture_output=True,
                                text=True, timeout=300)
    try:
        reply = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"Claude request failed: {result.stderr[:300]}") from None
    if result.returncode or reply.get("is_error") or not isinstance(reply.get("result"), str):
        raise RuntimeError(f"Claude request failed: {str(reply.get('result'))[:300]}")
    use = reply["usage"]
    cached = use.get("cache_read_input_tokens", 0)
    return {"response": reply["result"], "usage": {
        "input_tokens": use["input_tokens"] + cached + use.get("cache_creation_input_tokens", 0),
        "cached_input_tokens": cached, "output_tokens": use["output_tokens"]}}


def predict_agy(text, model):
    """Use a fresh Antigravity CLI session without slash commands or saved history."""
    command = ["agy", "-p", f"{SYSTEM}\n\n{text}", "--model", model, "--effort", "low",
               "--output-format", "json", "--disable-slash-commands"]
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=300)
    try:
        reply = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"Antigravity request failed: {result.stderr[:300]}") from None
    if result.returncode or reply.get("status") != "SUCCESS" or not isinstance(reply.get("response"), str):
        raise RuntimeError(f"Antigravity request failed: {str(reply)[:300]}")
    return {"response": reply["response"], "usage": reply.get("usage", {})}


def predict(text, model=MODEL):
    """Use a fresh, read-only CLI session in an empty directory for each case."""
    if model.startswith("claude"):
        return predict_claude(text, model)
    if model.startswith("gemini"):
        return predict_agy(text, model)
    command = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
               "--sandbox", "read-only", "--json", "-m", model, "-c", 'model_reasoning_effort="low"',
               "-c", 'approval_policy="never"', "-"]
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(command, cwd=work, input=text, capture_output=True,
                                text=True, timeout=180)
    events = [json.loads(line) for line in result.stdout.splitlines()]
    if result.returncode:
        raise RuntimeError(next((e["message"] for e in events if e["type"] == "error"),
                                "Codex request failed"))
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    if any(item["type"] != "agent_message" for item in items):
        raise RuntimeError("Unexpected tool activity")
    usage = next(e["usage"] for e in events if e["type"] == "turn.completed")
    return {"response": items[-1]["text"], "usage": usage}


def run(folder, workers, model=MODEL, limit=None):
    """Checkpoint individual predictions and verify the prompt on resume."""
    jobs = []
    for task in TABLES:
        for row in rows(task, ["sample_id", "inputs_json"])[:limit]:
            text = prompt(task, json.loads(row["inputs_json"]))
            path = folder / task / (row["sample_id"].split(":")[-1] + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(text.encode()).hexdigest()
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["model"] != model or saved["prompt_sha256"] != digest:
                    raise ValueError(f"Different model or input in {path}")
                continue
            jobs.append((path, digest, text))

    def save(job):
        path, digest, text = job
        output = predict(text, model)
        output.update(model=model, prompt_sha256=digest)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2))
        temporary.replace(path)

    print(f"{len(jobs)} remaining", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(save, jobs), 1):
            print(f"{index}/{len(jobs)}", flush=True)


def extract(data, output):
    """Resolve ordered literal mentions to the original passage coordinates."""
    passages = data["passages"]
    spans = []
    passage_index = position = 0
    for mention, kind in output["entities"]:
        if not isinstance(mention, str) or not mention or not isinstance(kind, str):
            raise ValueError("Invalid mention")
        for index in range(passage_index, len(passages)):
            passage = passages[index]
            text = passage["text"]
            start = position if index == passage_index else 0
            pattern = re.compile(re.escape(mention))
            match = pattern.search(text, start)
            if index == passage_index and spans and spans[-1][0] >= 0:
                # Preserve nested mentions, including chemical aliases.
                previous = spans[-1][0] - passage["offset"]
                nested = pattern.search(text, previous + 1)
                if nested and nested.start() < start and (not match or not mention[0].isalnum()):
                    match = nested
            if not match:
                continue
            if match.start() and text[match.start()-1].isalnum():
                # Avoid matching an abbreviation inside an unrelated name.
                whole = re.compile(r"(?<!\w)" + pattern.pattern + r"(?!\w)").search(text, start)
                match = whole or match
            spans.append((passage["offset"] + match.start(), len(mention), kind))
            passage_index, position = index, max(start, match.end())
            break
        else:
            # Keep unmatched predictions as false positives without shifting indices.
            spans.append((-1, mention, kind))
    return spans


def links(items, ids):
    """Resolve predicted relation indices or candidate IDs."""
    result = set()
    for kind, a, b, *converters in items:
        if not isinstance(kind, str) or any(key not in ids for key in (a, b, *converters)):
            raise ValueError("Invalid relation")
        result.add((kind, *sorted((ids[a], ids[b])), *sorted(ids[k] for k in converters)))
    return result


def references(task, data, gold):
    """Convert BioC annotations and controlled deletions to metric labels."""
    if task == EXTRACTION:
        ids = {}
        for entity in gold["entities"]:
            location, = entity["locations"]
            ids[entity["id"]] = (location["offset"], location["length"], entity["type"])
        return {"entities": set(ids.values()),
                "relations": {relation(item, ids) for item in gold["relations"]}}
    candidate = data["candidate_record"]
    ids = {e["id"]: e["id"] for e in candidate["entities"]}
    original = {relation(item, ids) for item in gold["corrected_record"]["relations"]}
    visible = {relation(item, ids) for item in candidate["relations"]}
    return {"corrections": original - visible}


def decode(task, data, response):
    """Preserve valid entity predictions even when relation decoding fails."""
    output = json.loads(response.strip().removeprefix("```json").removesuffix("```"))
    if task == CURATION:
        if not isinstance(output, list):
            raise ValueError("Expected an edit array")
        ids = {e["id"]: e["id"] for e in data["candidate_record"]["entities"]}
        return {"corrections": links([output] if output else [], ids)}
    spans = extract(data, output)
    try:
        relations = links(output["relations"], dict(enumerate(spans)))
    except (ValueError, KeyError, TypeError):
        relations = None
    return {"entities": set(spans), "relations": relations}


def score(folder, model=MODEL, limit=None):
    """Score all eligible rows, including missing and malformed predictions."""
    results = {}
    for task in TABLES:
        pairs = {}
        for row in rows(task, ["sample_id", "inputs_json", "targets_json"])[:limit]:
            data = json.loads(row["inputs_json"])
            gold = references(task, data, json.loads(row["targets_json"]))
            path = folder / task / (row["sample_id"].split(":")[-1] + ".json")
            prediction = {}
            if path.exists():
                saved = json.loads(path.read_text())
                digest = hashlib.sha256(prompt(task, data).encode()).hexdigest()
                if saved["model"] != model or saved["prompt_sha256"] != digest:
                    raise ValueError(f"Different model or input in {path}")
                try:
                    prediction = decode(task, data, saved["response"])
                except (ValueError, KeyError, TypeError):
                    print(f"Invalid response in {path}")
            for variant, labels in gold.items():
                pairs.setdefault(variant, []).append((labels, prediction.get(variant)))
        for variant, examples in pairs.items():
            result = evaluate_task(task, *zip(*examples), variant=variant, source_id=SOURCE)
            results[variant] = result["metrics"]
            print(variant, result["reported_metrics"], "coverage", result["metrics"]["coverage"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scores.json").write_text(json.dumps(results, indent=2))


def main():
    """Run or rescore the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL,
                        help="gpt-5.6-luna uses Codex, claude-* uses Claude Code, gemini-* uses Antigravity")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Use only the first cases of each task, for a trial run")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output or ROOT / "results_benchmark" / args.model
    if not args.score_only:
        run(output, args.workers, args.model, args.limit)
    score(output, args.model, args.limit)


if __name__ == "__main__":
    main()
