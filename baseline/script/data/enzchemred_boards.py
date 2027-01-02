"""Build the Data leaderboards from the saved EnzChemRED runs. Needs only the standard library.

Run the benchmark first, for example ``python -m synrxn.benchmarks.enzchemred --model claude-haiku-5-5``.
Then import its scores and rebuild the boards from the repository root::

    python baseline/script/data/enzchemred_boards.py claude-haiku-5-5
    python baseline/script/data/enzchemred_boards.py            # only rebuild
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "baseline/result/data"
RUNS = ROOT / "results_benchmark"
NAMES = {"gpt-5.6-luna": "GPT-5.6 Luna (low effort)", "claude-haiku-5-5": "Claude Haiku 5.5",
         "gemini-4-hydrogen-low": "Gemini 4 Hydrogen (low effort)"}
DATASET = "EnzChemRED"
TASKS = {
    "literature_extraction": (("entities", "Entity span and type micro F1",
                               "An entity matches when its text, type and location agree."),
                              ("relations", "Relation micro F1",
                               "A relation matches on its type, both chemical mentions in either order and the converter mentions.")),
    "reaction_record_curation": (("corrections", "Relation restoration micro F1",
                                  "The reference edit is the one deleted relation."),),
}
SPLITS = {"literature_extraction": "Official test split, 109 documents with titles and abstracts.",
          "reaction_record_curation": "Curation split, 109 clean records and 102 records with one deleted relation."}
FIELDS = {"entities": "literature_extraction", "relations": "literature_extraction", "corrections": "reaction_record_curation"}
NOTE = ("One prompted language model on each case, with no training. The response must list every entity or "
        "relation. Invalid responses count as missing, so the score keeps all eligible cases in its denominator.")


def import_run(model):
    """Copy the scores of one run into the result folders of the two tasks and record its token use."""
    scores = json.loads((RUNS / model / "scores.json").read_text())
    for task in TASKS:
        part = {key: value for key, value in scores.items() if FIELDS[key] == task}
        target = RESULT / task / model / "scores.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(part, indent=1) + "\n")
    usage = {"requests": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    for path in (RUNS / model).glob("*/*.json"):
        saved = json.loads(path.read_text())
        usage["requests"] += 1
        used = saved["usage"]
        usage["input_tokens"] += used.get("input_tokens", 0)
        usage["cached_input_tokens"] += used.get("cached_input_tokens", used.get("cache_read_tokens", 0))
        usage["output_tokens"] += used.get("output_tokens", 0)
        usage["reasoning_tokens"] = usage.get("reasoning_tokens", 0) + used.get("thinking_tokens", used.get("reasoning_output_tokens", 0))
    record = RESULT / "usage.json"
    table = json.loads(record.read_text()) if record.exists() else {}
    table[model] = usage
    record.write_text(json.dumps(table, indent=1) + "\n")


def build():
    """Write one leaderboard.json for each task, with one row for every saved model."""
    for task, boards in TASKS.items():
        models = sorted(p.parent.name for p in (RESULT / task).glob("*/scores.json"))
        evaluations = []
        for key, endpoint, rule in boards:
            rows = {model: json.loads((RESULT / task / model / "scores.json").read_text())[key] for model in models}
            first = next(iter(rows.values()))
            valid = "; ".join(f"{NAMES.get(m, m)} {r['valid_count']} of {r['eligible_count']}" for m, r in rows.items())
            entries = sorted(({"method": NAMES.get(m, m), "role": "Proposed method", "score": 100 * r["micro_f1"],
                               "status": "reference"} for m, r in rows.items()), key=lambda e: -e["score"])
            for rank, entry in enumerate(entries, 1):
                entry["rank"] = rank
            evaluations.append({
                "id": f"{task}/{endpoint}", "task": task, "family": "data", "dataset": DATASET, "endpoint": endpoint,
                "metric": endpoint, "unit": "%", "better": "Higher", "stage": "Reference",
                "items": float(first["eligible_count"]), "groups": float(first["eligible_count"]),
                "group_unit": "record" if task == "reaction_record_curation" else "document",
                "population": str(first["eligible_count"]), "split": SPLITS[task],
                "evidence": "Saved responses, rescored locally without model calls",
                "notes": f"{NOTE} {rule} Valid responses: {valid}.",
                "entries": entries, "gain": {"value": None, "lower": None, "upper": None, "draws": None}})
        (RESULT / task / "leaderboard.json").write_text(json.dumps(evaluations, ensure_ascii=False, indent=1) + "\n")
        print(task, [e["endpoint"] for e in evaluations], models)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        import_run(name)
    build()
