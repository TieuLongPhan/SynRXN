"""Rank EnzChemRED source documents for held-out chemical-pair queries."""

import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from synrxn.metrics import evaluate_task  # noqa: E402
from synrxn.access.leaderboard import rank as rank_entries  # noqa: E402

DATA = ROOT / "Data/releases/1.5.0/tables/main/coverage/knowledge/EnzChemRED2024"
RESULT = ROOT / "baseline/result/representation/reaction_retrieval"
TASK = "reaction_retrieval"


def rank(documents, queries, ids, analyzer, lengths):
    """Fit on gallery text only and use cosine similarity with stable ID ties."""
    vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=lengths, sublinear_tf=True)
    gallery = vectorizer.fit_transform(documents)
    similarity = (vectorizer.transform(queries) @ gallery.T).toarray()
    return ids[np.argsort(-similarity, axis=1, kind="stable")[:, :5]].tolist()


def main():
    """Score observed positives and export the rankings and explorer entries."""
    gallery = pq.read_table(DATA / "documents/data.parquet",
                            columns=["source_record_id", "inputs_json"]).to_pylist()
    gallery.sort(key=lambda row: row["source_record_id"])
    ids = np.array([row["source_record_id"] for row in gallery])
    documents = ["\n".join(p["text"] for p in json.loads(row["inputs_json"])["passages"])
                 for row in gallery]
    test = pq.read_table(DATA / "retrieval/data.parquet", filters=[("split", "=", "test")],
                         columns=["sample_id", "inputs_json", "targets_json"]).to_pylist()
    queries = [" ".join(json.loads(row["inputs_json"])["chemical_names"]) for row in test]
    rng = np.random.default_rng(42)
    predictions = {
        "Character TF-IDF": rank(documents, queries, ids, "char", (3, 5)),
        "Word TF-IDF": rank(documents, queries, ids, "word", (1, 2)),
        "Random ranking": [rng.choice(ids, 5, replace=False).tolist() for _ in queries],
    }
    truth = [{doc: 1 for doc in json.loads(row["targets_json"])["relevant_document_ids"]}
             for row in test]
    if len(set(ids)) != len(ids) or not set(ids).issuperset(set().union(*truth)):
        raise ValueError("Invalid gallery or missing reference documents")
    scores = {name: evaluate_task(TASK, truth, ranking, variant="observed_positive_ranking",
                                  source_id="EnzChemRED2024")["metrics"]
              for name, ranking in predictions.items()}
    boards = []
    for metric, label in [("recall", "Recall@5"), ("reciprocal_rank", "MRR@5")]:
        entries = []
        roles = ["Proposed method", "Alternative method", "Control"]
        for name, role in zip(scores, roles):
            entries.append({"method": name, "role": role, "status": "reference",
                            "score": 100 * scores[name]["top_k"][5][metric]})
        boards.append({
            "id": TASK + "/EnzChemRED " + label, "task": TASK, "family": "representation",
            "dataset": "EnzChemRED precedent queries", "endpoint": label, "metric": label,
            "unit": "%", "better": "Higher", "stage": "Limited", "items": len(test),
            "groups": len(test), "group_unit": "chemical pair", "population": "Test queries",
            "split": "Published test pairs against the full document gallery.",
            "evidence": "Expert-linked conversion documents",
            "notes": ("Rank titles and abstracts using the supplied chemical names. Character "
                      "TF-IDF uses 3–5 character sequences and word TF-IDF uses unigrams and "
                      "bigrams. Ties use document ID order. Random ranking uses seed 42. "
                      "Documents can overlap across query splits. Unjudged papers have unknown "
                      "relevance. Both scores average over queries and use only known links."),
            "entries": rank_entries(entries, "Higher"),
            "gain": {"value": None, "lower": None, "upper": None, "draws": None},
        })
    RESULT.mkdir(parents=True, exist_ok=True)
    rankings = {
        row["sample_id"]: {name: ranking[index] for name, ranking in predictions.items()}
        for index, row in enumerate(test)
    }
    for name, data in [("leaderboard", boards), ("scores", scores), ("rankings", rankings)]:
        (RESULT / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    for board in boards:
        print(board["metric"], [(e["method"], e["score"]) for e in board["entries"]])


if __name__ == "__main__":
    main()
