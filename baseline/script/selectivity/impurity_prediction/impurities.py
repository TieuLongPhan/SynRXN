"""Grouped out-of-fold baselines for the two SynRXN impurity endpoints."""

from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from synrxn.access.leaderboard import rank  # noqa: E402
from synrxn.metrics import evaluate_task  # noqa: E402

DATA = ROOT / "Data/releases/1.5.0/tables/main/coverage/impurity"
RESULT = ROOT / "baseline/result/selectivity/impurity_prediction"
TASK = "impurity_prediction"


def read(key):
    """Load the released observations in source order."""
    with gzip.open(DATA / key / "data.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def folds(groups):
    """Assign every observation to exactly one held-out group fold."""
    return GroupKFold(n_splits=5).split(np.arange(len(groups)), groups=groups)


def pba():
    """Hold out entire sets of metals on the first catalyst site."""
    rows = read("pba_benzaldehyde_side_product")
    metals = sorted(rows[0]["catalyst_metal_fractions"])
    x = np.array([[r["catalyst_metal_fractions"][m] for m in metals] for r in rows])
    y = np.array([r["side_product_yield_percent"]["O=Cc1ccccc1"] for r in rows])
    groups = ["+".join(m for m, v in zip(metals, row) if v and not m.startswith("M1-"))
              for row in x]
    predictions = {name: np.full(len(rows), np.nan)
                   for name in ("Random forest", "Ridge", "Training median")}
    held_out = np.empty(len(rows), dtype=int)
    for fold, (train, test) in enumerate(folds(groups)):
        held_out[test] = fold
        forest = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=4)
        predictions["Random forest"][test] = forest.fit(x[train], y[train]).predict(x[test])
        predictions["Ridge"][test] = Ridge().fit(x[train], y[train]).predict(x[test])
        predictions["Training median"][test] = np.median(y[train])
    scores = {name: evaluate_task(TASK, y, pred, variant="native_yield",
                                  unit="percentage points")["metrics"]
              for name, pred in predictions.items()}
    return save("pba", "PBA benzaldehyde side products", rows, groups, held_out, predictions,
                scores, "Benzaldehyde fraction MAE", "percentage points", "Lower",
                "metal sets", "Five folds grouped by the set of metals present on the first site.",
                "Predict the fitted benzaldehyde percentage of styrene, styrene oxide and "
                "benzaldehyde combined. The models use seven metal fractions. The control "
                "uses the training median. Each held-out metal set includes all its compositions and second-site "
                "mixtures. The reaction protocol is fixed.", "mae")


def linked_groups(rows):
    """Connect publications and reaction identities transitively before splitting."""
    ids = {}
    papers, reactions = [], []
    for row in rows:
        papers.append(ids.setdefault(row["source_publication_doi"], len(ids)))
        reactions.append(ids.setdefault(row["reaction_identity_group"], len(ids)))
    graph = coo_matrix((np.ones(len(rows)), (papers, reactions)), shape=(len(ids), len(ids)))
    _, labels = connected_components(graph, directed=False)
    return labels[papers]


def tokens(row):
    """Separate precursor and target formula tokens and their constituent elements."""
    result = []
    for role, key in [("input", "precursor_formulas"), ("target", "intended_target_formulas")]:
        for formula in row[key]:
            result.append(role + ":" + formula)
            result.extend(role + ":" + element for element in re.findall("[A-Z][a-z]?", formula))
    return result


def phases():
    """Rank observed formulas using the closest training recipes."""
    rows = read("solid_state_reported_impurity_phases")
    groups = linked_groups(rows)
    features = [tokens(row) for row in rows]
    truth = [row["reported_impurity_formulas"] for row in rows]
    predictions = {name: [None] * len(rows)
                   for name in ("Composition retrieval", "Precursor carryover", "Random formulas")}
    held_out = np.empty(len(rows), dtype=int)
    rng = np.random.default_rng(42)
    for fold, (train, test) in enumerate(folds(groups)):
        held_out[test] = fold
        encoder = TfidfVectorizer(analyzer=lambda x: x, binary=True)
        gallery = encoder.fit_transform([features[i] for i in train])
        queries = encoder.transform([features[i] for i in test])
        similarity = (queries @ gallery.T).toarray()
        neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :20]
        counts = Counter(f for i in train for f in truth[i])
        common = [f for f, _ in counts.most_common(5)]
        vocabulary = sorted(counts)
        for j, i in enumerate(test):
            votes = Counter()
            for neighbor in neighbors[j]:
                for formula in truth[train[neighbor]]:
                    votes[formula] += similarity[j, neighbor]
            ranked = [f for f, weight in votes.most_common(5) if weight > 0]
            predictions["Composition retrieval"][i] = list(dict.fromkeys(ranked + common))[:5]
            precursors = sorted(rows[i]["precursor_formulas"], key=lambda f: -counts[f])
            predictions["Precursor carryover"][i] = list(dict.fromkeys(precursors + common))[:5]
            predictions["Random formulas"][i] = rng.choice(vocabulary, 5, replace=False).tolist()
    scores = {name: evaluate_task(TASK, truth, pred, variant="observed_identities")["metrics"]
              for name, pred in predictions.items()}
    return save("solid_state", "Solid-state reported impurity phases", rows, groups, held_out,
                predictions, scores, "Formula recall@5", "%", "Higher", "linked groups",
                "Five folds with linked publications and reaction identities kept together.",
                "Average recall of reported formulas per recipe. Retrieve 20 nearest recipes "
                "by cosine similarity of precursor and target formula and element TF-IDF tokens. "
                "Sum similarity by reported formula. The alternative prioritizes precursor "
                "formulas. Both fill empty slots with frequent training formulas. Random "
                "ranking uses seed 42. Unreported phases are unknown.", "query_macro_recall")


def save(key, title, rows, groups, held_out, predictions, scores, metric, unit, better,
         group_unit, split, notes, measure):
    """Export the explorer entry, metric details and per-observation predictions."""
    if any(score["coverage"] != 1 for score in scores.values()):
        raise ValueError("Incomplete predictions")
    scale = 100 if unit == "%" else 1
    roles = ["Proposed method", "Alternative method", "Control"]
    entries = [{"method": name, "role": role, "status": "reference",
                "score": scale * scores[name][measure]} for name, role in zip(scores, roles)]
    board = {
        "id": TASK + "/" + metric, "task": TASK, "family": "selectivity", "dataset": title,
        "endpoint": metric, "metric": metric, "unit": unit, "better": better, "stage": "Limited",
        "items": len(rows), "groups": len(set(groups)), "group_unit": group_unit,
        "population": "All eligible observations", "split": split, "notes": notes,
        "evidence": "SynRXN 1.5.0 experimental references", "entries": rank(entries, better),
        "gain": {"value": None, "lower": None, "upper": None, "draws": None},
    }
    details = [{"record_id": row["record_id"], "fold": int(held_out[i]),
                "predictions": {name: pred[i] for name, pred in predictions.items()}}
               for i, row in enumerate(rows)]
    (RESULT / (key + "_scores.json")).write_text(json.dumps(scores, indent=2) + "\n")
    (RESULT / (key + "_predictions.json")).write_text(json.dumps(details) + "\n")
    print(metric, [(entry["method"], entry["score"]) for entry in board["entries"]])
    return board


if __name__ == "__main__":
    RESULT.mkdir(parents=True, exist_ok=True)
    boards = [pba(), phases()]
    (RESULT / "leaderboard.json").write_text(json.dumps(boards, indent=2) + "\n")
