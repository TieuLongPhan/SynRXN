"""HiTEA within-screen ee magnitude diagnostic for retained resolution recipes."""

import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from synrxn.metrics import evaluate_task  # noqa: E402

DATA = ROOT / "Data/releases/1.5.0/tables/main/canonical/selectivity/hitea_chiral_resolution"
RESULT = ROOT / "baseline/result/selectivity/enantioselectivity/hitea_diagnostic.json"


def evaluate_screen(rows):
    """Fit on known recipes and report the unseen-agent case separately."""
    agents = [row["reagents"] for row in rows]
    if rows[0]["screen_id"] == "SCRN_325":
        reactants = [set(row["reactants"].split(".")) for row in rows]
        substrate, = set.intersection(*reactants)
        agents = []
        for items in reactants:
            acid, = items - {substrate}
            agents.append(acid)
    recipes = np.array(list(zip(agents, [row["solvent"] for row in rows])))
    if len(np.unique(recipes, axis=0)) != len(rows):
        raise ValueError("Repeated recipes require grouped holdouts")
    y = np.abs([float(row["selectivity_value"]) for row in rows])
    data = {"known_ingredients": [], "unseen_ingredient": []}
    for train, test in LeaveOneOut().split(recipes):
        i = test[0]
        encoder = OneHotEncoder(handle_unknown="ignore")
        x = encoder.fit_transform(recipes[train])
        prediction = Ridge().fit(x, y[train]).predict(encoder.transform(recipes[test]))[0]
        known = all(value in column for value, column in zip(recipes[i], encoder.categories_))
        subset = "known_ingredients" if known else "unseen_ingredient"
        data[subset].append({"id": rows[i]["source_record_id"], "agent": agents[i],
                             "solvent": rows[i]["solvent"], "abs_ee_pct": y[i],
                             "ridge": prediction, "median": np.median(y[train])})
    primary = data["known_ingredients"]
    truth = [row["abs_ee_pct"] for row in primary]
    data["scores"] = {
        name: evaluate_task("enantioselectivity", truth, [row[name] for row in primary],
                            unit="ee percentage points")["metrics"]
        for name in ("ridge", "median")
    }
    return data


def main():
    """Run each screen independently using only resolving agent and solvent."""
    with gzip.open(DATA / "data.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    results = {}
    for screen in sorted({row["screen_id"] for row in rows}):
        results[screen] = evaluate_screen([row for row in rows if row["screen_id"] == screen])
        print(screen, {name: score["mae"] for name, score in results[screen]["scores"].items()})
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
