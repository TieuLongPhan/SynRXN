"""ChemSINDy elementary-network recovery with whole-trajectory holdouts."""

import csv
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from synrxn.metrics import evaluate_task  # noqa: E402

TABLE = ROOT / "Data/releases/1.5.0/tables/main/coverage/physics"
DATA = TABLE / "chemsindy_reference_trajectories/data.csv"
TASK = "reaction_network_modeling"


def candidates(training):
    """Enumerate elementary edges preserving the observed linear invariants."""
    changes = np.vstack([x - x[0] for _, x in training])
    conserved = null_space(changes, rcond=1e-8)
    basis = np.eye(changes.shape[1], dtype=int)
    complexes = list(basis)
    complexes.extend(a + b for a, b in combinations_with_replacement(basis, 2))
    edges = [(a, b) for a in complexes for b in complexes
             if not np.array_equal(a, b) and np.allclose((b - a) @ conserved, 0, atol=1e-7)]
    return np.array(edges).transpose(1, 0, 2)


def fit(training):
    """Estimate sparse nonnegative rates from integrated mass-action terms."""
    reactants, products = candidates(training)
    design, targets = [], []
    for times, states in training:
        terms = np.prod(states[:, None, :] ** reactants, axis=2)
        integral = CubicSpline(times, terms).antiderivative()(times)
        design.append((integral[:, None, :] * (products - reactants).T).reshape(-1, len(reactants)))
        targets.append((states - states[0]).ravel())
    matrix = np.vstack(design)
    target = np.concatenate(targets)
    rates = nnls(matrix, target)[0]
    return reactants, products, rates


def simulate(times, initial, reactants, products, rates):
    """Integrate the learned network on the held-out time grid."""
    change = (products - reactants).T

    def rhs(_, state):
        return change @ (rates * np.prod(state ** reactants, axis=1))

    result = solve_ivp(rhs, (times[0], times[-1]), initial, t_eval=times,
                       rtol=1e-10, atol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T


def edges(reactants, products):
    """Encode directed stoichiometry in the published species order."""
    return {(tuple(a), tuple(b)) for a, b in zip(reactants, products)}


def run():
    """Fit on all other trajectories of the same mechanism, then score each holdout."""
    with DATA.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    methods = ["Sparse mass action", "Unpruned mass action", "No reaction"]
    predictions = {name: [] for name in methods}
    truth, reference, grids, folds = [], [], [], []
    for held in rows:
        group = [r for r in rows if r["mechanism_id"] == held["mechanism_id"] and r is not held]
        if any(r["species"] != held["species"] for r in group):
            raise ValueError("Inconsistent species order")
        training = [(np.array(json.loads(r["time_values"])),
                     np.array(json.loads(r["concentration_trajectories"]))) for r in group]
        a, b, rates = fit(training)
        times = np.array(json.loads(held["time_values"]))
        initial = np.array(json.loads(held["initial_concentrations"]))
        masks = [rates > 0.05 * rates.max(), rates > 1e-8, np.zeros(len(rates), dtype=bool)]
        fold = {"trajectory": held["trajectory_id"], "species": json.loads(held["species"]),
                "predictions": {}}
        for name, mask in zip(methods, masks):
            predicted = simulate(times, initial, a[mask], b[mask], rates[mask])
            predictions[name].append((edges(a[mask], b[mask]), predicted))
            fold["predictions"][name] = {
                "reactants": a[mask].tolist(), "products": b[mask].tolist(),
                "rates": rates[mask].tolist(),
            }
        folds.append(fold)
        truth.append(edges(json.loads(held["reactant_stoichiometry"]),
                           json.loads(held["product_stoichiometry"])))
        states = np.array(json.loads(held["concentration_trajectories"]))
        reference.extend(states.T)
        grids.extend([times] * states.shape[1])

    scores = {}
    for name, outputs in predictions.items():
        graphs, trajectories = zip(*outputs)
        graph = evaluate_task(TASK, truth, graphs, variant="directed_edges")["metrics"]
        series = evaluate_task(TASK, reference, [s for x in trajectories for s in x.T],
                               variant="species_trajectory", times=grids,
                               unit="arbitrary concentration", time_unit="arbitrary time")["metrics"]
        scores[name] = {"edge_f1_percent": 100 * graph["micro_f1"],
                        "exact_graphs": round(graph["exact_match"] * len(rows)),
                        "macro_rmse": series["macro_rmse"]}
    return scores, folds


def main():
    """Write the two leaderboard endpoints and the per-fold fitted networks."""
    scores, folds = run()
    folder = ROOT / "baseline/result/mechanisms" / TASK
    folder.mkdir(parents=True, exist_ok=True)
    protocol = "Leave one complete trajectory out within each mechanism family."
    notes = ("Fit on the other five M1 or seven M20 trajectories. Infer conservation laws "
             "and fit nonnegative rates for unary and binary complexes. Sparse mass action "
             "keeps rates above 5% of the largest fitted rate. The alternative keeps rates "
             "above 1e-8. The control holds concentrations at their initial values. "
             "These are noiseless simulations from two families.")
    record = {"id": "96-" + TASK, "number": "96", "family": "mechanisms", "task": TASK,
              "dataset": "ChemSINDy reference trajectories", "protocol": protocol,
              "notes": notes, "scores": scores, "folds": folds}
    (folder / "records.json").write_text(json.dumps([record], indent=2) + "\n")
    rows = []
    for key, label, unit, better in [
        ("edge_f1_percent", "Directed edge micro F1", "%", "Higher"),
        ("macro_rmse", "Species trajectory macro RMSE", "arbitrary concentration", "Lower"),
    ]:
        primary, alternative, control = scores
        rows.append({
            "task": record["id"], "dataset": record["dataset"], "stage": "Limited",
            "metric": label, "endpoint": label, "unit": unit, "better": better,
            "items": len(folds), "groups": 2, "group_unit": "mechanism families",
            "test_or_pool": "14 trajectories", "primary": primary, "score": scores[primary][key],
            "control": control, "control_score": scores[control][key],
            "other": alternative, "other_score": scores[alternative][key],
            "gain_vs_control": abs(scores[primary][key] - scores[control][key]),
            "lower_vs_control": "", "upper_vs_control": "", "draws": "",
            "split": protocol, "evidence": "ChemSINDy simulated networks and concentrations",
            "notes": notes, "batch": "ChemSINDy", "task_type": TASK, "family": "mechanisms",
        })
    with (folder / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

