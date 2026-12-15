"""Refresh the embedded data in the offline 2.0.0 task explorer."""

import argparse
import json
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook
from verify import snapshot

HERE = Path(__file__).resolve().parent
BOOK = HERE / "SynRXN-2.0.0-scope.xlsx"
HTML = HERE / "tasks.html"


def projection(i, task):
    """Describe the allowed inputs and the target or source for a derived target."""
    if task == "atom_mapping":
        return (
            "Unmapped reactants and products",
            "Atom pairs across the two sides",
            "rxn" if i <= 5 else "reactions",
            "ground_truth",
        )
    if task == "condition_recovery":
        target, fields = {
            7: ("Generic agents and solvents", "agents, solvents"),
            9: (
                "Recipe components by role",
                "catalysts, ligands, bases, additives, reagents, solvents",
            ),
            93: ("Reagent list with multiplicities", "reagent"),
        }[i]
        return (
            "Reactants and products only",
            target,
            "rxn" if i == 93 else "reactants, products",
            fields,
        )
    if task == "mechanistic_prediction":
        return (
            "Atom-mapped reactants and products",
            "Ordered electron moves"
            if i == 10
            else "Ordered steps with simultaneous arrows",
            "reaction_smiles",
            "electron_path_json, mechanism_record_json",
        )
    if task == "regioselectivity":
        if i == 12:
            return (
                "Substrate in source atom order",
                "Set of observed reactive carbon sites",
                "substrate_smiles",
                "observed_site_indices",
            )
        return (
            "Substrate SMILES only",
            "Recorded product structures, without percentages",
            "inputs_json.substrate_smiles",
            "targets_json.product_smiles",
        )
    if task == "enzyme_kinetic_parameters":
        molecule, output = {
            16: ("reactant", "log₁₀(kcat / 1 s⁻¹)"),
            17: ("inhibitor", "log₁₀(Ki / 1 mM)"),
            18: ("substrate", "log₁₀(Km / 1 mM)"),
        }[i]
        return (
            "Enzyme sequence and " + molecule,
            output,
            "enzyme_sequence, substrate_smiles",
            "target_log10_brenda_record",
        )
    if task == "ts_geometry":
        atoms = "elements" if i == 32 else "atomic_numbers"
        return (
            "Atom types and both 3D endpoints",
            "Transition-state coordinates for each atom",
            atoms + ", reactant_positions_A, product_positions_A",
            "ts_positions_A",
        )
    if task in ("reactor_scale_modeling", "process_impact_assessment"):
        if i == 37:
            return (
                "Feed composition and reactor settings",
                "129 product mole fractions",
                "feed_molecular_composition, feed_temperature_C, reaction_temperature_C, WHSV_per_hour, catalyst_to_oil_ratio",
                "product_molecular_composition",
            )
        if i in (38, 39, 40):
            coke = task == "process_impact_assessment"
            return (
                "Pilot feed and operating conditions",
                "Coke mass yield"
                if coke
                else "Five bulk yields and five gasoline fractions",
                "Feed composition, feed and catalyst temperatures, reaction time and catalyst-to-oil ratio. Verify the pilot field meanings.",
                "coke_mass_percent" if coke else "product_bulk_properties",
            )
        return (
            "Geometry, flow, concentration and temperature",
            "Yield and space-time yield",
            "Qg, Ql, C, T, PP, t, SA, FV",
            "Yield, STY",
        )
    if task in ("activation_barrier", "reaction_energetics", "reaction_rates"):
        if i == 35:
            out, fields = {
                "activation_barrier": ("Forward barrier at 0 K", "barrier"),
                "reaction_energetics": (
                    "ΔH at 0 and 298 K, ΔG at 298 K",
                    "deltaHrxn, deltaHrxn298, deltaGrxn298",
                ),
                "reaction_rates": ("log₁₀ rate at 298 K", "log10_k_298"),
            }[task]
            return (
                "Directed hydrogen transfer reaction",
                out,
                "reaction_smiles",
                fields,
            )
        if i in (51, 52):
            barrier = task == "activation_barrier"
            return (
                "Reaction, solvent and temperature",
                "Activation free energy" if barrier else "Reaction free energy",
                "reaction_smiles, solvent, temperature_K",
                "activation_free_energy_kcal_mol"
                if barrier
                else "reaction_free_energy_kcal_mol",
            )
        if task == "activation_barrier":
            out, fields = "Directional activation barrier", "ea"
        elif task == "reaction_rates":
            out, fields = "log₁₀ rate at 1000 K", "lograte"
        else:
            out, fields = (
                (
                    "Electronic reaction energy"
                    if i == 85
                    else "Reaction enthalpy at 0 K"
                ),
                "dh",
            )
        return ("Directed reaction SMILES", out, "aam", fields)
    if task in ("reaction_clustering", "reaction_classification"):
        name, labels = {
            72: ("Three EC classification levels", "ec1, ec2, ec3"),
            73: ("One of 50 reaction types", "label"),
            74: ("One of 50 reaction types", "label"),
            75: ("Three template hierarchy levels", "label_0, label_1, label_2"),
            76: ("Reaction template class", "label"),
            77: ("Reaction template class", "label"),
            78: ("One of 10 reaction classes", "label"),
            79: ("One of 10 reaction classes", "label"),
        }[i]
        if task == "reaction_clustering":
            return (
                "Unlabeled reaction collection",
                "Cluster ID for each reaction",
                "rxn",
                "Evaluation labels only · " + labels,
            )
        return ("Reaction SMILES", name, "rxn", labels)
    if task == "reaction_balancing":
        return (
            "Incomplete reaction equation",
            "Completed equation with stoichiometry",
            "rxn",
            "ground_truth",
        )
    if task == "forward_prediction":
        return (
            "Reactant structures only",
            "Recorded product structures",
            "aam · reactant side, remove maps and map-derived order",
            "aam · product side",
        )
    if task == "retrosynthesis":
        return (
            "Product structures only",
            "Recorded precursor set",
            "aam · product side, remove maps and map-derived order",
            "aam · reactant side",
        )
    if task == "enantioselectivity":
        return (
            "Reactants, catalyst and pre-assay settings",
            "Enantiomeric excess magnitude",
            "inputs_json · reactants, catalyst and known settings. Hide the recorded product.",
            "targets_json.abs_ee" if i == 61 else "targets_json.p1_ee",
        )
    if task == "yield_conversion" and i == 84:
        return (
            "Substrate and enzyme identity",
            "Phosphate-release absorbance at 650 nm",
            "aam · substrate side, onehot",
            "Conversion",
        )
    if i in (59, 60):
        fields = "inputs_json · substrate, solvents, fraction, temperature and residence time"
        if task == "product_distribution":
            return (
                "Solvent mixture, temperature and residence time",
                "Residual substrate and "
                + ("two product fractions" if i == 59 else "product fraction"),
                fields,
                "targets_json · "
                + ("SM, Product 2, Product 3" if i == 59 else "SM, Product"),
            )
        if i == 59:
            return (
                "Candidate settings and revealed measurements",
                "Next setting to improve the objective",
                fields,
                "Choose a setting. Derive reward from revealed product fractions, temperature and time.",
            )
        return (
            "Candidate ramps and acquired measurements",
            "Next ramp to improve yield predictions",
            fields + ", context_json.ramp",
            "Choose a ramp. Evaluate yield predictions against targets_json.Product.",
        )
    if task in (
        "yield_conversion",
        "condition_ranking",
        "reaction_success",
        "sequential_optimization",
    ):
        if 53 <= i <= 56:
            given = "Substrate, reagent, catalyst system and solvent"
            fields = "inputs_json · starting material, reagent, catalyst plus optional ligand, solvent"
            response, outcome = (
                "Total monoborylation conversion",
                "targets_json.sum_mono_bo_conv",
            )
        elif i == 58:
            given = "Reactants, desired product and conditions"
            fields = "inputs_json · reactants, desired_products, components, conditions, reaction_time"
            response, outcome = (
                "Desired-product UPLC yield",
                "targets_json.assay_yield_pct",
            )
        else:
            given = "Reactants, agents and desired product"
            fields = "reactants, reagents, products"
            if i in (13, 14):
                fields += ", recorded pre-assay conditions"
            response = {
                13: "Cohort-specific assay response",
                14: "Product UV area percentage",
                15: "Reported patent yield",
            }[i]
            outcome = "yield_pct"
        if task == "condition_ranking":
            return (
                "Comparable settings for one transformation",
                "Settings ranked by "
                + response.lower().replace("uplc", "UPLC").replace("uv", "UV"),
                fields,
                "Rank by the held-out values of " + outcome,
            )
        if task == "reaction_success":
            return (
                given,
                "Probability of a recorded hit",
                fields,
                "source_metadata_json.upstream_labels"
                if i == 13
                else "targets_json.binary",
            )
        if task == "sequential_optimization":
            return (
                "Candidate wells and previous measurements",
                "Next well to test",
                fields,
                "Choose a well. Reveal only its " + outcome + " after selection.",
            )
        return (given, response, fields, outcome)
    return {
        6: (
            "Candidate reaction and enzyme assay",
            "Probability of activity",
            "rxn, system, assay",
            "activity",
        ),
        8: (
            "Reaction and allowed recipe details",
            "Ordered experimental actions",
            "Reactants, products and permitted recipe fields. Hide procedure text and action scores.",
            "action_sequence",
        ),
        20: (
            "Parent and variant sequences, assay context",
            "Change relative to the parent median",
            "parent_sequence, variant_sequence, validated assay context",
            "fitness_delta_native",
        ),
        21: (
            "Protein sequence and reaction participants",
            "Catalytic label for each residue",
            "enzyme_sequence, reaction_compounds_json",
            "residue_labels_json",
        ),
        22: (
            "Molecule signature and sequence collection",
            "Ranked enzyme sequences",
            "reaction_molecule_smiles and candidate enzyme_sequence values",
            "positive_reference · documented associations",
        ),
        23: (
            "Metal fractions under a fixed protocol",
            "Fitted benzaldehyde percentage",
            "catalyst_metal_fractions",
            "side_product_yield_percent · benzaldehyde",
        ),
        24: (
            "Precursor and target formulas, conditions",
            "Ranked impurity formulas",
            "precursor_formulas, intended_target_formulas, synthesis_condition_context",
            "reported_impurity_formulas",
        ),
        25: (
            "Masked recipe and desired yield interval",
            "Ranked candidate catalysts",
            "inputs_json · reactants, reagents, products, time_h, desired_response_pct_interval",
            "targets_json.catalyst_smiles",
        ),
        26: (
            "Passages and candidate annotation",
            "Correction decision and repaired record",
            "inputs_json.passages, inputs_json.candidate_record",
            "targets_json.needs_correction, targets_json.corrected_record",
        ),
        27: (
            "Title and abstract passages",
            "Typed entities and conversion relations",
            "inputs_json.passages",
            "targets_json.entities, targets_json.relations",
        ),
        28: (
            "Chemical pair and document collection",
            "Ranked supporting PubMed records",
            "inputs_json.chemical_identifiers, inputs_json.chemical_names and the fixed gallery",
            "targets_json.relevant_document_ids",
        ),
        29: (
            "Available substrates, settings and prior hits",
            "Next screens to find new hit substrates",
            "inputs_json and observations from previous rounds",
            "Reveal targets_json.native_hit_label only after selection.",
        ),
        34: (
            "Atoms and a 3D configuration",
            "Energy and per-atom force vectors",
            "atomic_numbers and the HDF5 array at positions_path",
            "HDF5 arrays at energies_path and forces_path",
        ),
        95: (
            "Reactant atoms in verified source order",
            "Pairs of atoms with changed bonds",
            "aam · reactant side only, verify the atom index convention",
            "rc",
        ),
    }[i]


def read_sheet(book, name):
    headers, *data = list(book[name].values)[3:]
    return [dict(zip(headers, line, strict=True)) for line in data]


def build():
    source = {r["number"]: r for r in snapshot()["tables"]}
    book = load_workbook(BOOK, read_only=True, data_only=True)
    metrics = read_sheet(book, "Metrics")
    evaluations = read_sheet(book, "Evaluations")
    facts = {r["Table"]: r["What the data support"] for r in read_sheet(book, "Tables")}
    book.close()
    expected = {
        (r["Table"], r["Task ID"]): r
        for r in evaluations
        if r["Decision"] != "Local only"
    }
    result = []
    for m in metrics:
        number, task = m["Table"], m["Task ID"]
        ev = expected.pop((number, task))
        merged = number == "53–56"
        ids = [53, 54, 55, 56] if merged else [int(number)]
        i = ids[0]
        bindings = [next(t for t in source[n]["tasks"] if t["id"] == task) for n in ids]
        reported = m["Reference"] == "Reported"
        if any((t["benchmark"]["status"] == "reported") != reported for t in bindings):
            raise ValueError(f"Source metric status mismatch on {number} {task}")
        if ev["Evaluation"] != m["Evaluation"] or merged and task != "yield_conversion":
            raise ValueError(f"Unexpected evaluation for {number} {task}")
        given, output, inputs, targets = projection(i, task)
        if merged:
            fact = (
                "5,968 eligible LC–MS wells from 93 substrates. The four campaigns contribute one conversion benchmark. "
                "Each well records total monoborylation. There are no product identities or isomer percentages per well."
            )
        else:
            fact = facts[i]
        result.append(
            {
                "id": f"{i}-{task}",
                "tables": ids,
                "number": number,
                "dataset": m["Dataset"],
                "task": task,
                "family": bindings[0]["family"],
                "name": m["Evaluation"],
                "group": m["Task group"],
                "status": m["Use"],
                "given": given,
                "output": output,
                "inputs": inputs,
                "targets": targets,
                "metric": m["Primary metric"],
                "unit": m["Unit or scale"],
                "better": m["Better"],
                "secondary": m["Also report"],
                "rule": m["Scoring rule"],
                "baseline": ev["Proposed baseline or control"],
                "protocol": ev["Protocol and limitations"],
                "check": ev["Use or check"],
                "fact": fact,
                "reported": reported,
                "author": m["Metrics in source review"] if reported else "",
                "methods": bindings[0]["benchmark"]["methods"] if reported else [],
                "records": sum(source[n]["rows"] for n in ids),
                "population": bindings[0]["benchmark"]["population"]
                if reported
                else "",
                "context": bindings[0]["target"]
                if not merged
                else "sum_mono_bo_conv is a fraction. The primary split has 4,880 training, 514 validation and 574 test wells. "
                "For the optional transfer test, hold out the entire AL3 campaign.",
            }
        )
    totals = (
        len(result),
        len({n for r in result for n in r["tables"]}),
        len({r["task"] for r in result}),
        sum(r["reported"] for r in result),
        len({r["id"] for r in result}),
    )
    if expected or totals != (115, 81, 35, 56, 115):
        raise ValueError(f"Scope mismatch {totals}, missing {list(expected)}")
    if len({r["family"] for r in result}) != 11:
        raise ValueError("Check scientific families against the current scope")
    if Counter(r["status"] for r in result) != {
        "Proposed": 82,
        "External": 3,
        "Check first": 24,
        "Historical": 2,
        "Support": 4,
    }:
        raise ValueError("Check readiness totals against the current scope")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the embedded tasks without updating the page",
    )
    parser.add_argument(
        "--refresh-examples",
        action="store_true",
        help="Read examples from the release files and archived Transition1x arrays",
    )
    args = parser.parse_args()
    rows = build()
    # Keep one portable HTML file. Only replace the JSON block, never the UI.
    old = HTML.read_text(encoding="utf-8")
    plan_marker = '<script id="protocols" type="application/json">'
    plans = json.loads(old.split(plan_marker, 1)[1].split("</script>", 1)[0])
    if set(plans) != {row["task"] for row in rows}:
        raise ValueError("Baseline plan and evaluation task types differ")
    for key, plan in plans.items():
        found = any(r["reported"] for r in rows if r["task"] == key)
        if found != bool(plan["reference"]):
            raise ValueError(f"Check source references for {key}")
    marker = '<script id="tasks" type="application/json">'
    start = old.index(marker) + len(marker)
    end = old.index("</script>", start)
    if args.refresh_examples:
        from task_examples import attach_examples

        attach_examples(rows)
    else:
        existing = {r["id"]: r for r in json.loads(old[start:end])}
        for row in rows:
            previous = existing.get(row["id"], {})
            if not previous.get("example") or any(
                previous.get(k) != row[k]
                for k in ("tables", "inputs", "targets", "dataset")
            ):
                raise SystemExit(f"Run with --refresh-examples for {row['id']}.")
            row["example"] = previous["example"]
    for row in rows:
        if not all(row["example"].get(key) for key in ("source", "input", "reference")):
            raise ValueError(f"Incomplete example for {row['id']}")
    payload = ",\n".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows
    )
    updated = (
        old[:start] + "\n[\n" + payload.replace("<", r"\u003c") + "\n]\n" + old[end:]
    )
    if args.check and old != updated:
        raise SystemExit("tasks.html needs a refresh. Run build_tasks.py.")
    if not args.check:
        HTML.write_text(updated, encoding="utf-8")
    print(f"Verified {len(rows)} tasks against the scope workbook and source review.")


if __name__ == "__main__":
    main()
