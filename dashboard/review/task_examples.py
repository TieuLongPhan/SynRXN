"""Project small, traceable examples from SynRXN 1.5.0 for the offline explorer."""

import csv
import gzip
import io
import json
from decimal import Decimal
from itertools import islice

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from verify import RELEASE, ROOT, registry, snapshot


def records(path):
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            yield from batch.to_pylist()
        return
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            yield from map(json.loads, stream)
        return
    with io.TextIOWrapper(pa.input_stream(str(path)), encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def locator(row):
    for k in (
        "sample_id",
        "record_id",
        "r_id",
        "source_record_id",
        "native_record_id",
        "source_row_index",
        "native_excel_row",
        "native_index",
    ):
        if k in row:
            return (
                f"{k} {row[k]}"
                if k in ("r_id", "source_row_index", "native_index", "native_excel_row")
                else str(row[k])
            )
    raise ValueError(f"No record locator in {list(row)}")


def value(x):
    if isinstance(x, (list, dict)):
        return json.dumps(
            x, ensure_ascii=False, separators=(", ", ": "), allow_nan=False
        )
    return str(x)


def pick(row, *keys):
    return {k: row[k] for k in keys if row.get(k) is not None and row[k] != ""}


def example(row, inputs, outputs, note="", *, label="", extra=()):
    if not inputs or not outputs:
        raise ValueError(f"Missing example input or reference for {locator(row)}")
    if any(v is None or v == "" for v in [*inputs.values(), *outputs.values()]):
        raise ValueError(f"Empty value in {locator(row)}")
    return {
        "source": label or " · ".join(locator(r) for r in (row, *extra)),
        "input": [[k, value(v)] for k, v in inputs.items()],
        "reference": [[k, value(v)] for k, v in outputs.items()],
        "note": note,
    }


def unmapped(side):
    mol = Chem.MolFromSmiles(side)
    if mol is None:
        raise ValueError("Invalid reaction endpoint")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def event_rows(i, rows):
    if i == 30:
        return [
            r
            for r in rows
            if r["verification_level"] == "EXACT"
            and not r["development_exposed"]
            and not r["source_development_exposed"]
            and json.loads(r["source_context_json"])["proposal"]["mechanism_rating"]
            >= 2
        ]
    return [r for r in rows if r["reference_replay_status"] == "VALID"]


def choose(i, stream):
    # Fixed pairs share the transformation or substrate. Each pair is only a
    # demonstration of the task, never an evaluation split or performance result.
    positions = {
        1: [565],
        13: [12608, 10374],
        14: [9592, 9593],
        95: [35616],
        53: [391, 384],
        54: [22, 2],
        55: [60, 0],
        56: [5, 18, 181],
        57: [541, 542],
        58: [75, 0],
    }
    if i in positions:
        indexes = positions[i]
        chosen = {
            j: r for j, r in enumerate(islice(stream, max(indexes) + 1)) if j in indexes
        }
        return [chosen[n] for n in indexes]
    if i in (10, 30):
        valid = event_rows(i, islice(stream, 300))
        return [
            min(
                valid,
                key=lambda r: len(r["reaction_smiles"]) + len(r["electron_path_json"]),
            )
        ]
    if i in (2, 3, 4, 5, 68, 69, 70, 71, 89, 90, 91, 92, 93, 94):
        column = "aam" if i >= 94 else "reactions" if 68 <= i <= 71 else "rxn"
        candidates = [
            r for r in islice(stream, 150) if r.get("ground_truth", "ok") and r[column]
        ]
        if i == 70:
            candidates = [
                r
                for r in candidates
                if r[column].split(">>")[0] != r[column].split(">>")[1]
            ]
        return [
            min(
                candidates,
                key=lambda r: len(r[column]) + len(r.get("ground_truth", "")),
            )
        ]
    if 72 <= i <= 79:
        candidates = sorted(islice(stream, 75), key=lambda r: len(r["rxn"]))
        return [
            candidates[0],
            next(r for r in candidates if r["rxn"] != candidates[0]["rxn"]),
        ]
    if i in (26, 27):
        eligible = (
            r
            for r in islice(stream, 100)
            if json.loads(r["targets_json"]).get(
                "needs_correction" if i == 26 else "relations"
            )
        )
        return [
            min(eligible, key=lambda r: len(r["targets_json"]) + len(r["inputs_json"]))
        ]
    if i == 23:
        return [
            next(
                r for r in stream if r["side_product_yield_percent"]["O=Cc1ccccc1"] > 0
            )
        ]
    if i == 29:
        return [
            next(
                r
                for r in stream
                if json.loads(r["targets_json"])["native_hit_label"] == 1
            )
        ]
    if i in (59, 60):
        first = next(stream)
        x = json.loads(first["inputs_json"])
        return [
            first,
            next(
                r
                for r in stream
                if r["parent_id"] != first["parent_id"]
                and json.loads(r["inputs_json"])["substrate_smiles"]
                == x["substrate_smiles"]
            ),
        ]
    if i == 15:
        return [
            next(
                r for r in stream if r["reagents"] and 0 < float(r["yield_pct"]) <= 100
            )
        ]
    if i == 84:
        return [next(r for r in stream if float(r["Conversion"]) > 0)]
    return [next(stream)]


def joined_settings(i, r):
    if i == 13:
        fields = {"Catalyst": r["catalyst"], "Base": r["base"], "Solvent": r["solvent"]}
        if ".".join(fields.values()) != r["reagents"]:
            raise ValueError("BH agent roles no longer reconstruct the released agents")
        return {
            "Reactants": r["reactants"],
            **fields,
            "Desired product": r["products"],
        }, r["yield_pct"] + "%"
    if i == 14:
        return {
            "Reactants": r["reactants"],
            "Conditions": json.loads(r["conditions_json"]),
            "Desired product": r["products"],
        }, r["yield_pct"] + "% UV area"
    x = json.loads(r["inputs_json"])
    y = json.loads(r["targets_json"])
    if i in (53, 54, 55, 56):
        fields = {
            "Substrate": x["startingmat_1_smiles"],
            "Reagent": x["reagent_1_smiles"],
            "Catalyst": x["catalyst_1_smiles"],
            "Ligand": x.get("ligand_1_smiles") or "None recorded",
            "Solvent": x["solvent_1_smiles"],
        }
        return fields, format(
            (Decimal(str(y["sum_mono_bo_conv"])) * 100).normalize(), "f"
        ) + "%"
    if i == 58:
        by_role = {}
        for c in x["components"]:
            if c["reaction_role"] in ("REACTANT", "PRODUCT"):
                continue
            for ident in c["identifiers"]:
                if ident["type"] == "SMILES":
                    by_role.setdefault(c["reaction_role"].title(), []).append(
                        ident["value"]
                    )
        fields = {"Reactants": ".".join(x["reactants"])}
        fields.update({k: ".".join(v) for k, v in by_role.items()})
        fields["Desired product"] = x["desired_products"][0]
        if len(x["desired_products"]) != 1 or not 0 <= y["assay_yield_pct"] <= 100:
            raise ValueError("Invalid Cernak example")
        return fields, str(y["assay_yield_pct"]) + "%"
    raise ValueError(i)


def screen(i, k, selected):
    r, b = selected[:2]
    fields, measured = joined_settings(i, r)
    if k == "yield_conversion":
        if i == 13:
            if locator(r) != "bh_hte_ood:12664_b0295042d0c7" or measured != "89%":
                raise ValueError("Unexpected JNJ reference")
            return example(
                r,
                fields,
                {"Recorded assay yield": measured},
                "The catalyst, base and solvent together form the agents input. The regression target is 0.89 as a fraction.",
                label=r["source"] + " · " + locator(r),
            )
        if i == 58:
            return example(
                r,
                fields,
                {"Desired-product UPLC yield": measured},
                "The structure-only baseline uses the recorded reagent and solvent fragments, including repeated entries.",
            )
        return example(
            r,
            fields,
            {"Product UV area": measured},
            "This measurement is a chromatographic area percentage.",
        )
    if k == "reaction_success":
        hit = (
            json.loads(r["source_metadata_json"])["upstream_labels"]
            if i == 13
            else json.loads(r["targets_json"])["binary"]
        )
        return example(
            r,
            fields,
            {"Recorded hit label": hit},
            "The reference is the source binary label. The model predicts a probability.",
        )
    fields_b, measured_b = joined_settings(i, b)
    shared = {key: v for key, v in fields.items() if fields_b.get(key) == v}
    different = [
        {key: v for key, v in f.items() if key not in shared}
        for f in (fields, fields_b)
    ]
    if not all(different) or not any(
        key in shared for key in ("Substrate", "Reactants")
    ):
        raise ValueError(f"Invalid condition pair for {i}")
    panel = {**shared, "Setting A": different[0], "Setting B": different[1]}
    outputs = {"A": measured, "B": measured_b}
    if k == "condition_ranking":
        a, b_val = [Decimal(n.split("%")[0]) for n in outputs.values()]
        outputs["Reference order"] = (
            "A > B" if a > b_val else "B > A" if b_val > a else "A = B"
        )
        note = "Two settings from the same panel. Hide both responses when ranking."
        if i == 14:
            note += " Verify wavelength compatibility before scoring."
    else:
        note = "Two candidate wells at the first selection. The model chooses a well. Only its measured response is revealed. There is no labeled next choice."
    return example(r, panel, outputs, note, extra=[b])


def project(i, task, selected):
    r = selected[0]
    x = json.loads(r.get("inputs_json") or "{}")
    y = json.loads(r.get("targets_json") or "{}")
    if task == "atom_mapping":
        label = locator(r)
        note = "The shared numbers in the reference identify corresponding atoms."
        if i == 1:
            label = f"BRENDA · {r['original_id']} · {label}"
            note = "The carbon next to oxygen maps to the carbonyl carbon. Consistent renumbering preserves the answer."
        if i == 70:
            note = "Repeated labels can mark equivalence classes in this source."
        return example(
            r,
            {"Input": r.get("rxn") or r["reactions"]},
            {"Reference": r["ground_truth"]},
            note,
            label=label,
        )
    if i == 6:
        return example(
            r,
            pick(r, "rxn", "system", "assay"),
            {"Activity": r["activity"]},
            "The source defines a binary activity threshold for each system.",
        )
    if i in (7, 8, 9):
        fields = pick(r, "reactants", "products")
        if i == 8:
            return example(
                r,
                fields,
                {"Action sequence": r["action_sequence"]},
                "This is the curated action string. The source uses placeholders for materials and conditions.",
            )
        roles = (
            ("agents", "solvents")
            if i == 7
            else (
                "agents",
                "reagents",
                "catalysts",
                "ligands",
                "bases",
                "additives",
                "solvents",
            )
        )
        return example(
            r, fields, pick(r, *roles), "Only populated source roles are shown."
        )
    if i in (10, 30):
        outputs = {"Electron moves": json.loads(r["electron_path_json"])}
        if i == 30:
            offsets = json.loads(r["native_index_json"])["arrow_offsets"]
            outputs["Step boundaries"] = offsets
        return example(
            r,
            {"Mapped reaction": r["reaction_smiles"]},
            outputs,
            "Each move records a type and the atom labels of its donor and acceptor.",
        )
    if i == 12:
        return example(
            r,
            {"Substrate": r["substrate_smiles"]},
            {"Observed site indices": r["observed_site_indices"]},
            "Indices start at zero in the supplied substrate atom order.",
        )
    if i == 53 and task == "yield_conversion":
        # Use the same pre-AL record as the earlier Minot illustration.
        r = selected[2]
        fields, pct = joined_settings(56, r)
        return example(
            r,
            fields,
            {
                "Total monoborylation conversion": f"{json.loads(r['targets_json'])['sum_mono_bo_conv']} = {pct} total"
            },
            "Catalyst and ligand share one input block. This well has no individual product yields.",
        )
    if i in (13, 14, 53, 54, 55, 56, 58):
        return screen(i, task, selected)
    if i == 15:
        return example(
            r,
            pick(r, "reactants", "reagents", "products"),
            {"Patent yield": r["yield_pct"] + "%"},
        )
    if i in (16, 17, 18):
        name = {16: "kcat", 17: "Ki", 18: "Km"}[i]
        return example(
            r,
            {
                "Inhibitor" if i == 17 else "Substrate": r["substrate_smiles"],
                "Enzyme sequence": r["enzyme_sequence"],
            },
            {
                "log₁₀ " + name: r["target_log10_brenda_record"],
                "Source value": f"{r['native_brenda_record_value']} {r['intended_native_unit']}",
            },
        )
    if i == 20:
        return example(
            r,
            pick(
                r,
                "mutations_native",
                "assay_technique",
                "fitness_type",
                "parent_sequence",
                "variant_sequence",
                "reaction_smiles",
            ),
            pick(
                r,
                "fitness_delta_native",
                "fitness_value_native",
                "parent_fitness_median_native",
            ),
            "The target is the variant measurement minus its parent median.",
            label=f"{r['source_member']} · row index {r['native_csv_row_index']}",
        )
    if i == 21:
        labels = json.loads(r["residue_labels_json"])
        return example(
            r,
            {
                "Enzyme sequence": r["enzyme_sequence"],
                "Participants": json.loads(r["reaction_compounds_json"]),
            },
            {"Annotated residues": [j for j, v in enumerate(labels, 1) if int(v) == 1]},
            "Positions are one-based indices of the positive labels in the released vector.",
        )
    if i == 22:
        return example(
            r,
            {"Molecule signature": r["reaction_molecule_smiles"]},
            {"One documented positive sequence": r["enzyme_sequence"]},
            "This is one query–sequence association from the retrieval collection.",
        )
    if i == 23:
        return example(
            r,
            pick(
                r,
                "reactant_smiles",
                "intended_product_smiles",
                "catalyst_metal_fractions",
                "temperature_C",
                "duration_hours",
            ),
            {"Benzaldehyde": str(r["side_product_yield_percent"]["O=Cc1ccccc1"]) + "%"},
            "Reported fitted fraction of three species. The release unit description needs correction.",
        )
    if i == 24:
        return example(
            r,
            pick(
                r,
                "precursor_formulas",
                "intended_target_formulas",
                "synthesis_condition_context",
            ),
            {"Reported impurities": r["reported_impurity_formulas"]},
            "Conditions are linked at the publication level.",
        )
    if i == 25:
        return example(
            r,
            x,
            {"Recorded catalyst": y["catalyst_smiles"]},
            "The desired interval is provided. The observed response is hidden.",
        )
    if i in (26, 27):
        fields = {
            "Passage " + str(j): p["text"]
            for j, p in enumerate(x["passages"], 1)
            if p["text"]
        }
        if i == 26:
            fields["Candidate record"] = x["candidate_record"]
        return example(r, fields, y, label=r["parent_group"] + " · " + locator(r))
    if i == 28:
        return example(
            r,
            x,
            {"Supporting PubMed IDs": y["relevant_document_ids"]},
            "The query is ranked against the fixed document collection.",
        )
    if i == 29:
        return example(
            r,
            pick(
                x,
                "startingmat_1_smiles",
                "reagent_1_smiles",
                "catalyst_1_smiles",
                "ligand_1_smiles",
                "solvent_1_smiles",
            ),
            {"Hit label after selection": y["native_hit_label"]},
            "One measured candidate. Its outcome becomes available only when selected.",
        )
    if i in (32, 33):
        return example(
            r,
            pick(
                r,
                "elements",
                "atomic_numbers",
                "reactant_positions_A",
                "product_positions_A",
            ),
            pick(r, "ts_positions_A"),
            "All coordinate arrays use the same atom order and are in angstroms.",
        )
    if i == 34:
        import h5py

        path = ROOT / "archive/datasets/raw/coverage/physics/Transition1x.h5"
        with h5py.File(path, "r") as h:
            pos, energy, force = [
                h[r[k + "_path"]][0].tolist()
                for k in ("positions", "energies", "forces")
            ]
        if len(pos) != len(force) or len(pos) != len(json.loads(r["atomic_numbers"])):
            raise ValueError("Transition1x atom counts differ")
        return example(
            r,
            {"Atomic numbers": r["atomic_numbers"], "Coordinates (Å)": pos},
            {"Energy (eV)": energy, "Forces (eV/Å)": force},
            "Values from frame 0 of the archived HDF5 trajectory. The release stores paths to these arrays.",
            label=r["trajectory_id"] + " · frame 0",
        )
    if i in (35, 51, 52):
        fields = pick(r, "reaction_smiles", "solvent", "temperature_K")
        if i == 35:
            target = {
                "activation_barrier": ["barrier"],
                "reaction_energetics": ["deltaHrxn", "deltaHrxn298", "deltaGrxn298"],
                "reaction_rates": ["log10_k_298"],
            }[task]
        else:
            target = [
                "activation_free_energy_kcal_mol"
                if task == "activation_barrier"
                else "reaction_free_energy_kcal_mol"
            ]
        return example(r, fields, pick(r, *target))
    if i in (37, 38, 39, 40):
        fields = pick(
            r,
            "feed_temperature_C",
            "reaction_temperature_C",
            "WHSV_per_hour",
            "catalyst_to_oil_ratio",
            "feed_molecular_composition",
        )
        target = (
            "coke_mass_percent"
            if task == "process_impact_assessment"
            else "product_molecular_composition"
            if i == 37
            else "product_bulk_properties"
        )
        return example(
            r,
            fields,
            pick(r, target),
            ""
            if i == 37
            else "Source column names are preserved. In the pilot data, the second temperature and WHSV fields encode catalyst temperature and reaction time.",
        )
    if i in (48, 49):
        return example(
            r,
            pick(r, "Qg", "Ql", "C", "T", "PP", "t", "SA", "FV"),
            pick(r, "Yield", "STY"),
            "Values use the archived mass convention."
            if i == 49
            else "Yield is a percentage. STY is in g L⁻¹ h⁻¹.",
        )
    if i == 57:
        b = selected[1]
        if x["substrate_smiles"] != json.loads(b["inputs_json"])["substrate_smiles"]:
            raise ValueError("Expected the same substrate in both regioisomer examples")
        return example(
            r,
            {"Substrate": x["substrate_smiles"]},
            {
                "Recorded product 1": y["product_smiles"],
                "Recorded product 2": json.loads(b["targets_json"])["product_smiles"],
            },
            "No well IDs or product ratios are supplied. Neither product can be assigned the 87% conversion.",
            extra=[b],
        )
    if i in (59, 60):
        if task == "product_distribution":
            return example(
                r, x, y, "Values are fractions. SM is the remaining starting material."
            )
        b = selected[1]
        return example(
            r,
            {"Setting A": x, "Setting B": json.loads(b["inputs_json"])},
            {
                "Recorded responses A": y,
                "Recorded responses B": json.loads(b["targets_json"]),
            },
            (
                "Two points from different ramps. Reveal the entire selected ramp together."
                if i == 60
                else "Two observed points. The objective uses their measured responses and operating settings."
            )
            + " There is no single reference next action.",
            extra=[b],
        )
    if 61 <= i <= 65:
        fields = {
            k: v
            for k, v in x.items()
            if not k.startswith("product") and v is not None and v != ""
        }
        return example(
            r,
            fields,
            {"Absolute ee": str(y.get("abs_ee", y.get("p1_ee"))) + "%"},
            "The recorded product and any energy derived from ee are withheld.",
        )
    if 72 <= i <= 79:
        labels = (
            ("ec1", "ec2", "ec3")
            if i == 72
            else ("label_0", "label_1", "label_2")
            if i == 75
            else ("label",)
        )
        if task == "reaction_clustering":
            b = selected[1]
            return example(
                r,
                {"Reaction A": r["rxn"], "Reaction B": b["rxn"]},
                {
                    "Evaluation labels A": pick(r, *labels),
                    "Evaluation labels B": pick(b, *labels),
                },
                "Two examples from the collection. The model supplies cluster IDs. These labels are used only for scoring.",
                extra=[b],
            )
        return example(r, {"Reaction": r["rxn"]}, pick(r, *labels))
    if i == 84:
        return example(
            r,
            {
                "Substrate side": unmapped(r["aam"].split(">")[0]),
                "Enzyme identity vector": r["onehot"],
            },
            {"Absorbance at 650 nm": r["Conversion"]},
            "The field named Conversion contains optical density.",
        )
    if 80 <= i <= 88:
        target = {
            "activation_barrier": "ea",
            "reaction_energetics": "dh",
            "reaction_rates": "lograte",
        }[task]
        unit = "eV" if i == 85 else "log₁₀ units" if i == 83 else "kcal/mol"
        return example(r, {"Reaction": r["aam"]}, {target: r[target] + " " + unit})
    if 89 <= i <= 92:
        return example(
            r,
            {"Incomplete equation": r["rxn"]},
            {"Reference completion": r["ground_truth"]},
        )
    if i == 93:
        return example(
            r, {"Recorded endpoints": r["rxn"]}, {"Reagent inventory": r["reagent"]}
        )
    if i in (94, 95):
        left, _, right = r["aam"].split(">")
        if task == "reaction_center":

            def bond_map(side):
                return {
                    tuple(
                        sorted(
                            (
                                b.GetBeginAtom().GetAtomMapNum(),
                                b.GetEndAtom().GetAtomMapNum(),
                            )
                        )
                    ): b.GetBondTypeAsDouble()
                    for b in Chem.MolFromSmiles(side).GetBonds()
                }

            before, after = bond_map(left), bond_map(right)
            changed = {
                p for p in before.keys() | after.keys() if before.get(p) != after.get(p)
            }
            if changed != {(6, 11), (6, 8)} or r["rc"] != "[(6, 11), (6, 8)]":
                raise ValueError(
                    "Selected center labels no longer match their mapped endpoints"
                )
            return example(
                r,
                {"Reactant side with source atom identifiers": left},
                {"Stored changed pairs": r["rc"]},
                "In this record the bond between 6 and 11 disappears and a bond between 6 and 8 forms. Other rows still need an indexing check.",
            )
        reagents = {"Reactants": unmapped(left)}
        products = {"Products": unmapped(right)}
        if task == "forward_prediction":
            return example(
                r,
                reagents,
                products,
                "Both sides are canonicalized separately with atom numbers removed.",
            )
        return example(
            r,
            products,
            reagents,
            "Both sides are canonicalized separately with atom numbers removed.",
        )
    raise ValueError((i, task))


def attach_examples(tasks):
    tables = {r["number"]: r for r in snapshot()["tables"]}
    reg, _ = registry()
    selected = {}
    for i in sorted({i for task in tasks for i in task["tables"]}):
        f = reg[tables[i]["id"]]["files"][0]
        selected[i] = choose(i, records(RELEASE / f["path"]))
    for t in tasks:
        i = t["tables"][0]
        data = selected[i]
        if t["id"] == "53-yield_conversion":
            data = selected[56]
        t["example"] = project(i, t["task"], data)
