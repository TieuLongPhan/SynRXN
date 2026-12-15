# SynRXN 2.0.0 proposed benchmark metrics

**81 tables · 115 entries · 35 task definitions** · [Explore inputs, outputs and metrics](tasks.html)

The [workbook](SynRXN-2.0.0-scope.xlsx) has one row per entry on the **Metrics** sheet. It gives the primary metric, direction, unit, secondary metrics, scoring rule and any metrics found in the source review. The **Evaluations** sheet includes the proposed baselines and the ten additional entries recommended for local use.

Of the 115 entries, **56** have a source protocol with reported metrics and **59** have no matching source metric in the review. A published protocol may use a different endpoint, split or population. Check the **Evidence** sheet before comparing scores. No models were run for this plan.

| Group | Entries | With source metrics | Primary measures |
|---|---:|---:|---|
| [Regression](#regression) | 42 | 26 | MAE in the measured unit, separately by endpoint |
| [Structured prediction](#structured-prediction) | 28 | 13 | Reference agreement, exact recovery, F1 or action edit distance |
| [Classification](#classification) | 15 | 13 | Macro F1 or average precision |
| [Retrieval and ranking](#retrieval-and-ranking) | 11 | 1 | Recall, hit rate or observed regret |
| [Clustering](#clustering) | 8 | 0 | Adjusted Rand index |
| [Experiment selection](#experiment-selection) | 8 | 2 | Recovery, regret, objective or prediction error by budget |
| [3D structure and potential](#3d-structure-and-potential) | 3 | 1 | Aligned RMSD or separate energy and force errors |
| **Total** | **115** | **56** | |

## Which entries can be scored?

| Use | Entries | Interpretation |
|---|---:|---|
| Proposed | 82 | A metric and target are identified. Freeze the split, eligible records and implementation before comparing models. |
| External | 3 | Score OrgAIcat tables 63–65 separately after model selection. |
| Check first | 24 | Complete the specified repair or verification. See the protocol in the workbook. |
| Historical | 2 | Restrict RGD1 (87) and Complex (89) to archived comparisons while the source issues remain open. |
| Support | 4 | FCC tables 39 and 40 each supply two training or validation entries. Use their errors as diagnostics only. |

This leaves 111 entries outside training and validation support, including the two historical comparisons. Some evaluations share the same experiments or targets. In particular, FCC coke yield also appears in the reactor response vector. Coordinate the splits using the **Shared records** sheet. Avoid averaging across incompatible quantities.

## Scoring conventions

- **Eligibility and coverage.** Freeze eligible test IDs before scoring. Report exclusions, successes, failures and valid predictions divided by eligible cases. Count missing or invalid top-k lists as misses. For continuous outputs, show valid-only error and coverage together. Require full coverage for a direct error comparison.
- **Units and direction.** ↓ means lower is better and ↑ means higher is better. MAE averages absolute errors. RMSE is the square root of the mean squared error (MSE). Multiply errors on 0–1 fractions by 100 only when reporting percentage points. Preserve the recorded log base and physical unit for rate and kinetic targets.
- **Classification.** Use non-interpolated average precision, summing precision times each increase in recall. Report prevalence and flag single-class panels. Macro F1 averages class F1 equally. Micro F1 pools true positives, false positives and false negatives before computing F1. The structured prediction rows express F1 as a percentage.
- **Matching.** Count an exact top-k hit if any of the first k predictions matches an accepted answer. Recall@k divides the recovered known positives by all known positives for each query, then averages queries equally. For mapping, report reference agreement among valid maps and the valid fraction of all eligible inputs. See the [BRENDA example](../source-review-1.5.0.md#brenda-atom-mapping).
- **Ranking.** Regret@k is the best measured response in a panel minus the best response among the first k recommendations. Use panels with at least two distinct settings and a varying response. Count flat and undersized panels separately. Resolve tied predictions independently of outcomes. Average panels equally.
- **Experiment selection.** B is the acquisition budget. Freeze budgets, initial observations, seed list and repeat policy before evaluation. Compare with random selection under the same budget. Reveal only selected outcomes. Count each attempted well, setting or ramp in the specified unit. For regret@B, subtract the best value revealed by B from the best measured value in that panel. Report results across seeds at each budget. The rank cutoffs are proposals. Set the budget grid for each campaign before testing.
- **Sources.** Table numbers follow the [1.5.0 register](../source-review-1.5.0.md#table-register). [Minot conversion](minot-benchmark.md) pools tables 53–56 once. Ranking, success and experiment selection retain their campaign-specific entries. The [yield guide](yield-benchmarks.md) specifies test populations and the fraction-to-percentage-point conversion.

## Regression

| Table | Dataset | Evaluation | Primary metric | Unit or scale | Use |
|---|---|---|---|---|---|
| 13 | NCS 2026 / BH-HTE-OOD yield collection | BH cohort response | Assay response MAE ↓ | percentage points | Proposed |
| 14 | HiTEA assay responses | UV area response | UV area MAE ↓ | percentage points | Check first |
| 15 | USPTO patent yield benchmark | Patent yield | Yield MAE ↓ | percentage points | Proposed |
| 16 | BRENDA kcat records | Turnover number kcat | Log₁₀ kcat MAE ↓ | log₁₀ units | Proposed |
| 17 | BRENDA Ki records | Inhibition constant Ki | Log₁₀ Ki MAE ↓ | log₁₀ units | Proposed |
| 18 | BRENDA Km records | Michaelis constant Km | Log₁₀ Km MAE ↓ | log₁₀ units | Proposed |
| 20 | EnzEng mutation effects | Mutation effects | Within-assay change MAE ↓ | native assay units | Check first |
| 23 | PBA benzaldehyde side products | Benzaldehyde abundance | Benzaldehyde fraction MAE ↓ | percentage points | Check first |
| 35 | QuantumPioneer HAT kinetics | Activation barrier | Barrier MAE ↓ | kcal/mol | Proposed |
| 35 | QuantumPioneer HAT kinetics | Reaction energetics | Enthalpy and free energy MAE ↓ | kcal/mol | Proposed |
| 35 | QuantumPioneer HAT kinetics | Computed rate at 298 K | Log₁₀ rate MAE ↓ | log₁₀ units | Proposed |
| 37 | FCC laboratory source data | Reactor response | Product fraction MAE ↓ | mol/mol | Proposed |
| 38 | FCC pilot test data | Coke yield | Coke MAE ↓ | wt% points | Check first |
| 38 | FCC pilot test data | Reactor response | Per-endpoint MAE ↓ | wt% points | Check first |
| 39 | FCC pilot training data | Coke yield (diagnostic) | Coke MAE ↓ | wt% points | Support |
| 39 | FCC pilot training data | Reactor response (diagnostic) | Per-endpoint MAE ↓ | wt% points | Support |
| 40 | FCC pilot validation data | Coke yield (diagnostic) | Coke MAE ↓ | wt% points | Support |
| 40 | FCC pilot validation data | Reactor response (diagnostic) | Per-endpoint MAE ↓ | wt% points | Support |
| 48 | Reac-Discovery case study 1 | Reactor response | Yield MAE ↓ | percentage points | Proposed |
| 49 | Reac-Discovery case study 2 | Reactor response | Yield MAE ↓ | percentage points | Check first |
| 51 | Cycloaddition activation and reaction free energies in water | Activation barrier | Activation ΔG‡ MAE ↓ | kcal/mol | Proposed |
| 51 | Cycloaddition activation and reaction free energies in water | Reaction energetics | Reaction ΔG MAE ↓ | kcal/mol | Proposed |
| 52 | SNAr activation free energies with solvent and temperature | Activation barrier | Activation ΔG‡ MAE ↓ | kcal/mol | Proposed |
| 53–56 | Minot combined LC–MS screen | Monoborylation conversion | Conversion MAE ↓ | percentage points | Proposed |
| 58 | Cernak C–N coupling screen | Desired-product UPLC yield | Desired-product yield MAE ↓ | percentage points | Proposed |
| 59 | Catechol flow conditions | Product distribution | Component MAE ↓ | fraction | Proposed |
| 60 | Claisen flow conditions | Product distribution | Component MAE ↓ | fraction | Check first |
| 61 | OrgAIcat aldol reactions | Enantiomeric excess | Absolute ee MAE ↓ | ee percentage points | Proposed |
| 62 | OrgAIcat Michael additions | Enantiomeric excess | Absolute ee MAE ↓ | ee percentage points | Proposed |
| 63 | OrgAIcat in-house acetone validation | Enantiomeric excess | Absolute ee MAE ↓ | ee percentage points | External |
| 64 | OrgAIcat in-house hydroxyacetone validation | Enantiomeric excess | Absolute ee MAE ↓ | ee percentage points | External |
| 65 | OrgAIcat literature aldol validation | Enantiomeric excess | Absolute ee MAE ↓ | ee percentage points | External |
| 80 | B97-D3 activation and reaction energies (legacy b97xd3 key) | Activation barrier | Barrier MAE ↓ | kcal/mol | Proposed |
| 80 | B97-D3 activation and reaction energies (legacy b97xd3 key) | Reaction energetics | Reaction enthalpy MAE ↓ | kcal/mol | Proposed |
| 81 | E2 activation energies | Activation barrier | Barrier MAE ↓ | kcal/mol | Proposed |
| 82 | E2/SN2 activation energies | Activation barrier | Barrier MAE ↓ | kcal/mol | Proposed |
| 83 | Reaction log rates | Reaction rate | Log₁₀ rate MAE ↓ | log₁₀ units | Proposed |
| 84 | Phosphatase assay responses | Phosphate-release absorbance | Absorbance MAE ↓ | OD at 650 nm | Proposed |
| 85 | RAD-6 reaction enthalpies | Reaction energetics | Reaction energy MAE ↓ | eV | Proposed |
| 86 | RDB7 activation energies | Activation barrier | Barrier MAE ↓ | kcal/mol | Proposed |
| 87 | RGD1 activation energies | Activation barrier | Barrier MAE ↓ | kcal/mol | Historical |
| 88 | SN2 activation energies | Activation barrier | Barrier MAE ↓ | kcal/mol | Proposed |

## Structured prediction

| Table | Dataset | Evaluation | Primary metric | Unit or scale | Use |
|---|---|---|---|---|---|
| 1 | BRENDA balanced atom mappings | Atom correspondence | Reference map agreement ↑ | % | Proposed |
| 2 | EHreact atom mappings | Atom correspondence | Reference map agreement ↑ | % | Proposed |
| 3 | EnzymeMap atom mapping | Atom correspondence | Reference map agreement ↑ | % | Proposed |
| 4 | FlowER composite atom mappings | Atom correspondence | Reference map agreement ↑ | % | Check first |
| 5 | FlowER elementary atom mappings | Atom correspondence | Reference map agreement ↑ | % | Check first |
| 7 | ORDerly condition-prediction benchmark | Recorded recipe recovery | Condition micro F1 ↑ | % | Proposed |
| 8 | OpenExp experimental procedure benchmark | Procedure generation | Normalized action edit distance ↓ | 0–1 | Proposed |
| 9 | ORD high-throughput condition benchmark | Recorded recipe recovery | Condition micro F1 ↑ | % | Check first |
| 10 | SynEPD polar mechanism annotations | Electron-flow prediction | Top-1 path recovery ↑ | % | Proposed |
| 12 | RegioSQM experimental EAS sites | Regioselectivity | Exact site-set recovery ↑ | % | Proposed |
| 26 | EnzChemRED controlled curation cases | Missing relation repair | Correction F1 ↑ | % | Proposed |
| 27 | EnzChemRED source documents | Literature extraction | Relation micro F1 ↑ | % | Proposed |
| 30 | M-CSA observed-start complete mechanisms | Electron-flow prediction | Top-1 path recovery ↑ | % | Check first |
| 57 | Minot borylation regioselectivity | Regioisomer recovery | Top-1 recorded product recovery ↑ | % | Proposed |
| 68 | E. coli atom mapping | Atom correspondence | Reference map agreement ↑ | % | Proposed |
| 69 | Golden atom-mapping set | Atom correspondence | Reference map agreement ↑ | % | Proposed |
| 70 | Recon3D atom mapping | Atom correspondence | Reference map agreement ↑ | % | Proposed |
| 71 | USPTO 3K atom mapping | Atom correspondence | Reference map agreement ↑ | % | Proposed |
| 89 | Complex reaction rebalancing | Equation completion | Exact completion match ↑ | % | Historical |
| 90 | Missing both sides rebalancing | Equation completion | Exact completion match ↑ | % | Proposed |
| 91 | Missing non-carbon rebalancing | Equation completion | Exact completion match ↑ | % | Proposed |
| 92 | Missing one side rebalancing | Equation completion | Exact completion match ↑ | % | Proposed |
| 93 | USPTO-500 reagent prediction | Recorded recipe recovery | Reagent micro F1 ↑ | % | Proposed |
| 94 | USPTO-50K synthesis | Forward synthesis | Top-1 product recovery ↑ | % | Check first |
| 94 | USPTO-50K synthesis | Retrosynthesis | Top-1 precursor recovery ↑ | % | Check first |
| 95 | USPTO-MIT synthesis | Forward synthesis | Top-1 product recovery ↑ | % | Check first |
| 95 | USPTO-MIT synthesis | Reaction center | Changed-pair micro F1 ↑ | % | Check first |
| 95 | USPTO-MIT synthesis | Retrosynthesis | Top-1 precursor recovery ↑ | % | Check first |

## Classification

| Table | Dataset | Evaluation | Primary metric | Unit or scale | Use |
|---|---|---|---|---|---|
| 6 | EHreact reaction activity | Enzyme activity | Average precision ↑ | 0–1 | Proposed |
| 13 | NCS 2026 / BH-HTE-OOD yield collection | Experimental success | Average precision ↑ | 0–1 | Proposed |
| 21 | M-CSA reference active sites | Catalytic residue prediction | Protein-macro average precision ↑ | 0–1 | Proposed |
| 53 | Minot borylation AL1 | Experimental success | Average precision ↑ | 0–1 | Proposed |
| 54 | Minot borylation AL2 | Experimental success | Average precision ↑ | 0–1 | Proposed |
| 55 | Minot borylation AL3 | Experimental success | Average precision ↑ | 0–1 | Proposed |
| 56 | Minot borylation pre-AL | Experimental success | Average precision ↑ | 0–1 | Proposed |
| 72 | ECReact classification | Reaction classification | Macro F1 ↑ | 0–1 | Proposed |
| 73 | Schneider balanced classification | Reaction classification | Macro F1 ↑ | 0–1 | Proposed |
| 74 | Schneider unbalanced classification | Reaction classification | Macro F1 ↑ | 0–1 | Check first |
| 75 | SynTemp hierarchical classification | Reaction classification | Macro F1 ↑ | 0–1 | Proposed |
| 76 | Balanced template classification | Reaction classification | Macro F1 ↑ | 0–1 | Proposed |
| 77 | Unbalanced template classification | Reaction classification | Macro F1 ↑ | 0–1 | Proposed |
| 78 | USPTO-50K balanced classification | Reaction classification | Macro F1 ↑ | 0–1 | Proposed |
| 79 | USPTO-50K unbalanced classification | Reaction classification | Macro F1 ↑ | 0–1 | Proposed |

## Retrieval and ranking

| Table | Dataset | Evaluation | Primary metric | Unit or scale | Use |
|---|---|---|---|---|---|
| 13 | NCS 2026 / BH-HTE-OOD yield collection | Measured condition ranking | Mean regret@1 ↓ | percentage points | Proposed |
| 14 | HiTEA assay responses | Measured condition ranking | Mean regret@1 ↓ | percentage points | Check first |
| 22 | ReactZyme enzyme–reaction retrieval | Enzyme retrieval | Recall@10 ↑ | % | Check first |
| 24 | Solid-state reported impurity phases | Reported impurity phases | Formula recall@5 ↑ | % | Check first |
| 25 | CatDRX / ORD component design | Recorded catalyst recovery | Catalyst hit rate@5 ↑ | % | Check first |
| 28 | EnzChemRED precedent queries | Precedent retrieval | Recall@10 ↑ | % | Proposed |
| 53 | Minot borylation AL1 | Measured condition ranking | Mean regret@1 ↓ | percentage points | Proposed |
| 54 | Minot borylation AL2 | Measured condition ranking | Mean regret@1 ↓ | percentage points | Proposed |
| 55 | Minot borylation AL3 | Measured condition ranking | Mean regret@1 ↓ | percentage points | Proposed |
| 56 | Minot borylation pre-AL | Measured condition ranking | Mean regret@1 ↓ | percentage points | Proposed |
| 58 | Cernak C–N coupling screen | Measured condition ranking | Mean regret@1 ↓ | percentage points | Proposed |

## Clustering

| Table | Dataset | Evaluation | Primary metric | Unit or scale | Use |
|---|---|---|---|---|---|
| 72 | ECReact classification | Reaction clustering | Adjusted Rand index ↑ | index | Proposed |
| 73 | Schneider balanced classification | Reaction clustering | Adjusted Rand index ↑ | index | Proposed |
| 74 | Schneider unbalanced classification | Reaction clustering | Adjusted Rand index ↑ | index | Check first |
| 75 | SynTemp hierarchical classification | Reaction clustering | Adjusted Rand index ↑ | index | Proposed |
| 76 | Balanced template classification | Reaction clustering | Adjusted Rand index ↑ | index | Proposed |
| 77 | Unbalanced template classification | Reaction clustering | Adjusted Rand index ↑ | index | Proposed |
| 78 | USPTO-50K balanced classification | Reaction clustering | Adjusted Rand index ↑ | index | Proposed |
| 79 | USPTO-50K unbalanced classification | Reaction clustering | Adjusted Rand index ↑ | index | Proposed |

## Experiment selection

| Table | Dataset | Evaluation | Primary metric | Unit or scale | Use |
|---|---|---|---|---|---|
| 29 | Minot substrate-scope campaigns | Substrate-scope discovery | Substrate hit recovery@B ↑ | % | Proposed |
| 53 | Minot borylation AL1 | Experiment selection | Mean observed regret@B ↓ | percentage points | Proposed |
| 54 | Minot borylation AL2 | Experiment selection | Mean observed regret@B ↓ | percentage points | Proposed |
| 55 | Minot borylation AL3 | Experiment selection | Mean observed regret@B ↓ | percentage points | Proposed |
| 56 | Minot borylation pre-AL | Experiment selection | Mean observed regret@B ↓ | percentage points | Proposed |
| 58 | Cernak C–N coupling screen | Experiment selection | Mean observed regret@B ↓ | percentage points | Proposed |
| 59 | Catechol flow conditions | Experiment selection | Best scalar objective@B ↑ | objective units | Proposed |
| 60 | Claisen flow conditions | Experiment selection | Yield MSE after B ramps ↓ | fraction² | Check first |

## 3D structure and potential

| Table | Dataset | Evaluation | Primary metric | Unit or scale | Use |
|---|---|---|---|---|---|
| 32 | OrgReact endpoint / TS triplets | Transition-state geometry | Mean aligned RMSD ↓ | Å | Proposed |
| 33 | Transition1x endpoint / TS triplets | Transition-state geometry | Mean aligned RMSD ↓ | Å | Proposed |
| 34 | Transition1x reactive trajectories | Energies and forces | Energy MAE and force MAE ↓ | eV and eV/Å | Check first |
