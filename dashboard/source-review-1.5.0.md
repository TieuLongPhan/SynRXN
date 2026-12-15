# SynRXN 1.5.0 source review

14 December 2026 · 95 source tables · 133 task assignments · 12 families

[Verification instructions and evidence scope](review/README.md) · [Offline dashboard](review/index.html) (open locally after checkout)

The benchmark scope excludes the two OrgAIcat validation tables. All 148 OrgAIcat rows remain in the release. The other 93 tables cover 131 task assignments, including both FlowER tables for manual repair.

The [evaluation plan](review/yield-benchmarks.md) has 128 benchmark entries after combining the four Minot yield assignments into one conversion benchmark. In the standard two-sided reaction SMILES track, 55 entries use a released reaction string and 5 assemble one from supplied structures. The other [68 entries use task-specific inputs](review/task-specific-inputs.md), including molecular ingredients, protein sequences, spectra, and incomplete reaction equations.

## Excluded from benchmarking

Both OrgAIcat workbooks match their SynRXN tables. Some measurements or experimental identities could not be confirmed against the publications.

| Table | Workbook | Scope | Evidence |
|---|---|---:|---|
| 66 · Case 24 | [Michael validation](https://raw.githubusercontent.com/DeepSynthesis/orgaicat/9ba285de6e2c5dfe0373e2815b90cd8b7a166632/data/validation_data/validation_new_literature_michael.xlsx) | All 109 rows | The review could not confirm 42 original measurements for the corresponding catalyst and product pairs. |
| 67 | [Virtual Chemist validation](https://raw.githubusercontent.com/DeepSynthesis/orgaicat/9ba285de6e2c5dfe0373e2815b90cd8b7a166632/data/validation_data/validation_virtual_chemist.xlsx) | All 39 rows | Eleven rows differ from the published evidence. Independence from training data remains unverified. |

For Virtual Chemist, review workbook rows 5, 9, 12, 13, 17, 31, 35, 36, 38, 39 and 40. In row 31, two different catalyst structures are associated with the same 67% enantiomeric excess. In row 35, a reported value above 99% was stored as exactly 99%. See the [published comparison supplement](https://static-content.springer.com/esm/art%3A10.1038%2Fs41929-020-0468-3/MediaObjects/41929_2020_468_MOESM1_ESM.pdf).

## Two tables retained with open source checks

On 15 December 2026, the decision was to keep tables 87 and 89 in the release. Their source reviews remain incomplete, and benchmark eligibility is still open.

- **87 · RGD1** — All 353,984 rows match the historical benchmark. The corrected deposit uses the opposite reaction direction for 86,646 barrier values. The review also found 188 rows without a matching channel and 244 with ambiguous channel IDs.
- **89 · Complex** — The review found 88 discrepancies among 1,748 reaction balancing records. Some links to the original reactions and the validity of the completed equations remain unresolved.

## BRENDA atom mapping

**Table 1 · Keep for reference agreement and valid mapping coverage.** The 3,138 reactions come from BRENDA records marked as IUBMB reactions. SynKit expands partial atom correspondences into complete maps. The distinction that matters for evaluation is where those partial correspondences come from.

### How the reference maps were built

1. **Recover the reaction.** The [BRENDA query](https://github.com/TieuLongPhan/SynRXN/blob/a7c629a7f48d636a0193c028bb9e8a6943e9de80/script/build_brenda_balanced.py#L171-L211) retrieves substrate and product identities, structures as InChI, and literature links. The builder requires one resolved structure per participant and checks element counts, including hydrogen, and total formal charge. It constructs the unmapped reaction SMILES in `rxn`.
2. **Resolve the atom pairs.** SynKit [can use matching map numbers on both sides](https://github.com/TieuLongPhan/SynKit/blob/cffede867914c89915e24fd86bacd608f4b651d0/synkit/Chem/Reaction/Mapper/chem/smiles.py#L106-L131) as constraints when supplied. In this build, all 3,138 inputs have zero map numbers. The [builder passes `rxn` directly to SynKit](https://github.com/TieuLongPhan/SynRXN/blob/a7c629a7f48d636a0193c028bb9e8a6943e9de80/script/build_brenda_balanced.py#L413-L446). The mapper [refines candidate groups of atoms](https://github.com/TieuLongPhan/SynKit/blob/cffede867914c89915e24fd86bacd608f4b651d0/synkit/Chem/Reaction/Mapper/slap/sequential.py#L297-L336) and [resolves ambiguous matches](https://github.com/TieuLongPhan/SynKit/blob/cffede867914c89915e24fd86bacd608f4b651d0/synkit/Chem/Reaction/Mapper/slap/sequential.py#L180-L222). The partial matches arise during this search. The archived source contains no BRENDA-supplied atom pairs.
3. **Select the reference.** Each explicit atom must have one positive map number, unique on its side and present on the other side. Implicit hydrogens receive no separate labels. Of the valid candidates SynKit returned, the builder stores one with the lowest chemical distance in `ground_truth`. It merges duplicate mapped reactions and combines their source IDs and PubMed links.

For example, BRENDA `I/3429` appears as `r_id=565`. Nitrogen and oxygen each have only one possible partner by element. The two carbons still need to be paired.

| Field | Released value |
|---|---|
| Input · `rxn` | `NCCO>>CC=O.N` |
| Reference · `ground_truth` | `[NH2:1][CH2:2][CH2:3][OH:4]>>[CH3:2][CH:3]=[O:4].[NH3:1]` |

The reference pairs the carbon next to oxygen with the product carbonyl carbon (map 3). The other carbon becomes the methyl carbon (map 2). The map numbers are local labels. Renumbering both sides consistently gives the same answer.

### What the review verified

On 15 December 2026, the review reconstructed all **3,177 contributing source IDs** from the 21 August BRENDA capture. All matched the released inputs. Of the 3,138 distinct reactions, 39 combine two source IDs. All PubMed ID sets matched after aggregation. Every reference passed the one-to-one and element checks. Removing map labels and normalizing hydrogens reproduced both reaction sides for every row. The [archived SynRXN file](../Data/metadata/sources/aam/brenda.json) and the 1.5.0 table have the same SHA-256 digest.

**Proposed scoring.** Give each mapper only `rxn`. Report the share of all 3,138 reactions with a valid complete map and the share of valid predictions that agree with the reference. Compare atom correspondences allowing for symmetry and consistent renumbering. Report failures separately. The table contains only reactions that passed SynKit's mapping checks, so coverage applies to this selected set. Reproducing the SynKit reference is a consistency check. Independent chemical accuracy would require separate evidence for the atom pairs. The review found no published baseline score for this exact table.

## Decisions by original review group

The review recorded 47 tables with no discrepancies, resolved 23 and accepted 19 with notes. These 89 decisions cover source fidelity for the reviewed versions. Benchmark eligibility and model scores require separate evaluation. The original repair review omitted both FlowER tables. Both are retained for manual repair.

| Group | No discrepancy recorded | Resolved | Accepted with notes | Excluded from benchmarking | Retained, review incomplete | Retained for manual repair | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 18 | 0 | 0 | 0 | 0 | 0 | 18 |
| B | 9 | 0 | 0 | 0 | 0 | 0 | 9 |
| C | 0 | 0 | 0 | 0 | 0 | 2 | 2 |
| D | 20 | 0 | 0 | 0 | 0 | 0 | 20 |
| E | 0 | 21 | 19 | 1 | 2 | 0 | 43 |
| F | 0 | 2 | 0 | 1 | 0 | 0 | 3 |
| G | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| All | 47 | 23 | 19 | 2 | 2 | 2 | 95 |

## Table register

Table numbers belong to the 95-table inventory. Case numbers belong to the separate 43-case review. Virtual Chemist was outside that case list. Links open the original SynRXN files at [the inventory revision](https://github.com/TieuLongPhan/SynRXN/tree/f10d1785332d038941b3f95e4dbf87e5e97543ec). Decisions include subsequent local repairs. The accompanying verification code checks the release and records the scope of the evidence.

| Table | Group | Case | Dataset | Rows | Tasks | Decision |
|---:|:---:|---:|---|---:|---|---|
| 1 | B | — | [BRENDA balanced atom mappings](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/aam/brenda/data.csv.gz) | 3,138 | atom mapping | No discrepancy recorded · [Mapping provenance and scoring](#brenda-atom-mapping) |
| 2 | B | — | [EHreact atom mappings](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/aam/ehreact/data.csv.gz) | 939 | atom mapping | No discrepancy recorded |
| 3 | B | — | [EnzymeMap atom mapping](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/aam/enzyme_map/data.csv.gz) | 47,974 | atom mapping | No discrepancy recorded |
| 4 | C | 1 | [FlowER composite atom mappings](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/aam/flower_c/data.csv.gz) | 38,745 | atom mapping | Retained for manual repair |
| 5 | C | 2 | [FlowER elementary atom mappings](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/aam/flower_e/data.csv.gz) | 179,345 | atom mapping | Retained for manual repair |
| 6 | A | — | [EHreact reaction activity](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/classification/ehreact_activity/data.csv.gz) | 1,943 | enzyme activity | No discrepancy recorded |
| 7 | A | — | [ORDerly condition-prediction benchmark](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables-zstd/orderly_condition-01.csv.zst) | 691,105 | condition recovery | No discrepancy recorded |
| 8 | A | — | [OpenExp experimental procedure benchmark](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables-zstd/openexp.csv.zst) | 274,439 | procedure generation | No discrepancy recorded |
| 9 | A | — | [ORD high-throughput condition benchmark](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/sharealike/canonical/condition_sharealike/ord_hte_condition/data.csv.gz) | 123,720 | condition recovery | No discrepancy recorded |
| 10 | A | — | [SynEPD polar mechanism annotations](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/mechanism/synepd_polar/data.csv.gz) | 1,926 | mechanistic prediction | No discrepancy recorded |
| 11 | A | — | [HiTEA chiral-resolution enantiomeric excess](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/selectivity/hitea_chiral_resolution/data.csv.gz) | 50 | enantioselectivity | No discrepancy recorded |
| 12 | A | — | [RegioSQM experimental EAS sites](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/selectivity/regiosqm_eas/data.csv.gz) | 535 | regioselectivity | No discrepancy recorded |
| 13 | A | — | [NCS 2026 / BH-HTE-OOD yield collection](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/yield/buchwald_hartwig_ood/data.csv.gz) | 27,438 | condition ranking, reaction success, yield conversion | No discrepancy recorded |
| 14 | E | 3 | [HiTEA assay responses](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/yield/hitea/data.csv.gz) | 39,546 | condition ranking, yield conversion | Resolved |
| 15 | E | 4 | [USPTO patent yield benchmark](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables-zstd/uspto_yield.csv.zst) | 526,468 | yield conversion | Resolved |
| 16 | A | — | [BRENDA kcat records](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/bio/brenda_record_kcat/data.parquet) | 11,775 | enzyme kinetic parameters | No discrepancy recorded |
| 17 | A | — | [BRENDA Ki records](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/bio/brenda_record_ki/data.parquet) | 5,517 | enzyme kinetic parameters | No discrepancy recorded |
| 18 | E | 5 | [BRENDA Km records](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/bio/brenda_record_km/data.parquet) | 19,676 | enzyme kinetic parameters | Accepted with notes |
| 19 | E | 6 | [EnzEng inverse biocatalyst design](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/bio/enzeng_inverse_biocatalyst_design/data.parquet) | 488 | reaction component design | Accepted with notes |
| 20 | E | 7 | [EnzEng mutation effects](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/bio/enzeng_mutation_effects/data.parquet) | 409,877 | mutation effects | Accepted with notes |
| 21 | D | — | [M-CSA reference active sites](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/bio/mcsa_reference_active_sites/data.parquet) | 969 | active sites | No discrepancy recorded |
| 22 | E | 8 | [ReactZyme enzyme–reaction retrieval](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/bio/reactzyme_retrieval/data.parquet) | 178,463 | enzyme retrieval | Resolved |
| 23 | E | 9 | [PBA benzaldehyde side products](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/impurity/pba_benzaldehyde_side_product/data.jsonl.gz) | 756 | impurity prediction | Resolved |
| 24 | E | 10 | [Solid-state reported impurity phases](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/impurity/solid_state_reported_impurity_phases/data.jsonl.gz) | 7,261 | impurity prediction | Resolved |
| 25 | F | — | [CatDRX / ORD component design](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/sharealike/coverage/knowledge/CatDRX_ORD2025/inverse_components/data.parquet) | 49,876 | reaction component design | Resolved |
| 26 | B | — | [EnzChemRED controlled curation cases](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/knowledge/EnzChemRED2024/curation/data.parquet) | 2,267 | reaction record curation | No discrepancy recorded |
| 27 | E | 11 | [EnzChemRED source documents](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/knowledge/EnzChemRED2024/documents/data.parquet) | 1,210 | literature extraction | Resolved |
| 28 | A | — | [EnzChemRED precedent queries](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/knowledge/EnzChemRED2024/retrieval/data.parquet) | 2,419 | reaction retrieval | No discrepancy recorded |
| 29 | D | — | [Minot substrate-scope campaigns](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/knowledge/MinotScope2026/scope_campaigns/data.parquet) | 6,865 | new reactivity discovery | No discrepancy recorded |
| 30 | E | 12 | [M-CSA observed-start complete mechanisms](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/mechanisms/mcsa_observed_mechanisms/data.parquet) | 278 | mechanistic prediction | Accepted with notes |
| 31 | B | — | [ChemSINDy reference trajectories](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/physics/chemsindy_reference_trajectories/data.csv) | 14 | kinetic parameter inference, reaction network modeling | No discrepancy recorded |
| 32 | B | — | [OrgReact endpoint / TS triplets](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/physics/orgreact_ts_geometry/data.csv) | 9,649 | ts geometry | No discrepancy recorded |
| 33 | B | — | [Transition1x endpoint / TS triplets](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/physics/transition1x_final_ts_geometry/data.csv) | 10,073 | ts geometry | No discrepancy recorded |
| 34 | A | — | [Transition1x reactive trajectories](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/physics/transition1x_reactive_trajectories/data.csv) | 10,073 | reactive potential | No discrepancy recorded |
| 35 | B | — | [QuantumPioneer HAT kinetics](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/physics_rates/quantumpioneer_hAT_kinetics/data.csv) | 166,158 | activation barrier, reaction energetics, reaction rates | No discrepancy recorded |
| 36 | D | — | [CSTR control transitions](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/lgpl/coverage/process/cstr_control_transitions/data.jsonl.gz) | 600 | process control | No discrepancy recorded |
| 37 | A | — | [FCC laboratory source data](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/fcc_lab_source_full/data.jsonl.gz) | 10,000 | reactor scale modeling | No discrepancy recorded |
| 38 | E | 13 | [FCC pilot test data](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/fcc_pilot_test/data.jsonl.gz) | 15 | process impact assessment, reactor scale modeling | Resolved |
| 39 | E | 14 | [FCC pilot training data](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/fcc_pilot_train/data.jsonl.gz) | 48 | process impact assessment, reactor scale modeling | Accepted with notes |
| 40 | E | 15 | [FCC pilot validation data](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/fcc_pilot_validation/data.jsonl.gz) | 12 | process impact assessment, reactor scale modeling | Accepted with notes |
| 41 | D | — | [Low-field NMR yield progress](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/lowfield_nmr_yield_progress/data.jsonl.gz) | 236 | reaction progress monitoring | No discrepancy recorded |
| 42 | D | — | [NMR PMG-284 progress](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/nmr_pmg_284_progress/data.jsonl.gz) | 998 | reaction progress monitoring | No discrepancy recorded |
| 43 | D | — | [PMG-284 NMR spectra](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/nmr_pmg_284_snapshots/data.jsonl.gz) | 999 | analytical interpretation | No discrepancy recorded |
| 44 | D | — | [NMR PMG-287 progress](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/nmr_pmg_287_progress/data.jsonl.gz) | 999 | reaction progress monitoring | No discrepancy recorded |
| 45 | D | — | [PMG-287 NMR spectra](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/nmr_pmg_287_snapshots/data.jsonl.gz) | 1,000 | analytical interpretation | No discrepancy recorded |
| 46 | D | — | [NMR saccharose hydrolysis progress](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/nmr_saccharose_hydrolysis_progress/data.jsonl.gz) | 1,022 | reaction progress monitoring | No discrepancy recorded |
| 47 | D | — | [Sucrose hydrolysis NMR spectra](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/nmr_saccharose_hydrolysis_snapshots/data.jsonl.gz) | 1,023 | analytical interpretation | No discrepancy recorded |
| 48 | D | — | [Reac-Discovery case study 1](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/reac_discovery_cs1/data.jsonl.gz) | 55 | reactor scale modeling | No discrepancy recorded |
| 49 | E | 16 | [Reac-Discovery case study 2](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/process/reac_discovery_cs2/data.jsonl.gz) | 58 | reactor scale modeling | Accepted with notes |
| 50 | E | 17 | [LiPRED solution activation Gibbs free energies](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/solution_barriers/lipred_solution_activation_gibbs/data.csv) | 4,514 | activation barrier | Accepted with notes |
| 51 | E | 18 | [Cycloaddition activation and reaction free energies in water](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/solution_context/cycloadd_solution_context/data.csv) | 5,269 | activation barrier, reaction energetics | Resolved |
| 52 | A | — | [SNAr activation free energies with solvent and temperature](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/coverage/solution_context/snar_solution_context/data.csv) | 503 | activation barrier | No discrepancy recorded |
| 53 | D | — | [Minot borylation AL1](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C02/minot_al1_data/data.parquet) | 2,907 | condition ranking, reaction success, sequential optimization, yield conversion | No discrepancy recorded |
| 54 | D | — | [Minot borylation AL2](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C02/minot_al2_data/data.parquet) | 954 | condition ranking, reaction success, sequential optimization, yield conversion | No discrepancy recorded |
| 55 | E | 19 | [Minot borylation AL3](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C02/minot_al3_data/data.parquet) | 960 | condition ranking, reaction success, sequential optimization, yield conversion | Accepted with notes |
| 56 | E | 20 | [Minot borylation pre-AL](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C02/minot_preal_data/data.parquet) | 2,044 | condition ranking, reaction success, sequential optimization, yield conversion | Accepted with notes |
| 57 | A | — | [Minot borylation regioselectivity](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C02/regio/data.parquet) | 1,030 | regioselectivity | No discrepancy recorded |
| 58 | E | 21 | [Cernak C–N coupling screen](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/sharealike/expansion/C03/cn_screen/data.parquet) | 50,688 | condition ranking, sequential optimization, yield conversion | Accepted with notes |
| 59 | E | 22 | [Catechol flow conditions](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C06/catechol/data.parquet) | 1,227 | product distribution, sequential optimization | Accepted with notes |
| 60 | E | 23 | [Claisen flow conditions](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C06/claisen/data.parquet) | 283 | product distribution, sequential optimization | Resolved |
| 61 | D | — | [OrgAIcat aldol reactions](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C16/aldol_reaction_dataset/data.parquet) | 13,360 | enantioselectivity | No discrepancy recorded |
| 62 | D | — | [OrgAIcat Michael additions](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C16/michael_addition_dataset/data.parquet) | 9,194 | enantioselectivity | No discrepancy recorded |
| 63 | D | — | [OrgAIcat in-house acetone validation](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C16/validation_in_house_acetone/data.parquet) | 24 | enantioselectivity | No discrepancy recorded |
| 64 | D | — | [OrgAIcat in-house hydroxyacetone validation](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C16/validation_in_house_hydroxyacetone/data.parquet) | 17 | enantioselectivity | No discrepancy recorded |
| 65 | D | — | [OrgAIcat literature aldol validation](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C16/validation_new_literature_aldol/data.parquet) | 81 | enantioselectivity | No discrepancy recorded |
| 66 | E | 24 | [OrgAIcat literature Michael validation](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C16/validation_new_literature_michael/data.parquet) | 109 | enantioselectivity | **Excluded from benchmarking** |
| 67 | F | — | [OrgAIcat Virtual Chemist validation](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/expansion/C16/validation_virtual_chemist/data.parquet) | 39 | enantioselectivity | **Excluded from benchmarking** |
| 68 | E | 25 | [E. coli atom mapping](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/aam/ecoli/data.csv.gz) | 273 | atom mapping | Accepted with notes |
| 69 | E | 26 | [Golden atom-mapping set](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/copyleft/canonical/aam/golden/data.csv.gz) | 1,758 | atom mapping | Accepted with notes |
| 70 | E | 27 | [Recon3D atom mapping](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial/canonical/aam/recon3d/data.csv.gz) | 382 | atom mapping | Accepted with notes |
| 71 | E | 28 | [USPTO 3K atom mapping](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/copyleft/canonical/aam/uspto_3k/data.csv.gz) | 3,000 | atom mapping | Resolved |
| 72 | E | 29 | [ECReact classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/database_sharealike/canonical/classification/ecreact/data.csv.gz) | 185,734 | reaction classification, reaction clustering | Accepted with notes |
| 73 | D | — | [Schneider balanced classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial/canonical/classification/schneider_b/data.csv.gz) | 50,000 | reaction classification, reaction clustering | No discrepancy recorded |
| 74 | E | 30 | [Schneider unbalanced classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial/canonical/classification/schneider_u/data.csv.gz) | 50,000 | reaction classification, reaction clustering | Resolved |
| 75 | F | — | [SynTemp hierarchical classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/classification/syntemp/data.csv.gz) | 43,441 | reaction classification, reaction clustering | Resolved |
| 76 | E | 31 | [Balanced template classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/classification/tpl_b/data.csv.gz) | 445,115 | reaction classification, reaction clustering | Accepted with notes |
| 77 | B | — | [Unbalanced template classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/classification/tpl_u/data.csv.gz) | 445,115 | reaction classification, reaction clustering | No discrepancy recorded |
| 78 | E | 32 | [USPTO-50K balanced classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial/canonical/classification/uspto_50k_b/data.csv.gz) | 50,016 | reaction classification, reaction clustering | Accepted with notes |
| 79 | D | — | [USPTO-50K unbalanced classification](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial/canonical/classification/uspto_50k_u/data.csv.gz) | 50,016 | reaction classification, reaction clustering | No discrepancy recorded |
| 80 | E | 33 | [B97-D3 activation and reaction energies (legacy b97xd3 key)](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/property/b97xd3/data.csv.gz) | 16,365 | activation barrier, reaction energetics | Resolved |
| 81 | A | — | [E2 activation energies](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/property/e2/data.csv.gz) | 1,264 | activation barrier | No discrepancy recorded |
| 82 | E | 34 | [E2/SN2 activation energies](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/property/e2sn2/data.csv.gz) | 3,625 | activation barrier | Accepted with notes |
| 83 | E | 35 | [Reaction log rates](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial/canonical/property/lograte/data.csv.gz) | 778 | reaction rates | Resolved |
| 84 | E | 36 | [Phosphatase assay responses](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial_educational/canonical/property/phosphatase/data.csv.gz) | 33,354 | yield conversion | Resolved |
| 85 | E | 37 | [RAD-6 reaction enthalpies](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/property/rad6re/data.csv.gz) | 31,923 | reaction energetics | Resolved |
| 86 | A | — | [RDB7 activation energies](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/property/rdb7/data.csv.gz) | 23,852 | activation barrier | No discrepancy recorded |
| 87 | E | — | [RGD1 activation energies](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/property/rgd1/data.csv.gz) | 353,984 | activation barrier | Retained, review incomplete |
| 88 | A | — | [SN2 activation energies](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/property/sn2/data.csv.gz) | 2,361 | activation barrier | No discrepancy recorded |
| 89 | E | — | [Complex reaction rebalancing](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/lgpl/canonical/rbl/complex/data.csv.gz) | 1,748 | reaction balancing | Retained, review incomplete |
| 90 | E | 38 | [Missing both sides rebalancing](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/rbl/mbs/data.csv.gz) | 491 | reaction balancing | Resolved |
| 91 | E | 39 | [Missing non-carbon rebalancing](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/rbl/mnc/data.csv.gz) | 33,147 | reaction balancing | Resolved |
| 92 | E | 40 | [Missing one side rebalancing](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/rbl/mos/data.csv.gz) | 12,781 | reaction balancing | Resolved |
| 93 | E | 41 | [USPTO-500 reagent prediction](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/synthesis/uspto_500/data.csv.gz) | 143,535 | condition recovery | Resolved |
| 94 | E | 42 | [USPTO-50K synthesis](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/noncommercial/canonical/synthesis/uspto_50k/data.csv.gz) | 50,016 | forward prediction, retrosynthesis | Resolved |
| 95 | E | 43 | [USPTO-MIT synthesis](https://github.com/TieuLongPhan/SynRXN/blob/f10d1785332d038941b3f95e4dbf87e5e97543ec/Data/releases/1.5.0/tables/main/canonical/synthesis/uspto_mit/data.csv.gz) | 479,035 | forward prediction, reaction center, retrosynthesis | Resolved |

## Notes on accepted cases

| Case | Dataset | Limitation |
|---:|---|---|
| 5 | BRENDA Km | CatPred values match. Some original assay identities and the origins of pH and temperature remain uncertain. |
| 6 | EnzEng inverse biocatalyst design | Activity scales are uncertain in 27 rows. Keep those rows out of quantitative design. |
| 7 | EnzEng mutation effects | The published mutation data match. The original normalization of individual records could not be reproduced. |
| 12 | M-CSA observed mechanisms | Spatial markings are omitted in 230 rows and metal connections in 91, with 68 rows in both groups. All 278 records are traceable. |
| 14 | FCC pilot train | The authors did not supply all records or weights used to interpolate training values. |
| 15 | FCC pilot validation | The same interpolation evidence is missing for validation values. |
| 16 | Reac Discovery CS2 | The available source has 58 records. Other experiment counts and the interpretation of two geometry fields remain uncertain. |
| 17 | LiPred solution activation Gibbs | Workbook and paper differ on some substrate names and energy corrections. |
| 19 | Minot AL3 | The deposit gives 21 hours for 384 rows. The paper gives 18 hours. |
| 20 | Minot pre-AL | Use Minot release 20773622. Its values differ from an earlier file in 39 rows. |
| 21 | C–N screen | The source gives two concentrations for the caffeine solution. The supplement supports 0.0667 M. |
| 22 | Catechol | Some reported yield totals exceed the upper bound stated in the paper. |
| 25 | E. coli atom mapping | Retain the sulfur discrepancy in ecoli_29 and the nine partial mappings. |
| 26 | Golden atom mapping | The released mapping file differs from older records in 120 rows. |
| 27 | Recon3D atom mapping | The source mapping for THRS leaves a carbon without a positive map number on each side. |
| 29 | ECReact classification | Multiple source records fit 29,442 rows. They agree on the first three enzyme classification levels. |
| 31 | TPL-B classification | Some original product descriptions differ from the exported structures. |
| 32 | USPTO-50K-B classification | For 100 ambiguous source links, the candidate records agree on the classification label. |
| 34 | E2/SN2 | The published values match. The calculation of nine estimates could not be independently reproduced. |
