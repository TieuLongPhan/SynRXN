# Keep or remove review for 68 benchmark entries

The evaluation plan has 128 entries. This review covers the 68 outside the standard two-sided reaction SMILES track. The earlier review supplied aggregate counts, so I reconstructed membership from the released fields and the task definitions. The boundary cases include EnzEng mutation effects, which uses sequence and assay context alongside a recorded reaction, and four rebalancing tasks, which supply two-sided strings describing incomplete chemistry.

| Recommendation | Entries | Effect on evaluation |
|---|---:|---|
| Keep | 51 | Use the inputs and scoring qualifications below. |
| Hold | 8 | Retain the entry and address the stated issue before scoring. |
| Supporting data or control | 9 | Retain the data for diagnostics or training use where qualified. Remove the entry from the standalone predictive comparison. |
| **Total** | **68** | |

These are recommendations for the benchmark lineup. The 60 reaction-SMILES entries were outside this review. A keep recommendation identifies a defensible task and can still require a split, input adapter, or reference projection.

## SynRXN 2.0.0 release decisions

Exclude ChemSINDy (#31) and LiPRED (#50) from the public 2.0.0 release, including any supplementary data download. Retain the local data and existing reconstruction code. The reviews below describe the 1.5.0 tables.

ChemSINDy provides a simulation recovery check on two fixed reaction networks, each with a shared set of rate constants across its trajectories. LiPRED can support a separate study of solvent effects on a computed barrier for a known reaction. Its released inputs contain names and calculation settings, and one reaction accounts for 521 solvent entries under a single method.

The two exclusions remove two tables and three planned evaluations. Starting from the agreed scope after excluding OrgAIcat #66 and #67 and combining the four Minot conversion assignments, this leaves 91 source tables and 125 candidate evaluations before readiness review.

### Proposed 2.0.0 benchmark scope

The [table and evaluation review](SynRXN-2.0.0-scope.xlsx) covers all 91 tables and 125 evaluations. The proposal reserves the 29 primary tables with byte-identical 1.0.0 files, 27 additional tables with at least one reported reference, and both FlowER tables for manual repair. A reported reference applies to its specific task and study population. The workbook flags any additional requirements for scoring.

Of the other 33 tables, 16 have a practical evaluation, seven need repairs or a revised protocol, and 10 are proposed for local use only. The 16 include [BRENDA atom mapping](../source-review-1.5.0.md#brenda-atom-mapping) for reference agreement and valid mapping coverage. This gives a proposed scope of **81 tables and 115 candidate evaluations**, including repairs, historical comparisons and supporting partitions. These recommendations await a release decision. The workbook's Shared records sheet describes which experiments need coordinated splits across tasks.

The [metric register](benchmark-metrics.md) lists all 115 proposed entries by task group. The workbook's **Metrics** sheet gives units, scoring rules, secondary measures and source metrics. The four FCC training and validation entries use diagnostic errors only.

## Sites and selectivity

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [11](index.html#table-11) | HiTEA chiral-resolution ee | Hold | The two screens use different sign regimes, and 17 rows lack reactant SMILES. Use the [within-screen magnitude diagnostic](#hitea-within-screen-regression) for the narrow regression question. |
| [12](index.html#table-12) | RegioSQM reactive sites | Keep | Use the substrate graph with its original atom order. Score site-set recovery and group related substrate variants. |
| [57](index.html#table-57) | Minot regioselectivity | Keep | Use the substrate structure to predict recorded products. Evaluate the 924 product-bearing rows and allow multiple observed products for the same substrate. |
| [61](index.html#table-61) | OrgAIcat aldol ee | Keep | Use substrates, catalyst and conditions. Withhold the recorded stereospecified product and group overlapping catalyst–reaction records. |
| [62](index.html#table-62) | OrgAIcat Michael-addition ee | Keep | Use substrates, catalyst and conditions. Withhold observed product stereo. Group identical inputs and preserve conflicting reported values. |
| [63](index.html#table-63) | OrgAIcat acetone validation ee | Keep | Use the 24 catalyst trials as a small external ee-magnitude panel. Verify separation from training data and omit the observed product. |
| [64](index.html#table-64) | OrgAIcat hydroxyacetone validation ee | Keep | Use the 17 catalyst trials as a small external ee-magnitude panel. Verify separation from training data and omit the observed product. |
| [65](index.html#table-65) | OrgAIcat literature aldol validation ee | Keep | Use substrates, catalyst and conditions. Remove overlapping publications or experiments from the training set and withhold the observed product. |

### HiTEA within-screen regression diagnostic

Predict the magnitude of the reported enantiomeric excess, `abs_ee_pct`, from the resolving agent and solvent. Fit separately within each screen. Temperature and time are fixed within a screen. Keep the signed measurement for provenance and withhold measured product structures and reported yield from the model inputs. The target describes the reported assay for the retained resolution experiments.

Use the source reagent shorthand for SCRN_253. For SCRN_325, use the acid SMILES on the reactant side after removing the single substrate common to all 33 experiments in that screen. Treat both as categorical resolving-agent identities. The diagnostic CSV has one row per unique agent–solvent recipe and retains the original experiment identifier.

Hold out one recipe at a time. The primary interpolation diagnostic covers 16 SCRN_253 and 33 SCRN_325 recipes whose agent and solvent each occur in at least one other recipe in that screen. The sole HBr recipe in SCRN_253 is a separate unseen-agent example. Compare one-hot ridge regression with the training median and report MAE in ee percentage points for each screen. This design tests new combinations of known ingredients within two fixed resolution systems. Keep the original signed-ee task on hold for broader generalization claims.

Keep the diagnostic outside the primary resolution benchmark. A preparative decision requires both the purity and recovery of the desired enantiomer in a specified phase. HiTEA retains 50 of 129 attempts after a positive reported UV-area-yield filter. The retained records lack a row-level phase or sign assignment and calibrated recovery. The 79 omitted attempts need outcome adjudication before they can be used as screening failures. The later [crystallographic chiral separation study](https://www.nature.com/articles/s41467-025-62825-4) provides a practical comparison because it evaluates enrichment together with solid mass fraction.

## Protein sequences and enzyme assays

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [16](index.html#table-16) | BRENDA turnover number | Keep | Use enzyme sequence and curated reactant structures. Score log10 kcat with sequence-aware grouping and label the retained record target. |
| [17](index.html#table-17) | BRENDA inhibitor constant | Keep | Use enzyme sequence and inhibitor structure. Score log10 Ki with sequence-aware grouping. |
| [18](index.html#table-18) | BRENDA Michaelis constant | Keep | Use enzyme sequence and substrate structure. Qualify pH and temperature before using them as assay-level features. |
| [20](index.html#table-20) | EnzEng mutation effects | Keep | Use parent and variant sequences plus qualified assay context. Score within an assay and keep direct measurements, growth proxies, and inferred labels identifiable. |
| [21](index.html#table-21) | M-CSA catalytic residues | Keep | Use enzyme sequence and released participant records. Score agreement with curated residue annotations and group related proteins and source entries. |
| [22](index.html#table-22) | ReactZyme retrieval | Hold | Use the native molecule signature to retrieve enzyme sequences. Verify the corrected task binding and resolve exact sequence overlap before reporting sequence-generalization results. |

## Literature and inorganic records

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [24](index.html#table-24) | Solid-state impurity formulas | Keep | Use precursor and intended-target formulas plus qualified synthesis context. Score recovery of reported impurity phases and group by publication and reaction. |
| [26](index.html#table-26) | EnzChemRED record correction | Keep | Use text and a candidate annotation. Group by original document and report correction quality alongside false edits on clean records. |
| [27](index.html#table-27) | EnzChemRED literature extraction | Keep | Use title and abstract passages. Score entity and relation extraction with document-level splits. |
| [28](index.html#table-28) | EnzChemRED precedent retrieval | Keep | Use chemical identifiers and names to retrieve documents. Keep the candidate gallery fixed and score against known positive links. |

## Geometry, dynamics and simulation

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [31](index.html#table-31) | ChemSINDy rate inference | Supporting data or control | Use known stoichiometry and concentration traces. The 14 trajectories use two fixed mechanisms with shared rate vectors. Report as simulation recovery. |
| [31](index.html#table-31) | ChemSINDy network reconstruction | Supporting data or control | Use full simulated concentration traces. Two reference networks support a recovery check with known answers. |
| [32](index.html#table-32) | OrgReact transition-state geometry | Keep | Use atom-ordered 3D endpoints. Evaluate aligned geometry error against the computed references. |
| [33](index.html#table-33) | Transition1x transition-state geometry | Keep | Use atom-ordered 3D endpoints. Score agreement with computed CI-NEB structures and preserve the source grouping. |
| [34](index.html#table-34) | Transition1x energies and forces | Hold | Input coordinates and labels require the pinned HDF5 asset. Verify that the evaluation environment can open it and group configurations by trajectory. |
| [36](index.html#table-36) | CSTR dynamic control | Hold | Use full simulated state and known scenario parameters. Point the released task to the verified transition callable and score policies in closed-loop episodes. |

## Reactor and process data

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [37](index.html#table-37) | FCC laboratory outlet composition | Keep | Use feed composition and operating settings. Treat the response as fixed-geometry simulator emulation. |
| [38](index.html#table-38) | FCC pilot test coke yield | Hold | Use corrected operating inputs and the 15 measured runs. Establish evaluation independence from interpolants derived from those same runs. |
| [38](index.html#table-38) | FCC pilot test bulk response | Hold | The same dependency affects the measured bulk-yield and composition endpoints. Require provenance-aware separation before scoring. |
| [39](index.html#table-39) | FCC pilot training coke yield | Supporting data or control | The 48 coke targets are interpolated from the measured pilot population. Use as auxiliary training data only after resolving parent lineage. |
| [39](index.html#table-39) | FCC pilot training bulk response | Supporting data or control | Treat the interpolated bulk responses as a training partition linked to the measured pilot study. |
| [40](index.html#table-40) | FCC pilot validation coke yield | Supporting data or control | The 12 coke references are interpolants from the same measured source. Use as validation diagnostics with explicit lineage. |
| [40](index.html#table-40) | FCC pilot validation bulk response | Supporting data or control | Treat the interpolated bulk responses as validation diagnostics within the same pilot study. |
| [48](index.html#table-48) | Reac-Discovery case 1 | Keep | Use flow settings and geometry descriptors. Score yield and space-time yield separately on held-out geometry groups. |
| [49](index.html#table-49) | Reac-Discovery case 2 | Keep | Use the reviewed product-based space-time-yield correction before scoring that endpoint. Score yield separately and group by reactor geometry. |

## NMR data

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [41](index.html#table-41) | Low-field NMR yield forecasting | Keep | Forecast a later yield observation from available history. Keep serial observations together or use time-ordered splits. Compare with persistence. |
| [42](index.html#table-42) | PMG-284 spectral forecasting | Keep | Predict next-spectrum relative areas from earlier observations. Use a time-ordered single-trajectory evaluation. |
| [43](index.html#table-43) | PMG-284 spectral quantification | Supporting data or control | The current spectrum and known windows determine the reference areas. Use integration as an analytical-processing check. |
| [44](index.html#table-44) | PMG-287 spectral forecasting | Keep | Predict future relative areas from present or past spectra. Use time-ordered evaluation and persistence. |
| [45](index.html#table-45) | PMG-287 spectral quantification | Supporting data or control | Use the known-window integration reference as a processing check after resolving the loader. |
| [46](index.html#table-46) | Sucrose hydrolysis forecasting | Keep | Predict next-spectrum relative areas with time-ordered evaluation and a persistence reference. |
| [47](index.html#table-47) | Sucrose hydrolysis spectral quantification | Supporting data or control | Use deterministic known-window integration as a processing check once the spectrum matrix and loader are available in the evaluation environment. |

## Named reaction and solvent context

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [50](index.html#table-50) | LiPRED activation Gibbs energy | Keep | Use named reactions, known solvent identifiers and calculation settings. Group by reaction/channel, exclude hypothetical solvents from physical-solvent tests, and report computed targets by method. |

## Minot screening and compound selection

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [29](index.html#table-29) | Minot substrate-scope discovery | Keep | Use ingredient structures and previously visible screening results. Evaluate recovery of recorded hits and share held-out groups with other Minot tasks when models reuse training data. |
| [53](index.html#table-53) | AL1 condition ranking | Keep | Rank recorded ligand–solvent settings within each substrate and preserve replicate and tie rules. |
| [53](index.html#table-53) | AL1 reaction success | Keep | Use ingredient structures and the native binary label. Group by substrate. |
| [53](index.html#table-53) | AL1 sequential experiment selection | Keep | Reveal outcomes only after selecting an observed well. Score retrospective replay within the measured candidate pool. |
| [54](index.html#table-54) | AL2 condition ranking | Keep | Rank settings within substrate panels and report coverage for partial or tied panels. |
| [54](index.html#table-54) | AL2 reaction success | Keep | Use ingredient structures and native success labels. Group by substrate. |
| [54](index.html#table-54) | AL2 sequential experiment selection | Keep | Use measured candidate wells in retrospective replay. |
| [55](index.html#table-55) | AL3 condition ranking | Keep | Rank measured settings within each substrate panel. Keep the reaction-duration conflict explicit. |
| [55](index.html#table-55) | AL3 reaction success | Keep | Use native success labels on a substrate- or campaign-held-out split. Keep disputed durations out of condition features until qualified. |
| [55](index.html#table-55) | AL3 sequential experiment selection | Keep | Use its measured panels for replay, with earlier-round feedback available only under a declared campaign protocol. |
| [56](index.html#table-56) | pre-AL condition ranking | Keep | Start with comparable Roche LC–MS screening panels. Literature assays require separate qualification. |
| [56](index.html#table-56) | pre-AL reaction success | Keep | Preserve the native binary label and the measurement-source distinction. Score the screening subset separately. |
| [56](index.html#table-56) | pre-AL sequential experiment selection | Keep | Use comparable measured screening panels and reveal each outcome only after selection. |
| [53–56](minot-benchmark.md) | Combined Minot conversion | Keep | Use four WL ingredient blocks. The clean benchmark has 5,968 wells and includes both grouped random and chronological splits. |

## Flow screening and product distributions

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [59](index.html#table-59) | Catechol product distribution | Keep | Use substrate, solvent mixture and operating conditions. Score each reported HPLC response separately and preserve measured mass-recovery variation. |
| [59](index.html#table-59) | Catechol sequential selection | Keep | Use a finite pool of measured flow settings. Declare whether one selection means one point or a whole ramp. |
| [60](index.html#table-60) | Claisen product distribution | Keep | Use corrected solvent identities and fractions from the reviewed data. Score product and residual starting material separately. |
| [60](index.html#table-60) | Claisen sequential selection | Keep | Use the corrected solvent inputs and measured outcomes. Declare the ramp or point decision unit. |

## Equation completion and synthesis

| Table | Task | Recommendation | Input and evaluation |
|---|---|---|---|
| [89](index.html#table-89) | Complex reaction balancing | Hold | Retain the source table. Score after resolving reference lineage and the flagged atom or formal-charge discrepancies. |
| [90](index.html#table-90) | Missing-both-sides completion | Keep | Use the incomplete reaction and evaluate recovery of the supplied completion plus element and charge conservation. |
| [91](index.html#table-91) | Missing non-carbon species | Keep | Use incomplete reaction inputs and compare with curated completion references. Keep alternative answers and one input together across splits. |
| [92](index.html#table-92) | One-sided deficit completion | Keep | Use the incomplete equation. Report formal conservation alongside reference-completion recovery. |
| [94](index.html#table-94) | USPTO-50K forward synthesis | Keep | Use the permitted left-side input. Withhold product-informed maps and keep duplicate and shared parent records grouped. |
| [94](index.html#table-94) | USPTO-50K retrosynthesis | Keep | Use the product as input and score recorded precursor recovery. Group repeated products and preserve alternatives. |
| [95](index.html#table-95) | USPTO-MIT forward synthesis | Keep | Use the permitted reactant-side structures. Withhold product-conditioned maps, center labels and source IDs. |
| [95](index.html#table-95) | USPTO-MIT reaction centers | Hold | Use reactant-side structures and validate the corrected atom-number basis before scoring any bond-center labels. |
| [95](index.html#table-95) | USPTO-MIT retrosynthesis | Keep | Use the product as input. Preserve precursor-set identity and use the reviewed references for repaired or incomplete records. |
