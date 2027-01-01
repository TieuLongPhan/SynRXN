# SynRXN S4 | Prediction and experiment selection

Start with [the two-page results brief](brief.pdf), [the dashboard](index.html) or [the findings](findings.md). The dashboard runs offline. Download this folder with its adjacent S3 dashboard and open `index.html` in a browser. The dashboard reads the original study from `data.js`, the split check from `split-data.js` and the 93-evaluation comparison from `expanded/suite.js`. Each download link points to a local file.

The [study plan](../../Data/metadata/reconstruction/study_protocol.json) asks S4 to follow up on findings from different task families. The [HiTEA plan](../../Data/metadata/reconstruction/case_studies/hitea_protocol.json) supplies the detailed questions, input rules and model budget. [Our dated design](design.json) specifies the exploratory extensions. We froze the design and the split before fitting the S4 comparison. S3 results were already visible. These are exploratory analyses.

## December 29 extension to all 93 evaluations

The new [cross-family comparison](index.html#suite) covers all 93 Keep evaluations on 62 tables and all 114 scores. The original 63 evaluations were checked against the saved S4 comparison. Every one of the 30 additions received an exploratory follow-up using all eligible test records. These questions were selected after S3 scores were known. The archived HiTEA and Minot fits, their published split checks and the S3 selection remain unchanged.

- [Electron flow](expanded/mechanisms.md) covers both mechanism tables. We checked replay screening on all test records. We also reran SynEPD without related reaction centers, repeated the run and compared it with three random training sets of the same size.
- [Balanced and unbalanced inputs](expanded/views.md) covers the eight classification and eight clustering evaluations. We matched IDs, label levels and groups across views and seeds.
- [Balancing](expanded/balance.md) tests three scoring rules on the three incomplete-equation tables, with both recorded launches.
- [Atom mapping](expanded/maps.md) tests six denominators and reference rules on nine tables. The comparisons keep S3's corrected stereo checks.

The new analyses count predictions on the existing task units. Only the SynEPD training restrictions require new model runs. The intervals are descriptive, pointwise 95% intervals from 2,000 paired resamples of the observed groups. They do not correct for testing multiple hypotheses. Related tables may reuse reactions. A run, a task evaluation and an endpoint score count different things. In particular, the archived 114 HiTEA and transfer run records are distinct from the 114 scores across 93 S3 evaluations.

To reproduce, follow the links above for each study. The original full S4 training instructions below apply to the archived design. Run `python3 -B dashboard/s4/expanded/suite.py --write` after rebuilding all four additions. The independent snapshot check below also rebuilds the 93 evaluation rows in memory and checks the exports. Keep both dashboard directories together. Raw predictions and temporary dependencies stay outside the dashboard.

## Paper results and split follow-up

For the paper, use the [vector figure](split-figure.pdf) and [LaTeX subsection](results.tex). Put the figure next to the main TeX file, load the graphicx package, then input the subsection. The [split comparison CSV](split-comparisons.csv) gives the four original tuned comparisons and the eight additional fixed ridge settings. The manuscript inventory generator remains separate. The primary input comparisons and the original 114 runs are unchanged.

The split diagnostic was part of the original plan. We chose to highlight it after reviewing the results. On December 25 we added 80 ridge fits to check whether differences in tuning could explain the gap. Every combination of the four original penalties and two input weights was run on both splits in all five test folds. No new best setting was selected. Validation scores for all 80 fits and the ten original selected prediction arrays must agree within 0.000001 point. This follow-up isolates the choice of numerical settings for ridge. The training observations still differ across splits.

The dashboard shows the original individual 95% intervals in the main table. The robustness section and LaTeX subsection also give exploratory simultaneous 95% intervals using the same paired group resampling and maximum standardized deviation calculation described below. The four tuned models and the eight fixed ridge settings form two separate families. The original eight field comparisons are a third, separately planned family. The influence check omits one group from the scored predictions at a time without retraining. The readable subset excludes the same 1,397 fallback records from both scores.

Run the following inside the private S4 work directory with the environment described below. The first command requires the original saved split-check files. Add `--fit` to recreate them. Add `--write` to update the local split snapshot after a new S4 export. The second command requires ReportLab 4.4.10 only when writing the PDF files. Both scripts can verify existing results without the write flag.

```sh
python -B "$S4/split_check.py"
python -B "$S4/paper.py" --write
```

## What the report covers

1. Across S3, how often does changing the comparison model change the conclusion? Keep every S3 label. Count only the 71 evaluations marked Compared in the family summary.
2. For HiTEA, does original preparation detail help predict a detector reading or pick a measured condition? Use five models and three input formats.
3. How different are the estimates when related experiments can cross the split? Score the same records with a separate model selection on the row split.
4. What happens when the test source changes? Repeat the comparison on three held-out sources of Buchwald–Hartwig reactions.
5. What changes after repairing missing catalyst details? Keep all identities, outcomes, panels and memberships fixed.
6. In four Minot phases, does better prediction translate into a better choice under a fixed five-observation budget? Separate the model comparison from the change in how molecules are encoded.

S4 leaves [S3](../s3/index.html) intact. S3 green means in scope. Compared means two model results and a control are available. Limited identifies six evaluations with evidence or independence limitations. Check first keeps 16 diagnostic evaluations outside the main comparisons. HiTEA remains Check first. S4 uses its case study population, which can differ from its S3 task population. The two mechanism tables measure reference agreement. Establishing a physical mechanism requires other evidence. No prospective experiments were performed.

## Check a downloaded report

From the project root, run the following with Python 3.12. The offline check uses the standard library.

```sh
python3 -B dashboard/s4/check_snapshot.py
python3 -B dashboard/s4/paper.py
```

A pass checks the stored source and protocol references, every trial's configuration and validation choice, all seed counts, all output CSVs, the reported differences, the real HiTEA panel calculation, every Minot phase and the S3 comparison rows. This check cannot establish how a trained model behaved without the private records. Use the full run or private audit below for that.

| File | What to look for |
| --- | --- |
| [hiTea.csv](hiTea.csv) | Errors, ranking scores, seed values, reaction classes and panel-size results for 21 combinations |
| [contrasts.csv](contrasts.csv) | Eight planned field comparisons with individual and simultaneous 95% intervals |
| [panels.csv](panels.csv) | Descriptive gains by fold, wavelength availability and parsing coverage |
| [transfer.csv](transfer.csv) | Each source and model in its own row |
| [minot.csv](minot.csv) | The mean gap at each of five observations, with a paired gain over random choice |
| [evaluations.csv](expanded/evaluations.csv) | All 93 assignments and comparison outcomes |
| [comparisons.csv](expanded/comparisons.csv) | All 114 scores, matched differences, intervals and stability checks |
| [suite.js](expanded/suite.js) | Four new studies and exact source and analysis file hashes |
| [families.csv](expanded/families.csv) | Counts of main models ahead of each comparator, with missing intervals explicit |
| [runs.csv](runs.csv) | 114 selections, split identities, row counts, software hashes, prediction hashes and checkpoint hashes |
| [trials.csv](trials.csv) | All 831 attempts including validation histories for the neural network. Epoch indices start at zero. |
| [data.js](data.js) | Original study snapshot, including the 63 historical S3 evaluations and the original families.csv |

## Reproduce from source

Use a clean Python 3.12 environment, a C++17 compiler and the SynRXN 1.5.0 release files. The reference run used an Apple M2 Pro, Python 3.12.16, CPU workers and PyTorch's Apple GPU backend (MPS). Cluster slots were occupied. The native code compiles locally, so rebuild it on a new CPU. A GPU is optional. Numeric results can change slightly with a different GPU, compiler, random library or math library.

The S3 input must contain `work/minot.parquet`, the four condition ranking JSON and CSV files, their 20 `ranking-*-42.pt` checkpoints, and the four sequential optimization JSON files from the same S3 run. Keep the original results directory structure. The bridge checks hashes against [S3 data](../s3/data.js). The code needs the local `dashboard/review` and `dashboard/s3` modules and `dashboard/review/tasks.html`. Raw records, serialized feature caches, per-row predictions, model weights and panel review sheets stay in the working directory. Use only trusted local caches.

```sh
python3.12 -m venv .cache/s4-env
source .cache/s4-env/bin/activate
python -m pip install -r dashboard/s4/requirements.txt
python dashboard/s4/run.py .cache/s4-reproduction \
  --s3 .cache/green63-20261219/s3 --device mps --prepare-only
```

This prepares the pinned HiTEA file, source checks, catalyst correction, split, model inputs, Minot replay and tests. The original file is fetched from the pinned HiTEA revision and checked by SHA-256. To reuse a local file, pass `--source /absolute/path/to/8_SEPT_APPROVED_full_dataset.csv` on both calls. The launcher refuses a work directory in the tracked project tree. It permits `.cache` or an external private directory. Keep at least 10 GB free. No training step deletes existing evidence.

```sh
python dashboard/s4/run.py .cache/s4-reproduction \
  --s3 .cache/green63-20261219/s3 --device mps
```

Use `--device cpu` on machines without Apple GPU support, or `--device cuda` with a compatible PyTorch build. The default saves `checked.json` inside the work directory. The optional `--publish` flag requires ReportLab 4.4.10. It replaces local dashboard data files after the audit, runs the 80 additional fixed-setting checks and rebuilds the figure, brief and manuscript snippet. Review the written conclusions before using a different dataset or release. It performs no network publication or Git operation. Completed selections are reused. Preserve any interrupted attempt and use a new directory for a fresh run. Each neural fold gets its own process to release GPU memory. The reference run used separate processes for the model families and reused one neural process across the first ten completed folds. The remaining folds ran in separate processes with unchanged settings.

To check the original private run without fitting again, activate the same dependencies and run the following from the project root.

```sh
export S4="$PWD/dashboard/s4"
export PYTHONPATH="$S4:$PWD/dashboard/s3:$PWD/dashboard/review:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd .cache/green63-20261219/s4
python -B "$S4/audit.py"
```

The launcher also runs `replay.py` to check all 60 saved neural states on CPU. It compares all held-out predictions and the validation losses with the original run, allowing less than 0.01 percentage point for numerical variation. The private audit reads each `test.npz`, checks prediction and input hashes, re-derives the held-out set and invalid input flags, verifies the training median, reviews every validation search and rebuilds every score and interval. It verifies saved predictions against the snapshot. A changed run, different libraries or altered report can fail exact equality. Keep new results local for a numerical comparison.

## How the comparisons work

### HiTEA records and splits

`prepare.py` calls the project's own [cohort implementation](../../synrxn/reconstruction/families/outcomes/yield_conversion/_hitea.py). It points an obsolete preparation file reference to that implementation and links the two release files into the layout the original builder expects. This only changes paths in the private run. For all 39,546 records, the builder checks unique identities, original reaction IDs, screen and notebook IDs and exact decimal agreement of the UV response. It records the 192 rows missing reactants in `cohort/exclusions.json`. The release and source files remain unchanged.

Before exclusions, connect records sharing a screen, notebook, chemical transformation, duplicate group or exact reactants. Indirect links count. Empty values never create a link. Of the eligible rows, 285 connected groups cover 354 screens. Five folds balance record counts without looking at target values. For each test fold the next fold provides validation and the other three provide training. Seed 2027 fixes the allocation. The row diagnostic repeats this using individual record IDs. A row split mixes models inside a panel, so it receives no ranking scores.

`features.py` separates six flat fields, the retained condition fields and 21 original preparation fields. The corrected condition view is a fourth input used only in the repair check. `repair_context.py` uses the four exact source catalyst column names, including the three missed by the historical builder. It checks the result against the hash of the separately rebuilt correction. To isolate the input change, we keep the original groups even when a corrected duplicate label changes. No source identifiers, wavelength, recorded response, selectivity, mass signal, class or split fields enter model inputs.

Each endpoint and allowed structure field uses a separate 2,048-bit Morgan fingerprint, a summary of local atom neighborhoods out to two bonds. Chirality is included and mapping numbers are removed. The graph model learns endpoint representations instead. Context slots preserve their original roles and exact cleaned text. Numeric fields use training medians, scaling and separate missing and invalid indicators. Missing and unseen text have different codes. A supplied structure that cannot be parsed triggers the training median at evaluation. Test rows remain in the denominator. The fallback differs across the input formats. We also report the rows and whole panels for which all three formats worked.

Each distinct recorded setting within a panel gets equal total training weight. Rows sharing that setting divide its weight equally. We normalize weights to mean one. Fit failures due to unreadable structures are omitted from the model loss and recorded separately. The training median uses all training rows and the same weighting rule. Outputs may fall outside the measured range. No clipping is applied.

### Model training

The constant median has no tuning. Every predictive model gets eight configurations per setting and fold. Pick the lowest validation group MAE, or row MAE on the row split. A tie keeps the first configuration. Selection uses seed 17. Forest and Chemprop repeat that chosen configuration at seeds 29 and 43. The report averages the three scores, with their ranges shown separately. Test predictions from different seeds never form an ensemble.

| Model | Implementation and search |
| --- | --- |
| Nearest neighbors | Mean training response per distinct cell. Rank by squared Euclidean distance after multiplying the context block by 0.5 or 1. Use 1, 3, 5 or 10 neighbors. Average uniformly across ties within 1e-9 at the distance boundary. |
| Ridge | Weighted least squares with intercept and L2 penalty. Penalties 0.1, 1, 10 and 100 crossed with the two context weights. LSQR tolerance 1e-5 and 300 iterations maximum. |
| Forest | 500 bootstrap trees. Minimum 1, 3, 10 or 30 distinct sampled observations per leaf and 0.3 or 1 of variable features per split. The C++ implementation uses weighted squared-error reduction. Binary inputs are accumulated by field. Numeric thresholds use the ordered training values. If no sampled feature splits a node, the best valid feature is allowed. |
| Chemprop 2.3.1 | A shared directed-bond network separately averages reactant and product graphs. Depth 2 or 3, hidden width 300 or 600 and dropout 0 or 0.2. A 48-unit projection combines the endpoints and condition features. Full-batch Adam at 0.003 with weight decay 1e-5, gradient norm capped at 5 and weighted mean squared error after training-only target scaling. Stop after 15 validation epochs without improvement or 100 epochs total. |

The core contains 640 search fits, 80 extra fits at the selected settings and 20 controls. The catalyst sensitivity adds 40 ridge fits. Three source tests add 48 fits and three controls. This gives 808 predictive fits and 23 controls. The Minot replays are separate.

The optimized C++ nearest-neighbor implementation was connected while the initial non-neighbor workers were running. `evidence_s4.py` reconstructs the earlier dispatch and checks both source hashes. The earlier dispatch is accepted only for workers that never called the replaced branch. Early timing and installation probes are outside model selection. A stock tree implementation was too slow in the pilot. The native implementation let the run retain 500 trees and the full search. The first neural pilot saw about 1.95 GB of process peak resident memory. That metric excludes some GPU memory. Trial seconds are elapsed fitting time, not a sum of CPU hours. Jobs ran concurrently.

### Scoring and uncertainty

The primary prediction score averages the absolute row error inside each group and then averages across groups. Each screen can contain multiple panels. A panel shares a screen, transformation, measurement type and normalized UV wavelength. Unknown wavelength has its own category. Within a panel, a candidate is one distinct combination of the 21 original fields. Of 36,606 input cells, 1,931 have multiple rows. The observed value is their median. Predictions are averaged over those same rows within each seed.

Loss at one is the best recorded candidate value minus the measured value of the model's first choice. Loss at three uses the best measured result among the three selected candidates. We integrate over equally likely choices at a tie, including ties for the last place among three. Within five is the probability of choosing a setting within five percentage points of the recorded best. Each of the 429 eligible panels counts once. Smaller panels contribute to regression.

We draw 285 whole groups with replacement 2,000 times using seed 20271223. Within each draw, we keep all panels in each sampled group and recalculate the denominator. The primary differences are flat minus source for each predictive method on group MAE and loss at one. Positive favors original fields. For each draw, take the largest absolute deviation from the observed difference after dividing each difference by its bootstrap standard deviation. The 95th percentile of those maxima gives the common multiplier for eight simultaneous intervals. The two- and five-point planning references are descriptive. Other intervals use individual percentile bounds. These comparisons use fixed fitted predictions. They leave uncertainty from refitting the entire study unmeasured. The model pairs, catalyst check, coverage sensitivity and split diagnostic are exploratory.

### New sources and the Minot replay

For Buchwald–Hartwig reactions, remove all HiTEA-labeled records and matching HiTEA transformation or reactant keys. These criteria overlap. Hold out one full source and exclude any connected groups from the development data that overlap the test source. Use grouped validation on the six remaining sources. Compare the median, ridge and forest with seed 17. Keep source measurement labels and groups visible. A single test group gives no evidence of variation across groups. A source test asks about one type of transfer and cannot prove independence from undocumented connections.

For Minot, `bridge.py` matches every screening record against S3 and separates the 24 parsing exclusions and 873 literature records. It reconstructs five substrate folds per phase, checks all 20 saved neural models against S3 predictions and refits the corresponding ridge models. S3 ranking saves network output in fractions and ridge output in percent. We checked the training means, scales and predictions against the checkpoints before converting network outputs to percentage points. A preliminary calculation omitted that conversion and was discarded. The positive scale change leaves the ordering unchanged.

The network and first ridge use the same 2,048-bit SynRFP input. To isolate the input representation, we also fit ridge with four 512-bit Morgan blocks for reactant, reagent, catalyst system and solvent. Both ridge models use penalty 10 and the same training groups. Each substrate carries equal weight in the phase summaries. The prediction comparison includes a training median. Its tied first choice has the expected response of a uniform draw.

The S3 condition ranking task averages repeated recipes and removes flat or singleton panels. S4 matches the S3 sequential task by treating each well as an available observation and showing both all substrates and the varying subset. There are four extra wells beyond distinct recipes in pre-AL and 96 in AL1. S3 uses the first maximum in sorted recipe order. S4 averages tied fixed rankings. We also reran the original S3 recipe scorer and matched every phase. Fixed models are compared separately from greedy and upper confidence methods. The main S3 method for sequential Minot comparisons is greedy, even though the historical trial JSON calls that strategy `greedy` and names upper confidence `model`.

For each substrate and each seed from 42 through 61, begin with the same two observations. Fixed models trained on other substrates rank the remaining wells once. Adaptive upper confidence and greedy policies use the measured wells on the current substrate to update their estimates. Random follows the seeded permutation. The three historical policies are rerun and checked against all saved picks and measured results. The static rankings use exact tie averages. Equal observation budgets do not imply equal access to prior training data. The cleanest model comparison uses network versus ridge, both fixed.

Report the missed conversion at each step, including the two starting observations. Average all 20 starts within each substrate before resampling substrates 2,000 times per phase. The all-substrate view retains 31 constant screens. A descriptive sensitivity restricts the calculation to the 62 substrates whose recorded responses vary. These are observed choices in recorded wells. The measurements say nothing about untried conditions. We make no claim about a prospective experiment.

## Remaining review work

The original human review cards are private at `cohort/panel_cards.csv`. The builder prepared 669 cards. The planned independent sample of 200 and targeted sample of 60 are disjoint. Reviewers still need to judge physical comparability and record any disagreements. The split controls the five documented relations. Undocumented dependencies can remain. Filling reviewer fields requires an actual reviewer. No status in S3 or the source review has been promoted here.
