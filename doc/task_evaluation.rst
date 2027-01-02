Task metrics, splits and dummy controls
=======================================

The 40 tasks in the main database, and the optional ``reaction_feasibility`` task,
have metric, split and dummy-control profiles. These profiles describe software
interfaces. Before results on a dataset can be compared, its source adapter must
still establish the permitted inputs, the completeness of the references, the units,
the candidate pools and which records depend on each other.

Two different checks
--------------------

An **empirical dummy baseline** predicts held-out records without learning a
chemical model. It uses training statistics, declared candidate IDs or a causal
observed state. For example, a training median predicts one native response for
every held-out reaction, while a random condition selector shuffles available
candidate IDs without seeing their measured responses.

A **synthetic evaluator check** supplies tiny references with known answers:
perfect predictions, controlled wrong predictions and missing outputs. Reference
copies and oracle orderings belong only to this check. They are not models and
must never appear as empirical baseline results. Passing synthetic checks does
not validate source labels, experimental independence or a model's utility.

The package divides the work as follows:

* ``synrxn.metrics`` contains the numerical and chemical scorers.
* ``synrxn.split`` assigns records to splits and keeps dependent records together.
* ``synrxn.baseline.dummy`` provides statistical and random controls fitted on training data only.
* ``synrxn.benchmarks`` holds the task contracts for validated sources and the synthetic metric checks.

Task-by-task evaluation
-----------------------

The following tables give the metrics, useful weak controls and the unit to keep
together when splitting each task. ↑ means higher is better and ↓ lower is better.
Each metric links to its definition in :ref:`metric-definitions`. ``evaluate_task``
returns the primary and secondary scores as ``reported_metrics`` and every other
score under ``metrics``. Where a task has several targets, the first is the default
and the others are selected with ``variant``.

Alternatives are separate experiments, not
interchangeable names for the same generalization claim. Geometry, mapping,
forward products, mechanisms, reactive potentials and dynamic control need
specialized baseline adapters, as their profiles state.

Data acquisition and curation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``literature_extraction``

       Report document coverage.
     - .. synrxn-task-metrics: literature_extraction
     - Empty annotations, or sampled training annotations
     - Source document, including all annotation derivatives
   * - ``reaction_record_curation``

       False edits are counted on clean controls.
     - .. synrxn-task-metrics: reaction_record_curation
     - No edits, or sampled training edits
     - Source document and uncorrupted parent record

Representation and search
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``atom_mapping``

       Correspondences are compared up to symmetry.
     - .. synrxn-task-metrics: atom_mapping
     - Element-compatible correspondence adapter, with a missing-output check
     - Complete parent reaction and all mapping variants
   * - ``reaction_balancing``

       Check atom and charge conservation separately.
     - .. synrxn-task-metrics: reaction_balancing
     - Empty completion, or sampled training completion
     - Complete parent reaction and all deletion variants
   * - ``reaction_classification``

       Keep source taxonomies separate.
     - .. synrxn-task-metrics: reaction_classification
     - Training majority or prior, or uniform labels
     - Transformation groups. Stratify only without breaking groups.
   * - ``reaction_clustering``

       Report stability over repeated runs separately.
     - .. synrxn-task-metrics: reaction_clustering
     - One cluster, or random clusters with predeclared k
     - Transformation groups for inductive fitting. Declare transductive variants.
   * - ``reaction_retrieval``

       Only observed positives are judged.
     - .. synrxn-task-metrics: reaction_retrieval
     - Uniform random order of available document IDs
     - Query variants. Pin the gallery and declare which documents were seen.

Single-step transformations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``forward_prediction``

       Compared with accepted product sets.
     - .. synrxn-task-metrics: forward_prediction
     - Training-retrieval or product adapter, with a missing-output check
     - Parent reaction shared with precursor and center views
   * - ``retrosynthesis``

       Compared with recorded precursors.
     - .. synrxn-task-metrics: retrosynthesis
     - Random order in a declared canonical candidate library
     - Parent reaction, with alternatives and duplicate projections together
   * - ``reaction_center``

       Validate the atom indices first.
     - .. synrxn-task-metrics: reaction_center
     - Empty edits, or sampled normalized training edits
     - Parent reaction with all site/candidate projections together

Outcomes and feasibility
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``yield_conversion``

       Per native endpoint.
     - .. synrxn-task-metrics: yield_conversion
     - Training median for MAE, training mean for squared error
     - Replicate observation groups. Test transfer to new chemistry or campaigns separately.
   * - ``reaction_success``
     - .. synrxn-task-metrics: reaction_success
     - Training prevalence, constant 0.5, or random probabilities
     - Same observations as yield, with native labels retained
   * - ``reaction_feasibility``

       Optional, and not part of the main database. Keep expert labels and generated labels separate.
     - .. synrxn-task-metrics: reaction_feasibility
     - Training prevalence, constant 0.5, or random probabilities
     - Reaction groups, with replicate and matched assay views together

Selectivity and mixtures
~~~~~~~~~~~~~~~~~~~~~~~~

RegioSQM supplies atom-site labels, and Minot supplies recorded products.
Use the site-set metric for RegioSQM. Use observed formula recovery for the
solid-state impurity source and native yield MAE for the single known
benzaldehyde side product.

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``regioselectivity``
     - .. synrxn-task-metrics: regioselectivity
     - Empty site set, sites sampled from training, or random candidate ranking
     - Substrate or reaction parents, with all candidate sites together
   * - ``enantioselectivity``

       In native ee or energy units. Add direction only with a resolved sign.
     - .. synrxn-task-metrics: enantioselectivity
     - Training median/mean
     - Substrate or reaction groups, with stereochemical variants retained
   * - ``product_distribution``

       Per named component.
     - .. synrxn-task-metrics: product_distribution
     - Training means or medians per component, or whole-vector resampling
     - Replicate condition cells, with a declared solvent-pair or condition-region holdout
   * - ``impurity_prediction``
     - .. synrxn-task-metrics: impurity_prediction
     - Empty identity set, sampled training sets, or the scalar median
     - Mixture or replicate groups, with declared transfer across compositions, systems or publications

Conditions and procedures
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``condition_recovery``

       Items include their role. Score each role separately too.
     - .. synrxn-task-metrics: condition_recovery
     - Empty recipe, sampled training recipe, or numeric median
     - Transformation and parent-procedure groups
   * - ``condition_ranking``

       Averaged over measured panels.
     - .. synrxn-task-metrics: condition_ranking
     - Uniform random order within each complete measured panel
     - Whole panels, plus verified dependencies between panels
   * - ``sequential_optimization``

       Report the curve over budgets.
     - .. synrxn-task-metrics: sequential_optimization
     - Random order with the same starting observations and budget
     - Whole panels or campaigns. Reveal only acquired outcomes.
   * - ``procedure_generation``
     - .. synrxn-task-metrics: procedure_generation
     - Empty procedure, or sampled training action sequence
     - Parent procedure or document, with paraphrases together

Physics and kinetics
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``activation_barrier``

       Separately by quantity, evidence and method.
     - .. synrxn-task-metrics: activation_barrier
     - Training median or mean per validated endpoint
     - Parent reaction across sites, conformers, solvents and methods
   * - ``reaction_energetics``

       Enthalpy and free energy separately.
     - .. synrxn-task-metrics: reaction_energetics
     - Training median/mean per quantity
     - Same parent membership as overlapping barrier/rate endpoints
   * - ``reaction_rates``

       In native or declared log-rate units.
     - .. synrxn-task-metrics: reaction_rates
     - Training median/mean in the declared target scale
     - Reactant-pair or parent groups. Report scaffold transfer separately.
   * - ``reactive_potential``

       Energy and force errors separately, per trajectory.
     - .. synrxn-task-metrics: reactive_potential
     - Constant-energy/zero-force adapter in native units
     - Complete reactive trajectories, with an optional reaction-family holdout
   * - ``kinetic_parameter_inference``

       Analyze identifiability separately.
     - .. synrxn-task-metrics: kinetic_parameter_inference
     - Training parameter template or source-specific fitted numerical control
     - Complete parameterized mechanism. The two source mechanisms cannot form three mechanism-disjoint partitions.

Mechanisms and networks
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``mechanistic_prediction``

       Recovery requires strict replay.
     - .. synrxn-task-metrics: mechanistic_prediction
     - Validated mechanism-template adapter, with checks for missing and invalid output
     - Complete mechanism and all steps/alternative proposals
   * - ``ts_geometry``

       RMSD does not verify a saddle point.
     - .. synrxn-task-metrics: ts_geometry
     - Endpoint/template geometry adapter with atom correspondence
     - Endpoint/TS triplet and conformer/reverse descendants
   * - ``reaction_network_modeling``

       Edges carry direction and stoichiometry.
     - .. synrxn-task-metrics: reaction_network_modeling
     - Empty network, or source-specific training-network template
     - Complete network/mechanism and simulated descendants

Analysis and monitoring
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``analytical_interpretation``

       In native area units.
     - .. synrxn-task-metrics: analytical_interpretation
     - Training component mean/median
     - Whole measured experiments and derived spectra
   * - ``reaction_progress_monitoring``

       Compare with the persistence baseline.
     - .. synrxn-task-metrics: reaction_progress_monitoring
     - Repeat last permitted observed value
     - Whole trajectories, with causal windows and train-only templates

Components and new reactivity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``reaction_component_design``

       Check design constraints separately.
     - .. synrxn-task-metrics: reaction_component_design
     - Random order of the declared library
     - Component-identity and campaign holdouts are distinct protocols
   * - ``new_reactivity_discovery``

       Needs a hit threshold and verified substrate groups.
     - .. synrxn-task-metrics: new_reactivity_discovery
     - Uniform random measured-attempt order
     - Current proposed substrate-parent split. Transfer across campaigns or time needs its own validation.

Process engineering
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``reactor_scale_modeling``

       Per source and endpoint: yield, STY or property.
     - .. synrxn-task-metrics: reactor_scale_modeling
     - Training median/mean per physical endpoint
     - Geometry or feedstock, and original experiments. Keep interpolated rows with their source.
   * - ``process_control``

       From closed-loop traces, per state channel.
     - .. synrxn-task-metrics: process_control
     - Fixed bounded action or random-policy adapter with actual simulator rollouts
     - Whole episodes, with held-out initial states or systems
   * - ``process_impact_assessment``

       In coke mass percentage points.
     - .. synrxn-task-metrics: process_impact_assessment
     - Training median/mean
     - Physical parent experiment and feedstock. Interpolated rows are not independent evidence.

Biocatalysis and enzyme function
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Reactzyme binding queries by enzyme sequence and ranks reactions in a
fixed gallery. All 1,573 native test reaction groups also occur in the native
training and validation pool. Report EnzEng mutation scores by source and
assay, with DMSDB reported separately from the curated enzyme-engineering and
literature-extracted collections.

.. list-table::
   :header-rows: 1
   :widths: 22 34 22 22

   * - Task ID
     - Metrics
     - Dummy or scientific control
     - Primary split unit
   * - ``enzyme_activity``

       Score each assay, then average.
     - .. synrxn-task-metrics: enzyme_activity
     - Within-training assay prevalence/majority
     - For EHreact, substrate or scaffold holdout within recorded assays. This does not test unseen proteins.
   * - ``enzyme_retrieval``

       Only observed positives are judged.
     - .. synrxn-task-metrics: enzyme_retrieval
     - Uniform random order in the declared gallery
     - Separate sequence and reaction holdouts. Pin the gallery and query direction.
   * - ``mutation_effects``

       Within each assay.
     - .. synrxn-task-metrics: mutation_effects
     - Zero change, or training median or mean
     - Parent enzyme or assay components. Test mutations within a parent separately.
   * - ``active_sites``

       Averaged over proteins.
     - .. synrxn-task-metrics: active_sites
     - Uniform random ranking of eligible residue IDs
     - Whole proteins and shared mechanism components
   * - ``enzyme_kinetic_parameters``

       Separately for *k*\ :sub:`cat`, *K*\ :sub:`m` and *K*\ :sub:`i`.
     - .. synrxn-task-metrics: enzyme_kinetic_parameters
     - Training median/mean per parameter and context
     - Enzyme or substrate measurement groups, with verified homology clusters for transfer

.. _metric-definitions:

Metric definitions
------------------

Errors and probability scores use valid outputs only, so always report them with
coverage. Recovery, label and sequence scores count a missing output as a failure.
*k* is a rank cutoff and *n* a number of experiments. The names below leave out the
cutoff, which results add, as in ``top_k.5.recall``.

In the formulas, *i* indexes records, *n* is their number, *y* a reference value and
:math:`\hat y` its prediction. *c* and :math:`\hat c` are true and predicted classes
among *K*, and *p* is a predicted probability. :math:`P_i` and :math:`G_i` are the
predicted and reference sets of record *i*. For ranked lists, *Q* is the number of
queries, :math:`G_q` the positives of query *q* and :math:`r_q` the rank of the first
positive. *A* is the set of accepted references. For experiment selection, *p* indexes
measured panels, :math:`C_p` their candidates, :math:`S_p(n)` the first *n* picks and
:math:`H_p` the candidates that meet the hit threshold.

.. synrxn-metric-definitions

Use a dummy predictor
---------------------

Profiles are discovered without loading datasets or importing chemical backends:

.. code:: python

   from synrxn.baseline.dummy import DummyPredictor, get_dummy_protocol
   from synrxn.metrics import evaluate_task

   print(get_dummy_protocol("product_distribution").as_dict())
   dummy = DummyPredictor("product_distribution", "train_mean", seed=7)
   dummy.fit(
       [[0.2, 0.6, 0.1], [0.4, 0.2, 0.2]],
       training_ids=["train-1", "train-2"],
   )
   predictions = dummy.predict(instance_ids=["held-out-1"])
   # [[0.3, 0.4, 0.15]], without normalizing the component sum.
   result = evaluate_task(
       "product_distribution", [[0.1, 0.7, 0.1]], predictions,
       unit="fraction", component_ids=["starting material", "product B", "product C"],
   )

Mean and median statistics, class frequencies and empirical resampling use the
training partition only. ``training_ids`` and prediction IDs must be disjoint. A
fixed seed and instance ID determine random predictions, so query order and batching
do not alter the result. This prevents accidental ID overlap. The caller must still
make sure that the supplied training targets come from the training partition.

Random ranking needs only available candidate IDs:

.. code:: python

   selector = DummyPredictor("condition_ranking", "random_order", seed=7)
   order = selector.predict(
       instance_ids=["held-out-panel"],
       candidate_ids=[["condition-A", "condition-B", "condition-C"]],
   )

Candidate-to-response dictionaries are rejected by the predictor. The measured
oracle is passed separately to the evaluator after selection. Available IDs and
pool membership must themselves follow the source contract. For sequential
comparisons, give every method the same initial observations and total budget.

``causal_persistence`` takes the last permitted observed value. It must not take
an unknown test target as that value. ``zero_change`` for mutation effects
predicts a native parent-to-variant delta of zero. Uniform probabilities, random
probabilities and sampled hard labels are distinct controls with different losses.

Verify the evaluator
--------------------

The following commands are provided for explicit execution. They do not train
models, generate fingerprints or benchmark source datasets::

    python -m synrxn.benchmarks.sanity --output .cache/synrxn/metric-sanity.json
    python -m synrxn.benchmarks.protocols --output .cache/synrxn/task-protocols.json

The sanity command checks each task's default variant on synthetic inputs:

* A perfect output reaches its specified ideal score.
* A controlled wrong output worsens that score.
* Missing outputs have zero coverage and the appropriate zero/undefined score.
* Chemistry checks need their supported backend. If it is unavailable, the check is reported as blocked and the command returns a nonzero status.

Nondefault variants and source-specific validators need their own checks.
Mechanism checks require the supported hydrogen-preserving SynKit comparator.
In this local checkout, the validated backend is under
``.cache/synrxn/backends/synkit-1.6.3+synrxn.1``. From the repository root, use
it without changing the default environment::

    PYTHONPATH=.cache/synrxn/backends/synkit-1.6.3+synrxn.1 python -m synrxn.benchmarks.sanity --output .cache/synrxn/metric-sanity.json

The control fixture supplies state traces only to test arithmetic. It does not
simulate a controller. A real control baseline must produce a bounded policy's
closed-loop rollout. A transition-state RMSD check does not establish a saddle, and
a mechanism replay checks representation consistency rather than laboratory
mechanistic truth.

Useful analytical checks include constant probability 0.5 giving Brier score
0.25 on complete binary labels, tied-score AUROC 0.5 when both classes exist,
and perfect native scalar/component predictions giving zero error. Uniform
random top-one selection in a complete measured panel has expected response
equal to that panel's mean response. Finite random runs fluctuate around
expectations, so one draw should not be asserted to equal its expected score.

A random-ranking null can be repeated with fixed predeclared seeds to quantify
its Monte Carlo variation. Those repetitions are not additional experimental
datasets or independent chemical replications. Synthetic oracle copies and
reference permutations must remain labeled evaluator fixtures.

Metric interpretation and failures
----------------------------------

Inspect ``get_task_metrics(task_id).as_dict()`` for variants and context
requirements. Scalar, component and geometry targets require ``unit``. Trajectories
also need ``time_unit``, and control adds ``action_unit`` and bounds. Energies and
forces each need their own native unit.

Every eligible reference retains a denominator. ``None`` represents a missing
prediction. A method that drops difficult outputs can show lower regression and
component errors, so compare those errors only at the same coverage. Undefined
quantities remain ``None``. Log loss can be infinite, and strict JSON has no value
for that, so choose a representation before export.

Composition errors preserve named component order and native scale. Finite
negative linear-model outputs still contribute error and are also reported as
physical-bound violations. The ``mean_total_mass_error`` field measures
predicted-versus-recorded component-sum disagreement. It does not identify the
physical mass omitted from the source measurement. No scorer renormalizes a
partially measured mixture.

Observed-positive retrieval is the default for the current literature, enzyme
association and active-site sources. Recall and reciprocal rank refer to the
supplied positive annotations. Unjudged candidates are not false positives or
confirmed negatives, and nDCG is suppressed in this mode. Complete-judgment variants
require a validated candidate universe. Average precision over residues also
requires complete binary labels for the eligible residues. Residues that M-CSA
leaves unannotated are not confirmed inactive.

Scope evaluation separates successful attempted experiments from distinct successful
substrate parents. Supply a verified candidate-to-parent mapping to measure
substrate coverage. Repeated positive conditions for one substrate count once.
Fractions with no positive reference groups are undefined. Source hit labels and any
continuous conversion measurement remain separate endpoints.

Chemical normalization, atom/charge conservation, stereochemical sign,
identifiability, homology clustering, design constraints, saddle validation and
physical simulator fidelity require source-specific checks. Generic metric
coverage does not establish those properties.

Construct a split
-----------------

.. code:: python

   from synrxn.split import get_task_split_protocol, make_task_split

   protocol = get_task_split_protocol("condition_ranking")
   report = make_task_split(
       "condition_ranking", records,
       group_fields=("panel_id", "component_id"), seed=7,
       provenance={"source_revision": "pinned", "grouping_version": "verified-v1"},
   )
   train_rows = [records[i] for i in report["indices"]["train"]]

``group_fields`` means a transitive union of equal values in each field, not a
grouping by their combined tuple. A panel linked to another panel by a shared
component stays with it. Fields must be complete, checked against the source and namespaced.
The splitter does not derive scaffolds or homology groups from arbitrary strings.

Whole documents, measured candidate panels, complete trajectories, mechanisms and
endpoint triplets are mandatory where required by the task. Native, random
and transfer strategies retain those units. You can supply verified
equivalent fields or complete groups of dependent records. Records from one physical
observation stay together, as do records derived from each other. Campaign and broad
parent identity are optional transfer axes, so a substrate holdout within a campaign
stays distinct from a test on unseen campaigns.

Never pass ``split``, ``native_split``, ``proposed_split``, ``derived_split`` or
fold assignments as dependency groups. They record memberships and give no reason
for records to stay together. The source registry currently mixes some of these
roles in ``group_fields``. The protocol report separates them and lists their source
validation as pending. A field named ``native_split`` does not prove its labels came
from a published native evaluation.

The strategies are grouped and stratified-group assignment, transfer across verified
sources, families, scaffolds, proteins, campaigns or entities, chronological
grouping, validated native memberships and a random split for comparison. Fit
preprocessing and selection rules inside training only. Chronological splits require
real source timestamps and fail when interleaved hard dependencies prevent causal
boundaries. Releases with only train and test partitions are reported without a
validation partition. Other requested partitions must have enough independent
groups.

Report achieved sizes, IDs, groups, overlap, missing lineage, labels unseen in
training and the exact generalization axis. Duplicate-block constraints can prevent
exact row-ratio matching. Reuse one fixed membership file across tasks that share
records. Retrieval galleries, finite-oracle candidate pools and controller
environments need contracts beyond a row split.

For current selected sources, HiTEA needs whole panels plus its prepared cross-panel
components. C06 supports transfer across solvent pairs or condition regions.
QuantumPioneer supports the proposed reactant-pair holdout. Minot's current scope
view has proposed substrate-parent memberships. Its column named ``native_split``
inherits an earlier generated expansion split and must not be reported as a
published native or chronological protocol. Campaign and date fields must be
extracted and validated before they can support stronger transfer claims.

Repeated-fold APIs reject empty or indivisible holdouts and discard stale membership
when the records change. Deterministic grouped outer folds repeat the same
partition. Use ``make_task_split`` with verified grouping fields for source-specific
protocols.

API discovery
-------------

.. code:: python

   from synrxn.baseline.dummy import list_dummy_protocols
   from synrxn.benchmarks.protocols import task_protocol_catalog
   from synrxn.metrics import list_task_metrics
   from synrxn.split import get_task_split_protocols

   metrics = list_task_metrics()
   splits = get_task_split_protocols()
   controls = list_dummy_protocols()
      protocols = task_protocol_catalog()

The last call reports which tasks have full profiles, which have a generic dummy,
which need a specialized adapter and which source bindings are not yet validated. It
reads registry definitions and code profiles only.