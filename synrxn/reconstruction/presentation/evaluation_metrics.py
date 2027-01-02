"""Write the metric lists of the evaluation page from the scorer profiles."""
from __future__ import annotations

import re

from synrxn.metrics import list_task_metrics

ARROWS = {"maximize": "\N{NO-BREAK SPACE}↑", "minimize": "\N{NO-BREAK SPACE}↓"}

# Group title, scorers, and (score name, label, definition, range).
# The definitions describe synrxn.metrics.primitives, .reference and .mechanism.
DEFINITIONS = (
    ("Scalar targets", ("regression", ),
     (("mae", "MAE", "Mean absolute error over valid predictions.", "0 to ∞, native unit"),
      ("rmse", "RMSE", "Square root of the mean squared error. Large errors weigh more than in MAE.",
       "0 to ∞, native unit"), ("r2", "R²",
                                "1 − (squared error ÷ squared deviation of the references from their mean). "
                                "Undefined for constant references.", "−∞ to 1"),
      ("spearman", "Spearman ρ",
       "Correlation between the ranks of references and predictions. Ties share their mean rank.", "−1 to 1"),
      ("direction_accuracy", "Direction accuracy", "Share of nonzero signed references whose sign is predicted. "
       "Computed only with ``signed=True``.", "0 to 1"),
      )), ("Class labels and probabilities", ("classification", "binary"),
           (("accuracy", "Accuracy", "Share of references with the correct label. Missing outputs are wrong.",
             "0 to 1"), ("macro_f1", "Macro-F1", "F1 per class, averaged with equal class weight.",
                         "0 to 1"), ("balanced_accuracy", "Balanced accuracy",
                                     "Recall per class, averaged over the classes in the references.", "0 to 1"),
            ("mcc", "MCC",
             "Matthews correlation between reference and predicted labels. Undefined if any output is missing "
             "or either label vector is constant.",
             "−1 to 1"), ("average_precision", "Average precision",
                          "Precision averaged over recall steps as the probability threshold falls "
                          "(AUPRC without interpolation).", "0 to 1"),
            ("auroc", "AUROC",
             "Probability that a random positive is scored above a random negative. Ties count one half. "
             "Needs both classes.", "0 to 1, chance 0.5"),
            ("brier_score", "Brier score",
             "Mean squared difference between the predicted probability and the 0/1 label.",
             "0 to 1"), ("log_loss", "Log loss",
                         "Mean negative log-probability of the true label. Not clipped, so one certain wrong "
                         "prediction makes it infinite.",
                         "0 to ∞"), ("expected_calibration_error", "Calibration error (ECE)",
                                     "Gap between mean probability and observed positive "
                                     "fraction in each probability bin (10 by default), weighted by bin size.",
                                     "0 to 1"), ("selective_risk_coverage", "Risk–coverage curve",
                                                 "Error rate among the most confident predictions, at each share "
                                                 "of references retained.", "curve"),
            )), ("Protein residues", ("residue_probabilities", ),
                 (("protein_macro_average_precision", "Protein-macro average precision",
                   "Average precision per protein, then averaged "
                   "over completely predicted proteins that have both residue classes.", "0 to 1"), )),
    ("Sets of entities, edits, sites or species", ("set_recovery", ),
     (("micro_f1", "Micro-F1", "F1 from true positives, false positives and false negatives pooled over all records.",
       "0 to 1"), ("macro_f1", "Record-macro F1", "F1 per record, averaged over records.",
                   "0 to 1"),
      ("exact_match", "Exact set match", "Share of records whose predicted set equals the reference set.", "0 to 1"),
      ("observed_recall", "Observed recall", "Share of all reference items recovered, pooled over records.", "0 to 1"),
      ("query_macro_recall", "Record-macro recall",
       "Share of reference items recovered per record, averaged over records "
       "with at least one item.", "0 to 1"), ("false_edit_rate", "False-edit rate",
                                              "Share of records with an empty reference, such as clean controls, that "
                                              "received any predicted item.", "0 to 1"),
      )), ("Ranked candidates", ("ranked_retrieval", ),
           (("top_k.recall", "Recall@k",
             "Share of a query's positives found in the first k candidates, averaged over queries.", "0 to 1"),
            ("top_k.hit_rate", "Hit rate@k", "Share of queries with at least one positive in the first k candidates "
             "(top-k accuracy).", "0 to 1"),
            ("top_k.reciprocal_rank", "MRR@k",
             "1 ÷ rank of the first positive, or 0 if none is in the first k, averaged over "
             "queries.", "0 to 1"), ("top_k.ndcg", "nDCG@k",
                                     "Rank-discounted gain of the first k candidates ÷ that of the ideal order. "
                                     "Needs complete relevance judgments.", "0 to 1"),
            )), ("Accepted products and atom mappings", ("reference_contract", ),
                 (("top1_accuracy", "Top-1 accuracy",
                   "Share of eligible reactions whose first candidate is an accepted reference.", "0 to 1"),
                  ("topk_accuracy", "Top-k accuracy",
                   "Share with an accepted reference among the first k distinct valid candidates. "
                   "The task contract sets k (5 by default).", "0 to 1"),
                  ("valid_output_coverage", "Valid output coverage",
                   "Share of eligible reactions with at least one valid candidate.", "0 to 1"),
                  )), ("Mechanisms", ("mechanism", ),
                       (("top_k.trajectory_recovery", "Trajectory recovery@k",
                         "Share of cases where one of the first k mechanisms passes strict "
                         "replay and matches the reference steps in order.", "0 to 1"),
                        ("top_k.event_recovery", "Event recovery@k",
                         "As trajectory recovery, but matching the electron events and allowing "
                         "independent events to swap.", "0 to 1"),
                        ("top_k.strict_validity", "Strict validity@k",
                         "Share of cases where one of the first k mechanisms passes strict replay.",
                         "0 to 1"), ("top_k.net_equivalence", "Net equivalence@k",
                                     "Share of cases where one of the first k mechanisms reaches the reference "
                                     "endpoints. Uninformative when the endpoints are given.", "0 to 1"),
                        )),
    ("Choosing experiments from a measured panel", ("observed_optimization", ),
     (("budgets.mean_observed_regret", "Regret@n",
       "Best response in the panel minus the best found in n picks (reversed when "
       "minimizing), averaged over panels.", "0 to ∞, native unit"),
      ("budgets.mean_best_response", "Best response@n",
       "Best measured response found in n picks, averaged over panels.", "native unit"),
      ("budgets.hit_rate", "Hit rate@n", "Share of panels where n picks include a response that meets the source's hit "
       "threshold.",
       "0 to 1"), ("budgets.source_hit_recovery", "Hit recovery@n",
                   "Share of a panel's hits found in n picks, averaged over panels that "
                   "have hits.", "0 to 1"), ("budgets.scope_hit_group_recovery", "Substrate-group recovery@n",
                                             "Share of a panel's hit-bearing substrate groups found "
                                             "in n picks. Several hits in one group count once.", "0 to 1"),
      ("budgets.mean_scope_hit_groups_recovered", "Substrate groups found@n",
       "Number of hit-bearing substrate groups found in n "
       "picks, as a mean per panel. The total over panels is also returned.",
       "0 to ∞"), ("budgets.mean_observed_failures", "Failures@n",
                   "Mean number of distinct picks per panel that miss the hit threshold.",
                   "0 to n"), ("budgets.observed_candidate_coverage", "Panel explored@n",
                               "Share of a panel's candidates tried in n picks.", "0 to 1"),
      )), ("Action sequences", ("sequence_recovery", ),
           (("mean_normalized_edit_distance", "Normalized edit distance",
             "Insertions, deletions and substitutions ÷ length of the "
             "longer sequence, averaged over records. A missing output scores 1.", "0 to 1"),
            ("mean_edit_distance", "Edit distance", "Mean number of insertions, deletions and substitutions.",
             "0 to ∞"), ("exact_match", "Exact sequence match", "Share of records whose whole sequence is reproduced.",
                         "0 to 1"),
            )),
    ("Mixtures", ("composition", ),
     (("component_mae_by_id", "MAE per component", "Mean absolute error of each named component.",
       "0 to ∞, native unit"), ("component_mae", "Component MAE",
                                "Mean absolute error over all components and records.", "0 to ∞, native unit"),
      ("mean_l1_error", "L1 error", "Absolute errors summed over the components of a record, averaged over records.",
       "0 to ∞, native unit"), ("mean_total_mass_error", "Component-sum error",
                                "Mean absolute difference between predicted and recorded component sums.",
                                "0 to ∞, native unit"), ("negative_prediction_component_count", "Negative predictions",
                                                         "Number of predicted component values below zero.", "0 to ∞"),
      )), ("Clusters", ("clustering", ), (("adjusted_rand_index", "Adjusted Rand index",
                                           "Pairwise agreement between clusters and reference classes, corrected for "
                                           "chance.", "−0.5 to 1, chance 0"),
                                          ("normalized_mutual_information", "Normalized mutual information",
                                           "Information shared by clusters and classes ÷ the mean "
                                           "of their entropies.", "0 to 1"),
                                          )),
    ("Time series and control", ("trajectory", "control"),
     (("macro_mae", "Trajectory MAE", "MAE per complete trajectory, averaged over trajectories.",
       "0 to ∞, native unit"), ("macro_rmse", "Trajectory RMSE",
                                "RMSE per complete trajectory, averaged over trajectories.", "0 to ∞, native unit"),
      ("mean_integrated_squared_error", "Integrated squared error", "Squared error integrated over time, averaged over "
       "trajectories.",
       "0 to ∞, unit² × time"), ("control_records.integrated_squared_action", "Control effort",
                                 "Squared control action integrated over time, per episode.", "0 to ∞, unit² × time"),
      ("control_records.action_bound_violations", "Action-bound violations",
       "Sampled points per episode where the action leaves "
       "its limits.", "0 to ∞"), ("control_records.state_bound_violations", "State-bound violations",
                                  "Sampled points per episode where the controlled state "
                                  "leaves its limits.", "0 to ∞"),
      )), ("Geometries, energies and forces", ("geometry", "energy_forces"),
           (("mean_aligned_rmsd", "Aligned RMSD",
             "Root-mean-square atom distance after the best rotation, without reflection, and the "
             "best accepted atom permutation, averaged over cases.", "0 to ∞, length"),
            ("force_components.mae", "Force MAE", "Mean absolute error over Cartesian force components.",
             "0 to ∞, force unit"), ("force_components.rmse", "Force RMSE", "RMSE over Cartesian force components.",
                                     "0 to ∞, force unit"),
            ("energy.mae", "Energy MAE", "Mean absolute error over configuration energies.", "0 to ∞, energy unit"),
            ("energy.rmse", "Energy RMSE", "RMSE over configuration energies.", "0 to ∞, energy unit"),
            )), ("All scorers", (),
                 (("coverage", "Coverage",
                   "Share of eligible references with a valid output. Time series need every point. Energies and "
                   "forces need both for the same configuration. Mechanism results name it ``prediction_coverage``.",
                   "0 to 1"), )),
)

# Formulas in LaTeX, keyed by group title and score name. Symbols are explained on the page.
FORMULAS = {
    ("Scalar targets", "mae"): r"\frac{1}{n}\sum_i \lvert y_i-\hat y_i\rvert",
    ("Scalar targets", "rmse"): r"\sqrt{\frac{1}{n}\sum_i (y_i-\hat y_i)^2}",
    ("Scalar targets", "r2"): r"1-\frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}",
    ("Scalar targets", "spearman"): r"\operatorname{corr}\big(\operatorname{rank}(y),\operatorname{rank}(\hat y)\big)",
    ("Scalar targets", "direction_accuracy"): (
        r"\frac{\lvert\{i:\ y_i\neq 0,\ \operatorname{sign}\hat y_i=\operatorname{sign}y_i\}\rvert}{\lvert\{i:\ y_i\neq"
        r" 0\}\rvert}"
    ),
    ("Class labels and probabilities", "accuracy"): r"\frac{1}{n}\sum_i \mathbf{1}[\hat c_i=c_i]",
    ("Class labels and probabilities", "macro_f1"): r"\frac{1}{K}\sum_k \frac{2\,TP_k}{2\,TP_k+FP_k+FN_k}",
    ("Class labels and probabilities", "balanced_accuracy"): r"\frac{1}{K}\sum_k \frac{TP_k}{TP_k+FN_k}",
    (
        "Class labels and probabilities",
        "mcc",
    ): r"\frac{n\,m-\sum_k p_k t_k}{\sqrt{(n^2-\sum_k p_k^2)(n^2-\sum_k t_k^2)}}",
    ("Class labels and probabilities", "average_precision"): r"\sum_j (R_j-R_{j-1})\,P_j",
    ("Class labels and probabilities", "auroc"): r"\Pr(s^{+}>s^{-})+\tfrac{1}{2}\Pr(s^{+}=s^{-})",
    ("Class labels and probabilities", "brier_score"): r"\frac{1}{n}\sum_i (p_i-y_i)^2",
    ("Class labels and probabilities", "log_loss"): r"-\frac{1}{n}\sum_i \ln p_{i,c_i}",
    (
        "Class labels and probabilities",
        "expected_calibration_error",
    ): r"\sum_b \frac{n_b}{n}\,\lvert\bar p_b-\bar y_b\rvert",
    (
        "Class labels and probabilities",
        "selective_risk_coverage",
    ): r"\big(\text{coverage}(\tau),\ \text{error rate}(\tau)\big)\ \text{over thresholds }\tau",
    (
        "Protein residues",
        "protein_macro_average_precision",
    ): r"\frac{1}{\lvert\mathcal{P}\rvert}\sum_{q\in\mathcal{P}}\mathrm{AP}_q",
    (
        "Sets of entities, edits, sites or species",
        "micro_f1",
    ): r"\frac{2\sum_i\lvert P_i\cap G_i\rvert}{\sum_i\lvert P_i\rvert+\sum_i\lvert G_i\rvert}",
    (
        "Sets of entities, edits, sites or species",
        "macro_f1",
    ): r"\frac{1}{n}\sum_i \frac{2\lvert P_i\cap G_i\rvert}{\lvert P_i\rvert+\lvert G_i\rvert}",
    ("Sets of entities, edits, sites or species", "exact_match"): r"\frac{1}{n}\sum_i \mathbf{1}[P_i=G_i]",
    (
        "Sets of entities, edits, sites or species",
        "observed_recall",
    ): r"\frac{\sum_i\lvert P_i\cap G_i\rvert}{\sum_i\lvert G_i\rvert}",
    (
        "Sets of entities, edits, sites or species",
        "query_macro_recall",
    ): r"\frac{1}{n'}\sum_{i:\,G_i\neq\emptyset}\frac{\lvert P_i\cap G_i\rvert}{\lvert G_i\rvert}",
    (
        "Sets of entities, edits, sites or species",
        "false_edit_rate",
    ): r"\frac{\lvert\{i:\ G_i=\emptyset,\ P_i\neq\emptyset\}\rvert}{\lvert\{i:\ G_i=\emptyset\}\rvert}",
    (
        "Ranked candidates",
        "top_k.recall",
    ): r"\frac{1}{Q}\sum_q \frac{\lvert \mathrm{top}_k(q)\cap G_q\rvert}{\lvert G_q\rvert}",
    ("Ranked candidates", "top_k.hit_rate"): r"\frac{1}{Q}\sum_q \mathbf{1}[\mathrm{top}_k(q)\cap G_q\neq\emptyset]",
    ("Ranked candidates", "top_k.reciprocal_rank"): r"\frac{1}{Q}\sum_q \frac{\mathbf{1}[r_q\le k]}{r_q}",
    (
        "Ranked candidates",
        "top_k.ndcg",
    ): r"\frac{\mathrm{DCG}_k}{\mathrm{IDCG}_k},\quad \mathrm{DCG}_k=\sum_{j=1}^{k}\frac{2^{g_j}-1}{\log_2(j+1)}",
    ("Accepted products and atom mappings", "top1_accuracy"): r"\frac{1}{N}\sum_i \mathbf{1}[c_{i,1}\in A_i]",
    (
        "Accepted products and atom mappings",
        "topk_accuracy",
    ): r"\frac{1}{N}\sum_i \mathbf{1}[\{c_{i,1},\dots,c_{i,k}\}\cap A_i\neq\emptyset]",
    (
        "Accepted products and atom mappings",
        "valid_output_coverage",
    ): r"\frac{1}{N}\sum_i \mathbf{1}[\text{case } i \text{ has a valid candidate}]",
    (
        "Mechanisms",
        "top_k.trajectory_recovery",
    ): r"\frac{1}{N}\sum_i \max_{j\le k}\mathbf{1}[\text{strict replay and steps match}]",
    (
        "Mechanisms",
        "top_k.event_recovery",
    ): r"\frac{1}{N}\sum_i \max_{j\le k}\mathbf{1}[\text{strict replay and events match}]",
    ("Mechanisms", "top_k.strict_validity"): r"\frac{1}{N}\sum_i \max_{j\le k}\mathbf{1}[\text{strict replay passes}]",
    ("Mechanisms", "top_k.net_equivalence"): r"\frac{1}{N}\sum_i \max_{j\le k}\mathbf{1}[\text{endpoints match}]",
    (
        "Choosing experiments from a measured panel",
        "budgets.mean_observed_regret",
    ): r"\frac{1}{P}\sum_p\Big(\max_{c\in C_p}y_c-\max_{c\in S_p(n)}y_c\Big)",
    (
        "Choosing experiments from a measured panel",
        "budgets.mean_best_response",
    ): r"\frac{1}{P}\sum_p\max_{c\in S_p(n)}y_c",
    (
        "Choosing experiments from a measured panel",
        "budgets.hit_rate",
    ): r"\frac{1}{P}\sum_p\mathbf{1}[S_p(n)\cap H_p\neq\emptyset]",
    (
        "Choosing experiments from a measured panel",
        "budgets.source_hit_recovery",
    ): r"\frac{1}{P'}\sum_{p:\,H_p\neq\emptyset}\frac{\lvert S_p(n)\cap H_p\rvert}{\lvert H_p\rvert}",
    (
        "Choosing experiments from a measured panel",
        "budgets.scope_hit_group_recovery",
    ): r"\frac{1}{P'}\sum_{p}\frac{\lvert\mathrm{groups}(S_p(n)\cap H_p)\rvert}{\lvert\mathrm{groups}(H_p)\rvert}",
    (
        "Choosing experiments from a measured panel",
        "budgets.mean_scope_hit_groups_recovered",
    ): r"\frac{1}{P}\sum_p\lvert\mathrm{groups}(S_p(n)\cap H_p)\rvert",
    (
        "Choosing experiments from a measured panel",
        "budgets.mean_observed_failures",
    ): r"\frac{1}{P}\sum_p\lvert S_p(n)\setminus H_p\rvert",
    (
        "Choosing experiments from a measured panel",
        "budgets.observed_candidate_coverage",
    ): r"\frac{1}{P}\sum_p\frac{\lvert S_p(n)\rvert}{\lvert C_p\rvert}",
    (
        "Action sequences",
        "mean_normalized_edit_distance",
    ): r"\frac{1}{n}\sum_i\frac{d(s_i,\hat s_i)}{\max(\lvert s_i\rvert,\lvert\hat s_i\rvert)}",
    ("Action sequences", "mean_edit_distance"): r"\frac{1}{n}\sum_i d(s_i,\hat s_i)",
    ("Action sequences", "exact_match"): r"\frac{1}{n}\sum_i \mathbf{1}[\hat s_i=s_i]",
    (
        "Mixtures",
        "component_mae_by_id",
    ): r"\frac{1}{n}\sum_i\lvert y_{ik}-\hat y_{ik}\rvert\quad\text{for each component }k",
    ("Mixtures", "component_mae"): r"\frac{1}{nK}\sum_i\sum_k\lvert y_{ik}-\hat y_{ik}\rvert",
    ("Mixtures", "mean_l1_error"): r"\frac{1}{n}\sum_i\sum_k\lvert y_{ik}-\hat y_{ik}\rvert",
    ("Mixtures", "mean_total_mass_error"): r"\frac{1}{n}\sum_i\Big\lvert\sum_k\hat y_{ik}-\sum_k y_{ik}\Big\rvert",
    ("Mixtures", "negative_prediction_component_count"): r"\sum_i\sum_k\mathbf{1}[\hat y_{ik}<0]",
    (
        "Clusters",
        "adjusted_rand_index",
    ): r"\frac{\mathrm{RI}-\mathbb{E}[\mathrm{RI}]}{\max\mathrm{RI}-\mathbb{E}[\mathrm{RI}]}",
    ("Clusters", "normalized_mutual_information"): r"\frac{I(U;V)}{\tfrac{1}{2}\big(H(U)+H(V)\big)}",
    ("Time series and control", "macro_mae"): r"\frac{1}{T}\sum_t\frac{1}{m_t}\sum_j\lvert y_{tj}-\hat y_{tj}\rvert",
    ("Time series and control", "macro_rmse"): r"\frac{1}{T}\sum_t\sqrt{\frac{1}{m_t}\sum_j (y_{tj}-\hat y_{tj})^2}",
    (
        "Time series and control",
        "mean_integrated_squared_error",
    ): r"\frac{1}{T}\sum_t\int\big(y_t(\tau)-\hat y_t(\tau)\big)^2\,d\tau",
    ("Time series and control", "control_records.integrated_squared_action"): r"\int a(\tau)^2\,d\tau",
    (
        "Time series and control",
        "control_records.action_bound_violations",
    ): r"\sum_j\mathbf{1}[a_j\notin[a_{\min},a_{\max}]]",
    (
        "Time series and control",
        "control_records.state_bound_violations",
    ): r"\sum_j\mathbf{1}[x_j\notin[x_{\min},x_{\max}]]",
    (
        "Geometries, energies and forces",
        "mean_aligned_rmsd",
    ): r"\frac{1}{n}\sum_i\min_{R,\pi}\sqrt{\frac{1}{m}\sum_a\lVert R\,x_{\pi(a)}-\hat x_a\rVert^2}",
    (
        "Geometries, energies and forces",
        "force_components.mae",
    ): r"\frac{1}{\lvert C\rvert}\sum_{c}\lvert f_c-\hat f_c\rvert",
    (
        "Geometries, energies and forces",
        "force_components.rmse",
    ): r"\sqrt{\frac{1}{\lvert C\rvert}\sum_{c}(f_c-\hat f_c)^2}",
    ("Geometries, energies and forces", "energy.mae"): r"\frac{1}{n}\sum_i\lvert E_i-\hat E_i\rvert",
    ("Geometries, energies and forces", "energy.rmse"): r"\sqrt{\frac{1}{n}\sum_i (E_i-\hat E_i)^2}",
    ("All scorers", "coverage"): r"\frac{\text{eligible references with a valid output}}{\text{eligible references}}",
}

# Denominators and totals returned beside a score that the page already lists.
SUPPORTING = frozenset({
    "budgets.scope_hit_groups_recovered_total", "budgets.scope_hit_group_denominator_total",
    "budgets.scope_hit_group_recovery_panel_denominator", "budgets.scope_hit_group_panel_denominator",
})
# Set scores that need complete annotations; the scorer returns None for them otherwise.
COMPLETE_ONLY = frozenset({"micro_f1", "macro_f1", "exact_match", "false_edit_rate"})


def _anchor(group, name):
    slug = re.sub(r"[^a-z0-9]+", "-", f"{group[1][0] if group[1] else 'all'} {name}".lower())
    return "metric-" + slug


def definition(scorer, name):
    """Find the definition of a score, whose name may include a cutoff.

    :param scorer: Scorer of the metric variant.
    :param name: Score name, such as ``top_k.5.recall``.
    :return: Reference anchor, label with its cutoff, and the definition record.
    """
    cutoff = next((part for part in name.split(".") if part.isdecimal()), None)
    plain = ".".join(part for part in name.split(".") if not part.isdecimal())
    for group in DEFINITIONS:
        for record in group[2]:
            if record[0] == plain and (scorer in group[1] or not group[1]):
                label = re.sub(r"@\w$", "@" + cutoff, record[1]) if cutoff else record[1]
                return _anchor(group, plain), label, record
    raise KeyError(f"no definition of {name!r} for {scorer}")


def reported_names(variant):
    """Return the other scores that a variant reports, in definition order."""
    chosen = {re.sub(r"\.\d+", "", name) for name in (variant.primary_metric, variant.secondary_metric) if name}
    skipped = chosen | SUPPORTING
    if variant.scorer == "set_recovery" and variant.defaults.get("observed_only"):
        skipped |= COMPLETE_ONLY
    if variant.scorer == "regression" and not variant.defaults.get("signed"):
        skipped |= {"direction_accuracy"}
    if variant.scorer == "reference_contract":
        skipped |= {"coverage"}  # returned as valid_output_coverage
    order = [record[0] for group in DEFINITIONS for record in group[2]]
    return sorted((name for name in variant.metrics if name not in skipped), key=order.index)


def task_cell(profile):
    """Write the metrics of one task as reStructuredText paragraphs.

    :param profile: Metric profile of the task.
    :return: Lines for a table cell, the default variant first.
    """
    def link(variant, name):
        anchor, label, _ = definition(variant.scorer, name)
        direction = variant.metrics[re.sub(r"\.\d+", "", name)]
        return f":ref:`{label}{ARROWS.get(direction, '')} <{anchor}>`"

    lines = []
    variants = sorted(profile.variants.items(), key=lambda item: item[0] != profile.default_variant)
    for name, variant in variants:
        if len(variants) > 1:
            lines += [f"``{name}``", ""]
        lines += ["| **Primary** " + link(variant, variant.primary_metric)]
        if variant.secondary_metric:
            lines += ["| **Secondary** " + link(variant, variant.secondary_metric)]
        lines += ["| Also " + ", ".join(link(variant, other) for other in reported_names(variant)), ""]
    return lines[:-1]


def definition_tables():
    """Write one table of definitions for each kind of output."""
    lines = []
    for group in DEFINITIONS:
        title, _, records = group
        lines += [
            title, "~" * len(title), "", ".. list-table::", "   :header-rows: 1", "   :widths: 18 24 40 18",
            "   :class: synrxn-metric-definitions", "", "   * - Metric", "     - Formula", "     - Definition",
            "     - Range"
        ]
        for name, label, text, limits in records:
            lines += [f"   * - .. _{_anchor(group, name)}:", "", f"       {label}", "", f"       ``{name}``",
                      f"     - :math:`{FORMULAS[title, name]}`", f"     - {text}", f"     - {limits}"]
        lines += [""]
    return "\n".join(lines)


def expand(source):
    """Replace the metric placeholders of the evaluation page.

    :param source: Page source with ``.. synrxn-task-metrics: <task>`` and
        ``.. synrxn-metric-definitions`` placeholders.
    :return: Complete reStructuredText.
    """
    profiles = list_task_metrics()

    def cell(match):
        indent = " " * len(match[1])
        return match[1] + ("\n" + indent).join(task_cell(profiles[match[2]])).replace("\n" + indent + "\n", "\n\n")

    source = re.sub(r"^( +- )\.\. synrxn-task-metrics: (\w+)$", cell, source, flags=re.M)
    return source.replace(".. synrxn-metric-definitions", definition_tables())
