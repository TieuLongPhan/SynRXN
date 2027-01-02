"""The evaluation page must define and list every score the task profiles report."""
import re

import pytest

from synrxn.metrics import list_task_metrics
from synrxn.reconstruction.paths import REPO
from synrxn.reconstruction.presentation.evaluation_metrics import (
    DEFINITIONS, SUPPORTING, definition, expand, reported_names,
)

PAGE = (REPO / "doc/task_evaluation.rst").read_text(encoding="utf-8")


def test_every_reported_score_has_one_definition():
    used = set()
    for profile in list_task_metrics().values():
        for variant in profile.variants.values():
            for name in set(variant.metrics) - SUPPORTING:
                used.add(definition(variant.scorer, name)[0])
    anchors = re.findall(r"\.\. _(metric-[\w-]+):", expand(PAGE))
    assert len(anchors) == len(set(anchors))
    assert used == set(anchors) - {"metric-definitions"}
    assert len(used) == sum(len(group[2]) for group in DEFINITIONS)


def test_page_lists_the_metrics_of_every_task():
    assert set(re.findall(r"synrxn-task-metrics: (\w+)", PAGE)) == set(list_task_metrics())
    page = expand(PAGE)
    assert "synrxn-task-metrics" not in page and ".. synrxn-metric-definitions" not in page
    variants = sum(len(profile.variants) for profile in list_task_metrics().values())
    assert page.count("| **Primary** ") == variants


def test_cutoffs_and_unavailable_scores():
    assert definition("ranked_retrieval", "top_k.5.recall")[1] == "Recall@5"
    assert definition("observed_optimization", "budgets.1.mean_observed_regret")[1] == "Regret@1"
    tasks = list_task_metrics()
    observed = tasks["impurity_prediction"].variants["observed_identities"]
    assert reported_names(observed) == ["coverage"]
    assert "direction_accuracy" not in reported_names(tasks["yield_conversion"].variants["native_response"])
    with pytest.raises(KeyError):
        definition("regression", "unknown")
