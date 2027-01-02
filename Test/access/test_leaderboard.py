import json

import pytest

from synrxn.access import leaderboard
from synrxn.access.leaderboard import check, ranked


def _row(better, score, other, control):
    return {"better": better, "primary": "A", "score": score, "other": "B", "other_score": other,
            "control": "C", "control_score": control}


def test_ranking_follows_the_direction_of_the_metric():
    higher = ranked(_row("Higher", "0.7", "0.9", "0.1"))
    assert [(e["rank"], e["method"]) for e in higher] == [(1, "B"), (2, "A"), (3, "C")]
    lower = ranked(_row("Lower", "0.7", "0.9", "0.1"))
    assert [e["method"] for e in lower] == ["C", "A", "B"]


def test_equal_scores_share_a_rank_and_missing_scores_are_left_out():
    entries = ranked(_row("Higher", "0.5", "0.5", ""))
    assert [(e["rank"], e["role"]) for e in entries] == [(1, "Proposed method"), (1, "Alternative method")]


KNOWN = {"e/x": {"entries": [{"method": "Baseline"}]}}
GOOD = {"evaluation": "e/x", "method": "Mine", "score": 1.5, "submitter": "A", "code": "https://example.org/c"}


def test_a_complete_submission_passes():
    assert check(GOOD, KNOWN) == []


@pytest.mark.parametrize("change, message", [
    ({"score": "high"}, "finite number"),
    ({"score": float("nan")}, "finite number"),
    ({"code": "http://example.org"}, "https link"),
    ({"evaluation": "e/y"}, "Unknown evaluation"),
    ({"method": "baseline"}, "already listed"),
    ({"date": "Jan 1"}, "date must"),
    ({"extra": 1}, "Unknown field"),
])
def test_invalid_submissions_are_explained(change, message):
    assert any(message in problem for problem in check({**GOOD, **change}, KNOWN))


def test_build_adds_valid_submissions_and_skips_invalid_ones(tmp_path, monkeypatch):
    base = {"evaluations": [{"id": "e/x", "better": "Lower", "entries": [
        {"method": "Control", "role": "Control", "score": 5.0, "status": "reference"}]}]}
    (tmp_path / "baselines.json").write_text(json.dumps(base))
    folder = tmp_path / "submissions"
    folder.mkdir()
    (folder / "a.json").write_text(json.dumps(GOOD))
    (folder / "b.json").write_text(json.dumps({**GOOD, "method": "Bad", "score": "x"}))
    monkeypatch.setattr(leaderboard, "BASELINES", tmp_path / "baselines.json")
    monkeypatch.setattr(leaderboard, "SUBMISSIONS", folder)
    entries = leaderboard.build(today="2027-01-02")["evaluations"][0]["entries"]
    assert (
        [(e["rank"], e["method"], e["status"]) for e in entries]
        == [(1, "Mine", "submitted"), (2, "Control", "reference")]
    )
    assert entries[0]["date"] == "2027-01-02"
