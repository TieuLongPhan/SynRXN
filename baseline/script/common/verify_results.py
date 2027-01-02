"""Check the saved baseline results offline. Needs only the standard library."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCRIPT = HERE.parent
GROUPS = {'reaction_balancing', 'reaction_classification', 'atom_mapping', 'mechanistic_prediction', 'reaction_clustering'}
CHECKS = (
    ("check.py", "--paper"),
    ("overlap.py",),
    ("extend.py",),
    ("test_extension.py",),
    ("test_repairs.py",),
)


def locate(name):
    """Find a script by file name. The four method groups keep their own folders."""
    found = [p for p in SCRIPT.rglob(name) if p.parent.name != "review"]
    if len(found) > 1:
        found = [p for p in found if p.parent.name not in GROUPS]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {name}, found {found}")
    return found[0]


def compare_leaderboard():
    """Require leaderboard/baselines.json to agree with the results table."""
    sys.path.insert(0, str(ROOT / "synrxn/access"))
    from leaderboard import BASELINES, baselines
    table = baselines(HERE.parents[1] / "result")
    if table != json.loads(BASELINES.read_text(encoding="utf-8")):
        raise ValueError("leaderboard/baselines.json is out of date. Run "
                         "python synrxn/access/leaderboard.py baselines")
    print(f"PASS · leaderboard agrees on {len(table['evaluations'])} scores")


if __name__ == "__main__":
    for script, *args in CHECKS:
        print("Checking", script, *args, flush=True)
        subprocess.run([sys.executable, "-B", "-S", "-E", "-X", "utf8", str(locate(script)), *args],
                       cwd=ROOT, check=True)
    compare_leaderboard()
