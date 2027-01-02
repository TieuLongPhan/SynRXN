"""Fixed seed sensitivity runs. These never select the best test seed or replace an original."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import argparse
import os
from pathlib import Path
import shutil


def run(seed, include_hitea):
    dest = Path("sensitivity")/str(seed)
    if shutil.disk_usage(".").free < 10_000_000_000:
        raise OSError("Stopped at the 10 GB storage reserve")
    dest.mkdir(exist_ok=False, parents=True)
    os.environ["S3_OUT"] = str(dest)
    import responses, policies, sites, screens
    for n in (12,57):
        sites.run(n,seed)
    for n in (59,60):
        policies.flow(n,seed)
    for name in ("minot","bh","cernak","uspto"):
        responses.run(name,seed)
        if name=="uspto":
            continue
        _, frame, x = responses.load(name)
        if name=="minot":
            for n in (53,54,55,56):
                mask = frame.source_table==n
                screens.evaluate(n,frame[mask],x[mask],seed)
        else:
            screens.evaluate(13 if name=="bh" else 58,frame,x,seed)
    if include_hitea:
        from provisional import hitea
        hitea(seed)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=(17,29,43))
    parser.add_argument("--hitea",action="store_true")
    args = parser.parse_args()
    run(args.seed,args.hitea)
