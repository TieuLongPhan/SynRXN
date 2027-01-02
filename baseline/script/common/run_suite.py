"""Run S3 in a fresh work directory. The source tree holds only code and the summary."""
import sys as _sys
from pathlib import Path as _Path
_SCRIPT = next(_p for _p in _Path(__file__).resolve().parents if _p.name == "script")
_sys.path[:0] = [str(_p) for _p in (_SCRIPT / "common", _SCRIPT / "common/review", *sorted(
    _d for _d in _SCRIPT.glob("*/*") if _d.is_dir() and _d.parent.name != "common" and _d.name not in ['atom_mapping', 'reaction_balancing', 'reaction_classification', 'reaction_clustering', 'mechanistic_prediction']))]
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent
ROOT = HERE.parents[2]
GROUPS = {'reaction_balancing', 'reaction_classification', 'atom_mapping', 'mechanistic_prediction', 'reaction_clustering'}
REVIEW = HERE / "review"
PLAN = "c36005bc4af3548816db27b8b037114d2d28a408bf0f4d90c7510e00dcb0d7da"


def locate(name):
    """Find a script by file name. The four method groups keep their own folders."""
    found = [p for p in SCRIPT.rglob(name) if p.parent.name != "review"]
    if len(found) > 1:
        found = [p for p in found if p.parent.name not in GROUPS]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {name}, found {found}")
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--hitea-fields", type=Path)
    parser.add_argument("--seeds", action="store_true", help="Repeat stochastic fits with seeds 17, 29 and 43")
    parser.add_argument("--openexp",type=Path,help="Original pinned OpenExp archive for the additional source audit")
    parser.add_argument("--repair-root", type=Path, help="Pinned repair directories for 94 and 95")
    parser.add_argument("--prepared", type=Path, help="Inputs rebuilt by prepare_repairs.py for tables 14, 94 and 95")
    parser.add_argument("--only-repaired", action="store_true",
                        help="Train and score just the seven evaluations that use --prepared")
    parser.add_argument("--publication", action="store_true", help="Require and re-score all 63 evaluations")
    args = parser.parse_args()
    if args.only_repaired and (not args.prepared or args.seeds or args.publication or args.openexp):
        parser.error("Use --only-repaired with --prepared and without full-suite checks")
    if args.prepared:
        if args.hitea_fields or args.repair_root:
            parser.error("Use --prepared on its own, or supply the two historical inputs")
        from prepare_repairs import FIELDS, verify
        try:
            verify(args.prepared)
        except (ValueError, OSError, EOFError) as exc:
            parser.error(f"Invalid prepared inputs. Run prepare_repairs.py first. {exc}")
        args.hitea_fields = args.prepared / FIELDS
        args.repair_root = args.prepared
    if args.seeds and not args.hitea_fields:
        parser.error("--seeds requires --prepared or --hitea-fields")
    if args.publication and not (args.hitea_fields and args.repair_root):
        parser.error("--publication requires --prepared or both --repair-root and --hitea-fields")
    if args.repair_root and not args.repair_root.is_dir():
        parser.error("Missing repair directory")
    if args.hitea_fields and not args.hitea_fields.is_file():
        parser.error("Missing HiTEA repair file")
    if hashlib.sha256((REVIEW / "tasks.html").read_bytes()).hexdigest() != PLAN:
        raise ValueError("The task plan changed. Reconcile the new scope before restarting.")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    base = args.directory.resolve()
    base.mkdir(parents=True, exist_ok=False)
    (base / "work").mkdir()
    env = dict(os.environ, PYTHONHASHSEED="42", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", SLURM_CPUS_PER_TASK=str(args.jobs))
    env["PYTHONPATH"] = os.pathsep.join([str(REVIEW), str(ROOT), env.get("PYTHONPATH","")])
    job = env.get("SLURM_JOB_ID", "local")
    output = base/"results"/job
    failed = []

    def launch(script, *flags, replay=False, folder="results"):
        if shutil.disk_usage(base).free < 10_000_000_000:
            raise OSError("Stopped at the 10 GB storage reserve")
        cmd = [sys.executable, "-Bu", str(locate(script)), *map(str, flags)]
        start = datetime.now(timezone.utc).isoformat()
        print(start, *cmd, flush=True)
        with (base/"run.log").open("a") as log:
            p = subprocess.run(cmd, cwd=base, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(env, S3_OUT="replay" if replay else folder))
        with (base/"attempts.jsonl").open("a") as log:
            log.write(json.dumps(dict(command=cmd, replay=replay, started=start, code=p.returncode))+"\n")
        if p.returncode:
            failed.append(cmd)

    if not args.only_repaired:
        for name in ("bh", "cernak", "uspto"):
            launch(REVIEW/"yield_benchmarks.py", "prepare", name, "--jobs", args.jobs, "--output-dir", "work")
        for name in ("minot", "bh", "cernak", "uspto"):
            launch("encode.py", name)
            launch("responses.py", name)
        launch("compare_yield.py", output)
        for table in (35, 51, 52, 80, 81, 82, 83, 84, 85, 86, 88):
            launch("physics.py", table)
        for script in ("numeric.py", "selectivity.py", "sites.py", "screens.py", "policies.py"):
            launch(script)
        for table in (93, 9, 8, 7):
            launch("retrieval.py", table)
            launch("text_retrieval.py", table)
    if args.hitea_fields:
        env["HITEA_FIELDS"] = str(args.hitea_fields.resolve())
    launch("provisional.py", "hitea" if args.only_repaired else "all" if args.hitea_fields else "design")
    if args.repair_root:
        env["S3_REPAIR_ROOT"] = str(args.repair_root.resolve())
        launch("synthesis_source.py", 94, 95)
        launch("templates.py", "train", 94, 95, folder="directional")
        launch("templates.py", "evaluate", 94, 95, folder="directional")
        launch("center_pairs.py", folder="directional")
    if args.only_repaired:
        launch("publication.py", "hitea", "transformations")
        if failed:
            raise SystemExit(f"{len(failed)} steps failed. See {base}/attempts.jsonl and run.log")
        from prepare_repairs import check_results
        check_results(base / "publication")
        return
    launch("physics.py", 83, replay=True)
    launch("responses.py", "minot", replay=True)
    if args.publication:
        launch("publication.py")
        launch("geometry_sensitivity.py")
    if args.openexp:
        launch("coverage_audit.py",args.openexp.resolve())
    if args.seeds:
        for seed in (17,29,43):
            launch("sensitivity.py", seed, "--hitea")
        launch("repeat.py", base, "--seeds")
    launch("check.py", "--runs", base, "--publication" if args.publication else "--complete")
    if failed:
        raise SystemExit(f"{len(failed)} steps failed. See {base}/attempts.jsonl and run.log")


if __name__ == "__main__":
    main()
