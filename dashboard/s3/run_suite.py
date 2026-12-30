"""Run S3 in a fresh work directory. The source tree holds only code and the summary."""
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
ROOT = HERE.parents[1]
REVIEW = ROOT / "dashboard/review"
PLAN = "c36005bc4af3548816db27b8b037114d2d28a408bf0f4d90c7510e00dcb0d7da"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--hitea-fields", type=Path)
    parser.add_argument("--seeds", action="store_true", help="Repeat stochastic fits with seeds 17, 29 and 43")
    parser.add_argument("--openexp",type=Path,help="Original pinned OpenExp archive for the additional source audit")
    parser.add_argument("--repair-root", type=Path, help="Pinned repair directories for 94 and 95")
    parser.add_argument("--publication", action="store_true", help="Require and re-score all 63 evaluations")
    args = parser.parse_args()
    if args.seeds and not args.hitea_fields:
        parser.error("--seeds requires --hitea-fields")
    if args.publication and not (args.hitea_fields and args.repair_root):
        parser.error("--publication requires --repair-root and --hitea-fields")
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
        cmd = [sys.executable, "-Bu", str(HERE/script), *map(str, flags)]
        start = datetime.now(timezone.utc).isoformat()
        print(start, *cmd, flush=True)
        with (base/"run.log").open("a") as log:
            p = subprocess.run(cmd, cwd=base, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(env, S3_OUT="replay" if replay else folder))
        with (base/"attempts.jsonl").open("a") as log:
            log.write(json.dumps(dict(command=cmd, replay=replay, started=start, code=p.returncode))+"\n")
        if p.returncode:
            failed.append(cmd)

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
    launch("provisional.py", "all" if args.hitea_fields else "design")
    if args.repair_root:
        env["S3_REPAIR_ROOT"] = str(args.repair_root.resolve())
        launch("synthesis_source.py", 94, 95)
        launch("templates.py", "train", 94, 95, folder="directional")
        launch("templates.py", "evaluate", 94, 95, folder="directional")
        launch("center_pairs.py", folder="directional")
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
