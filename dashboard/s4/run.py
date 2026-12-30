"""Run the prepared S4 comparison in a private work directory, with explicit publication."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("--s3",type=Path,default=ROOT/".cache/green63-20261219/s3")
    cli.add_argument("--source",type=Path,help="Original HiTEA CSV. The default fetches the pinned file.")
    cli.add_argument("--device",choices=["cpu","mps","cuda"],default="cpu")
    cli.add_argument("--prepare-only",action="store_true")
    cli.add_argument("--publish",action="store_true",help="Replace dashboard results after all checks pass")
    args=cli.parse_args()
    work=args.work.resolve()
    if work==ROOT or work.is_relative_to(ROOT) and not work.is_relative_to(ROOT/".cache"):
        cli.error("Keep private runs outside the project or inside .cache")
    if not (args.s3/"work/minot.parquet").is_file():
        cli.error("Supply --s3 with the original S3 records and work/minot.parquet")
    if args.source and not args.source.is_file():
        cli.error("The supplied HiTEA CSV does not exist")
    work.mkdir(exist_ok=True,parents=True)
    source=args.source.resolve() if args.source else work/"8_SEPT_APPROVED_full_dataset.csv"
    corrected=work/"hitea.corrected.csv.gz"
    paths=[HERE,HERE.parent/"s3",HERE.parent/"review",ROOT]
    env=dict(os.environ,S4_DEVICE=args.device,S3_RUNS=str(args.s3.resolve()),
             HITEA_SOURCE=str(source),HITEA_CORRECTED=str(corrected),
             PYTHONHASHSEED="42",PYTHONDONTWRITEBYTECODE="1",S3_OUT=str(work/"results"),
             PYTHONPATH=os.pathsep.join([str(p) for p in paths]+[os.environ.get("PYTHONPATH","")]))
    for var in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        env[var]="1"
    def call(script,*params):
        if shutil.disk_usage(work).free<=10_000_000_000:
            raise RuntimeError("10 GB storage reserve")
        print("Running",script,*params,flush=True)
        cmd=[sys.executable,"-Bu",str(HERE/script) if script!="-c" else script,*params]
        subprocess.run(cmd,env=env,cwd=work,check=True)
    if not (work/"frozen.json").exists():
        if (work/"cohort").exists():
            cli.error("Preserve partial preparation and review cards. Use an empty directory.")
        call("prepare.py","--fetch")
    call("-c","from prepare import *; verify(); check(sha(RAW)==h.RAW_SHA256,'Source changed')")
    if not corrected.exists():
        call("repair_context.py")
    if not (work/"encoded/index.json").exists():
        call("features.py")
    call("-c","from features import *; r=json.loads(Path('encoded/index.json').read_text()); "
         "check(sha(REPAIR)==r['repair']==REPAIR_SHA and r['adapter']==sha(HERE/'features.py') "
         "and r['frozen']==sha('frozen.json'),'Stale features'); "
         "check(all(sha(Path('encoded')/(k+'.pkl'))==v for k,v in r['hashes'].items()),'Changed data')")
    call("bridge.py")
    call("test_s4.py","-v")
    if args.prepare_only:
        return
    for log in (work/"fits").glob("*/*/*/attempts.jsonl"):
        if not log.with_name("done.json").is_file():
            cli.error(f"Incomplete attempt at {log}. Retain it and restart in a fresh work directory.")
    call("experiment.py","median","ridge","knn","forest")
    for condition in ("flat","retained","source","row"):
        for fold in range(5):
            call("experiment.py","mpnn","--settings",condition,"--folds",str(fold))
    call("replay.py")
    if args.publish:
        call("-c","import reportlab")
        call("audit.py","--write")
        call("audit.py")
        call("expanded/suite.py","--write")
        call("check_snapshot.py")
        call("split_check.py","--fit","--write")
        call("paper.py","--write")
    else:
        call("audit.py","--local")


if __name__=="__main__":
    run()
