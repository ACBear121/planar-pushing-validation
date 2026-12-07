"""Reconstruct local MIT data, score frozen splits, and create the editable workbook."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ALLOCATION = ROOT / "design/sampling/工况分配候选.csv"
ALLOCATION_SHA = "8bca36db24c19c5ccd62994e7b1bbccd905c43100f8c1e2dddc1320bd5df71ab"


def verify_design():
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "actions.csv"
        subprocess.run([sys.executable, ROOT/"design/sampling/build_manifest.py", "--output", target], check=True)
        for path in (ALLOCATION, target):
            if hashlib.sha256(path.read_bytes()).hexdigest() != ALLOCATION_SHA:
                raise RuntimeError("Frozen allocation differs")


def stages(work, jobs, archive):
    raw, res = work/"raw", work/"results"
    hist = work/"historical"
    ref = work/"historical-pilot/experiment/evaluate_trials.csv"
    fetch = ["--workspace",work,"--allocation",ALLOCATION,"--historical"]
    if archive:
        fetch.extend(["--archive",archive])
    sims = ["--raw",raw,"--manifest",ALLOCATION,"--out",res,"--jobs",str(jobs)]
    tip = ["--physical-tip-file",res/"friction/fixed_tip.json"]
    return [
        ["fetch_data.py",*fetch],
        ["rebuild_history.py","--raw",hist,"--out",work/"historical-pilot"],
        ["check_legacy_bridge.py","--raw",hist,"--reference",ref,"--out",res/"conformance"],
        ["unit_tests.py","--out",res/"units"],
        ["plot_units.py","--out",res/"units"],
        ["friction.py","--manifest",ALLOCATION,"--raw",raw,"--legacy",raw,"--out",res/"friction"],
        ["simrun.py","calibrate-floor",*sims],["simrun.py","calibrate-tip",*sims],
        ["plot_profiles.py","--results",res],
        ["tip_sensitivity.py","--manifest",ALLOCATION,"--raw",raw,"--results",res,"--out",res/"tip_sensitivity"],
        ["diagnose_known_actions.py","--manifest",work/"ingest/trials.csv","--raw-dir",raw,"--out",res/"known_geometry"],
        ["exploratory_geometry.py","--manifest",work/"ingest/trials.csv","--raw-dir",raw,"--out",res/"geometry_sensitivity","--jobs",str(jobs)],
        ["simrun.py","score-e",*sims,*tip],
        ["surface_check.py","--workspace",work,"--results",res],
        ["simrun.py","score-c",*sims,*tip],["simrun.py","lock-c",*sims,*tip],["simrun.py","score-d",*sims,*tip],
        *[["analysis.py","--split",s,"--results-root",res] for s in ("E","C","D")],
        ["replay.py","--raw-dir",hist,"--out",res/"figures/case_replay.html"],
        ["dashboard.py","--results-root",res,"--raw-dir",raw,"--out",res/"figures/confirmation_explorer.html"],
        ["make_video.py","--explorer",res/"figures/confirmation_explorer.html","--out",res/"figures/confirmation_replay.mp4"],
        ["audit_results.py","--workspace",work,"--results",res,"--historical","--historical-reference",ref,
         "--splits","A","B","E","C","D","--score-check","A","B","E","C","D","--friction","--block-d"],
        ["plot_repeat_order.py","--results",res,"--raw",raw],
        ["check_outputs.py","--workdir",work],
        ["review_friction.py","--source",ROOT,"--jobs",str(jobs),"--raw",raw,"--results",res,"--out",work/"review/friction.json"],
        ["make_workbook.py","--results",res,"--out",work/"placement-validation.xlsx"],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir",type=Path, help="a new outside directory; defaults to a unique sibling")
    parser.add_argument("--archive",type=Path, help="existing checksum-matching official rect1 ZIP")
    parser.add_argument("--jobs",type=int,default=min(4,os.cpu_count() or 1))
    parser.add_argument("--dry-run",action="store_true",help="verify the frozen allocation and print commands")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    verify_design()
    if args.workdir:
        work = args.workdir.expanduser().resolve()
        if work==ROOT or ROOT in work.parents or work in ROOT.parents:
            parser.error("Choose an output directory outside this checkout.")
        if not args.dry_run:
            work.mkdir(parents=True,exist_ok=False)
    elif args.dry_run:
        work = ROOT.parent/"pushing-run-preview"
    else:
        work = Path(tempfile.mkdtemp(prefix="pushing-run-",dir=ROOT.parent))
    env = dict(os.environ, MPLBACKEND="Agg",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    if not args.dry_run:
        (work/"logs").mkdir()
    commands = stages(work,args.jobs,args.archive.expanduser().resolve() if args.archive else None)
    for i,(script,*values) in enumerate(commands,1):
        command = [sys.executable,str(ROOT/script),*map(str,values)]
        print(f"[{i}/{len(commands)}] {shlex.join(command)}",flush=True)
        if not args.dry_run:
            log = work/"logs"/f"{i:02d}-{Path(script).stem}.log"
            with log.open("w") as stream:
                done = subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
            if done.returncode:
                raise SystemExit(f"Stage {i} failed. See {log}")
    if not args.dry_run:
        print(f"Workbook: {work/'placement-validation.xlsx'}")


if __name__=="__main__":
    main()
