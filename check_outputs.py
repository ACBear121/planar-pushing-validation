"""Test recomputed denominators, model choices and published D counts; report file digests."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(work, strict=False):
    expected = read(HERE / "docs/result-fingerprints.json")
    results = work / "results"
    files = [(results / name, value) for name, value in expected["results"].items()]
    files += [(work / "historical-pilot/experiment" / name, value)
              for name, value in expected["historical"].items()]
    matches = {str(path.relative_to(work)): sha(path) == digest for path, digest in files}
    models = {
        "floor_fit": {"box": .25, "box_noslip": .25, "grid": .25, "grid_noslip": .25},
        "tip_fit": {"box": .60, "box_noslip": .60, "grid": .55, "grid_noslip": .55}
    }
    for name, values in models.items():
        if read(results / f"{name}.json")["by_variant"] != values:
            raise ValueError(f"{name} parameter values differ")
    if read(results / "c_lock.json")["winner"] != "grid":
        raise ValueError("Selected C model differs")
    if read(results / "friction/fixed_tip.json")["fixed_tip_mu"] != .222507:
        raise ValueError("F sliding estimate differs")
    if sha(work / "ingest/trials.csv") != expected["source_trials_sha256"] or sha(work / "ingest/historical_trials.csv") != expected["history_trials_sha256"]:
        raise ValueError("Source checksums or assigned records differ")
    with (results / "scores_D.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    decisions = {(v, a): {r["file"]: (r["label"], r["sim_pass"]) for r in rows
                           if (r["variant"], r["arm"]) == (v, a)}
                 for v, a in (("box", "default"), ("box", "legacy25"), ("box", "deploy"), ("grid", "deploy"))}
    if decisions["box", "default"] != decisions["box", "legacy25"]:
        raise ValueError("Default/fitted floor D placements differ")
    for v, exp in (("grid", [0,18,303,879]), ("box", [303,497,0,400])):
        subset = decisions[v, "deploy"]
        counts = Counter(k[0] for k in subset.values())
        if len(subset) != 1200 or [counts[k] for k in ("TP","FP","FN","TN")] != exp:
            raise ValueError(f"{v} D decision totals differ")
    out = work / "verification.json"
    out.write_text(json.dumps({"primary_fits_and_outcomes_match":True,
                              "exact_file_digests":matches},indent=2)+"\n")
    print(f"Core choices and D labels matched. {sum(matches.values())}/{len(matches)} exact file digests. Details: {out}")
    if strict and not all(matches.values()):
        raise SystemExit("Exact output digest mismatch on this platform")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    check(args.workdir.resolve(), args.strict)
