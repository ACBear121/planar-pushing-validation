"""Reconstruct the original pilot and its extension from downloaded recordings."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

DESIGN = Path(__file__).resolve().parent / "design/historical"


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def rebuild(raw, out):
    stage, model = out / "experiment", out / "model"
    stage.mkdir(exist_ok=True, parents=True)
    model.mkdir(exist_ok=True)
    for name in ("pilot.py", "verify.py"):
        shutil.copyfile(DESIGN / "model" / name, model / name)
    for name in ("design.json", "run_extension.py"):
        shutil.copyfile(DESIGN / "experiment" / name, stage / name)
    for manifest, group in (("original_27", "previous"), ("train_12", "train"), ("fresh_12", "fresh")):
        dest = out / "data" / group
        dest.mkdir(exist_ok=True, parents=True)
        for record in json.loads((DESIGN / "manifests" / f"{manifest}.json").read_text()):
            name = Path(record["name"]).name
            path = raw / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Historical trial digest mismatch: {name}")
            shutil.copyfile(path, dest / name)
    previous = out / "data/previous"
    run(model / "pilot.py", previous, model / "fit.json")
    run(model / "verify.py", model / "fit.json", model / "verification.json", previous)
    for operation in ("train", "evaluate", "sensitivity"):
        run(stage / "run_extension.py", operation, "--original", model,
            "--previous-data", previous, "--train-data", out / "data/train",
            "--fresh-data", out / "data/fresh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rebuild(args.raw.resolve(), args.out.resolve())
