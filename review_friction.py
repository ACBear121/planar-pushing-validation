"""Reproduce the post-scoring pusher-friction check from the local rebuilt artifacts.

Run this script from the source checkout or use --source. Supply the rebuilt
results directory and the directory containing the extracted MIT trial JSONs.
The output contains aggregate estimates, paired decision counts and checksums.
It does not replace the original frozen D scores or produce a new model.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
from collections import Counter
from math import atan, degrees
from pathlib import Path
from statistics import mean, median


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def directional_summary(actions):
    by_angle = {float(row["action"].split("_t")[-1]): float(row["median_friction"])
                for row in actions}
    negative = [mu for angle, mu in by_angle.items() if angle < 0]
    positive = [mu for angle, mu in by_angle.items() if angle > 0]
    if len(negative) != 4 or len(positive) != 4:
        raise ValueError("Expected the four fixed F mirror pairs")
    center_negative, center_positive = median(negative), median(positive)
    return {
        "negative_angle_range": [min(negative), max(negative)],
        "positive_angle_range": [min(positive), max(positive)],
        "direction_medians_then_equal_mean": mean([center_negative, center_positive]),
        "direction_means_then_equal_mean": mean([mean(negative), mean(positive)]),
        "equivalent_half_angle_deg_from_direction_medians":
            degrees((atan(center_positive) - atan(center_negative)) / 2),
        "equivalent_half_angles_deg_by_mirror_pair": {
            str(angle): degrees((atan(by_angle[angle]) - atan(by_angle[-angle])) / 2)
            for angle in sorted(a for a in by_angle if a > 0)
        },
        "note": "The equivalent angle assumes symmetric true friction and a rotated "
                "force axis. It is an algebraic diagnostic, not a sensor calibration."
    }


def compare(reference, comparison):
    if reference.keys() != comparison.keys() or len(reference) != 1200:
        raise ValueError("D trial identities do not pair")
    before = Counter(row["label"] for row in reference.values())
    after = Counter(row["label"] for row in comparison.values())
    changes = Counter()
    for trial, old in reference.items():
        new = comparison[trial]
        if str(old["real_pass"]) != str(new["real_pass"]):
            raise ValueError("Measured decision mismatch")
        if old["label"] != new["label"]:
            changes[old["label"] + "_to_" + new["label"]] += 1
    return {
        "paired_trials": len(reference),
        "fixed_estimate": {label: before[label] for label in ("TP", "FP", "FN", "TN")},
        "alternative_025": {label: after[label] for label in ("TP", "FP", "FN", "TN")},
        "changed_decisions": sum(changes.values()),
        "changes": dict(sorted(changes.items()))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    src = args.source.resolve()
    sys.path.insert(0, str(src))
    import simrun

    manifest = src / "design/sampling/工况分配候选.csv"
    actions = args.results / "friction/actions.csv"
    scores = args.results / "scores_D.csv"
    stored = {(r["variant"], r["arm"], r["file"]): r for r in rows(scores)}

    def lookup(variant, arm):
        return {trial: row for (model, name, trial), row in stored.items()
                if model == variant and name == arm}

    old_grid = lookup("grid", "deploy")
    exact_tip = {float(r["tip_mu"]) for r in old_grid.values()}
    ground = {float(r["floor_mu"]) for r in old_grid.values()}
    if exact_tip != {0.222507} or ground != {0.25}:
        raise ValueError("Frozen grid inputs differ")
    schedule = simrun.schedule(manifest, "D")
    arms = [("grid", "reference", 0.25, 0.222507), ("grid", "alternative", 0.25, 0.25)]
    tasks = [(item, args.raw, arms) for item in schedule]
    simrun.compilation_target()
    replayed, alternative = {}, {}
    with mp.Pool(args.jobs) as pool:
        for index, (scored, quality) in enumerate(pool.imap_unordered(simrun.evaluate_task, tasks), 1):
            if len(scored) != 2:
                raise ValueError(f"Unscored D record: {quality}")
            for item in scored:
                target = replayed if item["arm"] == "reference" else alternative
                target[item["file"]] = item
            if index % 200 == 0:
                print(f"{index}/{len(schedule)}", flush=True)
    if old_grid.keys() != replayed.keys():
        raise ValueError("Reference trial IDs changed")
    cols = ("force_vec_rmse_N", "sim_advance_mm", "sim_lateral_mm", "sim_yaw_deg")
    max_delta = max(abs(float(value[col]) - float(old_grid[trial][col]))
                    for trial, value in replayed.items() for col in cols)
    if max_delta > 1e-10 or compare(old_grid, replayed)["changed_decisions"]:
        raise ValueError("Did not recover frozen D grid arm")
    if args.out.resolve().is_relative_to(args.results.resolve()):
        raise ValueError("Choose a separate output directory outside frozen results")
    files = [src / name for name in ("simrun.py", "physics.py", "native_step.c")] + [
        manifest, actions, scores]
    result = {
        "scope": "Reviewer-requested post-scoring sensitivity; no model selection or refit",
        "fixed_tip_mu": 0.222507, "alternative_tip_mu": 0.25, "floor_mu": 0.25,
        "direction": directional_summary(rows(actions)),
        "original_box_paired_frozen_arms": compare(lookup("box", "deploy"), lookup("box", "legacy25")),
        "selected_grid_posthoc": compare(replayed, alternative),
        "maximum_difference_from_frozen_grid_inputs_and_outputs_checked": max_delta,
        "sha256": {p.name: simrun.sha(p) for p in files}
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
