"""Score two fixed friction settings on eight held-out MIT pushing actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from pilot import rollout, trial


def accepted(poses):
    """Apply a placement tolerance in the initial frame of the pushed edge."""
    start = np.median(poses[:10], axis=0)
    end = np.median(poses[-10:], axis=0)
    dx, dy = (end[:2] - start[:2]) * 1000
    th = start[2]
    advance = np.sin(th) * dx - np.cos(th) * dy
    transverse = np.cos(th) * dx + np.sin(th) * dy
    delta_yaw = end[2] - th
    turn = np.degrees(np.arctan2(np.sin(delta_yaw), np.cos(delta_yaw)))
    return bool(advance >= 6 and abs(transverse) <= 2 and abs(turn) <= 3)


# (contact point, push angle, repetition IDs, scored only after the model was frozen)
ACTIONS = [
    (0.2, 0.1, (0, 1, 99), False),
    (0.5, 1.0, (0, 1, 99), False),
    (0.3, -0.5, (2, 23, 64), False),
    (0.7, 0.5, (2, 23, 64), False),
    (0.5, -0.6, (2, 23, 64), False),
    (0.1, 0.8, (2, 23, 64), False),
    (0.7, -0.4, (11, 51, 91), True),
    (0.4, 0.3, (11, 51, 91), True),
]


def run(data_dirs, output, fitted_mu):
    paths = {p.name: p for folder in data_dirs for p in folder.glob("motion*.json")}
    rows = []
    for point, angle, repetitions, sealed in ACTIONS:
        for rep in repetitions:
            name = (f"motion_surface=plywood_shape=rect1_a=0_v=20_i=0.000_"
                    f"s={point:.3f}_t={angle:.3f}_rep={rep:04d}.json")
            recording = trial(paths[name])
            for coefficient in sorted({1.0, 0.25, fitted_mu}):
                poses = rollout(recording, coefficient, return_trace=True)
                poses[:, 2] = np.unwrap(poses[:, 2])
                rows.append(dict(file=name, s=point, t=angle, rep=rep, sealed=sealed,
                                 mu=coefficient, real_pass=accepted(recording["ob"]),
                                 sim_pass=accepted(poses), **rollout(recording, coefficient)))
    output.write_text(json.dumps(rows, indent=2))
    for coefficient in sorted({row["mu"] for row in rows}):
        subset = [r for r in rows if r["mu"] == coefficient]
        for metric in ("force_vec_rmse_N", "endpoint_position_mm", "endpoint_angle_deg"):
            print(coefficient, metric, np.mean([r[metric] for r in subset]))
        false_passes = sum(r["sim_pass"] and not r["real_pass"] for r in subset)
        print(coefficient, "false passes", false_passes, "of", len(subset), "trials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("data", type=Path, nargs="+")
    args = parser.parse_args()
    settings = json.loads(args.fit.read_text())
    run(args.data, args.out, settings["selected_mu"])
