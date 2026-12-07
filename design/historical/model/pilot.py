"""Fit one support-surface friction coefficient using MIT planar pushing records."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


DT = 0.001
BASELINES = (1.0, 0.25)  # Engine sliding-friction default and plywood reference.
GRID = np.arange(2, 19) / 40
TRAIN_ACTION = (0.5, 0)
TEST_ACTIONS = ((0.2, 0.1), (0.5, 1))
METRICS = ("force_vec_rmse_N", "endpoint_position_mm", "endpoint_angle_deg")

SCENE = """<mujoco>
  <option timestep=".001" gravity="0 0 -9.81" cone="elliptic"
          integrator="implicitfast" iterations="80"/>
  <worldbody>
    <geom name="wood" type="plane" size="2 2 .1"/>
    <body name="square" pos="0 0 .0065">
      <freejoint/>
      <geom name="block" type="box" size=".045 .045 .0065" mass=".8374"/>
    </body>
    <body name="rod" pos="0 0 .012">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 1 0"/>
      <geom name="tip" type="cylinder" size=".00475 .009" mass="100"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="wood" geom2="block" condim="3"
          friction="{floor} {floor} .005 .0001 .0001" solref=".006 1"/>
    <pair geom1="block" geom2="tip" condim="3"
          friction=".25 .25 .005 .0001 .0001" solref=".006 1"/>
  </contact>
</mujoco>"""


def smooth(values, width):
    """Centered moving average with repeated endpoints, applied per column."""
    kernel = np.ones(width) / width
    return np.stack([
        np.convolve(np.pad(column, width // 2, mode="edge"), kernel, "valid")
        for column in values.T
    ], axis=1)


def trial(path):
    """Align the measured channels on their shared interval in the robot frame."""
    raw = json.loads(path.read_text())
    data = {}
    for channel in ("tip_pose", "object_pose", "ft_wrench"):
        samples = np.array(raw[channel])
        samples = samples[np.argsort(samples[:, 0])]
        unique_times = np.r_[True, np.diff(samples[:, 0]) > 0]
        data[channel] = samples[unique_times]

    start = max(samples[0, 0] for samples in data.values())
    end = min(samples[-1, 0] for samples in data.values())
    times = np.arange(0, end - start, DT)

    def sync(channel, columns):
        samples = data[channel]
        outputs = []
        for index in columns:
            values = samples[:, index]
            if channel == "object_pose" and index == 3:
                values = np.unwrap(values)
            outputs.append(np.interp(times, samples[:, 0] - start, values))
        return np.stack(outputs, axis=1)

    tip = smooth(sync("tip_pose", [1, 2]), 11)
    object_pose = sync("object_pose", [1, 2, 3])
    measured_force = smooth(sync("ft_wrench", [1, 2]), 21)

    # Estimate the initial block pose during the recorded dwell (first 20 ms).
    # Preserve the global yaw, which also fixes the axes of the force channels.
    initial_pose = np.median(object_pose[:20], axis=0)
    origin = initial_pose[:2].copy()
    tip -= origin
    object_pose[:, :2] -= origin
    initial_pose[:2] = 0

    displacement = tip[-1] - tip[0]
    progress = ((tip - tip[0]) @ displacement) / (displacement @ displacement)
    return {
        "name": path.name,
        "tip": tip,
        "vel": np.gradient(tip, DT, axis=0),
        "ob": object_pose,
        "f": measured_force,
        "init": initial_pose,
        "active": (progress >= 0.1) & (progress <= 0.9),
    }


def rollout(r, mu, return_trace=False):
    """Simulate the free square under measured pusher motion and score its response."""
    model = mujoco.MjModel.from_xml_string(SCENE.format(floor=mu))
    state = mujoco.MjData(model)
    half_yaw = r["init"][2] / 2
    state.qpos[:7] = [0, 0, 0.0065, np.cos(half_yaw), 0, 0, np.sin(half_yaw)]

    forces = np.zeros_like(r["f"])
    poses = np.zeros_like(r["ob"])
    contact_wrench = np.zeros(6)
    tip_id = model.geom("tip").id
    block_id = model.geom("block").id

    for i in range(len(poses)):
        # The rod has two prescribed horizontal slides. The square retains its
        # simulated pose and velocity throughout, including on held-out trials.
        state.qpos[7:] = r["tip"][i]
        state.qvel[6:] = r["vel"][i]
        mujoco.mj_step(model, state)

        for j in range(state.ncon):
            contact = state.contact[j]
            if {contact.geom1, contact.geom2} == {tip_id, block_id}:
                mujoco.mj_contactForce(model, state, j, contact_wrench)
                # Positive local force acts on geom2. Sum reactions on the rod
                # after rotating each contact's force into the robot frame.
                sign = 1 if contact.geom2 == tip_id else -1
                world_force = contact.frame.reshape(3, 3).T @ contact_wrench[:3]
                forces[i] += sign * world_force[:2]

        w, x, y, z = state.qpos[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        poses[i] = [*state.qpos[:2], yaw]

    if return_trace:
        return poses

    force_error = (smooth(forces, 21) - r["f"])[r["active"]]
    final_position_error = poses[-1, :2] - r["ob"][-1, :2]
    yaw_error = poses[-1, 2] - r["ob"][-1, 2]
    wrapped_yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
    return {
        "force_vec_rmse_N": float(np.sqrt(np.mean(np.sum(force_error ** 2, axis=1)))),
        "endpoint_position_mm": float(1000 * np.linalg.norm(final_position_error)),
        "endpoint_angle_deg": float(abs(np.rad2deg(wrapped_yaw_error))),
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing the nine original JSON files")
    parser.add_argument("out", type=Path, help="Output JSON for grid losses and per-trial metrics")
    args = parser.parse_args()

    records = {}
    for contact, angle in (TRAIN_ACTION, *TEST_ACTIONS):
        group = []
        for rep in (0, 1, 99):
            pattern = f"*_i=0.000_s={contact:.3f}_t={angle:.3f}_rep={rep:04d}.json"
            group.append(trial(next(args.data.glob(pattern))))
        records[contact, angle] = group

    losses = []
    for mu in GRID:
        errors = [rollout(record, mu)["force_vec_rmse_N"] for record in records[TRAIN_ACTION]]
        losses.append(float(np.mean(errors)))
    best_index = int(np.argmin(losses))
    fitted_mu = float(GRID[best_index])
    print("Best friction coefficient and training force RMSE:", fitted_mu, losses[best_index])

    models = (("engine", BASELINES[0]), ("prior", BASELINES[1]), ("fit", fitted_mu))
    rows = []
    for action, group in records.items():
        for record in group:
            for label, mu in models:
                rows.append({
                    "action": action,
                    "file": record["name"],
                    "model": label,
                    "mu": mu,
                    **rollout(record, mu),
                })

    output = {
        "engine_version": mujoco.__version__,
        "calibration_grid": list(GRID),
        "train_losses": losses,
        "selected_mu": fitted_mu,
        "rows": rows,
    }
    args.out.write_text(json.dumps(output, indent=2))
    for label, _ in models:
        held_out = [row for row in rows if row["model"] == label and row["action"] != TRAIN_ACTION]
        print(label, {metric: np.mean([row[metric] for row in held_out]) for metric in METRICS})


if __name__ == "__main__":
    run()
