"""Measure support mechanics in isolation with the physical pusher moved away.

Run from any directory. Each test receives a new simulation state. All forces
are in the world frame. Contact onset is a declared operational threshold, not
a material static friction measurement.
"""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from physics import BASE_DT, BLOCK_MASS, GRAVITY, HALF_HEIGHT, SIDE, build_model, model_xml

MU = 0.25
LOAD = BLOCK_MASS * GRAVITY
UNIFORM_R = SIDE * (np.sqrt(2) + np.log1p(np.sqrt(2))) / 6
CORNER_R = SIDE / np.sqrt(2)
PARAMS = {
    "floor_mu": MU, "g_m_s2": GRAVITY, "settle_s": 0.35, "ramp_s": 2.0,
    "sustained_onset_s": 0.02, "angular_onset_rad_s": 0.01,
    "linear_onset_m_s": 0.0005, "creep_load_fraction": 0.5,
    "creep_duration_s": 1.0, "spin_speed_rad_s": 0.4,
    "drag_speed_m_s": 0.015, "steady_duration_s": 0.3,
    "steady_measurement_s": 0.1, "unit_sampling_s": 0.02,
    "steady_sample_period": "every integration step", "ramp_max_fraction_of_corner_or_linear_limit": 1.6,
    "directions_degrees": [0.0, 22.5, 45.0],
    "additional_compliance_load_in_body_weights": 0.1,
}
CASES = {
    "box": ("box", {}), "box_noslip": ("box_noslip", {}),
    "grid3": ("grid", {"grid_n": 3}), "grid5": ("grid", {"grid_n": 5}),
    "grid": ("grid", {}), "grid_noslip": ("grid_noslip", {}),
    "box_pyramidal": ("box", {"cone":"pyramidal"}),
    "box_impratio10": ("box", {"impratio": 10}),
    "box_dt_half": ("box", {"dt": BASE_DT / 2}),
    "grid_dt_half": ("grid", {"dt": BASE_DT / 2}),
    "box_noslip_dt_half": ("box_noslip", {"dt": BASE_DT / 2}),
    "grid_noslip_dt_half": ("grid_noslip", {"dt": BASE_DT / 2}),
    # Secondary compliance-matched variants use the square root of the pad-count
    # ratio so the parallel supports approximately preserve normal compliance.
    "grid3_matched": ("grid", {"grid_n": 3, "support_solref":0.009}),
    "grid5_matched": ("grid", {"grid_n": 5, "support_solref":0.015}),
    "grid7_matched": ("grid", {"grid_n": 7, "support_solref":0.021}),
}


def settled(model):
    d = mujoco.MjData(model)
    d.qpos[7] = 0.60  # isolated support, rod far from block
    mujoco.mj_step(model, d, nstep=round(PARAMS["settle_s"] / model.opt.timestep))
    return d


def reactions(m, d):
    """Resultant of support contacts on square about its simulated COM."""
    w = np.zeros(6)
    forces = []
    wood = m.geom("wood").id
    for i, contact in enumerate(d.contact):
        if wood not in (contact.geom1, contact.geom2):
            raise RuntimeError("unit test includes unexpected non-support contact")
        block_geom = contact.geom2 if contact.geom1 == wood else contact.geom1
        sign = 1 if contact.geom1 == wood else -1
        mujoco.mj_contactForce(m, d, i, w)
        rotation = contact.frame.reshape(3, 3).T
        force = sign * (rotation @ w[:3])
        torque = sign * (rotation @ w[3:])
        moment = torque + np.cross(contact.pos - d.xipos[1], force)
        forces.append((block_geom, contact.pos.copy(), force, moment, contact.dist))
    return forces


def summarize_contact(forces):
    if not forces:
        return dict(count=0,positive_load_count=0,normal_N=0.,cop_x_m=None,cop_y_m=None,
                    max_normal_share=None,min_normal_share=None,max_penetration_m=0.,
                    friction_x_N=0.,friction_y_N=0.,torque_z_Nm=0.)
    xy = np.array([contact[1][:2] for contact in forces])
    vectors = np.array([contact[2] for contact in forces])
    moments = np.array([contact[3] for contact in forces])
    loads = vectors[:, 2]
    total = loads.sum()
    center = loads @ xy / total
    fx, fy = vectors.sum(axis=0)[:2]
    return dict(count=len(loads), positive_load_count=int((loads > 1e-8).sum()),
                normal_N=float(total), cop_x_m=float(center[0]), cop_y_m=float(center[1]),
                max_normal_share=float(loads.max() / total), min_normal_share=float(loads.min() / total),
                max_penetration_m=max(0.0, -min(c[-1] for c in forces)),
                friction_x_N=float(fx), friction_y_N=float(fy), torque_z_Nm=float(moments[:, 2].sum()))


def common(m, d):
    return {"x_m": d.qpos[0], "y_m": d.qpos[1], "sink_um": (HALF_HEIGHT - d.qpos[2]) * 1e6,
            "vx_m_s": d.qvel[0], "vy_m_s": d.qvel[1], "spin_rad_s": d.qvel[5]}


def family(case, m, test, deg, trace):
    d = settled(m)
    dt = m.opt.timestep
    unit = np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
    spin = test in {"torque_ramp", "steady_spin"}
    steady = test.startswith("steady")
    duration = PARAMS["steady_duration_s"] if steady else (
        PARAMS["creep_duration_s"] if test == "creep" else PARAMS["ramp_s"])
    start = d.qpos[:2].copy()
    keep = round(PARAMS["sustained_onset_s"] / dt)
    threshold = PARAMS["angular_onset_rad_s"] if spin else PARAMS["linear_onset_m_s"]
    max_load = MU * LOAD * PARAMS["ramp_max_fraction_of_corner_or_linear_limit"]
    if spin:
        max_load *= CORNER_R
    crossing = None
    hold_count = 0
    values, steady_normals, steady_touch = [], [], []
    sample_period = round(PARAMS["unit_sampling_s"] / dt)
    steps = round(duration / dt)
    for i in range(steps):
        t = i * dt
        load = 0.
        if steady:
            if spin:
                d.qvel[0:2] = 0
                d.qvel[5] = PARAMS["spin_speed_rad_s"]
            else:
                d.qvel[0:2] = unit * PARAMS["drag_speed_m_s"]
                d.qvel[5] = 0
        else:
            load = PARAMS["creep_load_fraction"] * MU * LOAD if test == "creep" else (
                max_load * (i + 1) / steps)
            if spin:
                d.xfrc_applied[1, 5] = load
            else:
                d.xfrc_applied[1, :2] = load * unit
        mujoco.mj_step(m, d)
        speed = float(d.qvel[5] if spin else d.qvel[:2] @ unit)
        if test.endswith("ramp") and crossing is None:
            hold_count = hold_count + 1 if speed >= threshold else 0
            if hold_count == keep:
                crossing = max_load * (i - keep + 2) / steps
        stop_ramp = test.endswith("ramp") and crossing is not None
        sample = ((i + 1) % sample_period == 0) or i + 1 == steps or stop_ramp
        if steady and (i+1)*dt > duration-PARAMS["steady_measurement_s"]+1e-9:
            # At the free joint these generalized contact forces are ground
            # reactions. Translation is world oriented, rotation is body oriented.
            reaction = -((d.xmat[1].reshape(3,3) @ d.qfrc_constraint[3:6])[2]
                          if spin else unit @ d.qfrc_constraint[:2])
            values.append(reaction)
            steady_normals.append(d.qfrc_constraint[2])
            steady_touch.append(d.ncon > 0)
        if sample:
            info = summarize_contact(reactions(m,d))
            opposition = -info["torque_z_Nm"] if spin else -np.dot(unit,
                [info["friction_x_N"], info["friction_y_N"]])
            trace.append(dict(case=case, test=test, direction_deg=deg,
                    time_s=(i+1)*dt, applied=load, opposition=opposition, **common(m,d), **info))
        if stop_ramp:
            break
    metric = float(np.mean(values)) if steady else crossing
    if test == "creep":
        metric = float(np.linalg.norm(d.qpos[:2]-start)*1e3)
    normalized = None if test == "creep" else (
        metric / (MU*LOAD*UNIFORM_R if spin else MU*LOAD) if metric is not None else None)
    return dict(case=case, test=test, direction_deg=deg, metric=metric,
                unit="mm" if test == "creep" else ("Nm" if spin else "N"),
                ratio_to_ideal=normalized, gravity_load_N=LOAD,
                steady_avg_normal_N=float(np.mean(steady_normals)) if steady else None,
                steady_contact_fraction=float(np.mean(steady_touch)) if steady else None,
                final_normal_N=info["normal_N"], final_count=info["count"],
                final_positive_load_count=info["positive_load_count"],
                final_max_penetration_um=info["max_penetration_m"] * 1e6)


def rotation_pressure(case, m):
    """Measure which pads/corners carry load while the square actually spins.

    Use the archived-step contact solution and the same last 0.1 s window as
    steady_spin. Contact locations and body matrices refer to the pre-integration
    constraint solution. Post-step speed records the drop from imposed speed.
    """
    dt = m.opt.timestep
    d = settled(m)
    frames, patches = [], {}
    for step in range(round(PARAMS["steady_duration_s"]/dt)):
        d.qvel[:2] = 0
        d.qvel[5] = PARAMS["spin_speed_rad_s"]
        mujoco.mj_step(m,d)
        if (step+1)*dt <= PARAMS["steady_duration_s"]-PARAMS["steady_measurement_s"]+1e-9:
            continue
        coords = d.xmat[1].reshape(3,3)
        tilt = np.rad2deg(np.arccos(np.clip(coords[2,2],-1,1)))
        bound = 0.
        observed = 0.
        normal = 0.
        all_centers = np.zeros(2)
        for geom,pos,force,moment,dist in reactions(m,d):
            lever = pos[:2]-d.xipos[1,:2]
            local = coords.T @ (pos-d.xipos[1])
            geomname = m.geom(geom).name
            identity = (f"corner_{int(local[0]>0)}_{int(local[1]>0)}"
                        if geomname=="block" else geomname)
            stats = patches.setdefault(identity, np.zeros(3))
            impulse_basis = MU * max(force[2],0) * np.linalg.norm(lever)
            bud = float(impulse_basis)
            bound += bud
            normal += force[2]
            all_centers += lever*force[2]
            observed -= moment[2]
            stats += [force[2],bud,-moment[2]]
        frames.append((normal,bound,observed,tilt,d.qvel[5],d.ncon,
                       np.linalg.norm(all_centers)/normal if normal>0 else np.nan))
    a = np.array(frames)
    total_n,total_b,total_m = a[:,:3].sum(axis=0)
    by_patch=[dict(case=case, patch=k,mean_normal_N=v[0]/len(a),
                   fraction_total_normal=v[0]/total_n,estimate_mu_Fnr_Nm=v[1]/len(a),
                   observed_resisting_Nm=v[2]/len(a)) for k,v in sorted(patches.items())]
    stats=dict(case=case,mean_normal_N=total_n/len(a),
               mean_mu_Fnr_Nm=total_b/len(a),mean_contact_torque_Nm=total_m/len(a),
               observed_fraction_of_mu_Fnr=total_m/total_b,
               mean_load_weighted_radius_mm=1000*total_b/(MU*total_n),
               max_tilt_deg=max(a[:,3]), max_pressure_center_displacement_mm=1000*np.nanmax(a[:,6]),
               mean_poststep_omega_rad_s=np.mean(a[:,4]),min_poststep_omega_rad_s=min(a[:,4]),
               zero_contact_fraction=(a[:,5]==0).mean(),mean_contact_count=a[:,5].mean(),
               target_velocity_reset_every_step_rad_s=PARAMS["spin_speed_rad_s"])
    return stats,by_patch


def dump_csv(path, rows):
    with path.open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True); (out/"models").mkdir(exist_ok=True)
    (out/"unit_config.json").write_text(json.dumps({**PARAMS, "cases":CASES,
        "analytic_uniform_friction_radius_m":UNIFORM_R,
        "analytic_four_corner_friction_radius_m":CORNER_R,
        "ideal_support_torque_ratio":CORNER_R/UNIFORM_R},indent=2))
    summary, trace, support, audit = [], [], [], {}
    rotation, rotating_patch = [], []
    for case,(variant,options) in CASES.items():
        m = build_model(variant, MU, MU, **options)
        (out/"models"/(case+".xml")).write_text(model_xml(variant,MU,MU,**options))
        d = settled(m); r = reactions(m,d)
        info = summarize_contact(r)
        inertia = m.body_inertia[1].copy()
        assert abs(m.body_mass[1]-BLOCK_MASS)<1e-12
        assert abs(inertia[2]-BLOCK_MASS*SIDE**2/6)<1e-12
        assert np.isclose(info["normal_N"],LOAD,rtol=1.e-6)
        for geom,pos,force,moment,dist in r:
            support.append(dict(case=case,geom_id=int(geom),xy_x_m=pos[0],xy_y_m=pos[1],
                   normal_N=force[2],normal_fraction=force[2]/info["normal_N"],
                   numerical_penetration_m=-dist))
        z0=d.qpos[2]
        d.xfrc_applied[1,2]=-PARAMS["additional_compliance_load_in_body_weights"]*LOAD
        mujoco.mj_step(m,d,nstep=round(PARAMS["settle_s"]/m.opt.timestep))
        audit[case]=dict(mass_kg=m.body_mass[1],inertia_kgm2=inertia.tolist(),
              dt_s=m.opt.timestep,model_npairs=m.npair,mujoco_version=mujoco.__version__,
              simulated_settled_z_m=z0,settled=info,
              normal_compliance_m_per_N=(z0-d.qpos[2])/(PARAMS["additional_compliance_load_in_body_weights"]*LOAD),
              puller_isolated=True)
        for test,deg in [("torque_ramp",0),("steady_spin",0),("creep",0),
                    *product(("force_ramp","steady_drag"), PARAMS["directions_degrees"])]:
            summary.append(family(case,m,test,deg,trace))
        stats,pads = rotation_pressure(case,m)
        rotation.append(stats)
        rotating_patch.extend(pads)
        print("Finished",case,flush=True)
    dump_csv(out/"unit_summary.csv",summary);dump_csv(out/"timeseries.csv",trace)
    dump_csv(out/"support_loads.csv",support)
    dump_csv(out/"rotation_pressure.csv",rotation);dump_csv(out/"rotation_patch_loads.csv",rotating_patch)
    (out/"model_audit.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"results"/"units")
    run(parser.parse_args().out)
