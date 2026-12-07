"""Audit sample identity, sensor-side placement labels, and score tables independently.

This file intentionally uses neither the study's simulation nor its preprocessing and
analysis modules. Each audit stage must be explicitly requested after unsealing it.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import math
import numpy as np

HERE = Path(__file__).resolve().parent
CHANNELS = ("object_pose", "tip_pose", "ft_wrench")
LIMITS = ("advance_mm", "lateral_mm", "yaw_deg")
HOLDOUT = ("E", "C", "D")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No data for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def wrapped(degrees):
    return (degrees + 180) % 360 - 180


def decision(v):
    return bool(v[0] >= 6 and abs(v[1]) <= 2 and abs(v[2]) <= 3)


def endpoint(start, end):
    dxy = (end[:2] - start[:2]) * 1000
    normal = np.array([np.sin(start[2]), -np.cos(start[2])])
    tangent = np.array([-normal[1], normal[0]])
    return tuple(map(float, [normal @ dxy, tangent @ dxy, wrapped(math.degrees(end[2] - start[2]))]))


def native_check(path):
    raw = json.loads(path.read_bytes())
    summary = {}
    data = {}
    reasons = []
    for key in CHANNELS:
        values = np.asarray(raw.get(key, []), dtype=float)
        columns = 4 if key == "object_pose" else 3
        if values.ndim != 2 or values.shape[1] < columns or not np.isfinite(values[:, :columns]).all():
            reasons.append(f"{key}: incomplete")
            continue
        times = values[:, 0]
        unique, ix = np.unique(times, return_index=True)
        if unique.size < 3:
            reasons.append(f"{key}: fewer than 3 unique timestamps")
            continue
        native_dt = np.diff(unique)
        summary.update({f"{key}_duplicates": len(times) - len(unique),
                        f"{key}_out_of_order": np.count_nonzero(np.diff(times) < 0),
                        f"{key}_median_dt_ms": np.median(native_dt) * 1000,
                        f"{key}_max_gap_ms": native_dt.max() * 1000})
        if native_dt.max() > .100:
            reasons.append(f"{key}: gap")
        data[key] = values[ix].copy()
    if len(data) != 3:
        return dict(summary, qc_ok=False, reasons="|".join(reasons))
    obj = data["object_pose"]
    obj[:, 3] = np.unwrap(obj[:, 3])
    lo = max(x[0, 0] for x in data.values())
    hi = min(x[-1, 0] for x in data.values())
    span = hi - lo
    summary["common_span_s"] = span
    if not .30 <= span <= 2:
        reasons.append("common span")
    if span < .020:
        return dict(summary, qc_ok=False, reasons="|".join(reasons))
    t = np.arange(0., span, .001)
    native_t = obj[:, 0] - lo
    edge_t = np.r_[t[:10], t[-10:]]
    ends = np.array([np.interp(edge_t, native_t, x) for x in obj[:, 1:4].T]).T
    aligned = endpoint(np.median(ends[:10], axis=0), np.median(ends[10:], axis=0))
    start_native = obj[(native_t >= 0) & (native_t < .010), 1:4]
    end_native = obj[(native_t >= span - .010) & (native_t <= span), 1:4]
    native = (None,) * 3
    if len(start_native) and len(end_native):
        native = endpoint(np.median(start_native, axis=0), np.median(end_native, axis=0))
    tip = data["tip_pose"]
    tip_t = tip[:, 0] - lo
    xy = np.array([np.interp(t, tip_t, x) for x in tip[:, 1:3].T])
    kernel = np.full(11, 1 / 11)
    xy = np.stack([np.convolve(np.pad(x, 5, mode="edge"), kernel, mode="valid") for x in xy], axis=1)
    delta = xy[-1] - xy[0]
    travel = np.linalg.norm(delta) * 1000
    proj = (xy - xy[0]) @ delta / (delta @ delta) if travel > 0 else np.full(len(t), np.nan)
    active = np.count_nonzero((proj >= .1) & (proj <= .9))
    if not 5 <= travel <= 15:
        reasons.append("travel")
    if active < 20:
        reasons.append("short active window")
    yaw_jump = np.max(np.abs(np.diff(obj[:, 3]))) * 180 / np.pi
    object_jump = np.max(np.linalg.norm(np.diff(obj[:, 1:3], axis=0), axis=1)) * 1000
    tip_jump = np.max(np.linalg.norm(np.diff(tip[:, 1:3], axis=0), axis=1)) * 1000
    summary.update(qc_ok=not reasons, reasons="|".join(reasons), active_n=active,
                   tip_travel_mm=travel, max_object_jump_mm=object_jump, max_tip_jump_mm=tip_jump,
                   max_object_yaw_jump_deg=yaw_jump, native_start_n=len(start_native), native_end_n=len(end_native),
                   native_label_defined=all(x is not None for x in native),
                   pass_sync=decision(aligned), pass_native=decision(native) if native[0] is not None else None)
    for k, x, y in zip(LIMITS, aligned, native):
        summary[f"sync_{k}"] = x
        summary[f"native_{k}"] = y
    return summary


def truth(s):
    if s in (True, "True", "true", 1, "1"):
        return True
    if s in (False, "False", "false", 0, "0"):
        return False
    raise ValueError(f"Unknown decision value {s!r}")


def crosscheck_historical(workspace, output, score_reference):
    refs = {r["filename"]: r["sha256"] for r in read_csv(HERE / "design/historical/archive_members.csv")}
    obs = {r["filename"]: r["sha256"] for r in read_csv(workspace / "ingest/historical_trials.csv")}
    if refs != obs or len(refs) != 51:
        raise ValueError("Historical archive ledger differs from original 51-trial ledger.")
    results = []
    for name in sorted(refs):
        path = workspace / "historical" / name
        if sha(path) != refs[name]:
            raise ValueError(f"Checksum mismatch: {name}")
        results.append(dict(filename=name, **native_check(path)))
    by_name = {r["filename"]: r for r in results}
    expected = read_csv(score_reference)
    max_delta = [0.] * 3
    breakdown = defaultdict(Counter)
    labels = set()
    for ref in expected:
        real = by_name[ref["file"]]
        for j, k in enumerate(LIMITS):
            max_delta[j] = max(max_delta[j], abs(real[f"sync_{k}"] - float(ref[f"real_{k}"])))
        actual = real["pass_sync"]
        pred = decision([float(ref["sim_" + k]) for k in LIMITS])
        if actual != truth(ref["real_pass"]) or pred != truth(ref["sim_pass"]):
            raise ValueError(f"Placement decision disagrees with historic reference: {ref['file']}")
        outcome = ("T" if actual == pred else "F") + ("P" if pred else "N")
        breakdown[(ref["group"], ref["tip_mu"])][outcome] += 1
        labels.add(ref["file"])
    if max(max_delta) > 1e-8:
        raise ValueError("Numerical mismatch with archived observed endpoints")
    save_csv(output / "historical_raw_labels.csv", results)
    return dict(n_sha=len(refs), n_score_rows=len(expected), n_score_trials=len(labels), max_endpoint_difference=max_delta,
                grouped_confusion={f"{k[0]} tip {k[1]}": dict(v) for k, v in breakdown.items()})


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def audit_sensor(workspace, split, output):
    rows = [r for r in read_csv(workspace / "ingest/trials.csv") if r["split"] == split]
    observed = []
    for row in rows:
        path = workspace / "raw" / row["filename"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"SHA mismatch for {path.name}")
        observed.append(dict(filename=row["filename"], split=split, s=row["s"], t_rad=row["t_rad"],
                             rep=row["rep"], **native_check(path)))
    if not observed:
        raise ValueError(f"No selected rows for {split}")
    save_csv(output / f"labels_{split}.csv", observed)
    valid = [r for r in observed if r["qc_ok"]]
    compared = [r for r in valid if r["native_label_defined"]]
    result = {"allocated":len(observed), "quality_pass":len(valid),
              "excluded_by_reason":dict(Counter(r["reasons"] for r in observed if not r["qc_ok"])),
              "native_sensitivity_n":len(compared), "native_label_changed":sum(r["pass_native"]!=r["pass_sync"] for r in compared),
              "native_only_pass":sum(r["pass_native"] and not r["pass_sync"] for r in compared),
              "grid_only_pass":sum(not r["pass_native"] and r["pass_sync"] for r in compared),
              "native_undefined":len(valid)-len(compared), "grid_passes":sum(r["pass_sync"] for r in valid),
              "object_jump_gt5mm":sum(bool(r["max_object_jump_mm"]>5) for r in valid),
              "tip_jump_gt5mm":sum(bool(r["max_tip_jump_mm"]>5) for r in valid),
              "object_yaw_jump_gt15deg":sum(bool(r["max_object_yaw_jump_deg"]>15) for r in valid)}
    if valid:
        # Descriptive bands around each decision plane. A pose accuracy specification
        # is not an error distribution or a propagated bound on a two-pose change.
        counts = defaultdict(Counter)
        for r in valid:
            group = "within_tolerances" if r["pass_sync"] else "outside_tolerances"
            margins = np.array([r["sync_advance_mm"]-6, 2-abs(r["sync_lateral_mm"]),
                                3-abs(r["sync_yaw_deg"])])
            scaled = margins / np.array([.5,.5,.5])
            near = np.abs(scaled) <= 1
            for key, value in zip(LIMITS, near):
                counts[group][f"near_{key}"] += int(value)
            counts[group]["near_any_plane"] += int(near.any())
            counts[group]["near_decision_boundary"] += int(-1 <= scaled.min() <= 1)
            counts[group]["scored"] += 1
        result["half_mm_half_degree_band_by_observed_gate"] = {k:dict(v) for k,v in counts.items()}
    if valid:
        for ch in CHANNELS:
            result[f"{ch}_duplicate_timestamps"] = int(sum(r[ch+"_duplicates"] for r in valid))
            result[f"{ch}_out_of_order_rows"] = int(sum(r[ch+"_out_of_order"] for r in valid))
            result[f"{ch}_median_native_dt_ms"] = pct([r[ch+"_median_dt_ms"] for r in valid],50)
            result[f"{ch}_largest_native_gap_ms"] = max(r[ch+"_max_gap_ms"] for r in valid)
    if compared:
        result["native_minus_grid_abs_p95"] = {k:pct([abs(r[f"sync_{k}"]-r[f"native_{k}"]) for r in compared],95) for k in LIMITS}
    return result


def audit_scores(split, root, output):
    """Use trial endpoints and independent labels to check calibration and choices."""
    label_map = {r["filename"]: r for r in read_csv(output / f"labels_{split}.csv")}
    qc = {r["file"]: r for r in read_csv(root / f"qc_{split}.csv")}
    if qc.keys() != label_map.keys():
        raise ValueError(f"{split} planned IDs disagree with QC ledger")
    keep = {f for f, r in label_map.items() if truth(r["qc_ok"])}
    if keep != {f for f, r in qc.items() if r["status"] == "included"}:
        raise ValueError(f"{split} independent QC exclusion decisions disagree")
    warnings = {f for f in keep if float(label_map[f]["max_object_jump_mm"]) > 5 or
                float(label_map[f]["max_object_yaw_jump_deg"]) > 15}
    main_flags = {f for f in keep if truth(qc[f]["object_jump_flag"])}
    if warnings != main_flags:
        raise ValueError(f"{split}: independent signal flags disagree")
    run = json.loads((root / f"run_{split}.json").read_text())
    arms = {(v, arm, float(floor), float(tip)) for v, arm, floor, tip in run["arms"]}
    data = defaultdict(lambda: {"files":set(), "by_action":defaultdict(list),
                                "conf":Counter(), "unflagged_conf":Counter()})
    max_delta = 0.
    max_loss_discrepancy = 0.
    nrows = 0
    with (root / f"scores_{split}.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            nrows += 1
            name = row["file"]
            if name not in keep or row["split"] != split:
                raise ValueError(f"Unexpected score ID {name}")
            key = row["variant"], row["arm"], float(row["floor_mu"]), float(row["tip_mu"])
            store = data[key]
            if name in store["files"] or key not in arms:
                raise ValueError(f"Duplicate or undeclared arm: {key}, {name}")
            store["files"].add(name)
            measured = label_map[name]
            obs = np.array([float(measured[f"sync_{k}"]) for k in LIMITS])
            pred = np.array([float(row[f"sim_{k}"]) for k in LIMITS])
            reported = np.array([float(row[f"real_{k}"]) for k in LIMITS])
            max_delta = max(max_delta, np.abs(reported - obs).max())
            if max_delta > 1e-8:
                raise ValueError(f"Independent endpoint differs: {name}")
            real = decision(obs)
            simulated = decision(pred)
            label = ("T" if real == simulated else "F") + ("P" if simulated else "N")
            if real != truth(row["real_pass"]) or simulated != truth(row["sim_pass"]) or label != row["label"]:
                raise ValueError(f"Independent confusion decision differs: {name}")
            if row["s"] != measured["s"] or float(row["t_rad"]) != float(measured["t_rad"]) or int(row["rep"]) != int(measured["rep"]):
                raise ValueError(f"Action metadata mismatch: {name}")
            loss = ((pred[1]-obs[1])/2) ** 2 + (wrapped(pred[2]-obs[2])/3) ** 2
            diff = abs(loss-float(row["lateral_yaw_loss"]))
            if not np.isclose(loss,float(row["lateral_yaw_loss"]),atol=1e-9,rtol=1e-12):
                raise ValueError(f"Published loss differs from endpoint reconstruction: {name}")
            max_loss_discrepancy = max(max_loss_discrepancy,diff)
            store["by_action"][(row["s"],row["t_rad"])].append((float(row["force_vec_rmse_N"]),loss,name not in warnings))
            store["conf"][label] += 1
            if name not in warnings:
                store["unflagged_conf"][label] += 1
    if data.keys() != arms or any(v["files"] != keep for v in data.values()):
        raise ValueError(f"{split} scores have unequal coverage across arms")
    summaries = []
    for (v, arm, ground, tip), d in data.items():
        means = np.mean([np.mean(np.asarray(vals)[:,:2],axis=0) for vals in d["by_action"].values()],axis=0)
        clean_cells = [[x[:2] for x in vals if x[2]] for vals in d["by_action"].values()]
        clean = np.mean([np.mean(c,axis=0) for c in clean_cells if c],axis=0)
        summary = dict(split=split,variant=v,arm=arm,floor_mu=ground,tip_mu=tip,n=len(keep),
                       action_equal_force_rmse=means[0],action_equal_endpoint_loss=means[1],
                       clean_force_rmse=clean[0],clean_endpoint_loss=clean[1],n_flagged=len(warnings))
        for k in ("TP","FP","FN","TN"):
            summary[k] = d["conf"][k]
            summary[f"unflagged_{k}"] = d["unflagged_conf"][k]
        summaries.append(summary)
    save_csv(output / f"arms_{split}.csv", summaries)
    status = dict(rows=nrows, arm_count=len(arms), unique_trials=len(keep), flagged_records=sorted(warnings),
                  max_component_diff=max_delta, max_loss_diff=max_loss_discrepancy,
                  score_sha256=sha(root / f"scores_{split}.csv"))
    if split in ("A","B"):
        category,coef,metric = (("floor","floor_mu","action_equal_force_rmse") if split == "A" else
                                ("tip","tip_mu","action_equal_endpoint_loss"))
        expected = json.loads((root / f"{category}_fit.json").read_text())
        curves = {(r["variant"],float(r[coef])):float(r["loss"]) for r in read_csv(root / f"{category}_grid.csv")}
        for r in summaries:
            if not np.isclose(r[metric],curves[(r["variant"],r[coef])],rtol=1e-12,atol=1e-10):
                raise ValueError(f"{category} calibration curve disagrees")
        best = {}
        for v in expected["by_variant"]:
            loss_params=[(r[metric],r[coef]) for r in summaries if r["variant"]==v]
            best[v] = min(loss_params,key=lambda x:(x[0],abs(x[1]-.25),x[1]))[1]
        if best != expected["by_variant"] or expected["score_sha256"] != status["score_sha256"]:
            raise ValueError(f"{category} grid conclusion disagrees")
        status["independent_minima"] = best
    elif split == "C":
        order = ["box","box_noslip","grid","grid_noslip"]
        losses={r["variant"]:r["action_equal_endpoint_loss"] for r in summaries if r["arm"]=="deploy"}
        winner = min(order,key=lambda v:losses[v])
        lock=json.loads((root/"c_lock.json").read_text())
        if winner!=lock["winner"] or lock["c_score_sha256"]!=status["score_sha256"]:
            raise ValueError("C selector/identity disagrees")
        status.update(winner=winner,loss_by_variant=losses)
    elif split=="D":
        lock=json.loads((root/"c_lock.json").read_text())
        if {r["variant"] for r in summaries if r["arm"]=="deploy"} != {"box",lock["winner"]}:
            raise ValueError("D deploy arm list differs from locked C selection")
        status["locked_winner"]=lock["winner"]
    summary_path = root / "analysis" / f"summary_{split}.json"
    if summary_path.exists():
        published = json.loads(summary_path.read_text())["estimates"]
        by_arm = {x["variant"]+"/"+x["arm"]:x for x in summaries}
        if len(published) != len(by_arm):
            raise ValueError(f"{split} published arm count disagrees")
        for record in published:
            arm = by_arm[record["model"]]
            if record["raw_counts"] != {k:arm[k] for k in ("TP","FP","FN","TN")}:
                raise ValueError(f"{split} final confusion summary disagrees: {record['model']}")
            for full, short in [("action_equal_endpoint_loss","loss"),("action_equal_force_rmse","force_rmse")]:
                if not np.isclose(arm[full],record["metrics"][short]["point"],atol=1e-10,rtol=1e-12):
                    raise ValueError(f"{split} final reported metric differs: {record['model']}/{short}")
        status["independently_matched_published_arms"]=len(by_arm)
    return status


def check_split_identity(workspace):
    """Use only IDs and archive hashes; this check does not read sealed signals."""
    ledger = read_csv(workspace / "ingest/trials.csv")
    history = read_csv(workspace / "ingest/historical_trials.csv")
    hist_names = {r["filename"] for r in history}
    hist_actions = {(float(r["s"]),float(r["t_rad"])) for r in history}
    action_sets = defaultdict(set)
    used = Counter()
    for r in ledger:
        action_sets[r["split"]].add((float(r["s"]),float(r["t_rad"])))
        used[r["split"]] += int(r["filename"] in hist_names)
    names = {r["filename"] for r in ledger}
    if len(names) != len(ledger) or len(ledger) != 4475 or len(hist_actions) != 17:
        raise ValueError("Unexpected count of unique official records/historical actions")
    for a, first in action_sets.items():
        for b, second in action_sets.items():
            if a != b and (first & second):
                raise ValueError(f"{a} and {b} actions overlap")
    if any(hist_actions & action_sets[x] for x in ("C","D","F")):
        raise ValueError("New-condition subsets overlap historical actions")
    for split in ("C","D","F"):
        for s,t in action_sets[split]:
            if (round(1-s,2),-t) not in action_sets[split]:
                raise ValueError(f"Broken mirror pair in {split}")
    counts = dict(Counter(r["split"] for r in ledger))
    persisted = json.loads((workspace / "ingest/capture.json").read_text())
    if counts != persisted["counts"] or sha(workspace/"ingest/trials.csv") != persisted["trial_manifest_sha256"]:
        raise ValueError("Captured manifest fingerprint or counts mismatched")
    return dict(records=counts, distinct_actions_by_split={k:len(v) for k,v in action_sets.items()},
                historical_records=len(hist_names),historical_actions=len(hist_actions),
                overlapping_historical_records=dict(used), distinct_records_across_both_ledgers=len(names|hist_names),
                archive_size_bytes=persisted["archive_size"], archive_sha256=persisted["archive_sha256"])


def check_slip_summary(root):
    """Check the stored F estimate from independent pooling of measured segment ratios."""
    source = root / "friction"
    summary = json.loads((source / "summary.json").read_text())
    pooled = defaultdict(lambda: defaultdict(list))
    for segment in read_csv(source / "segments.csv"):
        pooled[segment["action"]][int(segment["rep"])].append(float(segment["mu"]))
    actions = {a:float(np.median([np.median(v) for v in group.values()])) for a,group in pooled.items()}
    est = float(np.median(list(actions.values())))
    count = sum(len(g) for g in pooled.values())
    if not np.isclose(est,summary["estimate"],atol=1e-12) or count != summary["trials_with_slip"]:
        raise ValueError("F median pooling or valid sliding trial count differs")
    action_table = read_csv(source / "actions.csv")
    if any(not np.isclose(actions[r["action"]],float(r["median_friction"])) or
           len(pooled[r["action"]])!=int(r["slip_trials"]) for r in action_table):
        raise ValueError("F per-condition counts or estimates differ")
    return {"friction_estimate":est, "n_sliding_trials":count,
            "n_segments":sum(len(v) for g in pooled.values() for v in g.values()),
            "n_action_medians":len(actions), "comparison":"sample pooling from per-segment estimates"}


def block_sensitivity(workspace, root, output):
    """Post-hoc sensitivity to serially correlated repeats. Does not select a model."""
    winner = json.loads((root / "c_lock.json").read_text())["winner"]
    candidate = (winner,"deploy")
    baseline = ("box","deploy") if winner != "box" else ("box","legacy25")
    pair = [candidate, baseline]
    by_cell = defaultdict(dict)
    for row in read_csv(root / "scores_D.csv"):
        key = row["variant"], row["arm"]
        if key not in pair:
            continue
        cell = int(round(10*float(row["s"]))),int(round(10*float(row["t_rad"])))
        store = by_cell[cell].setdefault(row["file"],{})
        store[key] = [float(row["lateral_yaw_loss"]),*(float(row["label"]==v) for v in ("TP","FP","FN","TN"))]
    blocks = []
    cells = {}
    diagnostics = []
    for (s,t), values in sorted(by_cell.items()):
        mirror = 10-s,-t
        if mirror not in by_cell:
            raise ValueError(f"Missing mirrored action for {(s,t)}")
        if (s,t)<mirror:
            blocks.append(((s,t),mirror))
        dates = {}
        for name in values:
            raw = json.loads((workspace/"raw"/name).read_bytes())
            dates[name] = min(sample[0] for sample in raw["object_pose"])
        ordered = sorted(values,key=lambda f:(dates[f],f))
        delays = np.diff([dates[n] for n in ordered])
        reps = [int(n.rsplit("=",1)[-1].split(".")[0]) for n in ordered]
        diagnostics.append(dict(s=s/10,t_rad=t/10,n=len(ordered),
                                adjacent_rep_decreases=int(sum(a>b for a,b in zip(reps,reps[1:]))),
                                duplicate_start_times=len(dates)-len(set(dates.values())),
                                median_interval_s=float(np.median(delays)),max_interval_s=float(delays.max())))
        cells[s,t] = np.asarray([[values[n][model] for model in pair] for n in ordered],dtype=float)
    if len(blocks)!=6 or len(cells)!=12:
        raise ValueError("Expected 12 conditions in six mirrored pairs.")
    rng = np.random.default_rng(20261205)
    outer = rng.integers(len(blocks),size=(2000,len(blocks)))
    result = np.zeros((len(outer),2,5))
    block_length=10
    for i,mirror_pair in enumerate(blocks):
        draws,_ = np.where(outer==i)
        for cell in mirror_pair:
            mat = cells[cell]
            n = len(mat)
            starts = rng.integers(n,size=(len(draws),math.ceil(n/block_length),1))
            ix = ((starts+np.arange(block_length))%n).reshape(len(draws),-1)[:,:n]
            np.add.at(result,draws,mat[ix].mean(axis=1)/len(cells))
    mean=np.mean([v.mean(axis=0) for v in cells.values()],axis=0)[None,:,:]
    def contrasts(matrix):
        loss,tp,fp,fn,tn=np.moveaxis(matrix,-1,0)
        with np.errstate(divide="ignore",invalid="ignore"):
            vals=np.stack([loss,fp,fn,fp/(tp+fp),fn/(tp+fn),tp+fp],axis=-1)
        return vals[:,0]-vals[:,1]
    draws=contrasts(result)
    point=contrasts(mean)[0]
    metrics=("normalized_endpoint_loss","false_pass_per_trial","false_reject_per_trial",
             "false_pass_per_predicted_pass","false_reject_per_measured_pass","predicted_pass_rate")
    table=[]
    for j,key in enumerate(metrics):
        finite = draws[np.isfinite(draws[:,j]),j]
        bounds = np.quantile(finite,[.025,.975]) if len(finite) else [None,None]
        table.append(dict(metric=key,point=point[j],q025=bounds[0],q975=bounds[1],valid=len(finite)))
    save_csv(output / "D_block10_contrasts.csv", table)
    save_csv(output / "D_acquisition_order.csv", diagnostics)
    meta = dict(comparison=f"{candidate[0]}/{candidate[1]} minus {baseline[0]}/{baseline[1]}",
                block_length=block_length,outer="six geometrical mirror pairs",replicates=2000,seed=20261205,
                chronological_order="earliest native object_pose timestamp within each action",
                method="circular block sampling within action and mirror-pair resampling across actions; "
                       "draws paired across models; empirical percentile interval on preselected conditions",
                status="post-hoc robustness check, not used for selection",
                limitation="A fixed ten-repeat block tests one local dependence scale. Discontinuous time groups and longer-range drift are not modeled; circular wrap links the last and first trial.",
                total_duplicate_start_times=sum(x["duplicate_start_times"] for x in diagnostics),
                total_adjacent_rep_decreases=sum(x["adjacent_rep_decreases"] for x in diagnostics))
    (output / "D_block10_method.json").write_text(json.dumps(meta,indent=2)+"\n")
    return table


def write_report(output):
    """Render a compact, raw-data-free audit from the independently computed artifacts."""
    sections = ["# Independent checks on data, decisions, and model selection",
                "The audit implements its own channel synchronization, edge-frame transform, gate and loss. "
                "It uses the original timestamps and measured object poses. It checks simulated decisions from "
                "the saved simulator endpoints; the separate legacy bridge checks trajectories against the original Python runner."]
    hp = output / "historical.json"
    if hp.is_file():
        h = json.loads(hp.read_text())
        sections.append(f"Historical reconstruction matched {h['n_sha']} archived data checksums and "
                        f"all {h['n_score_rows']} paired parameter–trial decisions in the archived evaluation table.")
    sections.append("## Sensor-side sensitivity")
    sections.append("The registered decision uses the medians of the first/last 10 samples on a 1 ms common grid. "
                    "For sensitivity, we also use the medians of *native* object poses in the first/last 10 ms "
                    "of that same common recording interval. The native streams generally arrive about every 4 ms. "
                    "Native arrival order is sorted before either calculation.")
    sections.append("| Set | Valid | Measured passes | Native label changes / comparisons | Near any plane | "
                    "Near joint boundary (pass / fail) | Position or yaw jump flags |")
    sections.append("|---|---:|---:|---:|---:|---:|---:|")
    for split in "ABECD":
        file = output / f"sensor_{split}.json"
        if not file.is_file():
            continue
        r = json.loads(file.read_text())
        groups = r["half_mm_half_degree_band_by_observed_gate"]
        near = sum(x.get("near_any_plane",0) for x in groups.values())
        close = [groups.get(k,{}).get("near_decision_boundary",0) for k in ("within_tolerances","outside_tolerances")]
        outcomes = read_csv(output / f"labels_{split}.csv")
        flags = sum(float(x["max_object_jump_mm"])>5 or float(x["max_object_yaw_jump_deg"])>15 for x in outcomes if truth(x["qc_ok"]))
        sections.append(f"| {split} | {r['quality_pass']} | {r['grid_passes']} | "
                        f"{r['native_label_changed']} / {r['native_sensitivity_n']} | {near} | {close[0]} / {close[1]} | {flags} |")
    sections.append("\nNear-plane bands use ±0.5 mm for the two translational criteria and ±0.5° for yaw. "
                    "A case near a single plane may already fail a different criterion by a wide margin. The joint "
                    "boundary count uses the smallest normalized margin and includes values from −1 to +1. "
                    "These are descriptive sensitivity bands; the study has no push-by-push measurement uncertainty for the endpoint difference.")
    sections.append("## Scoring and model selection")
    sections.append("| Set | Row comparisons | Unique measured trials | Arms / parameter combinations | "
                    "Largest observed endpoint reconstruction difference (mm or deg) |")
    sections.append("|---|---:|---:|---:|---:|")
    for split in "ABECD":
        file = output / f"score_{split}.json"
        if not file.is_file():
            continue
        r = json.loads(file.read_text())
        sections.append(f"| {split} | {r['rows']:,} | {r['unique_trials']} | {r['arm_count']} | {r['max_component_diff']:.2g} |")
    sections.append("\nAll rows were checked for physical trial identity, included QC status, complete paired support across arms, "
                    "reported measured and predicted labels, confusion quadrant, and endpoint loss. A/B minima were reconstructed "
                    "from within-action means on the complete parameter grid. C's winner was checked against its score hash and "
                    "D's evaluated model identities against C's lock. Per-arm counts including sensitivity to removal of "
                    "preflagged orientation or XY jumps are in arms_*.csv. The primary metric retains flagged trials under the registered rule.")
    block_file = output / "D_block10_contrasts.csv"
    if block_file.is_file():
        sections.append("## Repeat-order sensitivity on D")
        sections.append("Actual acquisition start timestamps order the repeats within each action. Six mirror pairs are "
                        "resampled in the outer loop, and circular blocks of ten consecutive repeats in the inner loop. "
                        "Both models use exactly the same sampled trial IDs. This secondary analysis tests one serial "
                        "dependence scale on the chosen actions. The study also reports its prespecified repeat-level intervals.")
        sections.append("| Grid minus box, physical tip parameter | Difference | 95% block interval | Valid / 2000 |")
        sections.append("|---|---:|---:|---:|")
        for r in read_csv(block_file):
            if r["metric"] == "normalized_endpoint_loss":
                value = "{:.4f}".format(float(r["point"]))
                interval = "[{:.4f}, {:.4f}]".format(float(r["q025"]),float(r["q975"]))
            else:
                value = "{:+.2f} pp".format(100*float(r["point"]))
                interval = "[{:+.2f}, {:+.2f}] pp".format(100*float(r["q025"]),100*float(r["q975"]))
            sections.append(f"| {r['metric'].replace('_',' ')} | {value} | {interval} | {r['valid']} |")
        sections.append("The conditional false-pass interval excludes bootstrap draws in which an arm predicted "
                        "zero passes. D_block10_contrasts.csv lists the number of defined draws for every metric.")
    (output / "audit.md").write_text("\n\n".join(sections).replace("|\n\n|","|\n|")+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--splits", nargs="*", choices=["A","B","E","C","D"], default=[])
    parser.add_argument("--score-check", nargs="*", choices=["A","B","E","C","D"], default=[], help="Check score tables against previously generated audit labels")
    parser.add_argument("--block-d", action="store_true", help="Post-hoc 10-repeat block sensitivity after D release")
    parser.add_argument("--friction", action="store_true", help="Check F segment-to-action pooling without reading F raw trajectories")
    parser.add_argument("--historical-reference", type=Path, help="locally rebuilt evaluate_trials.csv")
    parser.add_argument("--historical", action="store_true", help="Audit previously recorded labels and known checksums")
    args = parser.parse_args()
    output = args.results / "audit"
    output.mkdir(parents=True, exist_ok=True)
    if args.friction:
        verified = check_slip_summary(args.results)
        (output / "slip_pooling.json").write_text(json.dumps(verified,indent=2)+"\n")
        print("F",verified,flush=True)
    if args.historical:
        identity = check_split_identity(args.workspace)
        (output / "split_identity.json").write_text(json.dumps(identity,indent=2)+"\n")
        if args.historical_reference is None:
            parser.error("--historical requires --historical-reference")
        hist = crosscheck_historical(args.workspace, output, args.historical_reference)
        (output / "historical.json").write_text(json.dumps(hist, indent=2)+"\n")
        print("historical", hist, flush=True)
    for split in args.splits:
        summary = audit_sensor(args.workspace, split, output)
        (output / f"sensor_{split}.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(split, summary, flush=True)


    for split in args.score_check:
        summary = audit_scores(split,args.results,output)
        (output / f"score_{split}.json").write_text(json.dumps(summary,indent=2)+"\n")
        print("score",split,summary,flush=True)


    if args.block_d:
        print("D block",block_sensitivity(args.workspace,args.results,output),flush=True)
    write_report(output)


if __name__ == "__main__":
    main()
