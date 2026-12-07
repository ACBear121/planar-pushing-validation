"""Generate an editable D decision workbook from the study's local result tables."""
import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import xlsxwriter
from xlsxwriter.utility import xl_col_to_name


LABELS = ("TP", "FP", "FN", "TN")
ENDPOINTS = ("advance_mm", "lateral_mm", "yaw_deg")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pose(row, prefix):
    point = tuple(float(row[f"{prefix}_{name}"]) for name in ENDPOINTS)
    if not all(map(math.isfinite, point)):
        raise ValueError(f"Nonfinite {prefix} endpoint in {row['file']}")
    return point


def passed(point):
    forward, lateral, yaw = point
    return forward >= 6 and abs(lateral) <= 2 and abs(yaw) <= 3


def label(observed, simulated):
    if simulated:
        return "TP" if observed else "FP"
    return "FN" if observed else "TN"


def display_model(row):
    return f"{row['variant']}/{row['arm']}"


def by_action(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(float(row["s"]), float(row["t_rad"]))].append(row)
    return groups


def styles(book):
    base = {"font_name": "Helvetica Neue", "font_size": 10, "font_color": "#20333A"}
    def fmt(**kwargs):
        return book.add_format({**base, **kwargs})
    return dict(title=fmt(font_size=15, bold=True), header=fmt(bg_color="#E3EEEF", bold=True),
                body=fmt(), number=fmt(num_format="0.000"), pct=fmt(num_format="0.0%"),
                hint=fmt(font_color="#445E67"), driver=fmt(font_color="#1747AA", bg_color="#EFF5FF",
                num_format="0.00",bold=True), section=fmt(font_color="#146567",bold=True))


def titled(book, f, name, title, caption):
    tab = book.add_worksheet(name)
    tab.hide_gridlines(2)
    tab.set_column("A:A", 3)
    tab.write("B2", title, f["title"])
    tab.write("B3", caption, f["hint"])
    return tab


def write_decisions(book, f, rows, winner):
    groups = defaultdict(list)
    real = {}
    seen = set()
    for r in rows:
        model = display_model(r)
        key = (model, r["file"])
        if key in seen:
            raise ValueError(f"Duplicate row: {key}")
        seen.add(key)
        actual = pose(r, "real")
        if real.setdefault(r["file"], actual) != actual:
            raise ValueError(f"Observed endpoint differs across models: {r['file']}")
        if label(passed(actual), passed(pose(r, "sim"))) != r["label"]:
            raise ValueError(f"Default tolerance label differs in {r['file']} {model}")
        groups[model].append(r)
    if any({r["file"] for r in group} != set(real) for group in groups.values()):
        raise ValueError("Unpaired D scores")
    models = list(dict.fromkeys(["box/default", "box/legacy25", "box/legacy50", "box/deploy", f"{winner}/deploy"]))
    if set(groups) != set(models):
        raise ValueError(f"Unexpected D model arms: {sorted(groups)}")

    summary = titled(book, f, "Decisions", "Independent confirmation — D",
                     "Edit the three blue limits to rescore both measured and simulated placements.")
    conditions = titled(book, f, "D conditions", "Decisions by condition and model",
                        "Each row summarizes the corresponding trials. Force RMSE uses each recorded push once.")
    trials = titled(book, f, "D trials", "Paired observed and simulated endpoints",
                    "Each record appears once per model. The same three decision limits apply to all models.")
    summary.set_column("B:B", 24)
    summary.set_column("C:J", 16)
    for offset, (name, value) in enumerate([("Min. advance (mm)", 6), ("Max. |lateral| (mm)", 2),
                                           ("Max. |yaw| (deg)", 3)], start=4):
        summary.write(offset, 1, name, f["body"])
        summary.write_number(offset, 2, value, f["driver"])
    summary.data_validation("C5:C7", {"validate": "decimal", "criteria": ">=", "value": 0,
                            "ignore_blank": False, "error_title": "Invalid tolerance",
                            "error_message": "Enter a nonnegative number."})
    summary.write("B9", "TP = passed in both. FP = simulated pass, real fail. FN = simulated fail, real pass. TN = failed in both.", f["hint"])
    summary.write_row("B11", ["Model",*LABELS,"Released", "FP / released", "FN / actual pass", "Mean force RMSE (N)"], f["header"])
    summary.set_column("J:J", 23)
    conditions.set_column("B:B", 23)
    conditions.set_column("C:M", 13)
    conditions.set_column("M:M", 22)
    conditions.write_row("B6", ["Model","Contact s","Angle (rad)","Trials",*LABELS,
        "Released","FP / released","FN / actual pass","Mean force RMSE (N)"], f["header"])
    trials.set_column("B:B", 24)
    trials.set_column("C:E", 11)
    trials.set_column("F:K", 17)
    trials.set_column("L:M", 15)
    trials.set_column("N:N", 11)
    trials.set_column("O:O", 18)
    trials.set_column("P:P", 92)
    trials.write_row("B6", ["Model","Contact s","Angle (rad)","Repeat","Real advance (mm)",
          "Real lateral (mm)","Real yaw (deg)","Sim advance (mm)","Sim lateral (mm)","Sim yaw (deg)",
          "Real pass (1/0)","Sim pass (1/0)","Decision","Force RMSE (N)","Source filename"], f["header"])
    trial_i = condition_i = 6
    for model_i, model in enumerate(models):
        model_counts = Counter()
        model_means = []
        first_condition = condition_i + 1
        for (s, t), action in sorted(by_action(groups[model]).items()):
            counts = Counter()
            first = trial_i + 1
            for r in sorted(action, key=lambda x: int(x["rep"])):
                k = trial_i + 1
                actual, simulated = pose(r, "real"), pose(r, "sim")
                actual_pass, sim_pass = passed(actual), passed(simulated)
                code = label(actual_pass, sim_pass)
                counts[code] += 1
                trials.write_row(trial_i,1,[model,s,t,int(r["rep"])],f["body"])
                trials.write_row(trial_i,5,[*actual,*simulated],f["number"])
                for col, names, cache in [(11, "FGH", actual_pass),(12, "IJK", sim_pass)]:
                    a,b,c = names
                    expr = (f'=IF(COUNT(Decisions!$C$5:$C$7)<>3,"",--AND('
                            f'{a}{k}>=Decisions!$C$5,ABS({b}{k})<=Decisions!$C$6,'
                            f'ABS({c}{k})<=Decisions!$C$7))')
                    trials.write_formula(trial_i,col,expr,f["body"],int(cache))
                trials.write_formula(trial_i,13,f'=IF(COUNT(L{k}:M{k})<>2,"",IF(M{k}=1,IF(L{k}=1,"TP","FP"),IF(L{k}=1,"FN","TN")))',f["body"],code)
                trials.write_number(trial_i,14,float(r["force_vec_rmse_N"]),f["number"])
                trials.write_string(trial_i,15,r["file"],f["body"])
                trial_i += 1
            end = trial_i
            k = condition_i + 1
            conditions.write_row(condition_i,1,[model,s,t,len(action)],f["body"])
            for i, name in enumerate(LABELS):
                conditions.write_formula(condition_i,5+i,f'=COUNTIF(\'D trials\'!N{first}:N{end},"{name}")',f["body"],counts[name])
            tp,fp,fn = (counts[n] for n in LABELS[:3])
            conditions.write_formula(condition_i,9,f'=F{k}+G{k}',f["body"],tp+fp)
            conditions.write_formula(condition_i,10,f'=IF(J{k}=0,"",G{k}/J{k})',f["pct"],fp/(tp+fp) if tp+fp else "")
            conditions.write_formula(condition_i,11,f'=IF(F{k}+H{k}=0,"",H{k}/(F{k}+H{k}))',f["pct"],fn/(tp+fn) if tp+fn else "")
            rmse = mean(float(r["force_vec_rmse_N"]) for r in action)
            conditions.write_formula(condition_i,12,f"=AVERAGE('D trials'!O{first}:O{end})",f["number"],rmse)
            model_counts.update(counts)
            model_means.append(rmse)
            condition_i += 1
        k = 12 + model_i
        summary.write(k-1,1,model,f["body"])
        for j, name in enumerate(LABELS):
            col = xl_col_to_name(5+j)
            summary.write_formula(k-1,2+j,f"=SUM('D conditions'!{col}{first_condition}:{col}{condition_i})",f["body"],model_counts[name])
        tp,fp,fn = (model_counts[n] for n in LABELS[:3])
        summary.write_formula(k-1,6,f'=C{k}+D{k}',f["body"],tp+fp)
        summary.write_formula(k-1,7,f'=IF(G{k}=0,"",D{k}/G{k})',f["pct"],fp/(tp+fp) if tp+fp else "")
        summary.write_formula(k-1,8,f'=IF(C{k}+E{k}=0,"",E{k}/(C{k}+E{k}))',f["pct"],fn/(tp+fn) if tp+fn else "")
        summary.write_formula(k-1,9,f"=AVERAGE('D conditions'!M{first_condition}:M{condition_i})",f["number"],mean(model_means))
    trials.autofilter(5,1,trial_i-1,15)
    conditions.autofilter(5,1,condition_i-1,12)
    trials.freeze_panes(6,5)
    conditions.freeze_panes(6,2)
    summary.write("B19","The force column averages action-level means and is independent of the three placement tolerances.",f["hint"])
    summary.write("B20","The C, friction and QC sheets record the original fitted analysis. Threshold edits only rescore D.",f["hint"])
    summary.write("B21","Source: MIT MCube validation dataset for modeling (rect1, plywood); robot recordings by MIT.",f["hint"])
    summary.write_url("B22","https://mcube.mit.edu/push-dataset/",string="MIT MCube data source")


def write_model_selection(book, f, root, winner):
    tab = titled(book, f, "C selection", "Model selection on C",
                 "Continuous normalized pose loss selected the support model before any D scoring. Action means receive equal weights.")
    tab.set_column("B:B",22)
    tab.set_column("C:M",18)
    tab.write_row("B6", ["Model", "Pushes", "Surface friction", "Pusher friction", "Pose loss", "Force RMSE (N)",
                         "Lateral MAE (mm)", "Yaw MAE (deg)", *LABELS], f["header"])
    groups = defaultdict(list)
    for row in read_csv(root / "scores_C.csv"):
        if row["arm"] == "deploy":
            groups[row["variant"]].append(row)
    for i, (variant, group) in enumerate(sorted(groups.items()), 6):
        actions = by_action(group).values()
        metrics = [mean(mean(float(r[key]) for r in act) for act in actions) for key in
                   ("lateral_yaw_loss", "force_vec_rmse_N", "lateral_mae_mm", "yaw_mae_deg")]
        counts = Counter(r["label"] for r in group)
        tab.write_row(i,1,[variant,len(group),float(group[0]["floor_mu"]),float(group[0]["tip_mu"]),
                           *metrics,*[counts[key] for key in LABELS]], f["body"])
    tab.write("B13","Model locked before D", f["section"])
    tab.write("C13",winner,f["body"])


def write_friction(book, f, root):
    tab = titled(book, f, "Friction", "Friction identification",
                 "Ground fit uses straight pushes in A. Endpoint-equivalent pusher friction uses B. Sliding-force estimates use F.")
    tab.set_column("B:B",30)
    tab.set_column("C:J",22)
    tab.write_row("B6",["Model","A ground fit","B endpoint fit"],f["header"])
    floor=read_json(root/"floor_fit.json")["by_variant"]
    tip=read_json(root/"tip_fit.json")["by_variant"]
    for i,name in enumerate(sorted(floor),6):
        tab.write_row(i,1,[name, floor[name], tip[name]],f["body"])
    summary=read_json(root/"friction/summary.json")
    tab.write_row("B13",["F eligible records","With sliding","Segments","Supported actions","Pusher estimate","Conditional 95% lower","Conditional 95% upper"],f["header"])
    tab.write_row("B14",[summary[k] for k in ("official_eligible_F","trials_with_slip","sliding_segments","supported_conditions","estimate")]+summary["interval_95"],f["body"])
    tab.write_row("B17",["Action","Eligible","With sliding","Action median friction","Positive-slip segments","Negative-slip segments"],f["header"])
    for i,row in enumerate(read_csv(root/"friction/actions.csv"),17):
        value=row["median_friction"]
        tab.write_row(i,1,[row["action"],int(row["eligible_trials"]),int(row["slip_trials"]),
                           float(value) if value and math.isfinite(float(value)) else None,
                           int(row["positive_slip_segments"]),int(row["negative_slip_segments"])], f["body"])
    tab.write("B28","The interval quantifies uncertainty in the pooled F estimate conditional on the selected actions.",f["hint"])


def write_audit(book, f, root, winner):
    tab=titled(book,f,"QC and intervals","Quality control and uncertainty",
               "Confidence intervals use the original fixed protocol. Editing D tolerances does not refit models or recompute intervals.")
    tab.set_column("B:B",23)
    tab.set_column("C:C",26)
    tab.set_column("D:I",22)
    tab.write_row("B6",["Split","Scheduled","Passed QC","Pose jumps flagged"],f["header"])
    for i, split in enumerate(("A","B","E","C","D"), 6):
        rows=read_csv(root/f"qc_{split}.csv")
        tab.write_row(i,1,[split,len(rows),sum(r["status"]=="included" for r in rows),
                           sum(r["object_jump_flag"].lower()=="true" for r in rows)],f["body"])
    tab.write_row("B14",["Selected vs reference","Metric","Paired difference","95% lower","95% upper","Valid draws","Leave-one lower","Leave-one upper"],f["header"])
    i=14
    def optional(value):
        try:
            v=float(value)
            return v if math.isfinite(v) else None
        except ValueError:
            return None
    for r in read_csv(root/"analysis/paired_contrasts_D.csv"):
        if r["model"] != f"{winner}/deploy" or r["model"] == r["reference"]:
            continue
        tab.write_row(i,1,[r["reference"],r["metric"],*[optional(r[k]) for k in (
            "paired_delta","ci_low","ci_high","valid_draws","leave_one_condition_low","leave_one_condition_high")]],f["body"])
        i+=1
    tab.autofilter(13,1,i-1,8)
    tab.freeze_panes(14,2)


def build(root, out):
    winner=read_json(root/"c_lock.json")["winner"]
    rows=read_csv(root/"scores_D.csv")
    if not rows:
        raise ValueError("No independently scored D trials")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix=".xlsx",delete=False) as temp:
        path=Path(temp.name)
    try:
        with xlsxwriter.Workbook(path, {"strings_to_formulas": False, "strings_to_urls": False}) as book:
            book.set_properties({"title":"MIT planar pushing — independent D placement validation",
                                 "comments":"Generated locally from experiment output tables."})
            f=styles(book)
            write_decisions(book,f,rows,winner)
            write_model_selection(book,f,root,winner)
            write_friction(book,f,root)
            write_audit(book,f,root,winner)
        os.replace(path,out)
    finally:
        path.unlink(missing_ok=True)
    print(f"Generated {out}")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,required=True,help="Local results directory created by the analysis")
    cli.add_argument("--out",type=Path,required=True,help="Local .xlsx output path")
    args=cli.parse_args()
    build(args.results,args.out)
