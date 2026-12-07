"""Descriptive acquisition-order analysis after D was scored and locked.

Selection of the displayed condition is post hoc: it contains all false passes
of the deployment model selected on C. The plot is a same-condition comparison,
and no thresholds, simulation settings or confidence models are refitted.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def dates_and_lags(data, raw):
    rows = []
    for (s, t), group in data.groupby(['s', 't_rad']):
        ordered = group.sort_values('rep')
        begin = []
        for name in ordered.file:
            native = json.loads((raw / name).read_bytes())
            begin.append(min(row[0] for row in native['object_pose']))
        gap = np.diff(begin)
        correlations = {}
        for source in ('real', 'sim'):
            for component in ('yaw_deg', 'lateral_mm'):
                values = ordered[f'{source}_{component}']
                correlations[f'{source}_{component}_lag1_r'] = values.autocorr(lag=1)
        rows.append({
            's': s, 't_rad': t, 'n': len(group),
            'strictly_chronological': bool(np.all(gap > 0)),
            'median_gap_s': float(np.median(gap)), 'min_gap_s': float(gap.min()),
            'max_gap_s': float(gap.max()), **correlations,
        })
    return pd.DataFrame(rows)


def condition_plot(case, out):
    fig, (yaw_ax, event_ax) = plt.subplots(2, 1, figsize=(8.8, 4.65), sharex=True,
                                           gridspec_kw={'height_ratios': [3.3, 1]})
    x = case.rep.to_numpy()
    yaw_ax.plot(x, case.real_yaw_deg.abs(), '.-', color='#16665b', ms=3, lw=1.15,
                label='Measured turn')
    yaw_ax.plot(x, case.sim_yaw_deg.abs(), '.-', color='#ae482d', ms=3, lw=1,
                label='Predicted turn')
    yaw_ax.axhline(3., color='#283947', ls='--', lw=1, label='3° tolerance')
    yaw_ax.set_ylabel('Endpoint turn magnitude (°)')
    yaw_ax.grid(axis='y', lw=.7, color='#e5e9e9')
    yaw_ax.legend(frameon=False, loc='upper left', ncol=3, fontsize=9)
    yaw_ax.set_ylim(top=max(5.2, 1.16 * case.real_yaw_deg.abs().max()))
    yaw_ax.set_title('Success belonged to different repetitions', loc='left',
                     fontsize=15, fontweight='bold', pad=19)
    yaw_ax.text(0, 1.035, 'Final split D  •  edge position 0.5  •  push angle +0.5 rad  •  selected after scoring',
                transform=yaw_ax.transAxes, ha='left', va='bottom', fontsize=9, color='#56646b')
    event_ax.scatter(case.loc[case.real_pass, 'rep'], np.ones(sum(case.real_pass)),
                     marker='|', s=125, lw=1.7, color='#16665b')
    event_ax.scatter(case.loc[case.sim_pass, 'rep'], np.zeros(sum(case.sim_pass)),
                     marker='|', s=125, lw=1.7, color='#ae482d')
    event_ax.set_yticks([1, 0], ['Measured passes', 'Predicted passes'])
    event_ax.set_ylim(-.5, 1.5)
    event_ax.set_xlabel('Repetition ID, verified in acquisition time order')
    event_ax.set_xticks([0, 20, 40, 60, 80, 99])
    for ax in (yaw_ax, event_ax):
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(-1, 100)
    event_ax.tick_params(axis='y', length=0)
    fig.subplots_adjust(left=.16, right=.985, bottom=.14, top=.86, hspace=.08)
    for extension in ['png', 'pdf']:
        fig.savefig(out / f'D_repeat_order.{extension}', dpi=170)
    plt.close(fig)


def run(results, raw):
    audit = results / 'audit'
    figures = results / 'figures'
    audit.mkdir(exist_ok=True, parents=True)
    figures.mkdir(exist_ok=True, parents=True)
    scores = pd.read_csv(results / 'scores_D.csv')
    winner = json.loads((results / 'c_lock.json').read_text())['winner']
    deployed = scores[(scores.variant == winner) & (scores.arm == 'deploy')].copy()
    if deployed.file.duplicated().any() or len(deployed) != 1200:
        raise ValueError('This post-hoc check expects the locked 1,200-row D result.')
    if winner != 'grid':
        raise ValueError('Archived model identity disagrees with C lock.')
    lags = dates_and_lags(deployed, raw)
    if not lags.strictly_chronological.all():
        raise ValueError('Repetition numbering and native acquisition time order disagree.')
    lags.to_csv(audit / 'D_order_lag1.csv', index=False)
    case = deployed[(deployed.s == .5) & (deployed.t_rad == .5)].sort_values('rep').copy()
    case['decade'] = case.rep // 10
    case[['rep', 'real_pass', 'sim_pass', 'label', 'real_yaw_deg', 'sim_yaw_deg',
          'real_lateral_mm', 'sim_lateral_mm', 'real_advance_mm', 'sim_advance_mm']].to_csv(
        audit / 'D_order_case.csv', index=False)
    deciles = case.groupby('decade').agg(
        first_rep=('rep', 'min'), last_rep=('rep', 'max'), n=('file', 'count'),
        real_successes=('real_pass', 'sum'), predicted_successes=('sim_pass', 'sum'),
        measured_mean_yaw_deg=('real_yaw_deg', 'mean'), predicted_mean_yaw_deg=('sim_yaw_deg', 'mean'),
    ).reset_index()
    deciles.to_csv(audit / 'D_order_case_decades.csv', index=False)
    real = sorted(case.loc[case.real_pass, 'rep'].astype(int))
    predicted = sorted(case.loc[case.sim_pass, 'rep'].astype(int))
    state = {
        'scope': 'Post-hoc descriptive ordering diagnostic on already scored D; no changes to any model, threshold, training or test.',
        'display_selection': 'Condition containing all false passes from the model selected on C.',
        's': .5, 't_rad': .5, 'measured_success_reps': real, 'predicted_success_reps': predicted,
        'overlap_reps': sorted(set(real) & set(predicted)),
        'all_D_false_passes': int((deployed.label == 'FP').sum()),
        'case_false_passes': int((case.label == 'FP').sum()),
        'across_cells_min_max_yaw_measured_lag1_r': [
            float(lags.real_yaw_deg_lag1_r.min()), float(lags.real_yaw_deg_lag1_r.max())],
        'dependence_check': 'See audit/D_block10_contrasts.csv for the independently run paired chronological ten-repeat block sensitivity.',
        'limit': 'Ordering and association do not identify a physical cause. Starting patch, contact and orientation may covary with acquisition order.',
    }
    (audit / 'D_order_case.json').write_text(json.dumps(state, indent=2) + '\n')
    condition_plot(case, figures)
    print(f'Chronology verified in {len(lags)} cells; selected cell: {len(real)} measured and '
          f'{len(predicted)} simulated passes, {len(state["overlap_reps"])} overlapping IDs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE / 'results')
    parser.add_argument('--raw', type=Path, required=True)
    args = parser.parse_args()
    run(args.results, args.raw)
