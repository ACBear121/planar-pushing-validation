"""Plot calibration losses over both friction grids, before new-action scoring."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STYLES = {
    'box': ('#1c5880', '-', 'Box'),
    'box_noslip': ('#1c5880', '--', 'Box + NoSlip'),
    'grid': ('#b24725', '-', '7 × 7 support'),
    'grid_noslip': ('#b24725', '--', '7 × 7 + NoSlip'),
}


def plot(results):
    output = results / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    tables = [('floor', 'floor_mu', 'Surface friction coefficient',
               'Mean trial force RMSE (N)', 'A   Centred-push ground calibration'),
              ('tip', 'tip_mu', 'Pusher friction coefficient',
               'Condition-balanced endpoint loss', 'B   Angled-push endpoint calibration')]
    for axis, (name, x_name, xlabel, ylabel, title) in zip(axes, tables):
        with (results / (name + '_grid.csv')).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for variant, (color, line, label) in STYLES.items():
            subset = [r for r in rows if r['variant'] == variant]
            xs = [float(r[x_name]) for r in subset]
            ys = [float(r['loss']) for r in subset]
            axis.plot(xs, ys, color=color, linestyle=line, lw=1.8, label=label)
            idx = ys.index(min(ys))
            axis.scatter(xs[idx], ys[idx], s=30, color=color, edgecolors='white', linewidths=.7, zorder=5)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.set_title(title, fontsize=11, loc='left', fontweight='bold', pad=12)
        axis.spines[['right', 'top']].set_visible(False)
        axis.grid(axis='y', color='#d9dedf', linewidth=.6)
        axis.set_axisbelow(True)
    with (results / 'friction/summary.json').open() as stream:
        measured = json.load(stream)
    interval = measured['interval_95']
    if interval:
        axes[1].axvspan(*interval, color='#4f8875', alpha=.2, linewidth=0)
        axes[1].axvline(measured['estimate'], color='#417560', lw=1.2, ls=':', label='Independent sliding estimate')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', frameon=False, ncol=3, fontsize=9, bbox_to_anchor=(.5,.008))
    fig.subplots_adjust(left=.085, right=.985, bottom=.30, top=.88, wspace=.34)
    for extension in ['png', 'pdf']:
        fig.savefig(output / ('calibration_profiles.' + extension), dpi=180,
                    metadata={'Creator':'MIT planar-pushing replication'})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'results')
    plot(parser.parse_args().results)
