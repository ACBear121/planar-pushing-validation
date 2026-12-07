"""Cross-check the native scorer against the 72 archived two-friction scores."""

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np

from physics import VARIANTS, model_xml
from simrun import load_record, placement, score, sha, write_csv, write_json

ROOT = Path(__file__).resolve().parent
LABELS = {'real_pass', 'sim_pass', 'label'}


def native_model_parity(path, out):
    """Check all four interventions against a fresh XML-compiled Python rollout."""
    archive = ROOT / 'design/historical/model/pilot.py'
    module_spec = importlib.util.spec_from_file_location('archived_pilot', archive)
    pilot = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(pilot)
    historical = pilot.trial(path)
    recording, _ = load_record(path)
    rows = []
    for variant in VARIANTS:
        for floor_mu, tip_mu in ((.275, .4), (.325, .75)):
            pilot.SCENE = model_xml(variant, floor_mu, tip_mu)
            reference_poses = pilot.rollout(historical, floor_mu, return_trace=True)
            reference_metrics = pilot.rollout(historical, floor_mu)
            metrics, poses, _ = score(recording, placement(recording['ob']), variant,
                                       floor_mu, tip_mu, trace=True)
            deltas = {key + '_abs_diff': abs(metrics[key] - value)
                      for key, value in reference_metrics.items()}
            rows.append(dict(file=path.name, variant=variant, floor_mu=floor_mu, tip_mu=tip_mu,
                             max_pose_component_abs_diff=float(np.max(np.abs(poses - reference_poses))),
                             **deltas))
    write_csv(out / 'compiled_model_parity.csv', rows)
    max_delta = max(value for row in rows for key, value in row.items() if 'diff' in key)
    if max_delta > 1e-10:
        raise RuntimeError(f'Native vs Python model parity failed: {max_delta}')
    print(f'{len(rows)} four-variant/off-grid settings matched the Python loop. Max difference {max_delta:.3g}.')


def compare(raw, out, reference):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    maxima = {}
    mismatches = 0
    with reference.open(encoding='utf-8-sig', newline='') as stream:
        for expected in csv.DictReader(stream):
            path = raw / expected['file']
            recording, _ = load_record(path)
            computed = score(
                recording, placement(recording['ob']), 'box',
                float(expected['floor_mu']), float(expected['tip_mu']),
            )
            differences = {
                name: abs(float(value) - float(expected[name]))
                for name, value in computed.items() if name not in LABELS
            }
            errors = sum(str(computed[name]) != expected[name] for name in LABELS)
            mismatches += errors
            records.append(dict(
                file=path.name, group=expected['group'], tip_mu=expected['tip_mu'],
                label=expected['label'], categorical_mismatches=errors,
                max_numeric_abs_difference=max(differences.values()),
            ))
            for name, difference in differences.items():
                maxima[name] = max(maxima.get(name, 0), difference)

    write_csv(out / 'legacy_numeric_check.csv', records)
    write_json(out / 'legacy_summary.json', dict(
        archive_csv_sha256=sha(reference), replayed_rows=len(records),
        numeric_max_by_column=maxima, categorical_mismatches=mismatches,
    ))
    if len(records) != 72 or mismatches or max(maxima.values()) > 1e-10:
        raise RuntimeError(f'Legacy conformance check failed. See {out}.')
    representative = 'motion_surface=plywood_shape=rect1_a=0_v=20_i=0.000_s=0.300_t=-0.500_rep=0002.json'
    native_model_parity(raw / representative, out)
    print(f'{len(records)} archived scores matched. Largest absolute difference {max(maxima.values()):.3g}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='directory containing the historical 51 MIT JSON recordings')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/conformance')
    parser.add_argument('--reference',type=Path,required=True, help='locally rebuilt historical evaluate_trials.csv')
    args = parser.parse_args()
    compare(args.raw, args.out, args.reference)
