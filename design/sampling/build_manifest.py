"""Rebuild the blinded action allocation from file names and historical IDs only."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUTS = HERE / 'inputs'
ALL_REPS = set(range(100))
MEMBER_PATTERN = re.compile(
    r'^motion_surface=plywood_shape=rect1_a=0_v=20_i=0\.000_'
    r's=(\d+\.\d+)_t=(-?\d+\.\d+)_rep=(\d+)\.json$'
)
FIELDS = ['split', 'role_zh', 'action_id', 's', 't_rad', 'stratum_s_abs_t_sign',
          'mirror_action_same_split', 'archive_reps_total', 'previously_used_reps',
          'eligible_reps_pre_official_QC', 'official_bad_in_target',
          'planned_reps_after_official_QC', 'planned_n_before_signal_QC',
          'member_template', 'rule_if_invalid']


def load_names(lines):
    groups = defaultdict(set)
    for line in lines:
        match = MEMBER_PATTERN.fullmatch(Path(line.strip()).name)
        if not match:
            raise ValueError(f'Unexpected member name: {line!r}')
        action = (round(10 * float(match[1])), round(10 * float(match[2])))
        rep = int(match[3])
        if rep in groups[action]:
            raise ValueError(f'Duplicate member: {line!r}')
        groups[action].add(rep)
    return groups


def mirror(action):
    site, angle = action
    return (10 - site, -angle)


def choose_actions(split, inventory, excluded):
    def orbits(sites, positive, magnitudes):
        result = set()
        for site, magnitude in itertools.product(sites, magnitudes):
            action = (site, magnitude if positive else -magnitude)
            pair = tuple(sorted((action, mirror(action))))
            if set(pair).issubset(inventory) and set(pair).isdisjoint(excluded):
                result.add(pair)
        return sorted(result)

    if split in ('C', 'D'):
        # Four lower-site strata fill four upper-site strata through reflection.
        # Two middle-site positive strata likewise fill their negative partners.
        options = [orbits([2, 3], positive, angles)
                   for positive in (False, True) for angles in ([2, 3], [4, 5, 6])]
        options += [orbits([4, 5, 6], True, angles) for angles in ([2, 3], [4, 5, 6])]
    else:
        angles = [8, 9, 10, 11, 12]
        options = [orbits([2, 3], positive, angles) for positive in (False, True)]
        options += [orbits([4, 5], True, angles), orbits([5, 6], True, angles)]

    best = None
    for pairs in itertools.product(*options):
        if len(set(pairs)) < len(options):
            continue
        actions = tuple(sorted(itertools.chain.from_iterable(pairs)))
        sites = Counter(s for s, t in actions)
        magnitudes = Counter(abs(t) for s, t in actions)
        coverage = (-len(magnitudes), -len(sites), sum(n*n for n in sites.values()),
                    sum(n*n for n in magnitudes.values()))
        if best and coverage > best[0]:
            continue
        digest = hashlib.sha256(f'{split}|{actions!r}'.encode('ascii')).hexdigest()
        key = (coverage, digest, actions)
        if best is None or key < best:
            best = key
    if best is None:
        raise ValueError(f'No eligible allocation for {split}')
    return best[-1]


def rep_ranges(ids):
    result = []
    for _, consecutive in itertools.groupby(enumerate(sorted(ids)), lambda item: item[1] - item[0]):
        numbers = [str(number).zfill(4) for _, number in consecutive]
        result.append(numbers[0] if len(numbers) == 1 else f'{numbers[0]}..{numbers[-1]}')
    return '|'.join(result)


def action_label(action):
    site, angle = action
    return f's{site/10:.1f}_t{angle/10:+.1f}'


def stratum(action):
    site, angle = action
    zone = 'low' if site <= 3 else 'high' if site >= 7 else 'mid'
    magnitude = abs(angle)
    size = {0:'zero', 2:'small', 3:'small', 4:'large', 5:'large', 6:'large',
            8:'high', 9:'high', 10:'high', 11:'high', 12:'high'}.get(magnitude, 'outside')
    sign = '+' if angle > 0 else '-' if angle < 0 else '0'
    return f'{zone}/{size}/{sign}'


def build(output):
    hashes = json.loads((INPUTS / 'provenance.json').read_text())['metadata_only_files']
    for name, digest in hashes.items():
        if hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen input changed: {name}')
    with gzip.open(INPUTS / 'archive_member_names.txt.gz', 'rt') as stream:
        inventory = load_names(stream)
    assert len(inventory) == 341 and all(reps == ALL_REPS for reps in inventory.values())
    bad = load_names((INPUTS / 'unreliable_files.txt').read_text().splitlines())
    roles = defaultdict(dict)
    seen = {}
    with (INPUTS / 'historical_actions.csv').open() as stream:
        for item in csv.DictReader(stream):
            action = (round(10 * float(item['s'])), round(10 * float(item['t_rad'])))
            assert action in inventory and action not in seen
            seen[action] = set(map(int, item['reps'].split('|')))
            roles[item['use']][action] = seen[action]
    assert len(seen) == 17
    excluded = set(seen)
    for split in ('C', 'D', 'F'):
        selected = choose_actions(split, inventory, excluded)
        roles[split] = dict.fromkeys(selected)
        excluded.update(selected)
    assert len(excluded) == 49
    meanings = {
        'A':'地面摩擦标定，使用本动作全部重复', 'B':'推杆摩擦标定，使用原4个补试标定动作的全部重复',
        'E':'已见原8工况的未用重复；只测同工况新重复', 'H':'已见原补试检验4工况；全部锁出新检验，本轮不分配',
        'C':'新动作首次封存比较；开封后若用于选模则写明', 'D':'最终独立复核；最终模型冻结后方可开封',
        'F':'直接滑移估计专用；推角仅用于选样，滑移需实测确认'}
    counts = Counter()
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for split, meaning in meanings.items():
            actions = roles[split]
            for k in sorted(actions):
                previous = seen.get(k, set())
                target = ALL_REPS - previous if split == 'E' else set() if split == 'H' else ALL_REPS
                dropped = target & bad[k]
                retained = target - dropped
                counts[split] += len(retained)
                s, t = k
                member = (f'rect1_json/motion_surface=plywood_shape=rect1_a=0_v=20_i=0.000_'
                          f's={s/10:.3f}_t={t/10:.3f}_rep={{rep4}}.json')
                partner = mirror(k)
                writer.writerow([split, meaning, action_label(k), f'{s/10:.1f}', f'{t/10:.1f}', stratum(k),
                                 action_label(partner) if partner != k and partner in actions else '', 100,
                                 rep_ranges(previous), rep_ranges(target), rep_ranges(dropped), rep_ranges(retained),
                                 len(retained), member, '仅按预注册质控排除并记录原因；不补选'])
    print(dict(counts))
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / '工况分配候选.csv')
    build(parser.parse_args().output)
