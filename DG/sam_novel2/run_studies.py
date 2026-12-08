"""Run the SAM-novel2 hyperparameter grid and pick the best configuration.

Phase 1 (hyper, prefix ``hyper_``)
    Spawn one process per seed.  Each process runs the 26-case grid on both
    combos and all three sources, writing only its own log/results file and
    overwriting one weight file per seed.

Phase 2 (select best)
    Aggregate OOD test Dice across the 3 seeds and write the winning config
    to ``logs_results/sam_novel2_hyper_best.json``.

Band-shuffle variant
    ``SHUFFLE_BANDS=1`` runs the same 26 cases with ``moe_shuffle_bands=True``
    and tags every output with ``shuffleTrue``::

        results_sam_novel2_hyper_shuffleTrue_seed<seed>.json
        log_sam_novel2_hyper_shuffleTrue_seed<seed>.txt
        sam_novel2_hyper_shuffleTrue_best.json

    Nothing else changes: still one process, log, results file and (overwritten)
    weight file per seed.

Run directly from y_DG/:
    python3 -u -m DG.sam_novel2.run_studies
    SHUFFLE_BANDS=1 python3 -u -m DG.sam_novel2.run_studies
"""
import json
import os
import re
import statistics
import subprocess
import sys

from DG.sam_novel2.cases import (
    HYPER_BASELINE_TAG, HYPER_CASES, SHUFFLE_HYPER_CASES, REFERENCE_BEST)
from DG.sam_novel2.data import DATASET_COMBOS

SEEDS = tuple(
    int(s) for s in os.environ.get('SAM_NOVEL2_SEEDS', '42,0,100').split(',')
    if s.strip()
)
if len(set(SEEDS)) != len(SEEDS):
    raise SystemExit(
        f'SAM_NOVEL2_SEEDS must be unique, got {SEEDS!r}. Every seed writes '
        f'its own results/log/weight files, so a duplicate would collide.')
OUT_DIR = os.environ.get('SAM_NOVEL2_OUT_DIR', 'logs_results')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL2_WEIGHT_DIR', os.path.join('weights', 'sam_novel2'))
# Band-shuffle study: same 26 cases, every output name tagged ``shuffleTrue``.
SHUFFLE_BANDS = os.environ.get('SHUFFLE_BANDS', '0') == '1'
_TAG = 'shuffleTrue_' if SHUFFLE_BANDS else ''
CASES = SHUFFLE_HYPER_CASES if SHUFFLE_BANDS else HYPER_CASES
HYPER_RESULTS = os.path.join(
    OUT_DIR, f'results_sam_novel2_hyper_{_TAG}seed{{seed}}.json')
HYPER_LOG = os.path.join(
    OUT_DIR, f'log_sam_novel2_hyper_{_TAG}seed{{seed}}.txt')
BEST_FILE = os.path.join(OUT_DIR, f'sam_novel2_hyper_{_TAG}best.json')

# One seed per device.  When SAM_NOVEL2_DEVICES is unset, (None,) means "use
# the .env CUDA_DEVICE" and the seeds run sequentially, so three processes
# never share one GPU.
DEVICES = tuple(
    d.strip() for d in os.environ.get('SAM_NOVEL2_DEVICES', '').split(',')
    if d.strip()
) or (None,)
# With one device, run the seeds in parallel by default (each seed has its own
# log/results/weight files). Set SAM_NOVEL2_PARALLEL=0 to run them one by one.
PARALLEL = os.environ.get('SAM_NOVEL2_PARALLEL', '1') != '0'

ALL_DOMAINS = tuple(
    dict.fromkeys(domain for combo in DATASET_COMBOS.values() for domain in combo)
)


def _env(seed, results_file, extra=None, device=None):
    env = os.environ.copy()
    env['SEED'] = str(seed)
    env['PYTHONHASHSEED'] = str(seed)
    env.setdefault('PROMPT_METHOD', 'gt')
    env['SAM_NOVEL2_RESULTS_FILE'] = results_file
    env['SAM_NOVEL2_WEIGHT_DIR'] = WEIGHT_DIR
    env['SHUFFLE_BANDS'] = '1' if SHUFFLE_BANDS else '0'
    if device:
        env['CUDA_DEVICE'] = device
    if extra:
        env.update(extra)
    return env


def _spawn(module, seed, results_file, log_file, extra=None, device=None):
    os.makedirs(os.path.dirname(log_file) or '.', exist_ok=True)
    log = open(log_file, 'w', encoding='utf-8')
    proc = subprocess.Popen(
        [sys.executable, '-u', '-m', module],
        env=_env(seed, results_file, extra, device=device),
        stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, log


def _wait(procs, phase):
    failed = []
    for proc, log in procs:
        code = proc.wait()
        log.close()
        if code != 0:
            failed.append((proc.pid, code))
    if failed:
        raise SystemExit(f'{phase} failed: {failed}')


def _load_results(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        data = [data]
    return data


def _parse_result(name):
    """Return ``(source, target, tag)`` from a result row name."""
    match = re.match(r'^(?:shuffleTrue_)?sam_novel2_seed\d+_s_(.+?)_t_(.+)$',
                     name)
    if not match:
        return None
    source, rest = match.group(1), match.group(2)
    for domain in sorted(ALL_DOMAINS, key=len, reverse=True):
        if rest.startswith(domain + '_'):
            return source, domain, rest[len(domain) + 1:]
    return None


def _seed_means(per_seed):
    """Mean / std / min / max of the per-seed OOD Dice means."""
    values = [statistics.mean(v) for v in per_seed.values() if v]
    if not values:
        return None
    return {
        'values': {str(seed): statistics.mean(v)
                   for seed, v in per_seed.items() if v},
        'mean': statistics.mean(values),
        'std': statistics.pstdev(values) if len(values) > 1 else 0.0,
        'min': min(values),
        'max': max(values),
        'num_seeds': len(values),
    }


def select_best(seeds):
    """Pick the best case by mean OOD test Dice, baseline included.

    Only tags from the current case grid (``HYPER_CASES``, or
    ``SHUFFLE_HYPER_CASES`` when ``SHUFFLE_BANDS=1``; same tags either way) are
    considered, and only tags with the full row count can win, so stale tags
    from older grids and partially finished runs are ignored.
    """
    by_tag = {case['tag']: case for case in CASES}
    rows_by_tag = {}
    per_seed_rows = {}
    counts = {}

    for seed in seeds:
        for row in _load_results(HYPER_RESULTS.format(seed=seed)):
            parsed = _parse_result(row.get('name', ''))
            if parsed is None:
                continue
            source, target, tag = parsed
            if source == target or tag not in by_tag:
                continue
            dice = row.get('results', {}).get('dice')
            if dice is None:
                continue
            dice = float(dice)
            rows_by_tag.setdefault(tag, []).append(dice)
            per_seed_rows.setdefault(tag, {}).setdefault(seed, []).append(dice)
            counts[tag] = counts.get(tag, 0) + 1

    if not rows_by_tag:
        raise SystemExit('No OOD Dice values found in the hyperparameter results.')

    reference = max(counts.values())
    means = {}
    incomplete = {}
    for tag, values in rows_by_tag.items():
        tag_seeds = per_seed_rows.get(tag, {})
        complete = (counts[tag] == reference and reference > 0
                    and len(tag_seeds) == len(seeds))
        if complete:
            means[tag] = statistics.mean(values)
        else:
            incomplete[tag] = {
                'num_ood_rows': counts[tag],
                'expected': reference,
                'num_seeds': len(tag_seeds),
                'expected_seeds': len(seeds),
            }

    if not means:
        raise SystemExit(
            f'No complete hyperparameter case found (expected {reference} OOD '
            f'rows per tag from {len(seeds)} seed(s)). Incomplete: {incomplete}')

    order = {case['tag']: i for i, case in enumerate(CASES)}
    best_tag = max(
        means,
        key=lambda tag: (means[tag], -order.get(tag, 10 ** 9)),
    )

    baseline_tag = HYPER_BASELINE_TAG if HYPER_BASELINE_TAG in means else None
    modules_tags = [tag for tag in means if tag != HYPER_BASELINE_TAG]
    best_modules_on = (max(modules_tags, key=lambda tag: means[tag])
                       if modules_tags else None)
    baseline_mean = means.get(baseline_tag) if baseline_tag else None
    best_modules_mean = means.get(best_modules_on) if best_modules_on else None

    config = dict(REFERENCE_BEST)
    config.update(by_tag[best_tag])

    payload = {
        'tag': best_tag,
        'mean_ood_dice': means[best_tag],
        'num_ood_rows': counts[best_tag],
        'expected_ood_rows': reference,
        'baseline_tag': baseline_tag,
        'baseline_mean_ood_dice': baseline_mean,
        'best_modules_on': best_modules_on,
        'best_modules_on_mean_ood_dice': best_modules_mean,
        'baseline_wins': baseline_tag is not None and best_tag == baseline_tag,
        'delta_vs_baseline': (
            means[best_tag] - baseline_mean
            if baseline_mean is not None else None),
        'per_seed': _seed_means(per_seed_rows.get(best_tag, {})),
        'baseline_per_seed': (_seed_means(per_seed_rows.get(baseline_tag, {}))
                              if baseline_tag else None),
        'incomplete_tags': incomplete,
        'config': config,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(BEST_FILE, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')

    print(f'# Best hyperparameters: {best_tag}')
    print(f'# Mean OOD Dice: {means[best_tag]:.4f} '
          f'({counts[best_tag]} OOD rows across {len(seeds)} seeds)')
    if baseline_mean is not None:
        print(f'# Baseline ({baseline_tag}): {baseline_mean:.4f} | '
              f'delta {payload["delta_vs_baseline"]:+.4f}')
        if payload['baseline_wins']:
            print('# NOTE: the SAM+LoRA baseline wins; no modules-on case '
                  'beat it.')
    if incomplete:
        print(f'# Incomplete cases ignored: {sorted(incomplete)}')
    print(f'# Winner written to {BEST_FILE}')
    return payload


def _preflight_devices(devices):
    """Fail fast if a requested physical GPU is masked by CUDA_VISIBLE_DEVICES.

    This mirrors ``utils/env.get_device`` without initialising CUDA in the
    parent process, so the orchestrator does not hold GPU memory for hours.
    """
    from utils.env import _visible_physical_ids, load_env

    load_env()
    visible = _visible_physical_ids()
    if visible is None:
        return

    for device in dict.fromkeys(devices):
        dev = device or os.environ.get('CUDA_DEVICE', 'cuda:2')
        parts = dev.split(':')
        if len(parts) < 2 or not parts[1].strip():
            continue
        try:
            requested = int(parts[1])
        except ValueError:
            continue
        if str(requested) not in visible:
            raise SystemExit(
                f'Device preflight failed: CUDA_DEVICE={dev} requests physical '
                f'GPU {requested}, which is not exposed '
                f'(CUDA_VISIBLE_DEVICES='
                f'{os.environ.get("CUDA_VISIBLE_DEVICES")}; visible physical '
                f'GPUs: [{", ".join(visible)}]).\n'
                f'Fix: set SAM_NOVEL2_DEVICES to visible devices '
                f'(e.g. SAM_NOVEL2_DEVICES=cuda:{visible[0]}), or unset '
                f'CUDA_VISIBLE_DEVICES.')


def _run_hyper(seeds, devices):
    """Run all seeds, one process each, on the configured devices.

    One device + ``SAM_NOVEL2_PARALLEL=1`` (default) starts every seed at once
    on that device; each seed still writes its own log/results/weight files.
    More than one device starts one seed per device in batches.
    """
    if len(devices) > 1:
        width = len(devices)
        print(f'# Devices: {list(devices)} -> up to {width} seeds in parallel')
    elif PARALLEL:
        width = len(seeds)
        print(f'# Device: {devices[0] or "CUDA_DEVICE from .env"} -> '
              f'{len(seeds)} seeds in parallel')
    else:
        width = 1
        print(f'# Device: {devices[0] or "CUDA_DEVICE from .env"} -> '
              f'seeds run sequentially')
    sys.stdout.flush()

    pending = list(enumerate(seeds))
    while pending:
        batch = pending[:width]
        procs = []
        for idx, seed in batch:
            device = devices[idx % len(devices)]
            print(f'#   seed {seed} on '
                  f'{device or "CUDA_DEVICE from .env"}')
            procs.append(_spawn(
                'DG.sam_novel2.main_h', seed,
                HYPER_RESULTS.format(seed=seed),
                HYPER_LOG.format(seed=seed),
                device=device))
        sys.stdout.flush()
        _wait(procs, 'hyperparameter phase')
        pending = pending[width:]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WEIGHT_DIR, exist_ok=True)

    print(f'# SAM-novel2 studies | seeds={SEEDS}')
    print(f'# Hyper grid: {len(CASES)} cases per seed '
          f'(1 baseline + {len(CASES) - 1} modules-on)')
    print(f'# Shuffle bands: {SHUFFLE_BANDS}')
    sys.stdout.flush()

    _preflight_devices(DEVICES)
    _run_hyper(SEEDS, DEVICES)
    select_best(SEEDS)

    print('# All SAM-novel2 studies complete.')
    print(f'# Hyper logs   : {HYPER_LOG.format(seed="<seed>")}')
    print(f'# Hyper results: {HYPER_RESULTS.format(seed="<seed>")}')
    print(f'# Best config  : {BEST_FILE}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
