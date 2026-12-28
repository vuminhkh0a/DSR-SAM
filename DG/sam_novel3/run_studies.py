"""Run a SAM-novel3 study and pick the best configuration.

Studies (``SAM_NOVEL3_STUDY``):
    ``hyper``    (default) stage 1: baseline ``hyper_sam_lora`` + 3 x 3 x 3
                 modules-on cases over N_band x N_expert x capacity factor c,
                 all novel modules enabled, amplitude mixing on (one donor per
                 sample) -> ``logs_results/results_sam_novel3_hyper_seed<seed>.json``
                 and ``logs_results/sam_novel3_hyper_best.json``.
    ``ablation`` stage 2: 4 dependency-valid cases ``sam_lora`` /
                 ``mbpfmoe_only`` / ``mbpfmoe_fa`` / ``mbpfmoe_fa_twa``; the
                 modules-on cases inherit the best hyper MoE config from
                 ``logs_results/sam_novel3_hyper_best.json``
                 -> ``logs_results/results_sam_novel3_ablation_seed<seed>.json``
                 and ``logs_results/sam_novel3_ablation_best.json``.

Phase 1 (run)
    Spawn one process per seed on the configured device(s).  Each process runs
    its cases on all combos and sources, writing only its own log/results file
    and overwriting one shared weight file per seed across all cases/sources.

Phase 2 (select best)
    Aggregate OOD test Dice across the seeds and write the winning config to
    ``logs_results/sam_novel3_<study>_best.json``.  ``--select-only`` skips
    Phase 1 and only runs Phase 2 on existing results.

Run directly from y_DG/:
    python3 -u -m DG.sam_novel3.run_studies
    SAM_NOVEL3_STUDY=ablation python3 -u -m DG.sam_novel3.run_studies
"""
import glob
import json
import os
import re
import statistics
import subprocess
import sys

from DG.sam_novel3.cases import (
    ABLATION_BASELINE_TAG, HYPER_BASELINE_TAG, HYPER_CASES, REFERENCE_BEST,
    build_ablation_cases, load_hyper_best_config)
from DG.sam_novel3.data import DATASET_COMBOS

SEEDS = tuple(
    int(s) for s in os.environ.get('SAM_NOVEL3_SEEDS', '42,0,100').split(',')
    if s.strip()
)
if len(set(SEEDS)) != len(SEEDS):
    raise SystemExit(
        f'SAM_NOVEL3_SEEDS must be unique, got {SEEDS!r}. Every seed writes '
        f'its own results/log/weight files, so a duplicate would collide.')
OUT_DIR = os.environ.get('SAM_NOVEL3_OUT_DIR', 'logs_results')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL3_WEIGHT_DIR', os.path.join('weights', 'sam_novel3'))
STUDY = os.environ.get('SAM_NOVEL3_STUDY', 'hyper')
if STUDY not in ('hyper', 'ablation'):
    raise SystemExit(
        f"SAM_NOVEL3_STUDY must be 'hyper' or 'ablation', got {STUDY!r}")
if STUDY == 'hyper':
    CASES = HYPER_CASES
else:
    HYPER_BEST_FILE = os.path.join(OUT_DIR, 'sam_novel3_hyper_best.json')
    CASES = build_ablation_cases(load_hyper_best_config(HYPER_BEST_FILE))
BASELINE_TAG = (ABLATION_BASELINE_TAG if STUDY == 'ablation'
                else HYPER_BASELINE_TAG)
HYPER_RESULTS = os.path.join(
    OUT_DIR, f'results_sam_novel3_{STUDY}_seed{{seed}}.json')
HYPER_LOG = os.path.join(
    OUT_DIR, f'log_sam_novel3_{STUDY}_seed{{seed}}.txt')
BEST_FILE = os.path.join(OUT_DIR, f'sam_novel3_{STUDY}_best.json')

# One seed per device.  When SAM_NOVEL3_DEVICES is unset, (None,) means "use
# the .env CUDA_DEVICE" and the seeds run sequentially, so three processes
# never share one GPU.
DEVICES = tuple(
    d.strip() for d in os.environ.get('SAM_NOVEL3_DEVICES', '').split(',')
    if d.strip()
) or (None,)
# With one device, run the seeds in parallel by default (each seed has its own
# log/results/weight files). Set SAM_NOVEL3_PARALLEL=0 to run them one by one.
PARALLEL = os.environ.get('SAM_NOVEL3_PARALLEL', '1') != '0'

ALL_DOMAINS = tuple(
    dict.fromkeys(domain for combo in DATASET_COMBOS.values() for domain in combo)
)


def _env(seed, results_file, extra=None, device=None):
    env = os.environ.copy()
    env['SEED'] = str(seed)
    env['PYTHONHASHSEED'] = str(seed)
    env['SAM_NOVEL3_RESULTS_FILE'] = results_file
    env['SAM_NOVEL3_WEIGHT_DIR'] = WEIGHT_DIR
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


def _load_seed_results(seed):
    """Load the shared per-seed result file."""
    return _load_results(HYPER_RESULTS.format(seed=seed))


def _parse_result(name):
    """Return ``(source, target, tag)`` from a result row name."""
    match = re.match(r'^sam_novel3_seed\d+_s_(.+?)_t_(.+)$', name)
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

    Only tags from the current study's cases (``CASES``) are considered, and
    only tags with the full row count can win, so stale tags from older grids
    and partially finished runs are ignored.
    """
    by_tag = {case['tag']: case for case in CASES}
    rows_by_tag = {}
    per_seed_rows = {}
    counts = {}

    for seed in seeds:
        for row in _load_seed_results(seed):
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

    baseline_tag = BASELINE_TAG if BASELINE_TAG in means else None
    modules_tags = [tag for tag in means if tag != BASELINE_TAG]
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
                f'Fix: set SAM_NOVEL3_DEVICES to visible devices '
                f'(e.g. SAM_NOVEL3_DEVICES=cuda:{visible[0]}), or unset '
                f'CUDA_VISIBLE_DEVICES.')


def _run_hyper(seeds, devices):
    """Run all seeds, one process each, on the configured devices.

    One device + ``SAM_NOVEL3_PARALLEL=1`` (default) starts every seed at once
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
                'DG.sam_novel3.main_h', seed,
                HYPER_RESULTS.format(seed=seed),
                HYPER_LOG.format(seed=seed),
                device=device))
        sys.stdout.flush()
        _wait(procs, 'hyperparameter phase')
        pending = pending[width:]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WEIGHT_DIR, exist_ok=True)
    select_only = '--select-only' in sys.argv[1:]

    print(f'# SAM-novel3 study: {STUDY} | seeds={SEEDS}')
    n_modules = sum(1 for case in CASES if case.get('use_fft_branch'))
    print(f'# Cases: {len(CASES)} per seed '
          f'({len(CASES) - n_modules} baseline + {n_modules} modules-on)')
    print(f'# mix_amplitude: '
          f'{sorted({bool(c.get("moe_mix_amplitude", False)) for c in CASES})}'
          f' | multi_partner_image: '
          f'{sorted({bool(c.get("moe_multi_partner_image", False)) for c in CASES})}'
          f' | two_way: '
          f'{sorted({bool(c.get("use_two_way_fusion", False)) for c in CASES})}')
    sys.stdout.flush()

    if not select_only:
        _preflight_devices(DEVICES)
        _run_hyper(SEEDS, DEVICES)
    select_best(SEEDS)

    print('# All SAM-novel3 studies complete.')
    print(f'# Study        : {STUDY}')
    print(f'# Study logs   : {HYPER_LOG.format(seed="<seed>")}')
    print(f'# Study results: {HYPER_RESULTS.format(seed="<seed>")}')
    print(f'# Best config  : {BEST_FILE}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
