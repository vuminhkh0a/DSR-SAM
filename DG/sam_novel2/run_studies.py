"""Run the SAM-novel2 hyperparameter grid first, then the ablation study.

Phase 1 (hyper, prefix ``hyper_``)
    Spawn one process per seed.  Each process runs the 9-case grid on both
    combos and all three sources, writing only its own log/results file and
    overwriting one weight file per seed.

Phase 2 (select best)
    Aggregate OOD test Dice across the 3 seeds and write the winning config
    to ``logs_results/sam_novel2_hyper_best.json``.

Phase 3 (ablation, prefix ``ablation_``)
    Spawn one process per seed.  The modules-on cases use the winning
    hyperparameters; L_imp / L_load are toggled on/off as ablation variables.

Run directly from y_DG/:
    python3 -u -m DG.sam_novel2.run_studies
"""
import json
import os
import re
import subprocess
import sys

from DG.sam_novel2.cases import HYPER_CASES, REFERENCE_BEST
from DG.sam_novel2.data import DATASET_COMBOS

SEEDS = tuple(
    int(s) for s in os.environ.get('SAM_NOVEL2_SEEDS', '42,0,100').split(',')
    if s.strip()
)
OUT_DIR = os.environ.get('SAM_NOVEL2_OUT_DIR', 'logs_results')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL2_WEIGHT_DIR', os.path.join('weights', 'sam_novel2'))
HYPER_RESULTS = os.path.join(
    OUT_DIR, 'results_sam_novel2_hyper_seed{seed}.json')
ABLATION_RESULTS = os.path.join(
    OUT_DIR, 'results_sam_novel2_ablation_seed{seed}.json')
HYPER_LOG = os.path.join(OUT_DIR, 'log_sam_novel2_hyper_seed{seed}.txt')
ABLATION_LOG = os.path.join(OUT_DIR, 'log_sam_novel2_ablation_seed{seed}.txt')
BEST_FILE = os.path.join(OUT_DIR, 'sam_novel2_hyper_best.json')

ALL_DOMAINS = tuple(
    dict.fromkeys(domain for combo in DATASET_COMBOS.values() for domain in combo)
)


def _env(seed, results_file, extra=None):
    env = os.environ.copy()
    env['SEED'] = str(seed)
    env['PYTHONHASHSEED'] = str(seed)
    env.setdefault('PROMPT_METHOD', 'gt')
    env['SAM_NOVEL2_RESULTS_FILE'] = results_file
    env['SAM_NOVEL2_WEIGHT_DIR'] = WEIGHT_DIR
    if extra:
        env.update(extra)
    return env


def _spawn(module, seed, results_file, log_file, extra=None):
    os.makedirs(os.path.dirname(log_file) or '.', exist_ok=True)
    log = open(log_file, 'w', encoding='utf-8')
    proc = subprocess.Popen(
        [sys.executable, '-u', '-m', module],
        env=_env(seed, results_file, extra),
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
    match = re.match(r'^sam_novel2_seed\d+_s_(.+?)_t_(.+)$', name)
    if not match:
        return None
    source, rest = match.group(1), match.group(2)
    for domain in sorted(ALL_DOMAINS, key=len, reverse=True):
        if rest.startswith(domain + '_'):
            return source, domain, rest[len(domain) + 1:]
    return None


def select_best(seeds):
    """Pick the hyperparameter case with the highest mean OOD test Dice."""
    scores = {}
    counts = {}
    for seed in seeds:
        for row in _load_results(HYPER_RESULTS.format(seed=seed)):
            parsed = _parse_result(row.get('name', ''))
            if parsed is None:
                continue
            source, target, tag = parsed
            if source == target:
                continue
            dice = row.get('results', {}).get('dice')
            if dice is None:
                continue
            scores[tag] = scores.get(tag, 0.0) + float(dice)
            counts[tag] = counts.get(tag, 0) + 1

    if not scores:
        raise SystemExit('No OOD Dice values found in the hyperparameter results.')

    means = {tag: scores[tag] / counts[tag] for tag in scores}
    order = {case['tag']: i for i, case in enumerate(HYPER_CASES)}
    best_tag = max(
        means,
        key=lambda tag: (means[tag], -order.get(tag, 10 ** 9)),
    )
    by_tag = {case['tag']: case for case in HYPER_CASES}
    config = dict(REFERENCE_BEST)
    config.update(by_tag[best_tag])

    payload = {
        'tag': best_tag,
        'mean_ood_dice': means[best_tag],
        'num_ood_rows': counts[best_tag],
        'config': config,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(BEST_FILE, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')

    print(f'# Best hyperparameters: {best_tag}')
    print(f'# Mean OOD Dice: {means[best_tag]:.4f} '
          f'({counts[best_tag]} OOD rows across {len(seeds)} seeds)')
    print(f'# Winner written to {BEST_FILE}')
    return payload


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WEIGHT_DIR, exist_ok=True)

    print(f'# SAM-novel2 studies | seeds={SEEDS}')
    print(f'# Hyper grid: {len(HYPER_CASES)} cases per seed')
    print(f'# Ablation  : 5 cases per seed (using the hyperparameter winner)')
    sys.stdout.flush()

    hyper = [
        _spawn('DG.sam_novel2.main_h', seed,
               HYPER_RESULTS.format(seed=seed),
               HYPER_LOG.format(seed=seed))
        for seed in SEEDS
    ]
    _wait(hyper, 'hyperparameter phase')
    select_best(SEEDS)

    ablation = [
        _spawn('DG.sam_novel2.main_a', seed,
               ABLATION_RESULTS.format(seed=seed),
               ABLATION_LOG.format(seed=seed),
               extra={'SAM_NOVEL2_HYPER_CONFIG': BEST_FILE})
        for seed in SEEDS
    ]
    _wait(ablation, 'ablation phase')

    print('# All SAM-novel2 studies complete.')
    print(f'# Hyper logs   : {HYPER_LOG.format(seed="<seed>")}')
    print(f'# Hyper results: {HYPER_RESULTS.format(seed="<seed>")}')
    print(f'# Ablation logs: {ABLATION_LOG.format(seed="<seed>")}')
    print(f'# Ablation res : {ABLATION_RESULTS.format(seed="<seed>")}')
    print(f'# Best config  : {BEST_FILE}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
