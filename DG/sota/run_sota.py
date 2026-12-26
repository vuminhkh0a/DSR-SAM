"""SOTA runner for y_DG (DG/sota/run_sota.py).

Active configuration: the DSR-SAM2 ablation study (see ``ACTIVE_STUDY``).
The regular METHOD_SPECS benchmark entries below are commented out, so
``python3 -m DG.sota.run_sota`` launches only the study.

DSR-SAM2 ablation:
  * 8 variants: Full, No L_CKA, No gate, No L_CKA + no gate,
    No CKA fusion, No L_CKA + no CKA fusion, No CBA, No CNN.
  * all three sources OTU, OVATUS, USOVA, each tested on its two held-out
    targets (single-source DG). Pass ``--study dsr_sam2_ablation_indomain``
    to train and test on the SAME source instead (in-domain control).
  * seeds 42, 0, 100 by default; every source/variant/seed overwrites ONE
    checkpoint at
    ``weights/dsr_sam2/vit_b_dsr_sam2_ablation_overwrite_best.pth``.
  * box prompts are selected by ``SOTA_PROMPT_METHOD`` / ``SOTA_PROMPT_TAG``:
    ``gt`` -> manual boxes from ``box_coords/box_coords.json`` (tag
    ``manual``, default), ``yolov8`` -> ``box_coords/box_coords_yolov8_<size>.json``
    (tag ``yolov8x``).
  * results appended to ``logs_results/results.json`` as
    ``vit_b_dsr_sam2_ab2_<tag>_sam_s_<source>_t_<target>_best_<prompt>_seed<seed>``.
  * for one process per seed, set ``SOTA_SEEDS``, ``SOTA_LOG_FILE``,
    ``SOTA_RESULTS_FILE``, ``SOTA_WEIGHT_PREFIX`` and ``SOTA_WEIGHT_SUFFIX``
    (see ``run.sh``); each process then writes its own log, results file and
    checkpoint.

Usage (from ``y_DG/`` with khoa-env active):
    python3 -m DG.sota.run_sota                 # run all 3 sources
    python3 -m DG.sota.run_sota --dry-run       # print the 72-run plan only
    DSR_SAM_DATASETS=OTU python3 -m DG.sota.run_sota      # one source only
    SOTA_SEEDS=42 SOTA_WEIGHT_SUFFIX=_seed42 SOTA_LOG_FILE=logs_results/log_seed42.txt \\
        SOTA_RESULTS_FILE=logs_results/results_seed42.json python3 -m DG.sota.run_sota
    python3 -m DG.sota.run_sota --study none    # use METHOD_SPECS instead
    python3 -m DG.sota.run_sota --study none --methods sr_sam --datasets OTU

``run.sh`` launches it detached, with every line streamed to ``logs_results/log.txt``:
    nohup python3 -u -m DG.sota.run_sota > "$LOG_FILE" 2>&1 &

Monitor:  tail -f ~/KhoaVM/y_DG/logs_results/log.txt
Stop:     pkill -f 'DG[.]sota[.]run_sota'
"""

import argparse
import contextlib
import datetime
import glob
import importlib
import inspect
import json
import os
import re
import sys
import time
import traceback

import torch

from utils.seed import get_generator, set_seed, worker_init_fn
from utils.sequential_training import SequentialDomainRunner, cleanup_resources
import utils.metrics as metrics_utils

# ---------------------------------------------------------------------------
# One fresh log per invocation. run.sh also redirects stdout to this file,
# so this header + every subsequent print land in the same file.
#
# Parallel-seed support (all optional, default = old single-process behavior):
#   SOTA_SEEDS          e.g. "42" or "42,0,100"  (default 42,0,100)
#   SOTA_LOG_FILE       log path                (default <root>/logs_results/log.txt)
#   SOTA_RESULTS_FILE   results path            (default logs_results/results.json)
#   SOTA_PROMPT_METHOD  'gt' (manual boxes, default) or 'yolov8'
#   SOTA_PROMPT_YOLO_SIZE  YOLOv8 size if 'yolov8' is selected (default 'x')
#   SOTA_PROMPT_TAG     suffix tag in result names (default 'manual')
#   SOTA_WEIGHT_PREFIX  checkpoint name prefix  (default dsr_sam2_ablation_overwrite)
#   SOTA_WEIGHT_SUFFIX  checkpoint tag suffix   (default none)
#   SOTA_WEIGHT_DIR     checkpoint directory    (default weights/dsr_sam2)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _project_path(value):
    """Resolve a relative path against the project root."""
    return value if os.path.isabs(value) else os.path.join(PROJECT_ROOT, value)


LOG_FILE = _project_path(os.environ.get('SOTA_LOG_FILE', '').strip()
                         or 'logs_results/log.txt')

# Per-process results file (keeps parallel seed runs from racing on one JSON).
metrics_utils.RESULT_FILE = _project_path(
    os.environ.get('SOTA_RESULTS_FILE', '').strip()
    or 'logs_results/results.json')


def _parse_seeds(raw):
    return tuple(int(part) for part in raw.replace(',', ' ').split())


# Fixed benchmark protocol for this runner. SOTA_SEEDS lets run.sh launch
# one process per seed; omit it to keep the original 42 -> 0 -> 100 loop.
# Prompt source is configurable so the same runner can use manual boxes
# (box_coords/box_coords.json) or YOLOv8-predicted boxes without code changes.
SEEDS = _parse_seeds(os.environ['SOTA_SEEDS']) if os.environ.get('SOTA_SEEDS') \
    else (42, 0, 100)
PROMPT_METHOD = (os.environ.get('SOTA_PROMPT_METHOD', 'gt').strip()
                 or 'gt')
PROMPT_YOLO_SIZE = (os.environ.get('SOTA_PROMPT_YOLO_SIZE', 'x').strip()
                    or 'x')
PROMPT_TAG = (os.environ.get('SOTA_PROMPT_TAG', 'manual').strip()
              or 'manual')
PROMPT_FILE = ('box_coords/box_coords.json'
               if PROMPT_METHOD.lower() in ('gt', 'manual')
               else f'box_coords/box_coords_yolov8_{PROMPT_YOLO_SIZE}.json')


def _stdout_is_log_file():
    """True when stdout already points at LOG_FILE (run.sh ``> logs_results/log.txt``)."""
    try:
        out = os.fstat(sys.stdout.fileno())
        log = os.stat(LOG_FILE)
    except (OSError, AttributeError, ValueError):
        return False
    return (out.st_dev, out.st_ino) == (log.st_dev, log.st_ino)


class _Tee:
    """Write to multiple text streams (used for per-method/seed logs)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def _tee_stdout(path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        old_stdout = sys.stdout
        sys.stdout = _Tee(old_stdout, f)
        try:
            yield
        finally:
            sys.stdout = old_stdout


def reset_log(tag='sota'):
    """Truncate/create logs_results/log.txt with a startup header (once per process)."""
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    header = f'=== NEW RUN: {tag} | started {ts} ===\n'
    os.makedirs(os.path.dirname(LOG_FILE) or '.', exist_ok=True)
    if not os.path.exists(LOG_FILE):
        open(LOG_FILE, 'a', encoding='utf-8').close()

    if _stdout_is_log_file():
        sys.stdout.flush()
        try:
            fd = sys.stdout.fileno()
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
        except (OSError, AttributeError, ValueError):
            pass
    else:
        with open(LOG_FILE, 'w', encoding='utf-8') as f:
            f.write(header)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    print(header.strip())
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Method registry, grouped by how the method is prompted / what it is.
# Groups run in this order: zero-shot -> U-Net baselines -> prompt-free SAM
# -> other SAM methods -> sam_novel2. Trainable methods expose CONFIG +
# run_single_source(); inference-only methods expose CONFIG + run_testonly().
# Use ``--study none`` to run this registry.
# ---------------------------------------------------------------------------
METHOD_GROUPS = {
    'zero_shot': ['medsam', 'sammed2d', 'ultrasam'],
    'unet_based': ['unet', 'dualnormalization', 'mi_segnet', 'maxstyle'],
    'sam_lora': ['sam'],
    # Methods that do NOT require a GT box: prompt-free or automatic prompts.
    'prompt_free_sam': ['transsam', 'cosam', 'nora', 'dapsam', 'sammed', 'desam'],
    # Methods that require the GT box prompt.
    'other': ['masam', 'samus', 'sr_sam', 'bussam', 'medsa'],
    'sam_novel2': ['sam_novel2'],
}

# Inference-only (zero-shot) methods: batch 1 to bound GPU memory.
METHOD_OVERRIDES = {
    'medsam': {'batch_size': 1},
    'sammed2d': {'batch_size': 1},
    'ultrasam': {'batch_size': 1},
}

METHOD_SPECS = [
    (name, f'DG.{name}.main', METHOD_OVERRIDES.get(name, {}))
    for group in METHOD_GROUPS.values()
    for name in group
]

LOOKUP = {name: (module, overrides)
          for name, module, overrides in METHOD_SPECS}
ALL_METHODS = [name for name, _, _ in METHOD_SPECS]

SAM_NOVEL2 = 'sam_novel2'

# Methods whose prompt is automatic / internal: run_sota does not inject a GT
# box prompt into these (DeSAM grid points, prompt-free SAM, learned prompt
# generators, SAMMed auto boxes, and the prompt-less CNN baselines).
AUTO_PROMPT_METHODS = {
    'desam', 'transsam', 'cosam', 'nora', 'dapsam', 'sammed',
    'unet', 'dualnormalization', 'mi_segnet', 'maxstyle',
}

# Each combo is an independent leave-one-out benchmark.
DATASET_COMBOS = {
    'ovarian': ('OTU', 'OVATUS', 'USOVA'),
    'breast': ('BUS_UC', 'BUSBRA', 'BUSI_WHU', 'BUSI', 'BrEaST', 'BUS_UCLM'),
    'thyroid': ('TN3K', 'DDTI', 'TNUI'),
}
DEFAULT_COMBOS = ('ovarian', 'breast', 'thyroid')
ALL_DATASETS = [d for domains in DATASET_COMBOS.values() for d in domains]

# Optional external restriction on source domains. The CLI --datasets /
# SOTA_DATASETS path below is the normal way to select sources.
SOURCE_DATASETS = None

# ---------------------------------------------------------------------------
# Active study: DSR-SAM2 ablation (8 variants x 3 seeds x 3 sources).
# This ab2 study re-runs all sources with the new global CKA.
# Set ACTIVE_STUDY = None to use METHOD_SPECS again.
# ---------------------------------------------------------------------------
ACTIVE_STUDY = 'dsr_sam2_ablation'
DSR_SAM2_ABLATION_IN_DOMAIN_STUDY = 'dsr_sam2_ablation_indomain'

DSR_SAM2_ABLATION_SOURCES = ('OTU', 'OVATUS', 'USOVA')
DSR_SAM2_ABLATION_COMPLETED = ()  # all sources re-run with the new CKA
DSR_SAM2_ABLATION_TARGETS_FOR = {
    'OTU': ('OVATUS', 'USOVA'),
    'OVATUS': ('OTU', 'USOVA'),
    'USOVA': ('OTU', 'OVATUS'),
}
# In-domain variant: train on a source, test on the SAME source's test split.
DSR_SAM2_ABLATION_INDOMAIN_TARGETS_FOR = {
    source: (source,) for source in DSR_SAM2_ABLATION_SOURCES
}


def _ablation_targets_for(study):
    """Return the source->targets map for the selected ablation study."""
    if study == DSR_SAM2_ABLATION_IN_DOMAIN_STUDY:
        return DSR_SAM2_ABLATION_INDOMAIN_TARGETS_FOR
    return DSR_SAM2_ABLATION_TARGETS_FOR

DSR_SAM2_ABLATION_OVERWRITE = 'dsr_sam2_ablation_overwrite'
# (tag, cnn_branch, cba_last_n, gate, cka_fusion, lcka) for the ab2 study.
# tools/make_ablation_table.py still describes the legacy ab grid.
DSR_SAM2_ABLATIONS = (
    ('full', True, 8, True, True, True),
    ('no_lcka', True, 8, True, True, False),
    ('no_gate', True, 8, False, True, True),
    ('no_lcka_no_gate', True, 8, False, True, False),
    ('no_cka_channel_fusion', True, 8, True, False, False),
    ('no_lcka_no_cka_channel_fusion', True, 8, False, False, False),
    ('no_cba', True, 0, False, False, False),
    ('no_cnn', False, 0, False, False, False),
)

# Weight directories for trainable methods. Most use weights/<method>; the
# dual-normalization baseline uses weights/dn.
WEIGHT_DIR_OVERRIDES = {
    'dualnormalization': 'weights/dn',
    'sam': 'weights/sam_lora',
}


def _weight_dir(method):
    return WEIGHT_DIR_OVERRIDES.get(method, os.path.join('weights', method))


def _expected_best_path(method, cfg, source):
    """Path of the main per-source best checkpoint for a trainable method."""
    model_type = cfg.get('model_type', '')
    if method == 'unet':
        prefix = f'unet_s_{source}'
    elif method == 'dualnormalization':
        prefix = f'dn_s_{source}'
    elif method == 'mi_segnet':
        prefix = f'mi_segnet_s_{source}'
    elif method == 'maxstyle':
        prefix = f'maxstyle_s_{source}'
    else:
        prefix = f'{model_type}_{method}_s_{source}'
    return os.path.join(_weight_dir(method), f'{prefix}_best.pth')


def _clean_known_extras(method, sources):
    """Remove old _last / _experiment outputs for the selected sources.

    The per-source *_best.pth files are overwritten by the seed loop.  This
    cleanup only removes the known extra outputs, not the best checkpoints.
    """
    weight_dir = _weight_dir(method)
    removed = []
    for source in sources:
        for pattern in (f'*_s_{source}_last.pth',
                        f'*_s_{source}_experiment_epoch_*.pth'):
            for path in glob.glob(os.path.join(weight_dir, pattern)):
                os.remove(path)
                removed.append(path)
    if removed:
        print(f'# {method}: cleaned {len(removed)} old extra weight file(s)')
        for path in removed:
            print(f'#   - {path}')


def _verify_weights(method, cfg, sources, seed_starts):
    """Check one seed checkpoint per seed exists (3 files per method)."""
    weight_dir = _weight_dir(method)
    paths = []
    missing = []
    stale = []
    for seed in SEEDS:
        matches = sorted(glob.glob(os.path.join(weight_dir,
                                                f'*seed{seed}*_best.pth')))
        if not matches:
            missing.append(f'seed{seed}: no *seed{seed}*_best.pth in {weight_dir}')
        else:
            for p in matches:
                if os.path.getmtime(p) < seed_starts[seed]:
                    stale.append(p)
            paths.extend(matches)
    extras = []
    for pattern in ('*_last.pth', '*_experiment_epoch_*.pth'):
        extras.extend(glob.glob(os.path.join(weight_dir, pattern)))

    print(f'# {method}: weight check (3 seed files per method)')
    for path in paths:
        print(f'#   best: {path}')
    if missing:
        print(f'#   MISSING: {missing}')
    if stale:
        print(f'#   NOT WRITTEN IN THIS SEED RUN: {stale}')
    if extras:
        print(f'#   EXTRA last/experiment files: {extras}')
    if missing or stale or extras:
        raise RuntimeError(
            f'{method}: weight check failed (missing={missing}, '
            f'stale={stale}, extras={extras})')
    print(f'#   OK: {len(paths)} best file(s) across seeds {list(SEEDS)}')


def _csv_list(value):
    """Turn 'a,b c' into ['a', 'b', 'c']."""
    return [item.strip() for item in value.replace(',', ' ').split() if item.strip()]


def parse_study_argv(argv=None):
    """Resolve the active study (--study > ACTIVE_STUDY) and --dry-run."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--study', default=ACTIVE_STUDY,
                        choices=('dsr_sam2_ablation',
                                 DSR_SAM2_ABLATION_IN_DOMAIN_STUDY,
                                 'none'))
    parser.add_argument('--dry-run', action='store_true')
    args, _ = parser.parse_known_args(argv)
    return args


def parse_methods_argv(argv=None):
    """Resolve the method list: CLI --methods > SOTA_METHODS env > all."""
    parser = argparse.ArgumentParser(
        description='Run DG methods consecutively (train->test per source).')
    parser.add_argument(
        '--methods', default=None,
        help='Comma/space-separated subset, e.g. --methods unet,maxstyle. '
             'Defaults to every method in METHOD_SPECS.')
    args, _ = parser.parse_known_args(argv)
    if args.methods:
        selected = _csv_list(args.methods)
    elif os.environ.get('SOTA_METHODS'):
        selected = _csv_list(os.environ['SOTA_METHODS'])
    else:
        selected = list(ALL_METHODS)
    unknown = [m for m in selected if m not in LOOKUP]
    if unknown:
        raise SystemExit(f'Unknown method(s): {unknown}. Choose from: {ALL_METHODS}')
    if not selected:
        raise SystemExit('Empty method list: nothing to run.')
    return list(dict.fromkeys(selected))


def parse_datasets_argv(argv=None):
    """Resolve the dataset list: CLI --datasets > SOTA_DATASETS env > all."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--datasets', default=None)
    args, _ = parser.parse_known_args(argv)
    if args.datasets:
        selected = _csv_list(args.datasets)
    elif os.environ.get('SOTA_DATASETS'):
        selected = _csv_list(os.environ['SOTA_DATASETS'])
    else:
        selected = list(ALL_DATASETS)
    unknown = [d for d in selected if d not in ALL_DATASETS]
    if unknown:
        raise SystemExit(f'Unknown dataset(s): {unknown}. Choose from: {ALL_DATASETS}')
    if not selected:
        raise SystemExit('Empty dataset list: nothing to run.')
    return list(dict.fromkeys(selected))


def parse_combos_argv(argv=None):
    """Resolve the combo list: CLI --combos > SOTA_COMBOS env > all."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--combos', default=None)
    args, _ = parser.parse_known_args(argv)
    if args.combos:
        selected = _csv_list(args.combos)
    elif os.environ.get('SOTA_COMBOS'):
        selected = _csv_list(os.environ['SOTA_COMBOS'])
    else:
        selected = list(DEFAULT_COMBOS)
    unknown = [c for c in selected if c not in DATASET_COMBOS]
    if unknown:
        raise SystemExit(f'Unknown combo(s): {unknown}. '
                         f'Choose from: {list(DATASET_COMBOS)}')
    if not selected:
        raise SystemExit('Empty combo list: nothing to run.')
    return list(dict.fromkeys(selected))


def _runs_for(module, combo_domains, sources):
    """Return leave-one-out [(source, [targets...])] for one combo.

    ``combo_domains`` is the full combo (all its domains); ``sources`` selects
    which of them to train. Targets are the other domains of the same combo,
    so a method is never trained/tested across combos.
    """
    selected = set(sources)
    if SOURCE_DATASETS is not None:
        selected &= set(SOURCE_DATASETS)
    return [(src, [t for t in combo_domains if t != src])
            for src in combo_domains if src in selected]


def _run_sam_novel2(module, datasets, combo=None, combo_domains=None):
    """Run the proposed SAM-novel2 model (combo-aware signature)."""
    base_cfg = dict(module.CONFIG)
    # SOTA default for the proposed model (mirrors DG/sam_novel2/main.py).
    base_cfg['moe_num_experts'] = 24
    base_cfg['moe_top_k'] = 3
    base_cfg['prompt_method'] = PROMPT_METHOD
    base_cfg['prompt_yolo_size'] = PROMPT_YOLO_SIZE
    base_cfg['n_epochs'] = int(os.environ.get('SOTA_EPOCHS', 100))
    base_cfg['patience'] = int(os.environ.get('SOTA_PATIENCE', 20))
    base_cfg['save_last_epoch'] = False
    device = torch.device(base_cfg.get('device') or 'cpu')
    # sam_novel2 writes through its own RESULTS_FILE global.
    module.RESULTS_FILE = metrics_utils.RESULT_FILE

    runs = []
    if combo is not None and combo_domains is not None:
        domains = list(combo_domains)
        for source in domains:
            if source not in datasets:
                continue
            targets = [source] + [d for d in domains if d != source]
            runs.append((combo, source, targets))
    else:
        from DG.sam_novel2.data import DATASET_COMBOS, combo_runs
        for combo_name, domains in DATASET_COMBOS.items():
            if not any(d in datasets for d in domains):
                continue
            runs += [(combo_name, source, targets)
                     for source, targets in combo_runs(combo_name)
                     if source in datasets]
    if not runs:
        print(f'# {SAM_NOVEL2}: no (combo, source) runs for datasets={datasets}; skipping.')
        return

    try:
        for seed in SEEDS:
            set_seed(seed)
            cfg = dict(base_cfg)
            cfg['seed'] = seed
            metrics_utils.RESULT_SUFFIX = f'_{PROMPT_TAG}_seed{seed}'
            runner = SequentialDomainRunner(
                device=device,
                generator=get_generator(seed),
                worker_init_fn=worker_init_fn,
            )
            print(f'# {SAM_NOVEL2}: seed={seed} ' +
                  ', '.join(f'{combo}:{src}->{"+".join(t)}'
                            for combo, src, t in runs) +
                  f' (prompt={PROMPT_TAG})')
            sys.stdout.flush()
            for combo, source, targets in runs:
                cleanup_resources(device)
                module.run_single_source(combo, source, targets, cfg, runner)
    finally:
        metrics_utils.RESULT_SUFFIX = ''


def run_method(name, sources, combo_domains, combo=None):
    module_name, overrides = LOOKUP[name]
    module = importlib.import_module(module_name)

    if name == SAM_NOVEL2:
        _run_sam_novel2(module, sources, combo=combo,
                        combo_domains=combo_domains)
        return

    is_trainable = hasattr(module, 'run_single_source')
    is_testonly = hasattr(module, 'run_testonly')
    if not (is_trainable or is_testonly):
        raise RuntimeError(
            f'{name} ({module_name}) exposes neither run_single_source() nor '
            f'run_testonly(); remove it from METHOD_SPECS or run it directly.')

    base_cfg = dict(module.CONFIG)
    base_cfg.update(overrides)
    # Fixed benchmark schedule for every trainable method (including SAMed's
    # separate ResNet stage, which otherwise keeps its own default).
    base_cfg['n_epochs'] = int(os.environ.get('SOTA_EPOCHS', 100))
    base_cfg['patience'] = int(os.environ.get('SOTA_PATIENCE', 20))
    if 'resnet_epochs' in base_cfg:
        base_cfg['resnet_epochs'] = base_cfg['n_epochs']
    # Fixed protocol: manual GT prompt boxes for box-consuming methods.
    if name not in AUTO_PROMPT_METHODS:
        base_cfg['prompt_method'] = PROMPT_METHOD
        base_cfg['prompt_yolo_size'] = PROMPT_YOLO_SIZE
    # One best checkpoint per source; no _last / experiment checkpoints.
    base_cfg['save_last_epoch'] = False
    base_cfg['experiment_process_save_epochs'] = False
    device = torch.device(base_cfg.get('device') or 'cpu')

    if not is_trainable:
        targets = [d for d in combo_domains if d in sources]
        if SOURCE_DATASETS is not None:
            targets = [d for d in targets if d in SOURCE_DATASETS]
        if not targets:
            print(f'# {name}: no test domains for datasets={datasets}; skipping.')
            sys.stdout.flush()
            return
    else:
        runs = _runs_for(module, combo_domains, sources)
        if not runs:
            print(f'# {name}: no (source, targets) runs for datasets={datasets}; skipping.')
            sys.stdout.flush()
            return
        wants_device = 'device' in inspect.signature(
            module.run_single_source).parameters
        sources = list(dict.fromkeys(src for src, _ in runs))
        _clean_known_extras(name, sources)

    try:
        seed_start = {}
        for seed in SEEDS:
            seed_start[seed] = time.time()
            cfg = dict(base_cfg)
            cfg['seed'] = seed
            set_seed(seed)
            metrics_utils.RESULT_SUFFIX = f'_{PROMPT_TAG}_seed{seed}'
            metrics_utils.RESULT_FILE = _project_path(
                os.path.join('logs_results', f'results_seed{seed}.json'))
            runner = SequentialDomainRunner(
                device=device,
                generator=get_generator(seed),
                worker_init_fn=worker_init_fn,
            )

            if not is_trainable:
                print(f'# {name}: seed={seed} test-only -> '
                      f'{", ".join(targets)} (prompt={PROMPT_TAG})')
                sys.stdout.flush()
                cleanup_resources(device)
                module.run_testonly(targets, cfg, runner)
                continue

            print(f'# {name}: seed={seed} {len(runs)} run(s) -> ' +
                  ', '.join(f'{src}->{"+".join(targets)}'
                            for src, targets in runs) +
                  f' (prompt={PROMPT_TAG})')
            sys.stdout.flush()
            for source, targets in runs:
                cleanup_resources(device)
                if wants_device:
                    module.run_single_source(source, targets, cfg, device, runner)
                else:
                    module.run_single_source(source, targets, cfg, runner)

        if is_trainable:
            _verify_weights(name, base_cfg, sources, seed_start)
        else:
            print(f'# {name}: zero-shot; no weight files written.')
    finally:
        metrics_utils.RESULT_SUFFIX = ''


def run_dsr_sam2_ablation_study(dry_run=False, study=None):
    """Run the 8-variant DSR-SAM2 ab2 ablation on all three sources.

    ``study`` selects the source->target protocol:
      * 'dsr_sam2_ablation'          -> leave-one-out (out-of-domain) targets
      * 'dsr_sam2_ablation_indomain' -> train/test on the same source
    """
    study = study or ACTIVE_STUDY
    targets_for = _ablation_targets_for(study)
    module = importlib.import_module('DG.dsr_sam2.main')
    base_cfg = dict(module.CONFIG)
    # One checkpoint per seed process: suffix the overwrite name instead of
    # sharing vit_b_dsr_sam2_ablation_overwrite_best.pth. The prefix can be
    # overridden so prompt-specific runs get distinct checkpoint names.
    weight_prefix = (os.environ.get('SOTA_WEIGHT_PREFIX', '').strip()
                     or DSR_SAM2_ABLATION_OVERWRITE)
    weight_suffix = os.environ.get('SOTA_WEIGHT_SUFFIX', '').strip()
    overwrite_name = f'{weight_prefix}{weight_suffix}'
    overwrite_dir = os.environ.get('SOTA_WEIGHT_DIR', '').strip() \
        or os.path.join('weights', 'dsr_sam2')
    base_cfg.update({
        'prompt_method': PROMPT_METHOD,
        'prompt_yolo_size': PROMPT_YOLO_SIZE,
        'save_last_epoch': False,
        'experiment_process_save_epochs': False,
        'overwrite_name': overwrite_name,
        'overwrite_dir': overwrite_dir,
    })
    if os.environ.get('DSR_SAM_EPOCHS'):
        base_cfg['n_epochs'] = int(os.environ['DSR_SAM_EPOCHS'])
    device = torch.device(base_cfg.get('device') or 'cpu')

    # Default: all three source domains. Override with e.g.
    # DSR_SAM_DATASETS=OTU or DSR_SAM_DATASETS=OTU,OVATUS,USOVA.
    if os.environ.get('DSR_SAM_DATASETS'):
        sources = [s.strip().upper() for s in
                   os.environ['DSR_SAM_DATASETS'].replace(',', ' ').split()
                   if s.strip()]
        unknown = [s for s in sources
                   if s not in targets_for]
        if unknown:
            raise SystemExit(
                f'Unknown source(s) in DSR_SAM_DATASETS: {unknown}; '
                f'choose from {list(targets_for)}')
    else:
        sources = list(DSR_SAM2_ABLATION_SOURCES)
    skipped = [s for s in sources if s in DSR_SAM2_ABLATION_COMPLETED]
    if skipped:
        print(f'# skipped completed source(s): {", ".join(skipped)}')
    sources = [s for s in sources if s not in DSR_SAM2_ABLATION_COMPLETED]
    if not sources:
        raise SystemExit(
            'No source left to run after skipping completed source(s): '
            f'{list(DSR_SAM2_ABLATION_COMPLETED)}')
    runs = [(source, list(targets_for[source]))
            for source in sources]
    n_trainings = len(runs) * len(DSR_SAM2_ABLATIONS) * len(SEEDS)
    sources_desc = '; '.join(
        f'{source}->{"+".join(targets)}' for source, targets in runs)

    weight_path = os.path.join(
        overwrite_dir,
        f'{base_cfg["model_type"]}_{overwrite_name}_best.pth')

    print(f'\n{"#" * 70}')
    print('# DSR-SAM2 ABLATION STUDY')
    mode = ('in-domain (train/test same source)'
            if study == DSR_SAM2_ABLATION_IN_DOMAIN_STUDY
            else 'out-of-domain (leave-one-out)')
    print(f'# mode     : {mode}')
    print(f'# sources  : {sources_desc}')
    print(f'# trainings: {len(runs)} source(s) x {len(DSR_SAM2_ABLATIONS)} '
          f'variants x {len(SEEDS)} seeds = {n_trainings}')
    print(f'# prompt   : {PROMPT_TAG} ({PROMPT_METHOD}, file {PROMPT_FILE})')
    print(f'# config   : rank={base_cfg["rank"]} '
          f'cba_last_n={base_cfg["cba_last_n"]} '
          f'cka_loss_weight={base_cfg["cka_loss_weight"]} '
          f'epochs={base_cfg["n_epochs"]} patience={base_cfg["patience"]}')
    print(f'# weight   : {weight_path} (ONE file per process, overwritten)')
    print(f'# results  : {metrics_utils.RESULT_FILE}, '
          f'vit_b_dsr_sam2_ab2_<tag>_sam_s_<source>_t_<target>_best'
          f'_{PROMPT_TAG}_seed<seed>')
    print(f'# log      : {LOG_FILE}')
    print(f'# {"#" * 68}')
    sys.stdout.flush()

    if dry_run:
        for seed in SEEDS:
            for source, targets in runs:
                for tag, cnn_branch, cba_n, gate, cka_fusion, lcka in DSR_SAM2_ABLATIONS:
                    print(f'#   seed={seed} '
                          f'{source}->{"+".join(targets):12s} {tag:32s} '
                          f'cnn={int(cnn_branch)} n={cba_n} gate={int(gate)} '
                          f'cka={int(cka_fusion)} lcka={int(lcka)}')
        print('# DRY RUN: nothing executed.')
        return

    os.makedirs(overwrite_dir, exist_ok=True)
    # Only remove this process's own stale checkpoint; other seed processes
    # use a different suffix and must not be touched.
    stale_prefix = f'{base_cfg["model_type"]}_{overwrite_name}'
    for name in os.listdir(overwrite_dir):
        if name.startswith(stale_prefix) and name.endswith('.pth'):
            os.remove(os.path.join(overwrite_dir, name))

    failed = []
    try:
        for seed in SEEDS:
            set_seed(seed)
            metrics_utils.RESULT_SUFFIX = f'_{PROMPT_TAG}_seed{seed}'
            for source, targets in runs:
                runner = SequentialDomainRunner(
                    device=device,
                    generator=get_generator(seed),
                    worker_init_fn=worker_init_fn,
                )
                for idx, (tag, cnn_branch, cba_n, gate, cka_fusion,
                          lcka) in enumerate(DSR_SAM2_ABLATIONS, start=1):
                    cfg = dict(base_cfg)
                    cfg.update({
                        'seed': seed,
                        'cnn_branch': cnn_branch,
                        'cba_last_n': cba_n,
                        'use_attention_gate': gate,
                        'use_attention_gate_cba': gate,
                        'cka_fusion': cka_fusion,
                        'compute_cka_loss': lcka,
                        'result_name_tag': f'dsr_sam2_ab2_{tag}',
                    })
                    print(f'\n{"#" * 70}')
                    print(f'# ABLATION {idx}/{len(DSR_SAM2_ABLATIONS)} '
                          f'| seed={seed} | {source}->{"+".join(targets)} '
                          f'| {tag}')
                    print(f'#   cnn_branch={cnn_branch} cba_last_n={cba_n} '
                          f'gate={gate} cka_fusion={cka_fusion} lcka={lcka}')
                    print(f'# {"#" * 68}')
                    sys.stdout.flush()
                    cleanup_resources(device)
                    try:
                        module.run_single_source(source, targets, cfg, runner)
                    except Exception as exc:
                        failed.append(
                            (source, tag, seed, f'{type(exc).__name__}: {exc}'))
                        print(f'\n# ABLATION {source} {tag} seed {seed} '
                              f'FAILED: {type(exc).__name__}: {exc}')
                        traceback.print_exc()
                        sys.stdout.flush()
                cleanup_resources(device)
    finally:
        metrics_utils.RESULT_SUFFIX = ''

    print(f'\n{"#" * 70}')
    if failed:
        print(f'# DSR-SAM2 ablation finished with {len(failed)} failed run(s):')
        for source, tag, seed, err in failed:
            print(f'#   - {source} {tag} seed {seed}: {err}')
    else:
        print('# DSR-SAM2 ablation complete. All runs finished.')
    print(f'# weight: {weight_path}')
    print(f'{"#" * 70}')
    sys.stdout.flush()


def _result_method_name(name):
    body = re.sub(r'^(?:gpu\d+|cpu)_', '', name)
    match = re.match(r'^(.+?)_(?:s|t)_', body)
    token = None
    if match:
        prefix = re.sub(r'^vit_[a-z]_', '', match.group(1))
        token = {'dn': 'dualnormalization'}.get(prefix, prefix)
    if token in ALL_METHODS:
        return token
    for method in sorted(ALL_METHODS, key=len, reverse=True):
        if re.search(rf'(?:^|_){re.escape(method)}(?:_|$)', name):
            return method
    return token or None


def _result_domains(name):
    """Return (source, target) domain tokens parsed from a result row name."""
    domain_alt = '|'.join(
        re.escape(d) for d in sorted(ALL_DATASETS, key=len, reverse=True))
    match = re.search(
        rf'(?:^|_)s_({domain_alt})_t_({domain_alt})(?:_|$)', name)
    if match:
        return match.group(1), match.group(2)
    match = re.search(rf'(?:^|_)t_({domain_alt})(?:_|$)', name)
    if match:
        return None, match.group(1)
    return None, None


def _write_results_file(file_path, entries):
    with open(file_path, 'w', encoding='utf-8') as f:
        if not entries:
            f.write('[]\n')
            return
        f.write('[\n')
        for i, entry in enumerate(entries):
            comma = ',' if i < len(entries) - 1 else ''
            f.write('  {"name": ' + json.dumps(entry['name']) + ',\n')
            f.write('   "results": ' + json.dumps(entry['results']) + '}' + comma + '\n')
        f.write(']\n')


def _sort_results_file(file_path):
    """Restore canonical benchmark row order in a per-seed results JSON.

    Existing rows keep their relative benchmark position; rows appended by a
    rerun are inserted back into their method/combo block. Combo order and any
    unknown-method relative order are taken from the file itself before
    sorting, so an existing results file is never reorganized unexpectedly.
    """
    if not file_path or not os.path.exists(file_path):
        return
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            entries = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, list) or not entries:
        return

    parsed = []
    combo_order = []
    method_order = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        name = str(entry.get('name', ''))
        method = _result_method_name(name)
        source, target = _result_domains(name)
        combo = None
        for combo_name, domains in DATASET_COMBOS.items():
            if source in domains or target in domains:
                combo = combo_name
                break
        if combo and combo not in combo_order:
            combo_order.append(combo)
        if method and method not in method_order:
            method_order.append(method)
        parsed.append((idx, entry, method, source, target, combo))

    # Canonical method order is the benchmark registry order; keep any
    # unexpected old method ordering from the file after the known methods.
    known_methods = [m for m in ALL_METHODS if m in method_order]
    extra_methods = [m for m in method_order if m not in ALL_METHODS]
    method_rank = {m: i for i, m in enumerate(known_methods + extra_methods)}
    for combo in DATASET_COMBOS:
        if combo not in combo_order:
            combo_order.append(combo)
    combo_rank = {c: i for i, c in enumerate(combo_order)}

    def _sort_key(item):
        idx, entry, method, source, target, combo = item
        domains = DATASET_COMBOS.get(combo, ())
        domain_rank = {d: i for i, d in enumerate(domains)}
        m_rank = method_rank.get(method, len(method_rank))
        c_rank = combo_rank.get(combo, len(combo_rank))
        source_rank = domain_rank.get(
            source if source is not None else target, len(domain_rank))
        target_rank = domain_rank.get(target, len(domain_rank))
        return (c_rank, m_rank, source_rank, target_rank, idx)

    ordered = [item[1] for item in sorted(parsed, key=_sort_key)]
    if ordered != entries:
        _write_results_file(file_path, ordered)


def main(argv=None):
    study_args = parse_study_argv(argv)
    if study_args.study and study_args.study != 'none':
        metrics_utils.RESULT_SUFFIX = ''
        if not study_args.dry_run:
            reset_log(study_args.study)
        run_dsr_sam2_ablation_study(dry_run=study_args.dry_run,
                                    study=study_args.study)
        return

    methods = parse_methods_argv(argv)
    datasets = parse_datasets_argv(argv)
    combos = parse_combos_argv(argv)
    metrics_utils.RESULT_SUFFIX = ''
    reset_log('sota')
    print(f'\n{"#" * 70}')
    print(f'# SOTA run: {len(methods)} method(s) consecutively')
    print(f'# groups  : ' + ' > '.join(
        f'{group} ({len(names)})' for group, names in METHOD_GROUPS.items()))
    print(f'# methods : {methods}')
    print(f'# combos  : {combos}')
    print(f'# sources : {datasets} (train each source, test the held-out targets)')
    print(f'# seeds   : {list(SEEDS)}')
    print(f'# epochs  : {os.environ.get("SOTA_EPOCHS", 100)} | '
          f'patience: {os.environ.get("SOTA_PATIENCE", 20)}')
    print(f'# prompt  : {PROMPT_TAG} ({PROMPT_METHOD}, file {PROMPT_FILE})')
    print(f'# prompt file: {PROMPT_FILE}')
    print(f'# no GT prompt injected for: {sorted(AUTO_PROMPT_METHODS)}')
    print(f'# results : {metrics_utils.RESULT_FILE} with suffix _{PROMPT_TAG}_seed<seed>')
    print(f'# weights : one <prefix>_best.pth per source; seeds 42->0->100 overwrite')
    print(f'#           final weight files are seed {SEEDS[-1]}; zero-shot: none')
    print(f'# log     : {LOG_FILE}')
    print(f'# {"#" * 68}')
    sys.stdout.flush()

    failed = []
    for combo in combos:
        combo_domains = list(DATASET_COMBOS[combo])
        sources = [d for d in combo_domains if d in datasets]
        if not sources:
            print(f'\n# COMBO {combo}: no selected sources in {combo_domains}; skipping.')
            continue
        print(f'\n{"#" * 70}')
        print(f'# COMBO {combo}: sources={sources} '
              f'targets=leave-one-out over {combo_domains}')
        print(f'{"#" * 70}')
        sys.stdout.flush()
        for i, name in enumerate(methods, 1):
            print(f'\n{"#" * 70}')
            print(f'# [{combo}] METHOD {i}/{len(methods)}: {name} [{LOOKUP[name][0]}]')
            print(f'{"#" * 70}')
            sys.stdout.flush()
            try:
                run_method(name, sources, combo_domains, combo=combo)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                failed.append((f'{combo}:{name}', f'{type(exc).__name__}: {exc}'))
                print(f'\n# METHOD {name} FAILED: {type(exc).__name__}: {exc}')
                traceback.print_exc()
                print(f'# Skipping {name}; continuing with the next method.')
                sys.stdout.flush()
                try:
                    cleanup_resources(
                        torch.device('cuda') if torch.cuda.is_available() else None)
                except Exception:
                    pass
                try:
                    _sort_results_file(metrics_utils.RESULT_FILE)
                except Exception as sort_exc:
                    print(f'# WARNING: could not reorder results file: {sort_exc}')
                continue
            try:
                _sort_results_file(metrics_utils.RESULT_FILE)
            except Exception as sort_exc:
                print(f'# WARNING: could not reorder results file: {sort_exc}')
            print(f'\n# METHOD {name} DONE')
            sys.stdout.flush()

    print(f'\n{"#" * 70}')
    if failed:
        print(f'# SOTA run finished with {len(failed)} failed method(s):')
        for name, err in failed:
            print(f'#   - {name}: {err}')
    else:
        print('# SOTA run complete. All methods finished.')
    print(f'{"#" * 70}')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
