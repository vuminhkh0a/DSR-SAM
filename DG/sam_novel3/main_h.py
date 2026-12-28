"""SAM-novel3 hyperparameter/ablation case runner for one seed.

Studies:
    ``hyper``    : baseline ``hyper_sam_lora`` + 3 x 3 x 3 grid
                   (N_band, N_expert, capacity factor c) with all novel
                   modules enabled and band amplitude mixing on (single donor
                   per sample).  Tags are
                   ``hyper_nb{N_band}_ne{N_expert}_c{c}``.
    ``ablation`` : 4 dependency-valid cases ``sam_lora``, ``mbpfmoe_only``,
                   ``mbpfmoe_fa``, ``mbpfmoe_fa_twa``; modules-on cases inherit
                   the best hyper MoE config from
                   ``<OUT_DIR>/sam_novel3_hyper_best.json``.

By default the grid runs on all three dataset combos and all sources of each
combo.  One log/results file is written per seed; one shared weight file per
seed is overwritten after every case/source.

Usage (from y_DG/):
    SEED=0 python3 -u -m DG.sam_novel3.main_h
    SAM_NOVEL3_STUDY=ablation SEED=0 python3 -u -m DG.sam_novel3.main_h
    SEED=0 SAM_NOVEL3_EPOCHS=1 SAM_NOVEL3_COMBOS=ovarian \
        SAM_NOVEL3_SOURCES=OTU python3 -u -m DG.sam_novel3.main_h
"""
import os

from utils.seed import set_seed
from DG.sam_novel3.cases import (
    HYPER_CASES, build_ablation_cases, load_hyper_best_config)
from DG.sam_novel3.study import run_study

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

OUT_DIR = os.environ.get('SAM_NOVEL3_OUT_DIR', 'logs_results')
STUDY = os.environ.get('SAM_NOVEL3_STUDY', 'hyper')
if STUDY not in ('hyper', 'ablation'):
    raise SystemExit(f"SAM_NOVEL3_STUDY must be 'hyper' or 'ablation', "
                     f"got {STUDY!r}")
if STUDY == 'hyper':
    CASES = HYPER_CASES
else:
    HYPER_BEST_FILE = os.path.join(OUT_DIR, 'sam_novel3_hyper_best.json')
    CASES = build_ablation_cases(load_hyper_best_config(HYPER_BEST_FILE))

RESULTS_FILE = os.environ.get(
    'SAM_NOVEL3_RESULTS_FILE',
    os.path.join(OUT_DIR, f'results_sam_novel3_{STUDY}_seed{ENV_SEED}.json'))
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL3_WEIGHT_DIR', os.path.join('weights', 'sam_novel3'))


def main():
    run_study(STUDY, CASES, ENV_SEED, RESULTS_FILE, WEIGHT_DIR)


if __name__ == '__main__':
    main()
