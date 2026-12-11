"""SAM-novel2 hyperparameter grid (prefix ``hyper_``).

Grid (26 cases):
    case 1         : hyper_sam_lora (SAM + LoRA baseline, no MBPFMoE/FA)
    num_experts    : 8, 16, 24, 32, 40
    top_k          : 1, 2, 3, 4, 5
    filter_mode    : select (fixed)
    filter_type    : gaussian (fixed)

Every case uses MBPFMoE + FA.  The grid is run on both
dataset combos and all three sources of each combo.  One log/results file is
written per seed; one weight file per seed is overwritten after every case.

Studies (``SAM_NOVEL2_STUDY``):
    ``hyper`` (default)  the 26-case grid above, no amplitude mixing
    ``ablation``         3 cases: ``hyper_sam_lora``,
                         ``hyper_n24_k3_nomix``, ``hyper_n24_k3_mix``

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel2.main_h
    SAM_NOVEL2_STUDY=ablation SEED=42 python3 -u -m DG.sam_novel2.main_h
    SEED=42 SAM_NOVEL2_EPOCHS=1 SAM_NOVEL2_COMBOS=ovarian \
        SAM_NOVEL2_SOURCES=OTU python3 -u -m DG.sam_novel2.main_h
"""
import os

from utils.seed import set_seed
from DG.sam_novel2.cases import ABLATION_CASES, HYPER_CASES
from DG.sam_novel2.study import run_study

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

# 'hyper' (26-case grid) or 'ablation' (3 cases, see cases.py).
STUDY = os.environ.get('SAM_NOVEL2_STUDY', 'hyper')
if STUDY not in ('hyper', 'ablation'):
    raise SystemExit(f"SAM_NOVEL2_STUDY must be 'hyper' or 'ablation', "
                     f'got {STUDY!r}')
RESULTS_FILE = os.environ.get(
    'SAM_NOVEL2_RESULTS_FILE',
    f'logs_results/results_sam_novel2_{STUDY}_seed{ENV_SEED}.json')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL2_WEIGHT_DIR', os.path.join('weights', 'sam_novel2'))


def main():
    cases = ABLATION_CASES if STUDY == 'ablation' else HYPER_CASES
    run_study(STUDY, cases, ENV_SEED, RESULTS_FILE, WEIGHT_DIR)


if __name__ == '__main__':
    main()
