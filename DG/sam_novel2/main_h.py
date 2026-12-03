"""SAM-novel2 hyperparameter grid (prefix ``hyper_``).

Grid (26 cases):
    case 1         : hyper_sam_lora (SAM + LoRA baseline, no MBPFMoE/FA)
    num_experts    : 8, 16, 24, 32, 40
    top_k          : 1, 2, 3, 4, 5
    filter_mode    : select (fixed)
    filter_type    : gaussian (fixed)
    lmd_imp        : 0.0 (fixed, MoE aux loss off)
    lmd_load       : 0.0 (fixed, MoE aux loss off)

Every case uses MBPFMoE + FA.  The grid is run on both
dataset combos and all three sources of each combo.  One log/results file is
written per seed; one weight file per seed is overwritten after every case.

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel2.main_h
    SEED=42 SAM_NOVEL2_EPOCHS=1 SAM_NOVEL2_COMBOS=ovarian \
        SAM_NOVEL2_SOURCES=OTU python3 -u -m DG.sam_novel2.main_h
"""
import os

from utils.seed import set_seed
from DG.sam_novel2.cases import HYPER_CASES
from DG.sam_novel2.study import run_study

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

RESULTS_FILE = os.environ.get(
    'SAM_NOVEL2_RESULTS_FILE',
    f'logs_results/results_sam_novel2_hyper_seed{ENV_SEED}.json')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL2_WEIGHT_DIR', os.path.join('weights', 'sam_novel2'))


def main():
    run_study('hyper', HYPER_CASES, ENV_SEED, RESULTS_FILE, WEIGHT_DIR)


if __name__ == '__main__':
    main()
