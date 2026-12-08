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

``SHUFFLE_BANDS=1`` runs the same 26 cases with the band shuffle enabled
(``moe_shuffle_bands=True``) and tags every name with ``shuffleTrue``:

    results_sam_novel2_hyper_shuffleTrue_seed<seed>.json
    shuffleTrue_sam_novel2_seed<seed>_s_<src>_t_<tgt>_hyper_<n>_k<k>

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel2.main_h
    SEED=42 SAM_NOVEL2_EPOCHS=1 SAM_NOVEL2_COMBOS=ovarian \
        SAM_NOVEL2_SOURCES=OTU python3 -u -m DG.sam_novel2.main_h
    SHUFFLE_BANDS=1 SEED=42 python3 -u -m DG.sam_novel2.main_h
"""
import os

from utils.seed import set_seed
from DG.sam_novel2.cases import HYPER_CASES, SHUFFLE_HYPER_CASES
from DG.sam_novel2.study import run_study

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

SHUFFLE_BANDS = os.environ.get('SHUFFLE_BANDS', '0') == '1'
_TAG = 'shuffleTrue_' if SHUFFLE_BANDS else ''
RESULTS_FILE = os.environ.get(
    'SAM_NOVEL2_RESULTS_FILE',
    f'logs_results/results_sam_novel2_hyper_{_TAG}seed{ENV_SEED}.json')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL2_WEIGHT_DIR', os.path.join('weights', 'sam_novel2'))


def main():
    cases = SHUFFLE_HYPER_CASES if SHUFFLE_BANDS else HYPER_CASES
    run_study('hyper', cases, ENV_SEED, RESULTS_FILE, WEIGHT_DIR)


if __name__ == '__main__':
    main()
