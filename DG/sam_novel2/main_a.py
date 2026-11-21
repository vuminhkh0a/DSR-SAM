"""SAM-novel2 ablation study (prefix ``ablation_``).

Cases:
    ablation_sam_lora          : SAM + LoRA baseline (no novel modules)
    ablation_moe_fa_limp_lload : MBPFMoE + FA, both aux losses
    ablation_moe_fa_limp_only  : MBPFMoE + FA, importance loss only
    ablation_moe_fa_lload_only : MBPFMoE + FA, load loss only
    ablation_moe_fa_no_aux     : MBPFMoE + FA, no aux losses

The modules-on cases use the hyperparameter winner written by the
hyperparameter phase (``logs_results/sam_novel2_hyper_best.json``).  If that
file is missing, a reference Gaussian/select/N=8/sigma=1.0 config is used.

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel2.main_a
    SEED=42 SAM_NOVEL2_EPOCHS=1 SAM_NOVEL2_COMBOS=ovarian \
        SAM_NOVEL2_SOURCES=OTU python3 -u -m DG.sam_novel2.main_a
"""
import json
import os

from utils.seed import set_seed
from DG.sam_novel2.cases import REFERENCE_BEST, build_ablation_cases
from DG.sam_novel2.study import run_study

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

RESULTS_FILE = os.environ.get(
    'SAM_NOVEL2_RESULTS_FILE',
    f'logs_results/results_sam_novel2_ablation_seed{ENV_SEED}.json')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL2_WEIGHT_DIR', os.path.join('weights', 'sam_novel2'))
BEST_CONFIG_FILE = os.environ.get(
    'SAM_NOVEL2_HYPER_CONFIG', 'logs_results/sam_novel2_hyper_best.json')


def load_best_config(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            payload = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f'[warn] hyperparameter winner not found at {path}; '
              f'using reference defaults: {REFERENCE_BEST}')
        return dict(REFERENCE_BEST)

    config = payload.get('config', payload) if isinstance(payload, dict) else {}
    return dict(REFERENCE_BEST,
                **{k: config[k] for k in REFERENCE_BEST if k in config})


def main():
    best = load_best_config(BEST_CONFIG_FILE)
    print(f'# Ablation hyperparameters: {best}')
    cases = build_ablation_cases(best)
    run_study('ablation', cases, ENV_SEED, RESULTS_FILE, WEIGHT_DIR)


if __name__ == '__main__':
    main()
