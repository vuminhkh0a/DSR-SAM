"""SAM-novel2 hyperparameter grid (prefix ``hyper_``).

Grids:
    ``hyper``    10 cases: ``hyper_sam_lora`` + 3 x 3 (N, k), no mixing
    ``hyper_mp`` 9 cases: same (N, k) tags, band amplitude mixing with one
                 donor image per band (``moe_multi_partner_image=True``),
                 no baseline
    ``hyper_1p`` 9 cases: same (N, k) tags, band amplitude mixing with one
                 donor image per sample shared by all bands
                 (``moe_multi_partner_image=False``), no baseline
    ``ablation`` 3 cases: ``hyper_sam_lora``,
                 ``hyper_n24_k3_nomix``, ``hyper_n24_k3_mix``

    num_experts    : 8, 16, 24 (also the number of band-pass filters)
    top_k          : 1, 2, 3
    filter_mode    : select (fixed)
    filter_type    : gaussian (fixed)

Every modules-on case uses MBPFMoE + FA.  By default the grid runs on all
three dataset combos and all sources of each combo.  One log/results file is
written per seed; one weight file per seed is overwritten after every case.

Usage (from y_DG/):
    SEED=42 python3 -u -m DG.sam_novel2.main_h
    SAM_NOVEL2_STUDY=hyper_mp SEED=42 python3 -u -m DG.sam_novel2.main_h
    SAM_NOVEL2_STUDY=hyper_1p SEED=42 python3 -u -m DG.sam_novel2.main_h
    SAM_NOVEL2_STUDY=ablation SEED=42 python3 -u -m DG.sam_novel2.main_h
    SEED=42 SAM_NOVEL2_EPOCHS=1 SAM_NOVEL2_COMBOS=ovarian \
        SAM_NOVEL2_SOURCES=OTU python3 -u -m DG.sam_novel2.main_h
"""
import os

from utils.seed import set_seed
from DG.sam_novel2.cases import (
    ABLATION_CASES, HYPER_CASES, HYPER_MIX_CASES, HYPER_1P_CASES)
from DG.sam_novel2.study import run_study

ENV_SEED = int(os.environ.get('SEED', 42))
set_seed(ENV_SEED)

# 'hyper' (10-case grid: baseline + 9), 'hyper_mp' (9 cases, mix + per-band
# donor), 'hyper_1p' (9 cases, mix + one donor per sample) or 'ablation'
# (3 cases).
STUDIES = {
    'hyper': HYPER_CASES,
    'hyper_mp': HYPER_MIX_CASES,
    'hyper_1p': HYPER_1P_CASES,
    'ablation': ABLATION_CASES,
}
STUDY = os.environ.get('SAM_NOVEL2_STUDY', 'hyper')
if STUDY not in STUDIES:
    raise SystemExit(f"SAM_NOVEL2_STUDY must be one of {sorted(STUDIES)}, "
                     f"got {STUDY!r}")
RESULTS_FILE = os.environ.get(
    'SAM_NOVEL2_RESULTS_FILE',
    f'logs_results/results_sam_novel2_{STUDY}_seed{ENV_SEED}.json')
WEIGHT_DIR = os.environ.get(
    'SAM_NOVEL2_WEIGHT_DIR', os.path.join('weights', 'sam_novel2'))


def main():
    run_study(STUDY, STUDIES[STUDY], ENV_SEED, RESULTS_FILE, WEIGHT_DIR)


if __name__ == '__main__':
    main()
