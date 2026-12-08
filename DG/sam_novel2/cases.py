"""Case definitions for the SAM-novel2 hyperparameter study.

Hyperparameter grid (prefix ``hyper_``)
---------------------------------------
The first case is the SAM + LoRA baseline (no MBPFMoE/FA).
The remaining cases use MBPFMoE + FA with axes:

    num_experts      : 8, 16, 24, 32, 40 (also the number of band-pass filters)
    top_k            : 1, 2, 3, 4, 5
    filter_mode      : select (fixed)
    filter_type      : gaussian (fixed)

The auxiliary MoE losses (``L_imp`` / ``L_load``) are kept in the model and
training code but are disabled in every study case (both weights are 0).

That is 1 + 5 x 5 = 26 cases.

Band-shuffle variant (prefix ``shuffleTrue_``)
---------------------------------------------
``build_hyper_cases(shuffle_bands=True)`` (``SHUFFLE_HYPER_CASES``) is the same
26-case grid with ``moe_shuffle_bands=True``: every training forward permutes,
independently per sample, which band-pass image feeds which expert slot.  The
SAM + LoRA baseline row is kept unchanged (it has no MBPFMoE).
"""
from itertools import product


EXPERT_COUNTS = (8, 16, 24, 32, 40)
TOP_KS = (1, 2, 3, 4, 5)
FILTER_MODE = 'select'
FILTER_TYPE = 'gaussian'
LMD_IMP = 0.0
LMD_LOAD = 0.0
HYPER_BASELINE_TAG = 'hyper_sam_lora'

# Fallback if the hyperparameter winner file is missing.
REFERENCE_BEST = {
    'moe_filter_type': 'gaussian',
    'moe_filter_mode': 'select',
    'moe_num_experts': 24,
    'moe_top_k': 3,
    'lmd_imp': 0.0,
    'lmd_load': 0.0,
}


def hyper_tag(experts, top_k):
    return f'hyper_n{experts}_k{top_k}'


def build_hyper_cases(shuffle_bands: bool = False):
    cases = [{
        'tag': HYPER_BASELINE_TAG,
        'use_fft_branch': False,
        'use_fa': False,
        'use_moe': False,
        'fusion_mode': 'all',
        'lmd_imp': 0.0,
        'lmd_load': 0.0,
        'moe_shuffle_bands': shuffle_bands,
    }]
    for experts, top_k in product(EXPERT_COUNTS, TOP_KS):
        cases.append({
            'tag': hyper_tag(experts, top_k),
            'use_fft_branch': True,
            'use_fa': True,
            'use_moe': True,
            'fusion_mode': 'all',
            'moe_num_experts': experts,
            'moe_top_k': top_k,
            'moe_filter_type': FILTER_TYPE,
            'moe_filter_mode': FILTER_MODE,
            'lmd_imp': LMD_IMP,
            'lmd_load': LMD_LOAD,
            'moe_shuffle_bands': shuffle_bands,
        })
    return cases


HYPER_CASES = build_hyper_cases()
SHUFFLE_HYPER_CASES = build_hyper_cases(True)
