"""Case definitions for the SAM-novel2 hyperparameter study.

Hyperparameter grid (prefix ``hyper_``)
---------------------------------------
The first case is the SAM + LoRA baseline (no MBPFMoE/FA).
The remaining cases use MBPFMoE + FA with axes:

    num_experts      : 8, 16, 24, 32, 40 (also the number of band-pass filters)
    top_k            : 1, 2, 3, 4, 5
    filter_mode      : select (fixed)
    filter_type      : gaussian (fixed)

That is 1 + 5 x 5 = 26 cases.
"""
from itertools import product


EXPERT_COUNTS = (8, 16, 24, 32, 40)
TOP_KS = (1, 2, 3, 4, 5)
FILTER_MODE = 'select'
FILTER_TYPE = 'gaussian'
HYPER_BASELINE_TAG = 'hyper_sam_lora'

# Fallback if the hyperparameter winner file is missing.
REFERENCE_BEST = {
    'moe_filter_type': 'gaussian',
    'moe_filter_mode': 'select',
    'moe_num_experts': 24,
    'moe_top_k': 3,
}


def hyper_tag(experts, top_k):
    return f'hyper_n{experts}_k{top_k}'


def build_hyper_cases():
    cases = [{
        'tag': HYPER_BASELINE_TAG,
        'use_fft_branch': False,
        'use_fa': False,
        'use_moe': False,
        'fusion_mode': 'all',
        'moe_mix_amplitude': False,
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
            # The 26-case grid keeps its original meaning (no mixing); the
            # *_mix ablation case turns it on explicitly.
            'moe_mix_amplitude': False,
        })
    return cases


HYPER_CASES = build_hyper_cases()

# ---------------------------------------------------------------------------
# 3-case ablation (both combos, 3 seeds):
#   hyper_sam_lora        : SAM + LoRA baseline (no MBPF-MoE)
#   hyper_n24_k3_nomix    : + MBPF-MoE (N=24, top-k=3), no amplitude mixing
#   hyper_n24_k3_mix      : + MBPF-MoE (N=24, top-k=3), band amplitude mixing
# ---------------------------------------------------------------------------
ABLATION_BASELINE_TAG = HYPER_BASELINE_TAG
ABLATION_NOMIX_TAG = 'hyper_n24_k3_nomix'
ABLATION_MIX_TAG = 'hyper_n24_k3_mix'


def _variant(case, tag=None, mix=None):
    out = dict(case)
    if tag is not None:
        out['tag'] = tag
    if mix is not None:
        out['moe_mix_amplitude'] = mix
    return out


_N24_K3 = next(c for c in HYPER_CASES if c['tag'] == hyper_tag(24, 3))

ABLATION_CASES = [
    _variant(HYPER_CASES[0]),
    _variant(_N24_K3, tag=ABLATION_NOMIX_TAG, mix=False),
    _variant(_N24_K3, tag=ABLATION_MIX_TAG, mix=True),
]
