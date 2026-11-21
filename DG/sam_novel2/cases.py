"""Case definitions for the SAM-novel2 hyperparameter and ablation studies.

Hyperparameter grid (prefix ``hyper_``)
---------------------------------------
Every case uses MBPFMoE + FA + L_imp + L_load.
The grid axes are:

    filter_mode      : neglect, select (default select)
    num_experts      : 8, 12, 16 (also the number of band-pass filters)
    filter_type      : ideal, butterworth, gaussian (default gaussian)
    lmd_imp          : 0.1 (fixed)
    lmd_load         : 0.1 (fixed)

That is 2 x 3 x 3 = 18 cases.

Ablation study (prefix ``ablation_``)
-------------------------------------
    ablation_sam_lora             : SAM + LoRA baseline (no novel modules)
    ablation_moe_fa_limp_lload    : MBPFMoE + FA, both aux losses
    ablation_moe_fa_limp_only     : MBPFMoE + FA, importance loss only
    ablation_moe_fa_lload_only    : MBPFMoE + FA, load loss only
    ablation_moe_fa_no_aux        : MBPFMoE + FA, no aux losses

The modules-on cases take their filter mode, expert count, filter type and
"on" loss weights from the best hyperparameter case.
"""
from itertools import product


FILTER_MODES = ('neglect', 'select')
EXPERT_COUNTS = (8, 12, 16)
FILTER_TYPES = ('ideal', 'butterworth', 'gaussian')
LMD_IMP = 0.1
LMD_LOAD = 0.1


def hyper_tag(mode, experts, filter_type):
    return f'hyper_{mode}_n{experts}_{filter_type}'


def build_hyper_cases():
    cases = []
    for mode, experts, filter_type in product(
            FILTER_MODES, EXPERT_COUNTS, FILTER_TYPES):
        cases.append({
            'tag': hyper_tag(mode, experts, filter_type),
            'use_fft_branch': True,
            'use_fa': True,
            'use_moe': True,
            'fusion_mode': 'all',
            'moe_num_experts': experts,
            'moe_filter_type': filter_type,
            'moe_filter_mode': mode,
            'lmd_imp': LMD_IMP,
            'lmd_load': LMD_LOAD,
        })
    return cases


HYPER_CASES = build_hyper_cases()

# Fallback if the hyperparameter winner file is missing.
REFERENCE_BEST = {
    'moe_filter_type': 'gaussian',
    'moe_filter_mode': 'select',
    'moe_num_experts': 8,
    'lmd_imp': 0.1,
    'lmd_load': 0.1,
}

ABLATION_CASES = [
    {
        'tag': 'ablation_sam_lora',
        'use_fft_branch': False,
        'use_fa': False,
        'use_moe': False,
        'fusion_mode': 'all',
        'lmd_imp': 0.0,
        'lmd_load': 0.0,
    },
    {
        'tag': 'ablation_moe_fa_limp_lload',
        'use_fft_branch': True,
        'use_fa': True,
        'use_moe': True,
        'fusion_mode': 'all',
        'lmd_imp': 'best',
        'lmd_load': 'best',
    },
    {
        'tag': 'ablation_moe_fa_limp_only',
        'use_fft_branch': True,
        'use_fa': True,
        'use_moe': True,
        'fusion_mode': 'all',
        'lmd_imp': 'best',
        'lmd_load': 0.0,
    },
    {
        'tag': 'ablation_moe_fa_lload_only',
        'use_fft_branch': True,
        'use_fa': True,
        'use_moe': True,
        'fusion_mode': 'all',
        'lmd_imp': 0.0,
        'lmd_load': 'best',
    },
    {
        'tag': 'ablation_moe_fa_no_aux',
        'use_fft_branch': True,
        'use_fa': True,
        'use_moe': True,
        'fusion_mode': 'all',
        'lmd_imp': 0.0,
        'lmd_load': 0.0,
    },
]


def build_ablation_cases(best=None):
    """Merge the hyperparameter winner into the ablation cases."""
    best = dict(REFERENCE_BEST, **(best or {}))
    cases = []
    for case in ABLATION_CASES:
        merged = dict(case)
        if merged['use_fft_branch']:
            merged['moe_filter_type'] = best['moe_filter_type']
            merged['moe_filter_mode'] = best['moe_filter_mode']
            merged['moe_num_experts'] = best['moe_num_experts']
        if merged['lmd_imp'] == 'best':
            merged['lmd_imp'] = best['lmd_imp']
        if merged['lmd_load'] == 'best':
            merged['lmd_load'] = best['lmd_load']
        cases.append(merged)
    return cases
