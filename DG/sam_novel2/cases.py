"""Case definitions for the SAM-novel2 hyperparameter study.

Hyperparameter grid (prefix ``hyper_``)
---------------------------------------
The first case is the SAM + LoRA baseline (no MBPFMoE/FA).
The remaining cases use MBPFMoE + FA with axes:

    num_experts      : 8, 16, 24 (also the number of band-pass filters)
    top_k            : 1, 2, 3
    filter_mode      : select (fixed)
    filter_type      : gaussian (fixed)

That is 1 + 3 x 3 = 10 cases for ``hyper`` (1 baseline + 9 modules-on).

Multi-partner variant (study ``hyper_mp``)
-----------------------------------------
``HYPER_MIX_CASES`` is the same 3 x 3 (N, k) grid (9 cases, no baseline) with
band amplitude mixing turned on and a different donor image drawn per band
(``moe_mix_amplitude=True``, ``moe_multi_partner_image=True``).  Tags are the
plain ``hyper_n<N>_k<K>`` names, so the two grids compare row by row, while the
two runs write to different results files.  The baseline case is omitted: it
carries no frequency branch, so it is identical to the baseline of the
``hyper`` grid.

Single-partner variant (study ``hyper_1p``)
-------------------------------------------
``HYPER_1P_CASES`` is the same 3 x 3 (N, k) grid (9 cases, no baseline) with
band amplitude mixing and one donor image per sample reused for every band
(``moe_mix_amplitude=True``, ``moe_multi_partner_image=False``).  No baseline.
"""
from itertools import product


EXPERT_COUNTS = (8, 16, 24)
TOP_KS = (1, 2, 3)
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


def build_hyper_cases(mix_amplitude=False, multi_partner_image=False,
                      include_baseline=True):
    """Build one (N, k) grid.

    ``mix_amplitude`` and ``multi_partner_image`` are written into every
    modules-on case.  The baseline case has no branch, so it always keeps
    ``moe_mix_amplitude=False`` regardless of the arguments.
    """
    cases = []
    if include_baseline:
        cases.append({
            'tag': HYPER_BASELINE_TAG,
            'use_fft_branch': False,
            'use_fa': False,
            'use_moe': False,
            'fusion_mode': 'all',
            'moe_mix_amplitude': False,
            'moe_multi_partner_image': False,
        })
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
            # The hyper grid keeps its original meaning (no mixing); the
            # *_mix ablation case turns it on explicitly.
            'moe_mix_amplitude': bool(mix_amplitude),
            'moe_multi_partner_image': bool(multi_partner_image),
        })
    return cases


HYPER_CASES = build_hyper_cases()

# Study ``hyper_mp``: 9 modules-on cases (no baseline) with band amplitude
# mixing and one donor image per band.  Same (N, k) tags as HYPER_CASES.
HYPER_MIX_CASES = build_hyper_cases(mix_amplitude=True,
                                    multi_partner_image=True,
                                    include_baseline=False)

# Study ``hyper_1p``: 9 modules-on cases (no baseline) with band amplitude
# mixing and one donor image per sample shared by all bands.  Same (N, k) tags.
HYPER_1P_CASES = build_hyper_cases(mix_amplitude=True,
                                   multi_partner_image=False,
                                   include_baseline=False)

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
