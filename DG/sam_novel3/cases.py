"""Case definitions for the SAM-novel3 studies.

Study ``hyper`` (stage 1)
--------------------------
Includes the SAM+LoRA baseline (all novel modules off) and the modules-on grid
(all novel modules enabled: MBPF-MoE + FA + two-way attention) sweeping:

    N_band         : 8, 16, 24
    N_expert       : 4, 8, 16
    capacity c     : 1, 2, 3  (expert capacity k = T*c/E, T = 8*N_band)
    filter_mode    : select (fixed)
    filter_type    : gaussian (fixed)
    moe_mix_amplitude      : True (train-only, phase kept)
    moe_multi_partner_image : False (one donor per sample, hyper_1p mode)

That is 1 baseline + 3 x 3 x 3 = 28 cases.  Tags are
``hyper_sam_lora`` and ``hyper_nb{N_band}_ne{N_expert}_c{capacity_factor}``.

Study ``ablation`` (stage 2)
----------------------------
4 dependency-valid cases (not a grid):
  1. ``sam_lora``       : SAM + LoRA baseline (MBPF-MoE off, FA off, TWA off)
  2. ``mbpfmoe_only``   : MBPF-MoE on, FA off, TWA off
                          (MBPF-MoE output added to every ViT block)
  3. ``mbpfmoe_fa``     : MBPF-MoE on, FA on, TWA off (novel2 additive fusion)
  4. ``mbpfmoe_fa_twa`` : MBPF-MoE on, FA on, TWA on (full novel3)

All modules-on ablation cases inherit the MoE configuration of the best
``hyper`` case from ``sam_novel3_hyper_best.json`` (so ablation must run after
the hyper study).  If MBPF-MoE is off no other novel module exists; if FA is
off two-way attention is invalid and raises an error at model build.
"""
import json
import os


N_BAND_COUNTS = (8, 16, 24)
N_EXPERT_COUNTS = (4, 8, 16)
CAPACITY_FACTORS = (1, 2, 3)
FILTER_MODE = 'select'
FILTER_TYPE = 'gaussian'
HYPER_BASELINE_TAG = 'hyper_sam_lora'

# Defaults used when assembling the best-config payload and as fallbacks for
# optional keys inherited by the ablation study.
REFERENCE_BEST = {
    'moe_num_bands': 24,
    'moe_num_experts': 4,
    'moe_capacity_factor': 2,
    'moe_filter_type': 'gaussian',
    'moe_filter_mode': 'select',
    'moe_patch_size': 16,
    'moe_patch_out_channels': 768,
    'moe_patch_shared': False,
    'moe_pos_embed_shared': False,
    'moe_expert_mult': 4,
    'moe_mix_amplitude': True,
    'moe_multi_partner_image': False,
    'use_two_way_fusion': True,
}

# Keys copied from the best hyper case into the modules-on ablation cases.
_ABLATION_INHERIT_KEYS = (
    'moe_num_bands', 'moe_num_experts', 'moe_capacity_factor',
    'moe_filter_type', 'moe_filter_mode',
    'moe_patch_size', 'moe_patch_out_channels',
    'moe_patch_shared', 'moe_pos_embed_shared',
    'moe_expert_mult',
    'moe_mix_amplitude', 'moe_multi_partner_image',
)


def hyper_tag(num_bands, num_experts, capacity_factor):
    return f'hyper_nb{num_bands}_ne{num_experts}_c{capacity_factor}'


def build_hyper_cases(include_baseline=True):
    """Baseline (optional) + 3 x 3 x 3 modules-on cases."""
    cases = []
    if include_baseline:
        cases.append({
            'tag': HYPER_BASELINE_TAG,
            'use_fft_branch': False,
            'use_fa': False,
            'use_moe': False,
            'use_two_way_fusion': False,
            'fusion_mode': 'all',
            'moe_mix_amplitude': False,
            'moe_multi_partner_image': False,
        })
    for num_bands in N_BAND_COUNTS:
        for num_experts in N_EXPERT_COUNTS:
            for capacity_factor in CAPACITY_FACTORS:
                cases.append({
                    'tag': hyper_tag(num_bands, num_experts, capacity_factor),
                    'use_fft_branch': True,
                    'use_fa': True,
                    'use_moe': True,
                    'use_two_way_fusion': True,
                    'fusion_mode': 'all',
                    'moe_num_bands': num_bands,
                    'moe_num_experts': num_experts,
                    'moe_capacity_factor': capacity_factor,
                    'moe_filter_type': FILTER_TYPE,
                    'moe_filter_mode': FILTER_MODE,
                    'moe_mix_amplitude': True,
                    'moe_multi_partner_image': False,
                })
    return cases


HYPER_CASES = build_hyper_cases(include_baseline=True)

# ---------------------------------------------------------------------------
# 4-case dependency-valid ablation (stage 2)
# ---------------------------------------------------------------------------
ABLATION_BASELINE_TAG = 'sam_lora'
ABLATION_MBPFMOE_TAG = 'mbpfmoe_only'
ABLATION_MBPFMOE_FA_TAG = 'mbpfmoe_fa'
ABLATION_FULL_TAG = 'mbpfmoe_fa_twa'


def load_hyper_best_config(best_path):
    """Load the winning hyper config from ``sam_novel3_hyper_best.json``."""
    if not os.path.exists(best_path):
        raise SystemExit(
            f'Missing {best_path}. Run the hyper study first so the ablation '
            'study can inherit the best hyper configuration.')
    try:
        with open(best_path, 'r', encoding='utf-8') as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f'Cannot read {best_path}: {exc}') from exc
    cfg = payload.get('config') if isinstance(payload, dict) else None
    if not isinstance(cfg, dict):
        raise SystemExit(f'{best_path} has no "config" object')
    missing = [k for k in ('moe_num_bands', 'moe_num_experts',
                           'moe_capacity_factor')
               if k not in cfg]
    if missing:
        raise SystemExit(
            f'{best_path} config is missing keys {missing}; re-run the '
            'hyper study with the current code.')
    return cfg


def build_ablation_cases(hyper_cfg):
    """Build the 4 ablation cases using the best hyper MoE config."""
    moe = {}
    for key in _ABLATION_INHERIT_KEYS:
        if key in hyper_cfg:
            moe[key] = hyper_cfg[key]
        elif key in REFERENCE_BEST:
            moe[key] = REFERENCE_BEST[key]

    return [
        {
            'tag': ABLATION_BASELINE_TAG,
            'use_fft_branch': False,
            'use_fa': False,
            'use_moe': False,
            'use_two_way_fusion': False,
            'fusion_mode': 'all',
            'moe_mix_amplitude': False,
            'moe_multi_partner_image': False,
        },
        {
            'tag': ABLATION_MBPFMOE_TAG,
            'use_fft_branch': True,
            'use_fa': False,
            'use_moe': True,
            'use_two_way_fusion': False,
            'fusion_mode': 'all',
            **moe,
        },
        {
            'tag': ABLATION_MBPFMOE_FA_TAG,
            'use_fft_branch': True,
            'use_fa': True,
            'use_moe': True,
            'use_two_way_fusion': False,
            'fusion_mode': 'all',
            **moe,
        },
        {
            'tag': ABLATION_FULL_TAG,
            'use_fft_branch': True,
            'use_fa': True,
            'use_moe': True,
            'use_two_way_fusion': True,
            'fusion_mode': 'all',
            **moe,
        },
    ]
