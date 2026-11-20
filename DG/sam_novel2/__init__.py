"""SAM-novel2: SAM ViT-B + LoRA r=8 + upconv x4 + MBPFMoE + FA.

Baseline:
    SAM ViT-B with LoRA rank 8 on q/v, frozen image-encoder base and prompt
    encoder, and the MA-SAM 4-stage progressive mask decoder (256x256 output).

MBPFMoE:
    One multi-band-pass filter mixture-of-experts branch at the beginning.
    Each of N radial rings filters the image FFT.  By default the branch keeps
    log-magnitude and raw phase (3+3 channels), applies per-band patch and
    positional embeddings, and routes the tokens through a noisy top-K MoE
    with learned per-expert ``W_noise``.  ``reverse=False`` by default (no
    inverse FFT); ``reverse=True`` uses the real inverse-filtered image.

FA:
    12 frequency adapters (LayerNorm -> 768/r -> GELU -> 768) with no
    residual.  ``a_0 = FA_0(f_moe)``, ``a_i = FA_i(a_{i-1})``, and the output
    of ViT block i is augmented with ``a_i``.

Loss:
    L_total = L_sup + lmd_load * L_load + lmd_imp * L_imp
    with the Shazeer et al. (2017) CV^2 load/importance losses; defaults
    ``lmd_load = lmd_imp = 0.1``.

Entry points:
    DG/sam_novel2/main.py   -> full ``fa_moe`` model
    DG/sam_novel2/main_a.py -> 4-case ablation
"""
