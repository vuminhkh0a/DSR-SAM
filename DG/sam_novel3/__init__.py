"""SAM-novel3: SAM ViT-B + LoRA r=8 + upconv x4 + MBPFMoE + FA + two-way attention.

Baseline:
    SAM ViT-B with LoRA rank 8 on q/v, frozen image-encoder base, and the
    MA-SAM 4-stage progressive mask decoder (256x256 output).  The prompt
    encoder is trainable by default (like the mask decoder).

MBPFMoE:
    One multi-band-pass filter mixture-of-experts branch at the beginning.
    Each of N_band radial rings filters the image FFT using:
    FFT -> fftshift -> shifted mask -> ifftshift -> iFFT(real).
    The resulting 3-channel band-pass image is patch-embedded with a per-band
    conv + positional embedding, spatially averaged (GAP) to one 768-d band
    token, and the N_band tokens feed a Shazeer noisy top-K MoE with N_expert
    independent MLP experts (no bias on W_g/W_noise, softplus noise scale with
    no 1e-2, training-only noise, L_imp/L_load balance losses).  A bias-free
    linear mixes the N_band MoE outputs back to the 16x16 spatial token grid.
    Train-only band-wise amplitude mixing uses a partner image.

FA:
    12 frequency adapters (LayerNorm -> 768/r -> GELU -> 768) with no
    residual.  ``a_0 = FA_0(f_moe)``, ``a_i = FA_i(a_{i-1})``; the output of
    ViT block i is augmented with ``a_i`` when two-way attention is off.

Two-way attention (``use_two_way_fusion=True``):
    At each block, after ViT block i and ``FA_i``, both streams (ViT/FA) pass
    through a pre-norm residual two-way cross-attention fusion block:
    LayerNorm on each stream, FA-queries-ViT and ViT-queries-FA cross
    attentions (768-d, 12 heads, downsample 1), residuals, then per-branch
    pre-LN 768 -> 3072 GELU -> 768 FFN with residual.  The FA-queries-ViT
    output feeds the FA branch (then ``FA_{i+1}``); the ViT-queries-FA output
    feeds the next ViT block and finally the neck.  It requires MBPF-MoE
    + FA enabled; with FA off the MBPF-MoE output is added to every block;
    with MBPF-MoE off no novel module exists.

Loss:
    L_sup   = CE + Dice on sigmoid predictions
    L_total = L_sup + L_imp + L_load (MoE balance losses, train only)

Entry points:
    DG/sam_novel3/main.py        -> full ``fa_moe_twa`` model
    DG/sam_novel3/main_h.py      -> hyperparameter grids + 4-case ablation
    DG/sam_novel3/run_studies.py -> study runner -> best selection
"""
