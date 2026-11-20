"""SAM-novel1: SAM ViT-B + LoRA with a ResNet dual branch and 4 CAMs.

The ViT branch is SAM ViT-B with LoRA rank 16.  The CNN branch is an
ImageNet1k ResNet18 (default) or ResNet50 (stem + layer1..layer4;
avgpool/fc dropped).  After the 1-based SAM blocks 2/5/8/11, a Cross
Attention Module (CAM) pairs the ViT feature with ResNet layer1/2/3/4
respectively:

    RM:   1x1 channel projection + transposed conv / avgpool / identity
    CSFM: ViT -> DW conv -> SE(r=8) -> PW conv; CNN -> CBAM(r=8)
    V_fil = V + Filter_V(V)       (ViT residual)
    C_fil = CBAM(C)               (CNN, no residual)
    CAM:  V_next = V_fil + FFN(CA(V_fil, RM(C_fil)))
          C_next = AttentionGate(C_fil, RM(V_fil))

Training is CE + Dice only (no EMA, KD, CKA or auxiliary loss).  The Last
Fusion Module (LFM) sits before the SAM neck:

    V_fil    = V + Filter_V(V)
    C_fil_re = RM(Filter_C(C))
    output   = FFN(V_fil + C_fil_re)

where V is the SAM block-12 output and C is CAM4's C_next.

The mask decoder uses MA-SAM-style progressive upsampling (``out_hw=256``)
so its output is 256x256 directly; ``Sam.postprocess_masks`` is bypassed.

Tier-1 ablation switches live in ``build_sam_novel1``: ``use_cnn``,
``use_cam``, ``use_lfm``, ``use_gate``, ``cam_use_csfm_v/c`` and
``lfm_use_csfm_v/c``.  ``use_cnn=False`` is the plain SAM+LoRA baseline;
CNN-without-CAM (A1) is intentionally not supported.  The ablation runner is
``DG/sam_novel1/main_a.py``.
"""
