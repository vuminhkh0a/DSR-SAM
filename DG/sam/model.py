"""
SAM + LoRA baseline (ViT-B, LoRA rank 8 by default).

Same adaptation as the SAM-novel2 backbone without FA/MBPFMoE: the image
encoder is frozen except LoRA on the q/v projections of every block; the
prompt encoder is frozen and the mask decoder is fine-tuned. Prompts are
ground-truth boxes from ``box_coords/box_coords.json``.
"""
from DG.sam_novel2.model import build_sam_novel2


def build_sam(checkpoint=None, model_type='vit_b', image_size=256, rank=8):
    """Build SAM ViT-B + LoRA (no FA, no MoE)."""
    return build_sam_novel2(
        checkpoint=checkpoint, image_size=image_size, num_classes=1,
        rank=rank, out_hw=image_size,
        use_fft_branch=False, use_fa=False, use_moe=False)
