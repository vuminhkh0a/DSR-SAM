"""Helpers for true multi-box SAM prompting.

Each image carries all of its boxes in a padded ``[B, N, 4]`` tensor.  Invalid
padding slots use negative/degenerate boxes and are filtered by shape
(``x2 > x1 and y2 > y1``).  When all samples in a batch have exactly one
valid box the regular batched prompt encoder/mask decoder path is used; when
a batch contains images with multiple boxes, each image's boxes are
concatenated into one sparse prompt sequence so the mask decoder produces one
mask conditioned on all its boxes.
"""
from __future__ import annotations

import torch


def valid_box_mask(boxes: torch.Tensor) -> torch.Tensor:
    """Return a boolean mask of valid boxes in a ``[B, N, 4]`` tensor."""
    return ((boxes[..., 2] > boxes[..., 0])
            & (boxes[..., 3] > boxes[..., 1]))


def normalize_box_tensor(boxes: torch.Tensor, device, dtype) -> torch.Tensor:
    """Ensure boxes is ``[B, N, 4]`` on the requested device/dtype."""
    if not torch.is_tensor(boxes):
        boxes = torch.as_tensor(boxes)
    boxes = boxes.to(device=device, dtype=dtype)
    if boxes.dim() == 2:
        boxes = boxes[:, None, :]
    elif boxes.dim() == 1:
        boxes = boxes[None, None, :]
    return boxes


def multi_box_sam_forward(image_embeddings, image_pe, boxes,
                          prompt_encoder, mask_decoder,
                          multimask_output=False):
    """Forward all boxes of every image in the batch.

    Returns ``(low_res_masks, iou_predictions)`` exactly like the wrapped
    SAM mask decoders.  For an image with N valid boxes, the N boxes are
    concatenated as 2*N sparse corner tokens and decoded in one prompt
    sequence, producing one joint mask conditioned on all boxes.
    """
    boxes = normalize_box_tensor(boxes, image_embeddings.device,
                                 image_embeddings.dtype)
    valid = valid_box_mask(boxes)
    batch_size = image_embeddings.shape[0]

    # Fast path: one valid box per image (all other padded slots invalid).
    counts = valid.sum(dim=1)
    if bool((counts == 1).all()) and bool(valid[:, 0].all()):
        sparse, dense = prompt_encoder(points=None,
                                       boxes=boxes[:, :1, :], masks=None)
        return mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask_output,
        )

    low_res_list = []
    iou_list = []
    for i in range(batch_size):
        box_i = boxes[i][valid[i]]
        if box_i.numel() == 0:
            raise ValueError(f'image {i} has no valid box prompt')
        sparse, dense = prompt_encoder(
            points=None, boxes=box_i.unsqueeze(0), masks=None)
        low_res_i, iou_i = mask_decoder(
            image_embeddings=image_embeddings[i:i + 1],
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask_output,
        )
        low_res_list.append(low_res_i)
        iou_list.append(iou_i)
    return torch.cat(low_res_list, dim=0), torch.cat(iou_list, dim=0)
