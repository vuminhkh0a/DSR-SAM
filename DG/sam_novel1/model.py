"""
SAM-novel1: SAM ViT-B + LoRA with a ResNet dual branch.

Architecture (256x256 input -> ViT 16x16 tokens):
  * ViT branch: SAM ViT-B with LoRA (rank 16 by default) on the q/v
    projections.
  * CNN branch: ImageNet1k ResNet18 (default) or ResNet50 stem +
    layer1..layer4 (avgpool/fc dropped).
  * Four fusion points, after the 1-based SAM blocks 2/5/8/11:
        SAM block 2  <-> ResNet layer1
        SAM block 5  <-> ResNet layer2
        SAM block 8  <-> ResNet layer3
        SAM block 11 <-> ResNet layer4
    (0-based indices 1/4/7/10.)
  * At each fusion point a Cross Attention Module (CAM) updates both
    branches; the updated ViT state continues through the next ViT block and
    the updated CNN state continues through the next ResNet stage.
  * Last Fusion Module (LFM) before the SAM neck:
        V_fil    = V + Filter_V(V)
        C_fil_re = RM(Filter_C(C))
        output   = FFN(V_fil + C_fil_re)
    where V is the SAM block-12 output and C is CAM4's C_next.
  * No EMA, no KD, no CKA/AUX loss: segmentation loss only.
  * Tier-1 ablation switches: use_cnn, use_cam, use_lfm, use_gate,
    cam_use_csfm_v/c, lfm_use_csfm_v/c.  use_cnn=False is the plain
    SAM+LoRA baseline; CNN-without-CAM (A1) is not supported.

Modules inside CAM:
  * RM  (Reshape Module): 1x1 channel projection + transposed conv / avgpool
    / identity to match the other branch's spatial grid.
  * CSFM (Channel-Spatial Filter Module): ViT filter = DW conv -> SE(r=8) ->
    PW conv; CNN filter = CBAM(r=8). Applied once in each branch's native
    space, then RM.  V_fil = V + Filter_V(V) (ViT residual), while
    C_fil = CBAM(C) (CNN, no residual, as in the original CBAM).
  * Cross-attention: V_fil as query, RM(C_fil) as key/value, 12 heads.
  * FFN: 768 -> 3072 -> 768, GELU.
  * AttentionGate: C_next = C_fil * sigmoid(psi(ReLU(W_x(C_fil) +
    W_g(RM(V_fil))))).
"""
import math
from functools import partial
from typing import Any, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # torchvision is only needed for the ImageNet CNN branch
    from torchvision.models import (
        ResNet18_Weights,
        ResNet50_Weights,
        resnet18,
        resnet50,
    )
except ImportError:  # pragma: no cover - torchvision is present in khoa-env
    ResNet18_Weights = None
    ResNet50_Weights = None
    resnet18 = None
    resnet50 = None

from utils.seed import deterministic_warn_only


# ============================================================
# Common building blocks (repo segment_anything/modeling/common.py)
# ============================================================

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int,
                 act: Type[nn.Module] = nn.GELU) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))


# ============================================================
# Image encoder (repo segment_anything/modeling/image_encoder.py,
# with a plain LoRA adapter on the q/v projections)
# ============================================================

def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows: torch.Tensor, window_size: int,
                       pad_hw: Tuple[int, int], hw: Tuple[int, int]) -> torch.Tensor:
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist, mode="linear",
        )
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos
    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(attn: torch.Tensor, q: torch.Tensor,
                           rel_pos_h: torch.Tensor, rel_pos_w: torch.Tensor,
                           q_size: Tuple[int, int], k_size: Tuple[int, int]) -> torch.Tensor:
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)
    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    attn = (attn.view(B, q_h, q_w, k_h, k_w) + rel_h[:, :, :, :, None]
            + rel_w[:, :, :, None, :]).view(B, q_h * q_w, k_h * k_w)
    return attn


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True,
                 use_rel_pos: bool = False, rel_pos_zero_init: bool = True,
                 input_size: Optional[Tuple[int, int]] = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            assert input_size is not None, "Input size must be provided if using relative positional encoding."
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
        attn = attn.softmax(dim=-1)
        x = (attn @ v).view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        x = self.proj(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, kernel_size: Tuple[int, int] = (16, 16),
                 stride: Tuple[int, int] = (16, 16), padding: Tuple[int, int] = (0, 0),
                 in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size,
                              stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1)
        return x


class Block(nn.Module):
    """ViT block with window/global attention (repo image_encoder.py)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, norm_layer: Type[nn.Module] = nn.LayerNorm,
                 act_layer: Type[nn.Module] = nn.GELU, use_rel_pos: bool = False,
                 rel_pos_zero_init: bool = True, window_size: int = 0,
                 input_size: Optional[Tuple[int, int]] = None) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              use_rel_pos=use_rel_pos, rel_pos_zero_init=rel_pos_zero_init,
                              input_size=input_size if window_size == 0 else (window_size, window_size))
        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(embedding_dim=dim, mlp_dim=int(dim * mlp_ratio), act=act_layer)
        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


# ============================================================
# ResNet CNN branch (ImageNet1k; avgpool and fc dropped)
# ============================================================

RESNET_STAGE_CHANNELS = {
    # stem: 256 -> 64; layer1..layer4 -> 64/32/16/8
    'resnet18': (64, 128, 256, 512),
    'resnet50': (256, 512, 1024, 2048),
}


class ResNetBranch(nn.Module):
    """ResNet stem + layer1..layer4, keeping the stage feature maps.

    For a 256x256 input the stage grids are 64x64, 32x32, 16x16 and 8x8.
    The stage channels depend on ``arch`` (ResNet18: 64/128/256/512;
    ResNet50: 256/512/1024/2048).  ``get_stage(i, x)`` runs one stage so the
    encoder can interleave the CNN and ViT branches.
    """

    def __init__(self, arch: str = 'resnet18', pretrained: bool = True) -> None:
        super().__init__()
        if arch not in RESNET_STAGE_CHANNELS:
            raise ValueError(f'Unsupported CNN backbone {arch!r}; '
                             f'choose from {sorted(RESNET_STAGE_CHANNELS)}')
        if arch == 'resnet18':
            if resnet18 is None:
                raise ImportError('torchvision is required for the ResNet18 '
                                  'CNN branch')
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = resnet18(weights=weights)
        else:
            if resnet50 is None:
                raise ImportError('torchvision is required for the ResNet50 '
                                  'CNN branch')
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = resnet50(weights=weights)
        self.arch = arch
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1,
                                  backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.stage_channels = RESNET_STAGE_CHANNELS[arch]

    def get_stage(self, stage: int, x: torch.Tensor) -> torch.Tensor:
        return getattr(self, f'layer{stage + 1}')(x)

    def forward(self, x: torch.Tensor):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        x = self.stem(x)
        outputs = []
        for stage in range(4):
            x = self.get_stage(stage, x)
            outputs.append(x)
        return outputs


# ============================================================
# Reshape Module (RM), Channel-Spatial Filter Module (CSFM)
# and Cross Attention Module (CAM)
# ============================================================

def _resnet_stage_sizes(image_size: int) -> Tuple[int, int, int, int]:
    """ResNet stage grids for a square input (256 -> 64/32/16/8)."""
    base = image_size // 4  # stem: stride-2 conv + stride-2 maxpool
    return base, base // 2, base // 4, base // 8


class ReshapeModule(nn.Module):
    """RM: channel projection followed by spatial resize.

    V_re: (B, D, N/P, N/P) -> (B, C, H, W)
    C_re: (B, C, H, W)      -> (B, D, N/P, N/P)
    Upsampling uses one transposed convolution with kernel=stride=scale;
    downsampling uses average pooling; equal sizes use identity.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 in_size: int, out_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        if out_size > in_size:
            scale = out_size // in_size
            if scale * in_size != out_size:
                raise ValueError(f'Cannot upsample {in_size} -> {out_size}')
            self.resize = nn.ConvTranspose2d(out_channels, out_channels,
                                             kernel_size=scale, stride=scale,
                                             bias=False)
        elif out_size < in_size:
            scale = in_size // out_size
            if scale * out_size != in_size:
                raise ValueError(f'Cannot downsample {in_size} -> {out_size}')
            self.resize = nn.AvgPool2d(kernel_size=scale, stride=scale)
        else:
            self.resize = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resize(self.proj(x))


class SEBlock(nn.Module):
    """Squeeze-and-excitation with reduction ratio 8."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.adaptive_avg_pool2d(x, 1)
        s = self.sigmoid(self.fc2(self.act(self.fc1(s))))
        return x * s


class ViTFilter(nn.Module):
    """CSFM ViT filter: DW conv (s=1, p=0) -> SE(r=8) -> PW conv."""

    def __init__(self, channels: int, reduction: int = 8,
                 kernel_size: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=kernel_size,
                            stride=1, padding=kernel_size // 2,
                            groups=channels, bias=False)
        self.se = SEBlock(channels, reduction=reduction)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.se(self.dw(x)))


class ChannelAttention(nn.Module):
    """CBAM channel attention (shared MLP, reduction ratio 8)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        # Global max via max_pool2d: its CUDA backward is deterministic,
        # unlike adaptive_max_pool2d_backward under strict determinism.
        mx = self.mlp(F.max_pool2d(x, kernel_size=(x.size(2), x.size(3))))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    """CBAM spatial attention (7x7 conv over channel avg+max)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.amax(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """CBAM: channel attention followed by spatial attention."""

    def __init__(self, channels: int, reduction: int = 8,
                 spatial_kernel: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction=reduction)
        self.spatial = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class CSFM(nn.Module):
    """Channel-Spatial Filter Module (filter only).

    CAM adds the residual only on the ViT side: ``V_fil = V + Filter_V(V)``.
    The CNN side is the pure CBAM output: ``C_fil = CBAM(C)``.
    """

    def __init__(self, channels: int, mode: str = 'vit',
                 reduction: int = 8, kernel_size: int = 1,
                 spatial_kernel: int = 7) -> None:
        super().__init__()
        if mode == 'vit':
            self.filter = ViTFilter(channels, reduction=reduction,
                                    kernel_size=kernel_size)
        elif mode == 'cnn':
            self.filter = CBAM(channels, reduction=reduction,
                               spatial_kernel=spatial_kernel)
        else:
            raise ValueError(f"CSFM mode must be 'vit' or 'cnn', got {mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.filter(x)


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al. 2018).

    ``x`` is the skip signal and ``g`` the gating signal:
        x' = x * sigmoid(psi(ReLU(W_x(x) + W_g(g))))
    """

    def __init__(self, channels: int,
                 inter_channels: Optional[int] = None) -> None:
        super().__init__()
        inter = channels if inter_channels is None else int(inter_channels)
        self.W_x = nn.Conv2d(channels, inter, kernel_size=1, bias=True)
        self.W_g = nn.Conv2d(channels, inter, kernel_size=1, bias=True)
        self.psi = nn.Conv2d(inter, 1, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        q = self.psi(self.relu(self.W_x(x) + self.W_g(g)))
        return x * self.sigmoid(q)


class CrossAttention(nn.Module):
    """Multi-head scaled dot-product cross-attention (no dropout)."""

    def __init__(self, dim: int, num_heads: int = 12) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim={dim} is not divisible by num_heads={num_heads}')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, n, d = q.shape
        m = kv.shape[1]
        q = self.q_proj(q).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).reshape(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).reshape(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.out_proj(out)


class CAM(nn.Module):
    """Cross Attention Module between one ViT block and one CNN stage.

    Inputs:
        v: (B, Hv, Wv, D) ViT feature
        c: (B, C, Hc, Wc) CNN feature

    Returns:
        v_next: (B, Hv, Wv, D)
        c_next: (B, C, Hc, Wc)
    """

    def __init__(self, vit_dim: int, cnn_dim: int,
                 vit_size: int, cnn_size: int,
                 ca_heads: int = 12, ffn_ratio: float = 4.0,
                 se_reduction: int = 8, cbam_reduction: int = 8,
                 cbam_spatial_kernel: int = 7,
                 gate_inter_channels: Optional[int] = None,
                 use_csfm_v: bool = True,
                 use_csfm_c: bool = True,
                 use_gate: bool = True) -> None:
        super().__init__()
        self.use_csfm_v = bool(use_csfm_v)
        self.use_csfm_c = bool(use_csfm_c)
        self.use_gate = bool(use_gate)
        self.csfm_v = (CSFM(vit_dim, mode='vit', reduction=se_reduction)
                       if self.use_csfm_v else None)
        self.csfm_c = (CSFM(cnn_dim, mode='cnn', reduction=cbam_reduction,
                            spatial_kernel=cbam_spatial_kernel)
                       if self.use_csfm_c else None)
        self.rm_v = ReshapeModule(vit_dim, cnn_dim, vit_size, cnn_size)
        self.rm_c = ReshapeModule(cnn_dim, vit_dim, cnn_size, vit_size)
        self.cross_attn = CrossAttention(vit_dim, num_heads=ca_heads)
        self.ffn = MLPBlock(vit_dim, int(vit_dim * ffn_ratio), nn.GELU)
        self.gate = (AttentionGate(cnn_dim, inter_channels=gate_inter_channels)
                     if self.use_gate else None)

    def forward(self, v: torch.Tensor, c: torch.Tensor):
        # V_fil = V + Filter_V(V); C_fil = CBAM(C) with no residual.
        v2d = v.permute(0, 3, 1, 2).contiguous()
        v_fil = v2d + self.csfm_v(v2d) if self.csfm_v is not None else v2d
        c_fil = self.csfm_c(c) if self.csfm_c is not None else c

        # RM after filtering: V_fil_re in CNN space, C_fil_re in ViT space.
        v_fil_re = self.rm_v(v_fil)                  # (B, C, Hc, Wc)
        c_fil_re = self.rm_c(c_fil)                  # (B, D, Hv, Wv)

        b, d, hv, wv = c_fil_re.shape
        q = v_fil.flatten(2).transpose(1, 2)         # (B, Hv*Wv, D)
        kv = c_fil_re.flatten(2).transpose(1, 2)     # (B, Hv*Wv, D)
        v_next = q + self.ffn(self.cross_attn(q, kv))
        v_next = (v_next.transpose(1, 2).reshape(b, d, hv, wv)
                  .permute(0, 2, 3, 1).contiguous())

        c_next = (self.gate(c_fil, v_fil_re)
                  if self.gate is not None else c_fil)
        return v_next, c_next


class LFM(nn.Module):
    """Last Fusion Module (LFM).

    Inputs:
        v: (B, Hv, Wv, D) output of SAM block 12
        c: (B, C, Hc, Wc) output of CNN block 4 after CAM4

    Procedure:
        V_fil     = V + Filter_V(V)          # CSFM ViT filter, residual
        C_fil_re  = RM(Filter_C(C))          # CSFM CNN filter, no residual
        output     = FFN(V_fil + C_fil_re)   # 768 -> 3072 -> 768, GELU

    The output replaces V before the SAM neck.
    """

    def __init__(self, vit_dim: int, cnn_dim: int,
                 vit_size: int, cnn_size: int,
                 ffn_ratio: float = 4.0,
                 se_reduction: int = 8, cbam_reduction: int = 8,
                 cbam_spatial_kernel: int = 7,
                 use_csfm_v: bool = True,
                 use_csfm_c: bool = True) -> None:
        super().__init__()
        self.use_csfm_v = bool(use_csfm_v)
        self.use_csfm_c = bool(use_csfm_c)
        self.csfm_v = (CSFM(vit_dim, mode='vit', reduction=se_reduction)
                       if self.use_csfm_v else None)
        self.csfm_c = (CSFM(cnn_dim, mode='cnn', reduction=cbam_reduction,
                            spatial_kernel=cbam_spatial_kernel)
                       if self.use_csfm_c else None)
        self.rm_c = ReshapeModule(cnn_dim, vit_dim, cnn_size, vit_size)
        self.ffn = MLPBlock(vit_dim, int(vit_dim * ffn_ratio), nn.GELU)

    def forward(self, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        v2d = v.permute(0, 3, 1, 2).contiguous()
        v_fil = v2d + self.csfm_v(v2d) if self.csfm_v is not None else v2d
        c_fil = self.csfm_c(c) if self.csfm_c is not None else c
        c_fil_re = self.rm_c(c_fil)                  # (B, D, Hv, Wv)
        fused = v_fil + c_fil_re
        b, d, hv, wv = fused.shape
        out = self.ffn(fused.flatten(2).transpose(1, 2))
        return (out.transpose(1, 2).reshape(b, d, hv, wv)
                .permute(0, 2, 3, 1).contiguous())


class ImageEncoderViT(nn.Module):
    def __init__(self, img_size: int = 1024, patch_size: int = 16, in_chans: int = 3,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12,
                 mlp_ratio: float = 4.0, out_chans: int = 256, qkv_bias: bool = True,
                 norm_layer: Type[nn.Module] = nn.LayerNorm, act_layer: Type[nn.Module] = nn.GELU,
                 use_abs_pos: bool = True, use_rel_pos: bool = False,
                 rel_pos_zero_init: bool = True, window_size: int = 0,
                 global_attn_indexes: Tuple[int, ...] = (),
                 cnn_pretrained: bool = True,
                 cnn_backbone: str = 'resnet18',
                 fusion_blocks: Tuple[int, ...] = (1, 4, 7, 10),
                 ca_heads: int = 12, ffn_ratio: float = 4.0,
                 se_reduction: int = 8, cbam_reduction: int = 8,
                 cbam_spatial_kernel: int = 7,
                 attention_gate_channels: Optional[int] = None,
                 use_cnn: bool = True,
                 use_cam: bool = True,
                 use_lfm: bool = True,
                 use_gate: bool = True,
                 cam_use_csfm_v: bool = True,
                 cam_use_csfm_c: bool = True,
                 lfm_use_csfm_v: bool = True,
                 lfm_use_csfm_c: bool = True) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.vit_size = img_size // patch_size

        # Tier-1 ablation switches. A0 is the only CNN-less path; the
        # CNN-branch-without-CAM variant (A1) is intentionally removed.
        use_cnn = bool(use_cnn)
        use_cam = bool(use_cam)
        use_lfm = bool(use_lfm)
        use_gate = bool(use_gate)
        if use_cnn and not use_cam:
            raise ValueError('use_cnn=True requires use_cam=True '
                             '(A1 is not part of the Tier-1 study)')
        if use_lfm and not use_cam:
            raise ValueError('use_lfm=True requires use_cam=True')
        if not use_cnn:
            use_cam = False
        if not use_cam:
            use_lfm = False
            use_gate = False
            cam_use_csfm_v = cam_use_csfm_c = False
            lfm_use_csfm_v = lfm_use_csfm_c = False
        if not use_lfm:
            lfm_use_csfm_v = lfm_use_csfm_c = False
        self.use_cnn = use_cnn
        self.use_cam = use_cam
        self.use_lfm = use_lfm
        self.use_gate = use_gate
        self.cnn_backbone = cnn_backbone

        if cnn_backbone not in RESNET_STAGE_CHANNELS:
            raise ValueError(f'Unsupported CNN backbone {cnn_backbone!r}; '
                             f'choose from {sorted(RESNET_STAGE_CHANNELS)}')
        cnn_channels = RESNET_STAGE_CHANNELS[cnn_backbone]

        # Fusion points are 1-based SAM block numbers in the paper/config;
        # store them as 0-based indices (paper 2/5/8/11 -> 1/4/7/10).
        blocks = tuple(sorted(int(i) for i in fusion_blocks))
        if len(set(blocks)) != len(blocks):
            raise ValueError(f'fusion_blocks contains duplicates: {fusion_blocks!r}')
        if len(blocks) > len(cnn_channels):
            raise ValueError(f'At most {len(cnn_channels)} fusion points '
                             f'are supported, got {blocks!r}')
        for i in blocks:
            if i < 0 or i >= depth:
                raise ValueError(f'fusion block index {i} outside [0, {depth - 1}]')
        if not use_cam:
            blocks = ()
        self.fusion_blocks = blocks
        self.cnn_encoder = (ResNetBranch(cnn_backbone, pretrained=cnn_pretrained)
                            if use_cnn else None)
        self.fusion_stages = nn.ModuleList()
        self.lfm = None
        if use_cam:
            cnn_sizes = _resnet_stage_sizes(img_size)
            for stage in range(len(blocks)):
                self.fusion_stages.append(CAM(
                    vit_dim=embed_dim,
                    cnn_dim=cnn_channels[stage],
                    vit_size=self.vit_size,
                    cnn_size=cnn_sizes[stage],
                    ca_heads=ca_heads, ffn_ratio=ffn_ratio,
                    se_reduction=se_reduction, cbam_reduction=cbam_reduction,
                    cbam_spatial_kernel=cbam_spatial_kernel,
                    gate_inter_channels=attention_gate_channels,
                    use_csfm_v=cam_use_csfm_v,
                    use_csfm_c=cam_use_csfm_c,
                    use_gate=use_gate,
                ))
            if use_lfm:
                last = len(blocks) - 1
                self.lfm = LFM(
                    vit_dim=embed_dim,
                    cnn_dim=cnn_channels[last],
                    vit_size=self.vit_size,
                    cnn_size=cnn_sizes[last],
                    ffn_ratio=ffn_ratio,
                    se_reduction=se_reduction,
                    cbam_reduction=cbam_reduction,
                    cbam_spatial_kernel=cbam_spatial_kernel,
                    use_csfm_v=lfm_use_csfm_v,
                    use_csfm_c=lfm_use_csfm_c,
                )

        self.patch_embed = PatchEmbed(kernel_size=(patch_size, patch_size),
                                      stride=(patch_size, patch_size),
                                      in_chans=in_chans, embed_dim=embed_dim)
        self.pos_embed = None
        if use_abs_pos:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.vit_size, self.vit_size, embed_dim)
            )
        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                          qkv_bias=qkv_bias, norm_layer=norm_layer, act_layer=act_layer,
                          use_rel_pos=use_rel_pos, rel_pos_zero_init=rel_pos_zero_init,
                          window_size=window_size if i not in global_attn_indexes else 0,
                          input_size=(self.vit_size, self.vit_size))
            self.blocks.append(block)
        self.neck = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False),
            LayerNorm2d(out_chans),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_chans),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # The CNN branch consumes the raw image; the ViT branch consumes patches.
        if self.cnn_encoder is not None:
            c = self.cnn_encoder.stem(image)

        x = self.patch_embed(image)
        if self.pos_embed is not None:
            x = x + self.pos_embed

        if self.cnn_encoder is None:
            for blk in self.blocks:
                x = blk(x)
        else:
            fusion = set(self.fusion_blocks)
            stage = 0
            for i, blk in enumerate(self.blocks):
                x = blk(x)
                if i in fusion:
                    # Run the paired CNN stage, then update both branches.
                    c = self.cnn_encoder.get_stage(stage, c)
                    x, c = self.fusion_stages[stage](x, c)
                    stage += 1
            # LFM: V is the final ViT output and C is CAM4's C_next.
            if self.lfm is not None:
                x = self.lfm(x, c)

        x = self.neck(x.permute(0, 3, 1, 2))
        return x


# ============================================================
# Prompt encoder (repo segment_anything/modeling/prompt_encoder.py)
# ============================================================

class PositionEmbeddingRandom(nn.Module):
    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer("positional_encoding_gaussian_matrix",
                             scale * torch.randn((2, num_pos_feats)))

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * math.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        h, w = size
        device = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        # Determinism exception: `cumsum` has no deterministic CUDA kernel per
        # PyTorch, but here it runs over a constant all-ones grid (a sequential
        # prefix sum), so the result is exact/stable. Scoped warn-only keeps
        # strict mode for every other op.
        with deterministic_warn_only():
            y_embed = grid.cumsum(dim=0) - 0.5
            x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w
        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.permute(2, 0, 1)

    def forward_with_coords(self, coords_input: torch.Tensor,
                            image_size: Tuple[int, int]) -> torch.Tensor:
        coords = coords_input.clone()
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]
        return self._pe_encoding(coords.to(torch.float))


class PromptEncoder(nn.Module):
    def __init__(self, embed_dim: int, image_embedding_size: Tuple[int, int],
                 input_image_size: Tuple[int, int], mask_in_chans: int,
                 activation: Type[nn.Module] = nn.GELU) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)
        self.num_point_embeddings: int = 4
        point_embeddings = [nn.Embedding(1, embed_dim) for _ in range(self.num_point_embeddings)]
        self.point_embeddings = nn.ModuleList(point_embeddings)
        self.not_a_point_embed = nn.Embedding(1, embed_dim)
        self.mask_input_size = (4 * image_embedding_size[0], 4 * image_embedding_size[1])
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4),
            activation(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans),
            activation(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, embed_dim)

    def get_dense_pe(self) -> torch.Tensor:
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def _embed_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        boxes = boxes + 0.5
        coords = boxes.reshape(-1, 2, 2)
        corner_embedding = self.pe_layer.forward_with_coords(coords, self.input_image_size)
        corner_embedding[:, 0, :] += self.point_embeddings[2].weight
        corner_embedding[:, 1, :] += self.point_embeddings[3].weight
        return corner_embedding

    def forward(self, points, boxes, masks) -> Tuple[torch.Tensor, torch.Tensor]:
        bs = boxes.shape[0]
        sparse_embeddings = torch.empty((bs, 0, self.embed_dim), device=self.point_embeddings[0].weight.device)
        if boxes is not None:
            box_embeddings = self._embed_boxes(boxes)
            sparse_embeddings = torch.cat([sparse_embeddings, box_embeddings], dim=1)
        if masks is not None:
            dense_embeddings = self.mask_downscaling(masks)
        else:
            dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                bs, -1, self.image_embedding_size[0], self.image_embedding_size[1])
        return sparse_embeddings, dense_embeddings


# ============================================================
# Two-way transformer (repo segment_anything/modeling/transformer.py)
# ============================================================

class TwoWayAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, downsample_rate: int = 1) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        assert self.internal_dim % num_heads == 0
        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

    def _separate_heads(self, x: torch.Tensor, num_heads: int) -> torch.Tensor:
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)

    def _recombine_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.transpose(1, 2)
        return x.reshape(b, n_tokens, n_heads * c_per_head)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)
        _, _, _, c_per_head = q.shape
        attn = q @ k.permute(0, 1, 3, 2)
        attn = attn / math.sqrt(c_per_head)
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v
        out = self._recombine_heads(out)
        return self.out_proj(out)


class TwoWayAttentionBlock(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, mlp_dim: int = 2048,
                 activation: Type[nn.Module] = nn.ReLU, attention_downsample_rate: int = 2,
                 skip_first_layer_pe: bool = False) -> None:
        super().__init__()
        self.self_attn = TwoWayAttention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.cross_attn_token_to_image = TwoWayAttention(embedding_dim, num_heads,
                                                         downsample_rate=attention_downsample_rate)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = MLPBlock(embedding_dim, mlp_dim, activation)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = TwoWayAttention(embedding_dim, num_heads,
                                                         downsample_rate=attention_downsample_rate)
        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                query_pe: torch.Tensor, key_pe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries)
            queries = queries + attn_out
        queries = self.norm1(queries)

        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys


class TwoWayTransformer(nn.Module):
    def __init__(self, depth: int, embedding_dim: int, num_heads: int,
                 mlp_dim: int, activation: Type[nn.Module] = nn.ReLU,
                 attention_downsample_rate: int = 2) -> None:
        super().__init__()
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layers = nn.ModuleList()
        for i in range(depth):
            self.layers.append(TwoWayAttentionBlock(
                embedding_dim=embedding_dim, num_heads=num_heads, mlp_dim=mlp_dim,
                activation=activation, attention_downsample_rate=attention_downsample_rate,
                skip_first_layer_pe=(i == 0)))
        self.final_attn_token_to_image = TwoWayAttention(embedding_dim, num_heads,
                                                         downsample_rate=attention_downsample_rate)
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(self, image_embedding: torch.Tensor, image_pe: torch.Tensor,
                point_embedding: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)
        queries = point_embedding
        keys = image_embedding
        for layer in self.layers:
            queries, keys = layer(queries=queries, keys=keys,
                                  query_pe=point_embedding, key_pe=image_pe)
        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)
        return queries, keys


# ============================================================
# Mask decoder (repo segment_anything/modeling/mask_decoder.py,
# num_mask_tokens = num_classes, 2-stage upsampling)
# ============================================================

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class MaskDecoder(nn.Module):
    def __init__(self, *, transformer_dim: int, transformer: nn.Module,
                 num_multimask_outputs: int = 3,
                 activation: Type[nn.Module] = nn.GELU,
                 iou_head_depth: int = 3, iou_head_hidden_dim: int = 256,
                 in_hw: int = 16, out_hw: int = 256) -> None:
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer
        self.num_multimask_outputs = num_multimask_outputs
        self.iou_token = nn.Embedding(1, transformer_dim)
        self.num_mask_tokens = num_multimask_outputs
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)

        # Progressive upsampling (MA-SAM, Sec. 3.4): enough stride-2
        # transposed convolutions to map the ViT grid (in_hw) to out_hw.
        # For 256x256 input (16x16 grid) and out_hw=256 this is four stages
        # 256 -> 64 -> 32 -> 16 -> 8, giving a 256x256 mask directly.
        if out_hw < in_hw:
            raise ValueError(f'out_hw={out_hw} must be >= in_hw={in_hw}')
        ratio = out_hw // in_hw
        if ratio * in_hw != out_hw or (ratio & (ratio - 1)) != 0:
            raise ValueError(f'out_hw/in_hw must be a power of two, got '
                             f'{in_hw} -> {out_hw}')
        self.in_hw = in_hw
        self.out_hw = out_hw
        self.upsample_stages = ratio.bit_length() - 1

        if self.upsample_stages == 0:
            self.output_upscaling = nn.Identity()
            final_channels = transformer_dim
        else:
            channels = [transformer_dim // (2 ** (i + 2))
                        for i in range(self.upsample_stages)]
            layers = []
            c_in = transformer_dim
            for i, c_out in enumerate(channels):
                layers.append(nn.ConvTranspose2d(c_in, c_out,
                                                 kernel_size=2, stride=2))
                if i < self.upsample_stages - 1:
                    layers.append(LayerNorm2d(c_out))
                    layers.append(activation())
                else:
                    # MA-SAM: the last stage has the activation only.
                    layers.append(activation())
                c_in = c_out
            self.output_upscaling = nn.Sequential(*layers)
            final_channels = channels[-1]

        self.output_hypernetworks_mlps = nn.ModuleList([
            MLP(transformer_dim, transformer_dim, final_channels, 3)
            for i in range(self.num_mask_tokens)])
        self.iou_prediction_head = MLP(transformer_dim, iou_head_hidden_dim,
                                       self.num_mask_tokens, iou_head_depth)

    def forward(self, image_embeddings: torch.Tensor, image_pe: torch.Tensor,
                sparse_prompt_embeddings: torch.Tensor, dense_prompt_embeddings: torch.Tensor,
                multimask_output: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        masks, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings, image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings)
        return masks, iou_pred

    def predict_masks(self, image_embeddings: torch.Tensor, image_pe: torch.Tensor,
                      sparse_prompt_embeddings: torch.Tensor,
                      dense_prompt_embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)
        # One box prompt per image, so the batch can be processed at once
        # (repeat_interleave(1) instead of tokens.shape[0], which is only
        # valid for a batch of one).
        src = torch.repeat_interleave(image_embeddings, 1, dim=0)
        src = src + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape
        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1:(1 + self.num_mask_tokens), :]
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)
        hyper_in_list = [self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
                         for i in range(self.num_mask_tokens)]
        hyper_in = torch.stack(hyper_in_list, dim=1)
        b, c, h, w = upscaled_embedding.shape
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
        iou_pred = self.iou_prediction_head(iou_token_out)
        return masks, iou_pred


# ============================================================
# LoRA module (q/v projections)
# ============================================================

class _LoRA_qkv(nn.Module):
    """qkv projection with LoRA increments on the q and v subspaces."""

    def __init__(self, qkv: nn.Module, linear_a_q: nn.Module,
                 linear_b_q: nn.Module, linear_a_v: nn.Module,
                 linear_b_v: nn.Module) -> None:
        super().__init__()
        self.qkv = qkv
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.dim = qkv.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        qkv[:, :, :, :self.dim] += self.linear_b_q(self.linear_a_q(x))
        qkv[:, :, :, -self.dim:] += self.linear_b_v(self.linear_a_v(x))
        return qkv


class LoRA_Sam(nn.Module):
    """SAM + LoRA (rank r) with the trainable ResNet/CAM dual branch.

    The pre-trained SAM image encoder and prompt encoder stay frozen.  LoRA
    matrices, the mask decoder, the ResNet branch and all RM/CSFM/CAM
    modules (``cnn_encoder.*`` and ``fusion_stages.*``) are trained.
    """

    def __init__(self, sam_model, r: int, lora_layer=None) -> None:
        super().__init__()
        assert r > 0
        if lora_layer:
            self.lora_layer = lora_layer
        else:
            self.lora_layer = list(range(len(sam_model.image_encoder.blocks)))

        for param in sam_model.prompt_encoder.parameters():
            param.requires_grad = False
        for param in sam_model.image_encoder.parameters():
            param.requires_grad = False
        # The new dual-branch modules are trained jointly with LoRA.
        for name, param in sam_model.image_encoder.named_parameters():
            if name.startswith(('cnn_encoder.', 'fusion_stages.', 'lfm.')):
                param.requires_grad = True

        for t_layer_i, blk in enumerate(sam_model.image_encoder.blocks):
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features

            w_a_linear_q = nn.Linear(self.dim, r, bias=False)
            w_b_linear_q = nn.Linear(r, self.dim, bias=False)
            w_a_linear_v = nn.Linear(self.dim, r, bias=False)
            w_b_linear_v = nn.Linear(r, self.dim, bias=False)
            self.reset_A_parameters(w_a_linear_q)
            self.reset_B_parameters(w_b_linear_q)
            self.reset_A_parameters(w_a_linear_v)
            self.reset_B_parameters(w_b_linear_v)

            blk.attn.qkv = _LoRA_qkv(
                w_qkv_linear,
                w_a_linear_q, w_b_linear_q, w_a_linear_v, w_b_linear_v,
            )
        self.sam = sam_model

    @staticmethod
    def reset_A_parameters(w_A) -> None:
        # Same LoRA initialisation as DSR-SAM2.
        nn.init.orthogonal_(w_A.weight)

    @staticmethod
    def reset_B_parameters(w_B) -> None:
        nn.init.zeros_(w_B.weight)

    def forward(self, batched_input, multimask_output, image_size,
                bbox_input=None):
        return self.sam(batched_input, multimask_output, image_size,
                        bbox_input=bbox_input)


# ============================================================
# SAM model (repo segment_anything/modeling/sam.py, forward_train
# extended with bounding-box prompts from the benchmark convention)
# ============================================================

class Sam(nn.Module):
    mask_threshold: float = 0.0
    image_format: str = "RGB"

    def __init__(self, image_encoder, prompt_encoder, mask_decoder,
                 pixel_mean=[0.0, 0.0, 0.0], pixel_std=[1.0, 1.0, 1.0]) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.prompt_encoder = prompt_encoder
        self.mask_decoder = mask_decoder
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

    @property
    def device(self) -> Any:
        return self.pixel_mean.device

    def forward(self, batched_input, multimask_output, image_size,
                bbox_input=None):
        return self.forward_train(batched_input, multimask_output, image_size,
                                  bbox_input=bbox_input)

    def forward_train(self, batched_input, multimask_output, image_size,
                      bbox_input=None):
        input_images = self.preprocess(batched_input)
        image_embeddings = self.image_encoder(input_images)
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None, boxes=bbox_input, masks=None)
        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output)
        # The progressive upscaler already returns out_hw x out_hw masks
        # (256x256 here), so postprocess_masks is intentionally bypassed.
        masks = low_res_masks
        outputs = {
            'masks': masks,
            'iou_predictions': iou_predictions,
            'low_res_logits': low_res_masks,
        }
        return outputs

    def postprocess_masks(self, masks, input_size, original_size) -> torch.Tensor:
        masks = F.interpolate(masks, (self.image_encoder.img_size, self.image_encoder.img_size),
                              mode="bilinear", align_corners=False)
        masks = masks[..., :input_size[0], :input_size[1]]
        masks = F.interpolate(masks, original_size, mode="bilinear", align_corners=False)
        return masks

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.image_encoder.img_size - h
        padw = self.image_encoder.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x


# ============================================================
# Model builder with SAM checkpoint loading (repo build_sam.py load_from)
# ============================================================

VIT_CONFIGS = {
    'vit_b': dict(
        encoder_embed_dim=768, encoder_depth=12, encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
    ),
    'vit_h': dict(
        encoder_embed_dim=1280, encoder_depth=32, encoder_num_heads=16,
        encoder_global_attn_indexes=[7, 15, 23, 31],
    ),
}


def _load_from(sam, state_dict, image_size, vit_patch_size, encoder_global_attn_indexes):
    ega = encoder_global_attn_indexes
    sam_dict = sam.state_dict()
    except_keys = ['mask_tokens', 'output_hypernetworks_mlps', 'iou_prediction_head']
    new_state_dict = {k: v for k, v in state_dict.items()
                      if k in sam_dict.keys()
                      and except_keys[0] not in k
                      and except_keys[1] not in k
                      and except_keys[2] not in k}
    pos_embed = new_state_dict['image_encoder.pos_embed']
    token_size = int(image_size // vit_patch_size)
    if pos_embed.shape[1] != token_size:
        pos_embed = pos_embed.permute(0, 3, 1, 2)
        pos_embed = F.interpolate(pos_embed, (token_size, token_size),
                                  mode='bilinear', align_corners=False)
        pos_embed = pos_embed.permute(0, 2, 3, 1)
        new_state_dict['image_encoder.pos_embed'] = pos_embed
        rel_pos_keys = [k for k in sam_dict.keys() if 'rel_pos' in k]
        global_rel_pos_keys = []
        for rel_pos_key in rel_pos_keys:
            num = int(rel_pos_key.split('.')[2])
            if num in ega:
                global_rel_pos_keys.append(rel_pos_key)
        for k in global_rel_pos_keys:
            rel_pos_params = new_state_dict[k]
            h, w = rel_pos_params.shape
            rel_pos_params = rel_pos_params.unsqueeze(0).unsqueeze(0)
            rel_pos_params = F.interpolate(rel_pos_params, (token_size * 2 - 1, w),
                                           mode='bilinear', align_corners=False)
            new_state_dict[k] = rel_pos_params[0, 0, ...]
    sam_dict.update(new_state_dict)
    sam.load_state_dict(sam_dict)


def _build_sam(image_size, num_classes, checkpoint=None, model_type='vit_h',
               cnn_pretrained=True, cnn_backbone='resnet18',
               out_hw=256, fusion_blocks=(1, 4, 7, 10),
               ca_heads=12, ffn_ratio=4.0, se_reduction=8,
               cbam_reduction=8, cbam_spatial_kernel=7,
               attention_gate_channels=None,
               use_cnn=True, use_cam=True, use_lfm=True, use_gate=True,
               cam_use_csfm_v=True, cam_use_csfm_c=True,
               lfm_use_csfm_v=True, lfm_use_csfm_c=True):
    prompt_embed_dim = 256
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    if int(out_hw) != int(image_size):
        raise ValueError(f'out_hw ({out_hw}) must equal image_size '
                         f'({image_size}) because postprocess_masks is bypassed')
    cfg = dict(VIT_CONFIGS[model_type])
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=cfg['encoder_depth'], embed_dim=cfg['encoder_embed_dim'],
            img_size=image_size, mlp_ratio=4,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_heads=cfg['encoder_num_heads'], patch_size=vit_patch_size,
            qkv_bias=True, use_rel_pos=True,
            global_attn_indexes=cfg['encoder_global_attn_indexes'],
            window_size=14, out_chans=prompt_embed_dim,
            cnn_pretrained=cnn_pretrained,
            cnn_backbone=cnn_backbone,
            fusion_blocks=fusion_blocks,
            ca_heads=ca_heads, ffn_ratio=ffn_ratio,
            se_reduction=se_reduction, cbam_reduction=cbam_reduction,
            cbam_spatial_kernel=cbam_spatial_kernel,
            attention_gate_channels=attention_gate_channels,
            use_cnn=use_cnn, use_cam=use_cam,
            use_lfm=use_lfm, use_gate=use_gate,
            cam_use_csfm_v=cam_use_csfm_v, cam_use_csfm_c=cam_use_csfm_c,
            lfm_use_csfm_v=lfm_use_csfm_v, lfm_use_csfm_c=lfm_use_csfm_c,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=num_classes,
            transformer=TwoWayTransformer(
                depth=2, embedding_dim=prompt_embed_dim,
                mlp_dim=2048, num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3, iou_head_hidden_dim=256,
            in_hw=image_embedding_size, out_hw=out_hw,
        ),
        pixel_mean=[0.0, 0.0, 0.0],
        pixel_std=[1.0, 1.0, 1.0],
    )
    sam.train()
    if checkpoint is not None:
        with open(checkpoint, 'rb') as f:
            state_dict = torch.load(f, map_location='cpu', weights_only=True)
        _load_from(sam, state_dict, image_size, vit_patch_size,
                   cfg['encoder_global_attn_indexes'])
    return sam, image_embedding_size


def build_sam_novel1(checkpoint=None, model_type='vit_b', image_size=256,
                     num_classes=1, rank=16, cnn_pretrained=True,
                     cnn_backbone='resnet18', out_hw=256,
                     fusion_blocks=(1, 4, 7, 10), ca_heads=12,
                     ffn_ratio=4.0, se_reduction=8, cbam_reduction=8,
                     cbam_spatial_kernel=7, attention_gate_channels=None,
                     use_cnn=True, use_cam=True, use_lfm=True, use_gate=True,
                     cam_use_csfm_v=True, cam_use_csfm_c=True,
                     lfm_use_csfm_v=True, lfm_use_csfm_c=True):
    """Build SAM + LoRA with the ResNet-CNN/CAM/LFM dual branch.

    ``cnn_backbone`` is 'resnet18' (default) or 'resnet50'.  ``out_hw`` is
    the mask-decoder output resolution; with image_size=256 and out_hw=256
    the progressive upscaler uses four stages (MA-SAM style).
    """
    assert model_type in VIT_CONFIGS
    sam, _ = _build_sam(
        image_size=image_size, num_classes=num_classes,
        checkpoint=checkpoint, model_type=model_type,
        cnn_pretrained=cnn_pretrained, cnn_backbone=cnn_backbone,
        out_hw=out_hw, fusion_blocks=fusion_blocks,
        ca_heads=ca_heads, ffn_ratio=ffn_ratio,
        se_reduction=se_reduction, cbam_reduction=cbam_reduction,
        cbam_spatial_kernel=cbam_spatial_kernel,
        attention_gate_channels=attention_gate_channels,
        use_cnn=use_cnn, use_cam=use_cam,
        use_lfm=use_lfm, use_gate=use_gate,
        cam_use_csfm_v=cam_use_csfm_v, cam_use_csfm_c=cam_use_csfm_c,
        lfm_use_csfm_v=lfm_use_csfm_v, lfm_use_csfm_c=lfm_use_csfm_c,
    )
    return LoRA_Sam(sam, r=rank)
