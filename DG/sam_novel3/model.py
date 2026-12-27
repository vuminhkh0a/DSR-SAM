"""SAM-novel3: SAM ViT-B + LoRA (r=8) + upconv x4 + MBPFMoE + FA + two-way attention.

The baseline is the plain SAM ViT-B image encoder/decoder:

  * LoRA rank 8 on the q/v projections of all 12 ViT blocks.
  * MA-SAM-style progressive upsampling in the mask decoder: four stride-2
    transposed convolutions map the 16x16 token grid to a 256x256 mask
    directly (``out_hw=256``), so ``postprocess_masks`` is bypassed.
  * Frozen SAM image-encoder base; LoRA, prompt encoder, mask decoder and the
    new frequency modules are trained (prompt encoder is unfrozen by default,
    same as the mask decoder).

New modules (all optional via config):

  * MBPFMoE: one multi-band-pass filter mixture-of-experts branch at the
    beginning.  Each of N_band radial rings filters the image FFT; the
    filtered spectrum is inverted back to a real 3-channel image, patch
    embedded with a per-band conv + pos embed, spatially averaged (GAP) to a
    768-d band token, and the N_band tokens go through a Shazeer noisy top-K
    MoE (N_expert MLP experts, train-only noise, L_imp/L_load balance
    losses).  A bias-free linear maps the N_band MoE outputs back to the
    spatial token grid (B, 16, 16, 768).
  * FA: 12 frequency adapters (LayerNorm -> 768/r -> GELU -> 768, no
    residual).  ``a_0 = FA_0(f_moe)``, ``a_i = FA_i(a_{i-1})``; by default
    (``use_two_way_fusion=False``) the output of ViT block i is augmented
    with ``a_i`` exactly as in SAM-novel2.
  * Two-way attention (``use_two_way_fusion=True``): at each block,
    after the ViT block and FA_i, the ViT and FA streams are fused by a
    pre-norm residual two-way cross-attention block:
    LayerNorm on each stream, FA-queries-ViT and ViT-queries-FA cross
    attentions (each with its own FFN), residuals and pre-FFN LayerNorm.
    The FA-queries-ViT output updates the FA branch (which feeds FA_{i+1});
    the ViT-queries-FA output updates the ViT branch (which feeds block
    i+1 and finally the neck).
"""
import math
from functools import partial
from typing import Any, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.seed import deterministic_warn_only
from utils.multibox import multi_box_sam_forward


# SAM ViT-B: blocks 2, 5, 8 and 11 use global attention (window_size=0);
# the remaining blocks use 14x14 windowed attention.
_GLOBAL_ATTN_INDEXES = (2, 5, 8, 11)

# Fixed internal parameters of the MBPFMoE frequency workflow.
_FFT_NORM = 'ortho'
_BUTTERWORTH_ORDER = 4
_GAUSSIAN_SIGMA = 1.0
# Number of bands processed per batched iFFT in the amplitude-mix path.
# 4 keeps the batched iFFT bit-identical to the previous per-band loop.
_MIX_BAND_CHUNK = 4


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
# Frequency-domain modules (MBPFMoE + FA)
# ============================================================

def _normalized_radius(h: int, w: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Radius in the unshifted FFT grid, normalised so the corner is 1.0."""
    fy = torch.fft.fftfreq(h, dtype=torch.float64)[:, None]
    fx = torch.fft.fftfreq(w, dtype=torch.float64)[None, :]
    r = torch.sqrt(fy * fy + fx * fx) / math.hypot(0.5, 0.5)
    return r.to(dtype)


def _band_response(r: torch.Tensor, r1: float, r2: float,
                   family: str = 'gaussian', order: int = 4,
                   gaussian_sigma: float = 1.0) -> torch.Tensor:
    """Radial band-pass response for the closed band r1 <= r <= r2."""
    if family == 'ideal':
        return ((r >= r1) & (r <= r2)).to(r.dtype)

    if family == 'butterworth':
        h = torch.ones_like(r)
        if r2 < 1.0:
            h = h * (1.0 / (1.0 + (r / max(r2, 1e-12)) ** (2 * order)))
        if r1 > 0.0:
            h = h * (1.0 / (1.0 + (r1 / torch.clamp(r, min=1e-12)) ** (2 * order)))
        return h

    if family == 'gaussian':
        center = 0.5 * (r1 + r2)
        sigma = gaussian_sigma * 0.5 * (r2 - r1)
        if sigma <= 0.0:
            return torch.zeros_like(r)
        return torch.exp(-0.5 * ((r - center) / sigma) ** 2)

    raise ValueError(f'Unsupported band filter {family!r}; use '
                     f"'ideal', 'butterworth' or 'gaussian'")


def build_band_masks(num_bands: int, image_size: int,
                     filter_type: str = 'gaussian',
                     filter_mode: str = 'select',
                     order: int = 4,
                     gaussian_sigma: float = 1.0) -> torch.Tensor:
    """Return ``(N, 1, H, W)`` fixed radial masks.

    ``filter_mode='neglect'`` keeps everything except the ring (band-stop);
    ``filter_mode='select'`` keeps only the ring (band-pass).
    ``gaussian_sigma`` scales the Gaussian sigma relative to half-bandwidth.
    """
    if num_bands < 1:
        raise ValueError(f'num_bands must be >= 1, got {num_bands}')
    if gaussian_sigma <= 0.0:
        raise ValueError(f'gaussian_sigma must be > 0, got {gaussian_sigma}')
    r = _normalized_radius(image_size, image_size)
    edges = torch.linspace(0.0, 1.0, num_bands + 1, dtype=r.dtype)
    masks = []
    for i in range(num_bands):
        r1, r2 = float(edges[i]), float(edges[i + 1])
        response = _band_response(r, r1, r2, filter_type, order, gaussian_sigma)
        if filter_mode == 'neglect':
            mask = 1.0 - response
        elif filter_mode == 'select':
            mask = response
        else:
            raise ValueError(f'Unsupported filter_mode {filter_mode!r}; use '
                             f"'neglect' or 'select'")
        masks.append(mask)
    return torch.stack(masks, dim=0).unsqueeze(1)


class FrequencyAdapter(nn.Module):
    """LayerNorm -> Linear(768, 768/r) -> GELU -> Linear(768/r, 768)."""

    def __init__(self, dim: int = 768, rank: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        hidden = max(1, dim // rank)
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(x))))


class MBPFMoE(nn.Module):
    """Multi-band-pass filter mixture-of-experts (Shazeer-style MoE).

    Band branch:
      image -> FFT -> N_band radial masks -> iFFT -> band images z_b
      z_b -> per-band patch conv + pos embed -> (B, grid, grid, C)
      GAP over spatial grid -> h_b in R^{B x C}
      stack bands -> X in R^{B x N_band x C}

    MoE branch (Shazeer et al., arXiv:1701.06538) on the N_band band
    descriptors per sample.  For every band token x:
      a(x)     = W_g x                         (no bias)
      sigma(x) = Softplus(W_noise x)           (no +1e-2)
      H(x)     = a(x) + sigma(x) * eps,        eps ~ N(0, I) (train only)
      keep top-k of H, G(x) = Softmax(keep_top_k(H(x)))
      y(x)     = sum_e G_e(x) * E_e(x)
    Each expert E_e keeps the existing 2-layer MLP architecture
    (Linear(768, expert_hidden) -> GELU -> Linear(expert_hidden, 768)).
    W_g and W_noise are zero-initialised as in the paper.

    While training, the Shazeer expert-balancing losses are also returned
    through ``aux``:
      Importance_e = sum_x G_e(x)
      Load_e       = sum_x Phi((a_e(x) - kth_excluding(H,k,e)) / sigma_e(x))
      L_imp        = imp_weight  * CV(Importance)^2
      L_load       = load_weight * CV(Load)^2
    with CV(v) = std(v, unbiased=False) / (mean(v) + 1e-8).

    Spatial projection: the MoE output Y in R^{B x N_band x C} is mapped by
    a band-mixing linear layer W_out in R^{grid^2 x N_band} (no bias, shared
    across the C channels) back to (B, grid, grid, C), i.e. (B, 16, 16, 768)
    for a 256 input with patch 16.

    ``mix_amplitude`` (training only, needs a partner image) mixes the
    amplitude of band ``i`` with the amplitude of the *same* band of a partner
    image, ``A_i' = (1 - lam) * A_i + lam * A_i_partner``, while the phase of
    the input image is kept.  ``multi_partner_image=True`` draws one partner
    image per band; ``False`` draws one partner per sample and reuses it for
    every band.
    """

    def __init__(self, image_size: int = 256, in_chans: int = 3,
                 num_bands: int = 24, num_experts: int = 4, top_k: int = 3,
                 filter_type: str = 'gaussian', filter_mode: str = 'select',
                 patch_size: int = 16, out_channels: int = 768,
                 patch_shared: bool = False, pos_embed_shared: bool = False,
                 expert_hidden: int = 1024,
                 expert_activation: Type[nn.Module] = nn.GELU,
                 noise_train_only: bool = True,
                 use_moe: bool = True, mix_amplitude: bool = True,
                 multi_partner_image: bool = False,
                 imp_weight: float = 0.1,
                 load_weight: float = 0.1) -> None:
        super().__init__()
        if num_bands < 1:
            raise ValueError(f'num_bands must be >= 1, got {num_bands}')
        if num_experts < 1:
            raise ValueError(f'num_experts must be >= 1, got {num_experts}')
        if not use_moe:
            raise ValueError('MBPFMoE requires use_moe=True: the GAP MoE and '
                             'the spatial linear projection are part of the '
                             'frequency branch')
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f'top_k must be in [1, {num_experts}], got {top_k}')
        if not noise_train_only:
            raise ValueError('MBPFMoE noise is training-only')

        self.image_size = int(image_size)
        self.num_bands = int(num_bands)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.fft_norm = _FFT_NORM
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)
        self.patch_shared = bool(patch_shared)
        self.pos_embed_shared = bool(pos_embed_shared)
        self.noise_train_only = True
        self.use_moe = True
        self.mix_amplitude = bool(mix_amplitude)
        self.multi_partner_image = bool(multi_partner_image)
        self.imp_weight = float(imp_weight)
        self.load_weight = float(load_weight)

        masks = build_band_masks(
            self.num_bands, self.image_size, filter_type, filter_mode,
            _BUTTERWORTH_ORDER, _GAUSSIAN_SIGMA)
        self.register_buffer('band_masks', masks, persistent=False)
        self.register_buffer(
            'band_masks_shifted',
            torch.fft.fftshift(masks, dim=(-2, -1)),
            persistent=False,
        )

        in_channels = in_chans
        grid = self.image_size // self.patch_size
        if grid * self.patch_size != self.image_size:
            raise ValueError(f'image_size ({self.image_size}) must be divisible '
                             f'by patch_size ({self.patch_size})')
        self.grid = grid

        conv = lambda: nn.Conv2d(in_channels, self.out_channels,
                                 self.patch_size, self.patch_size)
        if self.patch_shared:
            self.patch_convs = nn.ModuleList([conv()])
        else:
            self.patch_convs = nn.ModuleList([conv() for _ in range(self.num_bands)])

        # SAM stores its positional embedding as (1, H, W, C); keep the same
        # layout and permute it to NCHW only when adding to the conv output.
        pos = lambda: nn.Parameter(torch.zeros(1, grid, grid, self.out_channels))
        if self.pos_embed_shared:
            self.pos_embeds = nn.ParameterList([pos()])
        else:
            self.pos_embeds = nn.ParameterList([pos() for _ in range(self.num_bands)])

        # Shazeer noisy top-k gates: no bias, zero-initialised.
        self.gate = nn.Linear(self.out_channels, self.num_experts, bias=False)
        self.noise_gate = nn.Linear(self.out_channels, self.num_experts, bias=False)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.noise_gate.weight)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.out_channels, expert_hidden),
                expert_activation(),
                nn.Linear(expert_hidden, self.out_channels),
            ) for _ in range(self.num_experts)
        ])

        # Band tokens -> spatial token grid (shared across channels).
        self.band_to_token = nn.Linear(
            self.num_bands, self.grid * self.grid, bias=False)

    def _band_image(self, spectrum_shifted: torch.Tensor,
                    band: int) -> torch.Tensor:
        """One band-pass image: band mask -> ifftshift -> iFFT (no gradient)."""
        with torch.no_grad():
            filtered_shifted = spectrum_shifted * self.band_masks_shifted[band]
            filtered = torch.fft.ifftshift(filtered_shifted, dim=(-2, -1))
            return torch.fft.ifft2(filtered, dim=(-2, -1),
                                   norm=self.fft_norm).real

    def _embed_patch(self, z: torch.Tensor, slot: int) -> torch.Tensor:
        """Patch-embed one band image with band ``slot``'s conv + pos-embed."""
        conv = self.patch_convs[0] if self.patch_shared else self.patch_convs[slot]
        pos = self.pos_embeds[0] if self.pos_embed_shared else self.pos_embeds[slot]
        p = conv(z).permute(0, 2, 3, 1) + pos              # (B, grid, grid, C)
        e = p.flatten(1, 2)                                # (B, tokens, C)
        return e.view(e.shape[0], self.grid, self.grid, self.out_channels)

    def _embeddings(self, spectrum_shifted: torch.Tensor,
                    spectrum_partner: torch.Tensor = None,
                    partner_images: torch.Tensor = None):
        """Per-band spatial tokens before GAP, one entry per band.

        With ``mix_amplitude`` (training only, partner spectrum required) the
        band amplitude is mixed with the partner amplitude of the same band
        while the phase of the input image is kept.  The support stays inside
        band ``i``, so band ``i`` still receives only band ``i``.

        ``spectrum_partner`` (``B,C,H,W``) is one donor per sample, reused for
        every band.  ``partner_images`` (``B,N,3,H,W``, mutually exclusive)
        holds one donor image per band; band ``i`` of donor ``j_i`` is selected
        by the same mask ``M_i``.
        """
        if not (self.mix_amplitude and self.training
                and (spectrum_partner is not None or partner_images is not None)):
            return [self._embed_patch(self._band_image(spectrum_shifted, i), i)
                    for i in range(self.num_bands)]

        amp = spectrum_shifted.abs()
        amp_partner = (spectrum_partner.abs()
                       if spectrum_partner is not None else None)
        phase = spectrum_shifted / (amp + 1e-8)      # unit phase, 0 where |S|=0
        batch = spectrum_shifted.shape[0]
        num_bands = self.num_bands
        if partner_images is not None and partner_images.shape[1] != num_bands:
            raise ValueError(f'partner_images must have {num_bands} bands, got '
                             f'{partner_images.shape[1]}')
        lam = torch.rand(batch, num_bands, 1, 1, 1,
                         device=spectrum_shifted.device,
                         dtype=spectrum_shifted.real.dtype)     # (B, N, 1, 1, 1)
        masks = self.band_masks_shifted                            # (N, 1, H, W)

        # Vectorised over bands in chunks (same numbers as the per-band loop,
        # fewer iFFT calls, bounded temporary memory).
        chunk = max(1, min(_MIX_BAND_CHUNK, num_bands))
        mixed = []
        for start in range(0, num_bands, chunk):
            mk = masks[start:start + chunk]                        # (k,1,H,W)
            w = lam[:, start:start + chunk]                        # (B,k,1,1,1)
            a_i = amp.unsqueeze(1) * mk                            # (B,k,C,H,W)
            if partner_images is None:
                a_partner = amp_partner.unsqueeze(1) * mk
            else:
                # One donor per band; mask ``mk`` selects the donor's band i.
                pk = partner_images[:, start:start + chunk]        # (B,k,3,H,W)
                with torch.no_grad():
                    sp = torch.fft.fftshift(
                        torch.fft.fft2(pk, dim=(-2, -1), norm=self.fft_norm),
                        dim=(-2, -1)).abs()                        # (B,k,C,H,W)
                a_partner = sp * mk
            spec = ((1.0 - w) * a_i + w * a_partner) * phase.unsqueeze(1)
            mixed.append(
                torch.fft.ifft2(torch.fft.ifftshift(spec, dim=(-2, -1)),
                                dim=(-2, -1), norm=self.fft_norm).real)
        z_all = torch.cat(mixed, dim=1)                            # (B,N,C,H,W)
        return [self._embed_patch(z_all[:, i], i) for i in range(num_bands)]

    @staticmethod
    def _cv(values: torch.Tensor) -> torch.Tensor:
        mean = values.mean()
        std = values.std(unbiased=False)
        return std / (mean + 1e-8)

    def _moe_forward(self, tokens: torch.Tensor):
        """Shazeer noisy top-k MoE on ``tokens`` of shape (B, N_band, C)."""
        batch, num_bands, channels = tokens.shape
        flat = tokens.reshape(-1, channels)                # (B*N_band, C)
        num_tokens = flat.shape[0]

        logits = self.gate(flat)                           # (M, N_expert)
        noise_logits = self.noise_gate(flat)               # (M, N_expert)
        sigma = F.softplus(noise_logits)                   # no +1e-2

        if self.training:
            noisy_logits = logits + sigma * torch.randn_like(logits)
        else:
            noisy_logits = logits

        k = self.top_k
        top_values, top_indices = torch.topk(noisy_logits, k, dim=-1)
        top_weights = torch.softmax(top_values, dim=-1)
        gate_weights = torch.zeros_like(noisy_logits)
        gate_weights.scatter_(-1, top_indices, top_weights)

        out = torch.zeros_like(flat)
        for e in range(self.num_experts):
            selected = (top_indices == e).any(dim=-1)      # (M,)
            if not selected.any():
                continue
            expert_out = self.experts[e](flat[selected])
            out[selected] = (out[selected]
                             + gate_weights[selected, e].unsqueeze(-1)
                             * expert_out)

        aux = {}
        if self.training:
            importance = gate_weights.sum(dim=0)           # (N_expert,)
            if k >= self.num_experts:
                load_prob = torch.ones_like(noisy_logits)
            else:
                # kth_excluding(H, k, e): for each token and expert e, the
                # k-th largest H among the other N_expert-1 experts.
                eye = torch.eye(self.num_experts, device=flat.device,
                                dtype=torch.bool).unsqueeze(0)
                masked = noisy_logits.unsqueeze(1).expand(
                    num_tokens, self.num_experts, self.num_experts
                ).masked_fill(eye, float('-inf'))
                kth_excl = torch.topk(masked, k, dim=-1).values[..., -1]
                denom = sigma.clamp_min(1e-8)
                load_prob = torch.special.ndtr(
                    (logits - kth_excl) / denom)
            load = load_prob.sum(dim=0)                    # (N_expert,)
            cv_imp = self._cv(importance)
            cv_load = self._cv(load)
            aux = {
                'moe_imp_loss': self.imp_weight * cv_imp ** 2,
                'moe_load_loss': self.load_weight * cv_load ** 2,
                'moe_importance_cv': cv_imp.detach(),
                'moe_load_cv': cv_load.detach(),
            }

        return out.view(batch, num_bands, channels), aux

    def forward(self, image: torch.Tensor,
                partner: torch.Tensor = None):
        # One shifted FFT shared by all bands.  This is fixed preprocessing,
        # so it is excluded from autograd.
        with torch.no_grad():
            spectrum = torch.fft.fft2(image, dim=(-2, -1),
                                      norm=self.fft_norm)
            spectrum = torch.fft.fftshift(spectrum, dim=(-2, -1))
            spectrum_partner = None
            partner_images = None
            if partner is not None:
                if self.multi_partner_image and partner.dim() == 5:
                    # (B, N_band, 3, H, W): one donor image per band.
                    partner_images = partner
                else:
                    spectrum_partner = torch.fft.fft2(partner, dim=(-2, -1),
                                                      norm=self.fft_norm)
                    spectrum_partner = torch.fft.fftshift(spectrum_partner,
                                                          dim=(-2, -1))
        embeddings = self._embeddings(spectrum, spectrum_partner, partner_images)

        # Patch+pos tokens (B, grid, grid, C) -> GAP -> (B, C) per band,
        # stacked over bands -> (B, N_band, C).
        band_tokens = torch.stack(
            [e.mean(dim=(1, 2)) for e in embeddings], dim=1)
        moe_out, aux = self._moe_forward(band_tokens)      # (B, N_band, C)

        # Mix band tokens into the spatial token grid: y[b,p,c] =
        # sum_j W_out[p,j] * moe_out[b,j,c] -> (B, 256, 768) -> (B, 16, 16, 768).
        proj = self.band_to_token(moe_out.transpose(1, 2))      # (B, C, grid^2)
        proj = proj.transpose(1, 2).reshape(
            image.shape[0], self.grid, self.grid, self.out_channels)
        return proj, aux


# ============================================================
# Image encoder (SAM ViT-B with optional MBPFMoE/FA fusion)
# ============================================================

class ImageEncoderViT(nn.Module):
    def __init__(self, img_size: int = 1024, patch_size: int = 16, in_chans: int = 3,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12,
                 mlp_ratio: float = 4.0, out_chans: int = 256, qkv_bias: bool = True,
                 norm_layer: Type[nn.Module] = nn.LayerNorm, act_layer: Type[nn.Module] = nn.GELU,
                 use_abs_pos: bool = True, use_rel_pos: bool = False,
                 rel_pos_zero_init: bool = True, window_size: int = 0,
                 use_fft_branch: bool = False, use_fa: bool = False,
                 fusion_mode: str = 'all', fa_rank: int = 4,
                 use_two_way_fusion: bool = False,
                 mbpfmoe_kwargs: Optional[dict] = None) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.vit_size = img_size // patch_size
        self.use_fft_branch = bool(use_fft_branch)
        self.use_fa = bool(use_fa and use_fft_branch and fusion_mode == 'all')
        self.fusion_mode = fusion_mode
        self.use_two_way_fusion = bool(use_two_way_fusion)

        if fusion_mode not in ('all', 'last'):
            raise ValueError(f"fusion_mode must be 'all' or 'last', got {fusion_mode!r}")

        if self.use_fft_branch:
            self.mbpfmoe = MBPFMoE(**(mbpfmoe_kwargs or {}))
        else:
            self.mbpfmoe = None

        if self.use_fa:
            self.fa = nn.ModuleList(
                [FrequencyAdapter(embed_dim, rank=fa_rank) for _ in range(depth)])
        else:
            self.fa = None

        if self.use_two_way_fusion:
            if (not self.use_fft_branch or not self.use_fa
                    or self.mbpfmoe is None or not self.mbpfmoe.use_moe):
                raise ValueError(
                    'use_two_way_fusion=True requires fusion_mode="all", '
                    'use_fft_branch=True, use_fa=True and use_moe=True')
            self.two_way = nn.ModuleList([
                TwoWayFusionBlock(embedding_dim=embed_dim, num_heads=num_heads,
                                  mlp_ratio=mlp_ratio, norm_layer=norm_layer)
                for _ in range(depth)])
        else:
            self.two_way = None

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
                          window_size=window_size if i not in _GLOBAL_ATTN_INDEXES else 0,
                          input_size=(self.vit_size, self.vit_size))
            self.blocks.append(block)
        self.neck = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans, kernel_size=1, bias=False),
            LayerNorm2d(out_chans),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_chans),
        )

    def forward(self, image: torch.Tensor,
                partner: torch.Tensor = None):
        x = self.patch_embed(image)
        if self.pos_embed is not None:
            x = x + self.pos_embed

        branch_out = None
        aux = {}
        if self.mbpfmoe is not None:
            branch_out, aux = self.mbpfmoe(image, partner)

        if branch_out is not None and self.two_way is not None:
            a = branch_out
            for i, blk in enumerate(self.blocks):
                x = blk(x)
                a = self.fa[i](a)
                x, a = self.two_way[i](x, a)
        elif branch_out is not None and self.fa is not None:
            a = branch_out
            for i, blk in enumerate(self.blocks):
                x = blk(x)
                a = self.fa[i](a)
                if self.fusion_mode == 'all' or i == len(self.blocks) - 1:
                    x = x + a
        elif branch_out is not None:
            for i, blk in enumerate(self.blocks):
                x = blk(x)
                if self.fusion_mode == 'all' or i == len(self.blocks) - 1:
                    x = x + branch_out
        else:
            for blk in self.blocks:
                x = blk(x)

        x = self.neck(x.permute(0, 3, 1, 2))
        return x, aux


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
        if boxes.dim() == 2:
            boxes = boxes[:, None, :]
        bs, num_boxes = boxes.shape[0], boxes.shape[1]
        coords = boxes.reshape(-1, 2, 2)
        corner_embedding = self.pe_layer.forward_with_coords(coords, self.input_image_size)
        corner_embedding[:, 0, :] += self.point_embeddings[2].weight
        corner_embedding[:, 1, :] += self.point_embeddings[3].weight
        return corner_embedding.reshape(bs, 2 * num_boxes, self.embed_dim)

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


class TwoWayFusionBlock(nn.Module):
    """Bidirectional cross-attention fusion between the ViT and FA streams.

    Per block (SAM ViT-B defaults):
      * LayerNorm(eps=1e-6) on each stream before attention;
      * two ``TwoWayAttention`` modules (768-d, 12 heads, downsample 1):
        FA queries ViT -> FFN -> FA branch, ViT queries FA -> FFN -> ViT branch;
      * residual around each cross-attention and each FFN;
      * pre-FFN LayerNorm on each branch and a 4x GELU MLP FFN.
    No positional encoding is added inside cross-attention.  The final
    encoder output is the ViT branch; the FA branch only feeds the next FA.
    """

    def __init__(self, embedding_dim: int = 768, num_heads: int = 12,
                 mlp_ratio: float = 4.0,
                 norm_layer: Type[nn.Module] = nn.LayerNorm) -> None:
        super().__init__()
        self.norm_tb_attn = norm_layer(embedding_dim)
        self.norm_fa_attn = norm_layer(embedding_dim)
        # FA is query, ViT is key/value; output stays on the FA branch.
        self.cross_attn_fa_q_tb_kv = TwoWayAttention(
            embedding_dim, num_heads=num_heads, downsample_rate=1)
        # ViT is query, FA is key/value; output stays on the ViT branch.
        self.cross_attn_tb_q_fa_kv = TwoWayAttention(
            embedding_dim, num_heads=num_heads, downsample_rate=1)
        self.norm_tb_ffn = norm_layer(embedding_dim)
        self.norm_fa_ffn = norm_layer(embedding_dim)
        mlp_dim = int(embedding_dim * mlp_ratio)
        self.ffn_tb = MLPBlock(embedding_dim, mlp_dim, nn.GELU)
        self.ffn_fa = MLPBlock(embedding_dim, mlp_dim, nn.GELU)

    def forward(self, tb: torch.Tensor,
                fa: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, h, w, c = tb.shape
        tb_tokens = tb.reshape(b, h * w, c)
        fa_tokens = fa.reshape(b, h * w, c)

        tb_attn_in = self.norm_tb_attn(tb_tokens)
        fa_attn_in = self.norm_fa_attn(fa_tokens)
        fa_att = self.cross_attn_fa_q_tb_kv(
            q=fa_attn_in, k=tb_attn_in, v=tb_attn_in)
        tb_att = self.cross_attn_tb_q_fa_kv(
            q=tb_attn_in, k=fa_attn_in, v=fa_attn_in)

        tb_mid = tb_tokens + tb_att
        fa_mid = fa_tokens + fa_att
        tb_out = tb_mid + self.ffn_tb(self.norm_tb_ffn(tb_mid))
        fa_out = fa_mid + self.ffn_fa(self.norm_fa_ffn(fa_mid))
        return (tb_out.reshape(b, h, w, c),
                fa_out.reshape(b, h, w, c))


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
    """SAM + LoRA (rank r) plus optional MBPFMoE/FA/two-way modules.

    The pretrained image-encoder base stays frozen.  The prompt encoder is
    trainable by default (like the mask decoder); ``unfreeze_prompt_encoder``
    can disable that for ablations.  Checkpoints only ever store trainable
    parameters plus buffers, so the pretrained SAM weights are never modified.
    """

    def __init__(self, sam_model, r: int = 8, lora_layer=None,
                 unfreeze_prompt_encoder: bool = True) -> None:
        super().__init__()
        assert r > 0
        if lora_layer:
            self.lora_layer = lora_layer
        else:
            self.lora_layer = list(range(len(sam_model.image_encoder.blocks)))

        for param in sam_model.image_encoder.parameters():
            param.requires_grad = False
        # Prompt encoder is trained like the mask decoder by default.
        for param in sam_model.mask_decoder.parameters():
            param.requires_grad = True
        for param in sam_model.prompt_encoder.parameters():
            param.requires_grad = bool(unfreeze_prompt_encoder)
        # New modules are trained jointly with LoRA/decoder.
        for name, param in sam_model.image_encoder.named_parameters():
            if name.startswith(('mbpfmoe.', 'fa.', 'two_way.')):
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
        self._assert_pretrained_base_frozen()

    def _assert_pretrained_base_frozen(self) -> None:
        """Guard that only LoRA/MBPFMoE/FA/two-way image-encoder params are trainable."""
        for name, param in self.sam.image_encoder.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(('mbpfmoe.', 'fa.', 'two_way.')):
                continue
            if '.attn.qkv.linear_a_' in name or '.attn.qkv.linear_b_' in name:
                continue
            raise RuntimeError(
                'Pretrained SAM image-encoder parameter must stay frozen: '
                f'{name}')

    @staticmethod
    def reset_A_parameters(w_A) -> None:
        nn.init.orthogonal_(w_A.weight)

    @staticmethod
    def reset_B_parameters(w_B) -> None:
        nn.init.zeros_(w_B.weight)

    def forward(self, batched_input, multimask_output, image_size,
                bbox_input=None, partner_image=None):
        return self.sam(batched_input, multimask_output, image_size,
                        bbox_input=bbox_input, partner_image=partner_image)


# ============================================================
# SAM model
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
                bbox_input=None, partner_image=None):
        return self.forward_train(batched_input, multimask_output, image_size,
                                  bbox_input=bbox_input,
                                  partner_image=partner_image)

    def forward_train(self, batched_input, multimask_output, image_size,
                      bbox_input=None, partner_image=None):
        input_images = self.preprocess(batched_input)
        partner = None
        if partner_image is not None:
            partner = self.preprocess(partner_image)
        image_embeddings, aux = self.image_encoder(input_images, partner)
        low_res_masks, iou_predictions = multi_box_sam_forward(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            boxes=bbox_input,
            prompt_encoder=self.prompt_encoder,
            mask_decoder=self.mask_decoder,
            multimask_output=multimask_output)
        masks = low_res_masks
        return {
            'masks': masks,
            'iou_predictions': iou_predictions,
            'low_res_logits': low_res_masks,
            'aux': aux,
        }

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
# Builders
# ============================================================

def _load_from(sam, state_dict, image_size, vit_patch_size):
    sam_dict = sam.state_dict()
    except_keys = ('mask_tokens', 'output_hypernetworks_mlps',
                   'iou_prediction_head')
    excluded = {k for k in state_dict if any(e in k for e in except_keys)}
    unexpected = sorted(k for k in state_dict
                        if k not in excluded and k not in sam_dict)
    if unexpected:
        raise RuntimeError(
            f'Unexpected SAM checkpoint keys: {unexpected}')
    new_state_dict = {k: v for k, v in state_dict.items()
                      if k in sam_dict and k not in excluded}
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
        if num in _GLOBAL_ATTN_INDEXES:
            global_rel_pos_keys.append(rel_pos_key)
    for k in global_rel_pos_keys:
        rel_pos_params = new_state_dict[k]
        h, w = rel_pos_params.shape
        rel_pos_params = rel_pos_params.unsqueeze(0).unsqueeze(0)
        rel_pos_params = F.interpolate(rel_pos_params, (token_size * 2 - 1, w),
                                       mode='bilinear', align_corners=False)
        new_state_dict[k] = rel_pos_params[0, 0, ...]
    mismatched = sorted(k for k, v in new_state_dict.items()
                        if v.shape != sam_dict[k].shape)
    if mismatched:
        raise RuntimeError(
            f'SAM checkpoint shape mismatches: {mismatched}')
    sam_dict.update(new_state_dict)
    sam.load_state_dict(sam_dict, strict=True)


def _init_frequency_branch(sam):
    """Warm-start the MBPFMoE branch from SAM's pretrained patch embedding.

    Each expert's patch conv and positional embedding are copied from the
    pretrained ViT stem, so the band-pass branch does not start from random
    filters.  The copies remain regular trainable parameters (``LoRA_Sam``
    unfreezes every ``mbpfmoe.*`` parameter).
    """
    encoder = getattr(sam, 'image_encoder', None)
    branch = getattr(encoder, 'mbpfmoe', None)
    if branch is None:
        return

    proj = encoder.patch_embed.proj
    for conv in branch.patch_convs:
        if conv.weight.shape != proj.weight.shape:
            continue
        with torch.no_grad():
            conv.weight.copy_(proj.weight)
            if conv.bias is not None and proj.bias is not None:
                conv.bias.copy_(proj.bias)

    if encoder.pos_embed is not None:
        for pos in branch.pos_embeds:
            if pos.shape != encoder.pos_embed.shape:
                continue
            with torch.no_grad():
                pos.copy_(encoder.pos_embed)


def _build_sam(image_size, num_classes, checkpoint=None,
               out_hw=256, use_fft_branch=False, use_fa=False,
               use_moe=False, fusion_mode='all', fa_rank=4,
               use_two_way_fusion=False,
               moe_num_bands=24, moe_num_experts=4, moe_top_k=3,
               moe_filter_type='gaussian', moe_filter_mode='select',
               moe_patch_size=16, moe_patch_out_channels=768,
               moe_patch_shared=False, moe_pos_embed_shared=False,
               moe_expert_hidden=1024, moe_noise_train_only=True,
               moe_mix_amplitude=True, moe_multi_partner_image=False,
               moe_imp_weight=0.1, moe_load_weight=0.1):
    # Fixed SAM ViT-B configuration.
    encoder_embed_dim = 768
    encoder_depth = 12
    encoder_num_heads = 12
    prompt_embed_dim = 256
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    if int(out_hw) != int(image_size):
        raise ValueError(f'out_hw ({out_hw}) must equal image_size '
                         f'({image_size}) because postprocess_masks is bypassed')
    if use_fft_branch and not use_moe:
        raise ValueError('use_fft_branch=True requires use_moe=True: the '
                         'GAP MoE and spatial projection are part of MBPFMoE')
    if use_two_way_fusion and not (use_fft_branch and use_fa and use_moe):
        raise ValueError(
            'use_two_way_fusion=True requires use_fft_branch=True, '
            'use_fa=True and use_moe=True')

    mbpfmoe_kwargs = dict(
        image_size=image_size, in_chans=3,
        num_bands=moe_num_bands, num_experts=moe_num_experts,
        top_k=moe_top_k,
        filter_type=moe_filter_type, filter_mode=moe_filter_mode,
        patch_size=moe_patch_size, out_channels=moe_patch_out_channels,
        patch_shared=moe_patch_shared, pos_embed_shared=moe_pos_embed_shared,
        expert_hidden=moe_expert_hidden, noise_train_only=moe_noise_train_only,
        mix_amplitude=moe_mix_amplitude, use_moe=use_moe,
        multi_partner_image=moe_multi_partner_image,
        imp_weight=moe_imp_weight, load_weight=moe_load_weight,
    )

    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth, embed_dim=encoder_embed_dim,
            img_size=image_size, mlp_ratio=4,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads, patch_size=vit_patch_size,
            qkv_bias=True, use_rel_pos=True,
            window_size=14, out_chans=prompt_embed_dim,
            use_fft_branch=use_fft_branch, use_fa=use_fa,
            fusion_mode=fusion_mode, fa_rank=fa_rank,
            use_two_way_fusion=use_two_way_fusion,
            mbpfmoe_kwargs=mbpfmoe_kwargs,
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
        _load_from(sam, state_dict, image_size, vit_patch_size)
    _init_frequency_branch(sam)
    return sam, image_embedding_size


def build_sam_novel3(checkpoint=None, image_size=256,
                     num_classes=1, rank=8, out_hw=256,
                     use_fft_branch=False, use_fa=False, use_moe=False,
                     fusion_mode='all', fa_rank=4,
                     use_two_way_fusion=False,
                     moe_num_bands=24, moe_num_experts=4, moe_top_k=3,
                     moe_filter_type='gaussian', moe_filter_mode='select',
                     moe_patch_size=16, moe_patch_out_channels=768,
                     moe_patch_shared=False, moe_pos_embed_shared=False,
                     moe_expert_hidden=1024, moe_noise_train_only=True,
                     moe_mix_amplitude=True, moe_multi_partner_image=False,
                     moe_imp_weight=0.1, moe_load_weight=0.1,
                     unfreeze_prompt_encoder=True):
    """Build the fixed SAM ViT-B + LoRA (rank 8) model with optional MBPFMoE/FA/TWA.

    ``use_fft_branch=True`` requires ``use_moe=True`` (the GAP MoE and the
    spatial linear projection are part of MBPFMoE).  ``use_two_way_fusion``
    requires ``use_fft_branch=True``, ``use_fa=True``, ``use_moe=True`` and
    ``fusion_mode='all'``; otherwise it raises ValueError.
    ``unfreeze_prompt_encoder`` defaults to True (train it like the mask
    decoder); pass False to keep the prompt encoder frozen.
    """
    sam, _ = _build_sam(
        image_size=image_size, num_classes=num_classes,
        checkpoint=checkpoint, out_hw=out_hw,
        use_fft_branch=use_fft_branch, use_fa=use_fa, use_moe=use_moe,
        fusion_mode=fusion_mode, fa_rank=fa_rank,
        use_two_way_fusion=use_two_way_fusion,
        moe_num_bands=moe_num_bands,
        moe_num_experts=moe_num_experts, moe_top_k=moe_top_k,
        moe_filter_type=moe_filter_type, moe_filter_mode=moe_filter_mode,
        moe_patch_size=moe_patch_size,
        moe_patch_out_channels=moe_patch_out_channels,
        moe_patch_shared=moe_patch_shared,
        moe_pos_embed_shared=moe_pos_embed_shared,
        moe_expert_hidden=moe_expert_hidden,
        moe_noise_train_only=moe_noise_train_only,
        moe_mix_amplitude=moe_mix_amplitude,
        moe_multi_partner_image=moe_multi_partner_image,
        moe_imp_weight=moe_imp_weight,
        moe_load_weight=moe_load_weight,
    )
    return LoRA_Sam(sam, r=rank,
                    unfreeze_prompt_encoder=unfreeze_prompt_encoder)
