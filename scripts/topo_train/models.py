# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strictly length-invariant neural architectures (A1, A2, B, A2-Large, A1-V2, A1-V2-Loc10, A1-V2-BiGRU-Loc10, ConvBiGRU) + 13/23-state CRF, decoupled LOC10/MemAssoc4 head & 0-FLOP LUPI aux heads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, TypedDict, assert_never, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .constants import (
    FEATURE_DIM,
    LINEAGE_TAX6_CHANNELS,
    LOC10_TAX_MASK,
    NUM_CRF_STATES,
    NUM_STATE_3DI,
    PVTOPO_DEFAULT_LN_EPS,
    PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    PVTOPO_LOC_MOTIF_THRESHOLD,
    PVTOPO_MAX_BIGRU_HIDDEN,
    PVTOPO_MOTIF_WINDOW_AA,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    STATE_3DI_IGNORE_INDEX,
    ArchKind,
)
from .crf import CrfGrammar, PartialLabelCrf

_NEG_POOL_FILL = -1.0e9
# Canonical Phase-1 v1 A1 L=400, K=1 exact fp32 FLOP reference (350.4128 MFLOPs).
V1_A1_L400_MFLOPS = 350.4128
V1_A1_NUM_PARAMS = 443_472


def make_valid_mask(lengths: Tensor, t_max: int) -> Tensor:
    """Returns boolean valid-residue mask [B, T_max]."""
    steps = torch.arange(t_max, device=lengths.device)
    return steps.unsqueeze(0) < lengths.unsqueeze(1)


@dataclass(frozen=True, slots=True)
class Loc10HeadOutput:
    """Decoupled multi-query LOC10 + DeepLoc 2.1 MemAssoc4 head outputs (zero CRF cls8 dependency)."""

    loc10_logits: Tensor  # [B, 10] float32
    mem_assoc4_logits: Tensor  # [B, 4] float32
    attn_weights: Tensor  # [B, T, 10] float32 (softmax over valid 0..L, 0 on padding)


class Loc10MemAssocHead(nn.Module):
    """Decoupled multi-query LOC10 + DeepLoc 2.1 MemAssoc4 head (INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5).

    Operates strictly on trunk embeddings H [B, L, D] and lineage_tax6 [B] (6-dim one-hot) with
    ZERO dependency on CRF cls8 posteriors so LOC10-only rows skip CRF DP cleanly.
    """

    def __init__(
        self,
        in_dim: int,
        *,
        bottleneck: int = PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
        ln_eps: float = PVTOPO_DEFAULT_LN_EPS,
        dropout: float = 0.0,
        use_global_ctx: bool = False,
    ) -> None:
        super().__init__()
        if in_dim < 1 or bottleneck < 1:
            raise ValueError(f"Invalid Loc10MemAssocHead dims: in_dim={in_dim}, bottleneck={bottleneck}")
        if not math.isfinite(dropout) or dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"Loc10MemAssocHead dropout must be in [0.0, 1.0), got {dropout!r}")
        self.in_dim = in_dim
        self.bottleneck = bottleneck
        self.dropout = float(dropout)
        self.use_global_ctx = bool(use_global_ctx)
        self.attn_proj = nn.Linear(in_dim, PVTOPO_NUM_LOC_CLASSES)
        loc_in_dim = (3 * in_dim if self.use_global_ctx else in_dim) + LINEAGE_TAX6_CHANNELS
        self.loc_fc1 = nn.Linear(loc_in_dim, bottleneck)
        self.loc_ln = nn.LayerNorm(bottleneck, eps=ln_eps)
        self.loc_out_weight = nn.Parameter(torch.empty(PVTOPO_NUM_LOC_CLASSES, bottleneck))
        self.loc_out_bias = nn.Parameter(torch.zeros(PVTOPO_NUM_LOC_CLASSES))
        bound = 1.0 / math.sqrt(float(bottleneck))
        nn.init.uniform_(self.loc_out_weight, -bound, bound)

        self.mem_fc1 = nn.Linear(2 * in_dim + LINEAGE_TAX6_CHANNELS, bottleneck)
        self.mem_ln = nn.LayerNorm(bottleneck, eps=ln_eps)
        self.mem_fc2 = nn.Linear(bottleneck, PVTOPO_NUM_MEM_ASSOC)

    def forward(
        self,
        h: Tensor,
        valid_mask: Tensor,
        lineage_tax6: Tensor,
    ) -> Loc10HeadOutput:
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h32 = h.to(torch.float32)
            mask_f = valid_mask.unsqueeze(-1).to(torch.float32)
            inv_mask = ~valid_mask.unsqueeze(-1)
            tax_idx = lineage_tax6.to(device=h32.device, dtype=torch.long)
            tax6_oh = F.one_hot(tax_idx, num_classes=LINEAGE_TAX6_CHANNELS).to(torch.float32)

            attn_logits = self.attn_proj(h32).masked_fill(inv_mask, _NEG_POOL_FILL)
            attn_weights = F.softmax(attn_logits, dim=1) * mask_f  # [B, T, 10]
            pooled = torch.einsum("btc,btd->bcd", attn_weights, h32)  # [B, 10, D]

            valid_count = mask_f.sum(dim=1).clamp_min(1.0)
            g_mean = (h32 * mask_f).sum(dim=1) / valid_count
            g_max = h32.masked_fill(inv_mask, _NEG_POOL_FILL).max(dim=1).values

            tax_exp = tax6_oh.unsqueeze(1).expand(-1, PVTOPO_NUM_LOC_CLASSES, -1)
            if self.use_global_ctx:
                gm_exp = g_mean.unsqueeze(1).expand(-1, PVTOPO_NUM_LOC_CLASSES, -1)
                gx_exp = g_max.unsqueeze(1).expand(-1, PVTOPO_NUM_LOC_CLASSES, -1)
                loc_in = torch.cat([pooled, gm_exp, gx_exp, tax_exp], dim=-1)  # [B, 10, 3*D + 6]
            else:
                loc_in = torch.cat([pooled, tax_exp], dim=-1)  # [B, 10, D + 6]
            loc_h = F.gelu(self.loc_ln(self.loc_fc1(loc_in)))  # [B, 10, bn]
            if self.dropout > 0.0 and self.training:
                loc_h = F.dropout(loc_h, p=self.dropout, training=True)
            loc10_logits = (loc_h * self.loc_out_weight.unsqueeze(0)).sum(
                dim=-1
            ) + self.loc_out_bias.unsqueeze(0)

            mem_in = torch.cat([g_mean, g_max, tax6_oh], dim=-1)  # [B, 2*D + 6]
            mem_h = F.gelu(self.mem_ln(self.mem_fc1(mem_in)))
            if self.dropout > 0.0 and self.training:
                mem_h = F.dropout(mem_h, p=self.dropout, training=True)
            mem_assoc4_logits = self.mem_fc2(mem_h)

            return Loc10HeadOutput(
                loc10_logits=loc10_logits,
                mem_assoc4_logits=mem_assoc4_logits,
                attn_weights=attn_weights,
            )


def compute_loc10_motif_spans(
    attn_weights: npt.NDArray[np.float32],
    loc10_probs: npt.NDArray[np.float32],
    lineage_tax6: int,
    *,
    window_aa: int = PVTOPO_MOTIF_WINDOW_AA,
    threshold: float = PVTOPO_LOC_MOTIF_THRESHOLD,
) -> list[tuple[int, int] | None]:
    """Deterministic W_eff = min(15, L) top-attended 1-based closed motif span per LOC10 compartment.

    Ties are broken strictly by smallest start index (`>`). Suppressed (`None`) whenever
    LOC10_TAX_MASK[lineage_tax6][c] == 0 or loc10_probs[c] < threshold.
    """
    if attn_weights.ndim != 2 or attn_weights.shape[1] != PVTOPO_NUM_LOC_CLASSES:
        raise ValueError(
            f"attn_weights must have shape [L, {PVTOPO_NUM_LOC_CLASSES}], got {attn_weights.shape}"
        )
    if loc10_probs.shape != (PVTOPO_NUM_LOC_CLASSES,):
        raise ValueError(
            f"loc10_probs must have shape ({PVTOPO_NUM_LOC_CLASSES},), got {loc10_probs.shape}"
        )
    seq_len = int(attn_weights.shape[0])
    tax_row = LOC10_TAX_MASK[int(lineage_tax6)]
    if seq_len == 0:
        return [None] * PVTOPO_NUM_LOC_CLASSES

    w_eff = min(int(window_aa), seq_len)
    spans: list[tuple[int, int] | None] = []
    for c in range(PVTOPO_NUM_LOC_CLASSES):
        if tax_row[c] == 0 or float(loc10_probs[c]) < threshold:
            spans.append(None)
            continue
        col = attn_weights[:, c].astype(np.float64, copy=False)
        cs = np.empty(seq_len + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(col, out=cs[1:])
        best_i = 0
        best_sum = float(cs[w_eff] - cs[0])
        for i in range(1, seq_len - w_eff + 1):
            win_sum = float(cs[i + w_eff] - cs[i])
            if win_sum > best_sum:
                best_sum = win_sum
                best_i = i
        spans.append((best_i + 1, best_i + w_eff))
    return spans


def compute_loc10_memassoc_loss(
    loc_out: Loc10HeadOutput,
    loc10_targets: Tensor,  # [B, 10] float32
    loc10_loss_mask: Tensor,  # [B] bool
    mem_assoc4_targets: Tensor,  # [B, 4] float32
    mem_assoc4_loss_mask: Tensor,  # [B] bool
    lineage_tax6: Tensor,  # [B] int64
) -> tuple[Tensor, Tensor]:
    """Exact fp32 taxonomy-masked LOC10 BCE + MemAssoc4 BCE (0 on synthetic chimeras & unlabeled rows)."""
    dev = loc_out.loc10_logits.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        loc_logits = loc_out.loc10_logits.to(torch.float32)
        mem_logits = loc_out.mem_assoc4_logits.to(torch.float32)
        zero_loc = loc_logits.sum() * 0.0
        zero_mem = mem_logits.sum() * 0.0

        tax_mask_lut = torch.tensor(LOC10_TAX_MASK, dtype=torch.float32, device=dev)  # [6, 10]
        tax_idx = lineage_tax6.to(device=dev, dtype=torch.long)
        valid_tax = tax_mask_lut.index_select(0, tax_idx)  # [B, 10]

        loc_row_m = loc10_loss_mask.to(device=dev, dtype=torch.float32).unsqueeze(1)  # [B, 1]
        loc_cell_m = loc_row_m * valid_tax  # [B, 10]
        loc_denom = loc_cell_m.sum()
        if float(loc_denom.item()) > 0.0:
            loc_bce = F.binary_cross_entropy_with_logits(
                loc_logits,
                loc10_targets.to(device=dev, dtype=torch.float32),
                reduction="none",
            )
            loc_loss = (loc_bce * loc_cell_m).sum() / loc_denom.clamp_min(1.0)
        else:
            loc_loss = zero_loc

        mem_row_m = mem_assoc4_loss_mask.to(device=dev, dtype=torch.float32).unsqueeze(1)  # [B, 1]
        mem_denom = mem_row_m.sum() * float(PVTOPO_NUM_MEM_ASSOC)
        if float(mem_denom.item()) > 0.0:
            mem_bce = F.binary_cross_entropy_with_logits(
                mem_logits,
                mem_assoc4_targets.to(device=dev, dtype=torch.float32),
                reduction="none",
            )
            mem_loss = (mem_bce * mem_row_m).sum() / mem_denom.clamp_min(1.0)
        else:
            mem_loss = zero_mem

        return loc_loss, mem_loss


@dataclass(frozen=True, slots=True)
class LupiAuxLogits:
    """Training-only 0-FLOP privileged 3D auxiliary head outputs (stripped before export)."""

    dssp_logits: Tensor  # [B, T, 3]
    hse_pred: Tensor  # [B, T]
    state3di_logits: Tensor  # [B, T, 20]


class LupiAuxHeads(nn.Module):
    """Lightweight linear LUPI auxiliary heads predicting DSSP (3-ch), HSE (1-ch), and State3Di-v2 (20-ch)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.lupi_dssp_head = nn.Linear(in_dim, 3)
        self.lupi_hse_head = nn.Linear(in_dim, 1)
        self.lupi_3di_head = nn.Linear(in_dim, NUM_STATE_3DI)

    def forward(self, x: Tensor, mask_f: Tensor) -> LupiAuxLogits:
        mask_1d = mask_f.squeeze(-1)
        return LupiAuxLogits(
            dssp_logits=self.lupi_dssp_head(x) * mask_f,
            hse_pred=self.lupi_hse_head(x).squeeze(-1) * mask_1d,
            state3di_logits=self.lupi_3di_head(x) * mask_f,
        )


class BackboneProtocol(Protocol):
    """Typed structural interface satisfied by all candidate topology backbones."""

    in_channels: int
    dilations: tuple[int, ...]
    use_aux_cleavage_head: bool
    use_multiscale_stem: bool
    use_lupi_aux_heads: bool
    num_states: int

    def __call__(self, features: Tensor, lengths: Tensor) -> Tensor: ...

    def forward_with_aux(
        self, features: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor | None, LupiAuxLogits | None]: ...


class LengthInvariantSEGate(nn.Module):
    """Length-invariant Squeeze-Excitation gate: Global Max + N-term (0..80 aa) Mean/Max Pool."""

    def __init__(self, channels: int, bottleneck: int = 16, nterm_window: int = 80) -> None:
        super().__init__()
        self.channels = channels
        self.bottleneck = bottleneck
        self.nterm_window = nterm_window
        self.fc1 = nn.Linear(channels * 3, bottleneck)
        self.ln = nn.LayerNorm(bottleneck)
        self.fc2 = nn.Linear(bottleneck, channels)
        # Identity initialization: 2 * sigmoid(0) == 1.0
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor, valid_mask: Tensor) -> Tensor:
        orig_dtype = h.dtype
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h32 = h.to(torch.float32)
            mask_f = valid_mask.unsqueeze(-1).to(torch.float32)
            inv_mask = ~valid_mask.unsqueeze(-1)

            g_max = h32.masked_fill(inv_mask, _NEG_POOL_FILL).max(dim=1).values

            w = min(self.nterm_window, h32.shape[1])
            h_n = h32[:, :w, :]
            m_n = valid_mask[:, :w].unsqueeze(-1)
            n_count = m_n.to(torch.float32).sum(dim=1).clamp_min(1.0)
            n_mean = (h_n * m_n.to(torch.float32)).sum(dim=1) / n_count
            n_max = h_n.masked_fill(~m_n, _NEG_POOL_FILL).max(dim=1).values

            ctx = torch.cat([g_max, n_mean, n_max], dim=-1)
            gate = 2.0 * torch.sigmoid(self.fc2(F.gelu(self.ln(self.fc1(ctx)))))
            out = (h32 * gate.unsqueeze(1)) * mask_f
            return out.to(orig_dtype)


class MaskedGlobalContextGate(nn.Module):
    """Padding-isolated Global Mean + Global Max FiLM context broadcast (Tier B-lite, zero BiGRU)."""

    def __init__(self, channels: int, bottleneck: int = 16) -> None:
        super().__init__()
        self.channels = channels
        self.bottleneck = bottleneck
        self.fc1 = nn.Linear(channels * 2, bottleneck)
        self.ln = nn.LayerNorm(bottleneck)
        self.fc2 = nn.Linear(bottleneck, channels * 2)
        # Identity initialization: gamma = 2 * sigmoid(0) = 1.0, beta = 0.0.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor, valid_mask: Tensor) -> Tensor:
        orig_dtype = h.dtype
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h32 = h.to(torch.float32)
            mask_f = valid_mask.unsqueeze(-1).to(torch.float32)
            inv_mask = ~valid_mask.unsqueeze(-1)

            valid_count = mask_f.sum(dim=1).clamp_min(1.0)
            g_mean = (h32 * mask_f).sum(dim=1) / valid_count
            g_max = h32.masked_fill(inv_mask, _NEG_POOL_FILL).max(dim=1).values

            ctx = torch.cat([g_mean, g_max], dim=-1)
            gamma_raw, beta = self.fc2(F.gelu(self.ln(self.fc1(ctx)))).chunk(2, dim=-1)
            gate = 2.0 * torch.sigmoid(gamma_raw)
            out: Tensor = (h32 * gate.unsqueeze(1) + beta.unsqueeze(1)) * mask_f
            return out.to(orig_dtype)


class SpatialChannelDropout1d(nn.Module):
    """Fast channel-wise spatial dropout on [B, L, C] tensors (Tompson et al., 2015).

    Drops entire feature channels across sequence length L with probability p during training
    using inverted 1/(1-p) scaling. Avoids PyTorch CPU's single-threaded O(B*L*C)
    aten::bernoulli_ bottleneck (~130x faster on CPU), has zero parameters (identical
    state_dict & PVTOPO export), and is an exact no-op in eval() mode.
    """

    def __init__(self, p: float = 0.1) -> None:
        super().__init__()
        if p < 0.0 or p >= 1.0:
            raise ValueError(f"dropout probability must be in [0.0, 1.0), got {p}")
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep_p = 1.0 - self.p
        mask = (
            torch.rand((x.shape[0], 1, x.shape[-1]), device=x.device, dtype=torch.float32) < keep_p
        ).to(x.dtype)
        return x * (mask * (1.0 / keep_p))


class DilatedDepthwiseBlock(nn.Module):
    """Padding-isolated dilated depthwise-separable ConvNeXt-style residual block."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 7,
        dilation: int = 1,
        expand: int = 2,
        dropout: float = 0.1,
        use_se: bool = False,
        se_bottleneck: int = 16,
        use_global_ctx: bool = False,
        global_ctx_bottleneck: int = 16,
    ) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.dwconv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=channels,
        )
        self.ln = nn.LayerNorm(channels)
        self.pw1 = nn.Linear(channels, channels * expand)
        self.drop = SpatialChannelDropout1d(dropout)
        self.pw2 = nn.Linear(channels * expand, channels)
        self.se = LengthInvariantSEGate(channels, bottleneck=se_bottleneck) if use_se else None
        self.global_ctx = (
            MaskedGlobalContextGate(channels, bottleneck=global_ctx_bottleneck)
            if use_global_ctx
            else None
        )

    def forward(self, x: Tensor, valid_mask: Tensor, mask_f: Tensor) -> Tensor:
        h: Tensor = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.ln(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        h = h * mask_f
        if self.se is not None:
            h = self.se(h, valid_mask)
        if self.global_ctx is not None:
            h = self.global_ctx(h, valid_mask)
        out: Tensor = (x + h) * mask_f
        return out


class DilatedConvBackbone(nn.Module):
    """Multi-scale dilated depthwise-separable Conv1D backbone (A1, A2, A2-Large, A1-V2, optional BiGRU)."""

    def __init__(
        self,
        *,
        in_channels: int = FEATURE_DIM,
        channels: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        kernel_size: int = 7,
        expand: int = 2,
        dropout: float = 0.1,
        se_blocks: frozenset[int] = frozenset(),
        se_bottleneck: int = 16,
        global_ctx_blocks: frozenset[int] = frozenset(),
        global_ctx_bottleneck: int = 16,
        use_multiscale_stem: bool = False,
        use_aux_cleavage_head: bool = False,
        use_lupi_aux_heads: bool = False,
        num_states: int = NUM_CRF_STATES,
        bigru_hidden: int = 0,
    ) -> None:
        super().__init__()
        if bigru_hidden < 0 or bigru_hidden > PVTOPO_MAX_BIGRU_HIDDEN:
            raise ValueError(
                f"bigru_hidden must be in 0..={PVTOPO_MAX_BIGRU_HIDDEN}, got {bigru_hidden}"
            )
        self.in_channels = in_channels
        self.channels = channels
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = kernel_size
        self.expand = expand
        self.bigru_hidden = int(bigru_hidden)
        self.trunk_dim = 2 * self.bigru_hidden if self.bigru_hidden > 0 else channels
        self.num_states = num_states
        self.use_multiscale_stem = use_multiscale_stem
        self.use_aux_cleavage_head = use_aux_cleavage_head
        self.use_lupi_aux_heads = use_lupi_aux_heads

        if use_multiscale_stem:
            half = channels // 2
            self.stem_conv: nn.Conv1d | None = None
            self.stem_k3: nn.Conv1d | None = nn.Conv1d(in_channels, half, kernel_size=3, padding=1)
            self.stem_k9: nn.Conv1d | None = nn.Conv1d(
                in_channels, channels - half, kernel_size=9, padding=4
            )
        else:
            self.stem_conv = nn.Conv1d(in_channels, channels, kernel_size=5, padding=2)
            self.stem_k3 = None
            self.stem_k9 = None

        self.stem_ln = nn.LayerNorm(channels)
        self.stem_drop = SpatialChannelDropout1d(dropout)
        self.blocks = nn.ModuleList(
            [
                DilatedDepthwiseBlock(
                    channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    expand=expand,
                    dropout=dropout,
                    use_se=(idx in se_blocks),
                    se_bottleneck=se_bottleneck,
                    use_global_ctx=(idx in global_ctx_blocks),
                    global_ctx_bottleneck=global_ctx_bottleneck,
                )
                for idx, d in enumerate(self.dilations)
            ]
        )
        self.gru: nn.GRU | None = (
            nn.GRU(
                input_size=channels,
                hidden_size=self.bigru_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            if self.bigru_hidden > 0
            else None
        )
        self.out_ln = nn.LayerNorm(self.trunk_dim)
        self.head = nn.Linear(self.trunk_dim, num_states)
        self.aux_cleavage_head = nn.Linear(self.trunk_dim, 1) if use_aux_cleavage_head else None
        self.lupi_heads = LupiAuxHeads(self.trunk_dim) if use_lupi_aux_heads else None

    def forward_features(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        t_max = features.shape[1]
        valid_mask = make_valid_mask(lengths, t_max)
        mask_f = valid_mask.unsqueeze(-1).to(features.dtype)

        x_in = (features * mask_f).transpose(1, 2)
        if self.use_multiscale_stem:
            assert self.stem_k3 is not None and self.stem_k9 is not None
            x: Tensor = torch.cat([self.stem_k3(x_in), self.stem_k9(x_in)], dim=1).transpose(1, 2)
        else:
            assert self.stem_conv is not None
            x = self.stem_conv(x_in).transpose(1, 2)
        x = self.stem_drop(F.gelu(self.stem_ln(x))) * mask_f
        for block in self.blocks:
            x = block(x, valid_mask, mask_f)
        if self.gru is not None:
            x = _run_fused_exact_bidir_gru(self.gru, x, lengths, valid_mask).to(features.dtype)
        out_x: Tensor = self.out_ln(x) * mask_f
        return out_x, mask_f

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        x, mask_f = self.forward_features(features, lengths)
        out: Tensor = self.head(x) * mask_f
        return out

    def forward_with_aux(
        self, features: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor | None, LupiAuxLogits | None]:
        x, mask_f = self.forward_features(features, lengths)
        emissions: Tensor = self.head(x) * mask_f
        aux_logits: Tensor | None = (
            self.aux_cleavage_head(x).squeeze(-1) * mask_f.squeeze(-1)
            if self.aux_cleavage_head is not None
            else None
        )
        lupi_logits: LupiAuxLogits | None = (
            self.lupi_heads(x, mask_f) if self.lupi_heads is not None else None
        )
        return emissions, aux_logits, lupi_logits


def _run_fused_exact_bidir_gru(
    gru: nn.GRU,
    x: Tensor,
    lengths: Tensor,
    valid_mask: Tensor,
) -> Tensor:
    """Runs exact padding-free bidirectional GRU via fused oneDNN dense kernels (2.9x faster than packed).

    Reverses each sequence's valid `0..L-1` prefix so both forward and reverse directions start
    at `t = 0` with `h_0 = 0`, preventing padding bias contamination while avoiding PyTorch CPU's
    unfused `pack_padded_sequence` fallback. Preserves identical `nn.GRU` parameter names & math.
    """
    t_max = x.shape[1]
    if x.device.type != "cpu" or not gru.bidirectional or gru.num_layers != 1:
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.to("cpu"), batch_first=True, enforce_sorted=False
        )
        gru_out, _ = gru(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(
            gru_out, batch_first=True, total_length=t_max
        )
        return unpacked

    with torch.amp.autocast(device_type="cpu", enabled=False):
        x_f = x.float()
        b_sz, _, c_in = x_f.shape
        h0 = x_f.new_zeros((1, b_sz, gru.hidden_size))
        t_arange = torch.arange(t_max, device=x_f.device).unsqueeze(0)
        len_col = lengths.to(x_f.device).unsqueeze(1)
        rev_idx = torch.where(valid_mask, len_col - 1 - t_arange, t_arange)
        x_rev = torch.gather(x_f, 1, rev_idx.unsqueeze(-1).expand(-1, -1, c_in))

        w_fwd: tuple[Tensor, ...] = (
            cast(Tensor, gru.weight_ih_l0),
            cast(Tensor, gru.weight_hh_l0),
            cast(Tensor, gru.bias_ih_l0),
            cast(Tensor, gru.bias_hh_l0),
        )
        w_bwd: tuple[Tensor, ...] = (
            cast(Tensor, gru.weight_ih_l0_reverse),
            cast(Tensor, gru.weight_hh_l0_reverse),
            cast(Tensor, gru.bias_ih_l0_reverse),
            cast(Tensor, gru.bias_hh_l0_reverse),
        )
        y_fwd: Tensor
        y_bwd_rev: Tensor
        y_fwd, _ = torch._VF.gru(
            x_f, h0, w_fwd, True, 1, 0.0, gru.training, False, True
        )
        y_bwd_rev, _ = torch._VF.gru(
            x_rev, h0, w_bwd, True, 1, 0.0, gru.training, False, True
        )
        y_bwd = torch.gather(y_bwd_rev, 1, rev_idx.unsqueeze(-1).expand(-1, -1, gru.hidden_size))
        out = torch.cat([y_fwd, y_bwd], dim=-1)
        return out * valid_mask.unsqueeze(-1).to(out.dtype)


class ConvBiGruBackbone(nn.Module):
    """Multi-scale local Conv1D stem (k=3, 9) + 1-layer pack-padded Bidirectional GRU (B)."""

    def __init__(
        self,
        *,
        in_channels: int = FEATURE_DIM,
        stem_channels: int = 128,
        gru_hidden: int = 200,
        dropout: float = 0.1,
        use_aux_cleavage_head: bool = False,
        use_lupi_aux_heads: bool = False,
        num_states: int = NUM_CRF_STATES,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.dilations: tuple[int, ...] = ()
        self.num_states = num_states
        self.use_multiscale_stem = True
        self.use_aux_cleavage_head = use_aux_cleavage_head
        self.use_lupi_aux_heads = use_lupi_aux_heads
        half = stem_channels // 2
        self.stem_k3 = nn.Conv1d(in_channels, half, kernel_size=3, padding=1)
        self.stem_k9 = nn.Conv1d(in_channels, stem_channels - half, kernel_size=9, padding=4)
        self.stem_ln = nn.LayerNorm(stem_channels)
        self.stem_drop = SpatialChannelDropout1d(dropout)
        self.gru = nn.GRU(
            input_size=stem_channels,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        out_dim = gru_hidden * 2
        self.out_ln = nn.LayerNorm(out_dim)
        self.out_drop = SpatialChannelDropout1d(dropout)
        self.head = nn.Linear(out_dim, num_states)
        self.aux_cleavage_head = nn.Linear(out_dim, 1) if use_aux_cleavage_head else None
        self.lupi_heads = LupiAuxHeads(out_dim) if use_lupi_aux_heads else None

    def forward_features(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        t_max = features.shape[1]
        valid_mask = make_valid_mask(lengths, t_max)
        mask_f = valid_mask.unsqueeze(-1).to(features.dtype)

        x_in = (features * mask_f).transpose(1, 2)
        h = torch.cat([self.stem_k3(x_in), self.stem_k9(x_in)], dim=1).transpose(1, 2)
        h = self.stem_drop(F.gelu(self.stem_ln(h))) * mask_f

        unpacked = _run_fused_exact_bidir_gru(self.gru, h, lengths, valid_mask)
        unpacked = self.out_drop(F.gelu(self.out_ln(unpacked))) * mask_f
        return unpacked, mask_f

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        x, mask_f = self.forward_features(features, lengths)
        out: Tensor = self.head(x) * mask_f
        return out

    def forward_with_aux(
        self, features: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor | None, LupiAuxLogits | None]:
        x, mask_f = self.forward_features(features, lengths)
        emissions: Tensor = self.head(x) * mask_f
        aux_logits: Tensor | None = (
            self.aux_cleavage_head(x).squeeze(-1) * mask_f.squeeze(-1)
            if self.aux_cleavage_head is not None
            else None
        )
        lupi_logits: LupiAuxLogits | None = (
            self.lupi_heads(x, mask_f) if self.lupi_heads is not None else None
        )
        return emissions, aux_logits, lupi_logits


class ConvNeXtBiGruBackbone(nn.Module):
    """PVTOPO04 Hybrid: parallel k=3+k=9 stem + 4-block dilated ConvNeXt (d=1,2,4,8) + 1-layer thin BiGRU (h=128)."""

    def __init__(
        self,
        *,
        in_channels: int = FEATURE_DIM,
        channels: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        kernel_size: int = 7,
        expand: int = 2,
        gru_hidden: int = 128,
        dropout: float = 0.1,
        use_aux_cleavage_head: bool = False,
        use_lupi_aux_heads: bool = False,
        num_states: int = NUM_CRF_STATES,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = kernel_size
        self.expand = expand
        self.gru_hidden = gru_hidden
        self.num_states = num_states
        self.use_multiscale_stem = True
        self.use_aux_cleavage_head = use_aux_cleavage_head
        self.use_lupi_aux_heads = use_lupi_aux_heads

        half = channels // 2
        self.stem_k3 = nn.Conv1d(in_channels, half, kernel_size=3, padding=1)
        self.stem_k9 = nn.Conv1d(in_channels, channels - half, kernel_size=9, padding=4)
        self.stem_ln = nn.LayerNorm(channels)
        self.stem_drop = SpatialChannelDropout1d(dropout)

        self.blocks = nn.ModuleList(
            [
                DilatedDepthwiseBlock(
                    channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    expand=expand,
                    dropout=dropout,
                )
                for d in self.dilations
            ]
        )
        self.gru = nn.GRU(
            input_size=channels,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        out_dim = gru_hidden * 2
        self.out_ln = nn.LayerNorm(out_dim)
        self.out_drop = SpatialChannelDropout1d(dropout)
        self.head = nn.Linear(out_dim, num_states)
        self.aux_cleavage_head = nn.Linear(out_dim, 1) if use_aux_cleavage_head else None
        self.lupi_heads = LupiAuxHeads(out_dim) if use_lupi_aux_heads else None

    def forward_features(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        t_max = features.shape[1]
        valid_mask = make_valid_mask(lengths, t_max)
        mask_f = valid_mask.unsqueeze(-1).to(features.dtype)

        x_in = (features * mask_f).transpose(1, 2)
        x: Tensor = torch.cat([self.stem_k3(x_in), self.stem_k9(x_in)], dim=1).transpose(1, 2)
        x = self.stem_drop(F.gelu(self.stem_ln(x))) * mask_f
        for block in self.blocks:
            x = block(x, valid_mask, mask_f)

        unpacked = _run_fused_exact_bidir_gru(self.gru, x, lengths, valid_mask)
        unpacked = self.out_drop(F.gelu(self.out_ln(unpacked))) * mask_f
        return unpacked, mask_f

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        x, mask_f = self.forward_features(features, lengths)
        out: Tensor = self.head(x) * mask_f
        return out

    def forward_with_aux(
        self, features: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor | None, LupiAuxLogits | None]:
        x, mask_f = self.forward_features(features, lengths)
        emissions: Tensor = self.head(x) * mask_f
        aux_logits: Tensor | None = (
            self.aux_cleavage_head(x).squeeze(-1) * mask_f.squeeze(-1)
            if self.aux_cleavage_head is not None
            else None
        )
        lupi_logits: LupiAuxLogits | None = (
            self.lupi_heads(x, mask_f) if self.lupi_heads is not None else None
        )
        return emissions, aux_logits, lupi_logits


def compute_gold_cleavage_aux_loss(
    aux_logits: Tensor,
    gold_cleavage_targets: Tensor,
    lengths: Tensor,
    tier_weights: Tensor,
) -> Tensor:
    """Exact fp32 masked sequence-level CE strictly on HAS_GOLD269_CLEAVAGE rows (zero silver blur)."""
    with torch.amp.autocast(device_type=aux_logits.device.type, enabled=False):
        logits32 = aux_logits.to(torch.float32)
        valid_row = gold_cleavage_targets >= 0
        if not bool(valid_row.any().item()):
            return logits32.sum() * 0.0

        t_max = logits32.shape[1]
        valid_pos = make_valid_mask(lengths, t_max)
        masked_logits = logits32.masked_fill(~valid_pos, _NEG_POOL_FILL)

        sel_logits = masked_logits[valid_row]
        sel_targets = gold_cleavage_targets[valid_row].to(dtype=torch.long, device=logits32.device)
        sel_weights = tier_weights[valid_row].to(dtype=torch.float32, device=logits32.device)
        per_row_ce = F.cross_entropy(sel_logits, sel_targets, reduction="none")
        denom = tier_weights.to(dtype=torch.float32, device=logits32.device).sum().clamp_min(1.0e-8)
        return (sel_weights * per_row_ce).sum() / denom


def compute_nterm_orientation_aux_loss(
    emissions: Tensor,
    nterm_orient_targets: Tensor,
    tier_weights: Tensor,
) -> Tensor:
    """Exact fp32 auxiliary Inside(0)/Outside(1) CE on pre-TM1 oriented AlphaTM N-terminal loops."""
    with torch.amp.autocast(device_type=emissions.device.type, enabled=False):
        emit32 = emissions.to(torch.float32)
        valid_pos = nterm_orient_targets >= 0
        if not bool(valid_pos.any().item()):
            return emit32.sum() * 0.0

        logits_io = emit32[:, :, :2]  # [B, T, 2]: state 0 = Inside, state 1 = Outside (both 13 & 23 state!)
        targets = nterm_orient_targets.to(dtype=torch.long, device=emit32.device)
        safe_targets = targets.clamp_min(0)
        tok_ce = F.cross_entropy(
            logits_io.reshape(-1, 2),
            safe_targets.reshape(-1),
            reduction="none",
        ).reshape_as(targets)
        valid_f = valid_pos.to(dtype=torch.float32, device=emit32.device)
        row_counts = valid_f.sum(dim=1)
        has_row = row_counts > 0.0
        row_mean_ce = (tok_ce * valid_f).sum(dim=1) / row_counts.clamp_min(1.0)
        w = tier_weights.to(dtype=torch.float32, device=emit32.device)
        w_sel = torch.where(has_row, w, torch.zeros_like(w))
        denom = w.sum().clamp_min(1.0e-8)
        return (w_sel * row_mean_ce).sum() / denom


def compute_lupi_aux_loss(
    lupi_logits: LupiAuxLogits,
    dssp_targets: Tensor,  # [B, T] int64 (-100 ignore, 0..=2)
    hse_targets: Tensor,  # [B, T] float32
    state3di_targets: Tensor,  # [B, T] int64 (-100 ignore, 0..=19)
    lupi_mask: Tensor,  # [B, T] bool (True strictly where has_3d_col==1 AND 3D input was dropped/masked)
    tier_weights: Tensor,  # [B] float32
) -> Tensor:
    """Exact fp32 privileged LUPI aux loss masked strictly on dropped-3D valid-3D residues (INV-B4)."""
    dev = lupi_logits.dssp_logits.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        dssp32 = lupi_logits.dssp_logits.to(torch.float32)
        hse32 = lupi_logits.hse_pred.to(torch.float32)
        s3di32 = lupi_logits.state3di_logits.to(torch.float32)
        zero_anchor = (dssp32.sum() + hse32.sum() + s3di32.sum()) * 0.0

        mask_b = lupi_mask.to(device=dev, dtype=torch.bool)
        if not bool(mask_b.any().item()):
            return zero_anchor

        w = tier_weights.to(device=dev, dtype=torch.float32)
        w_denom = w.sum().clamp_min(1.0e-8)
        total_loss = zero_anchor
        active_terms = 0

        # 1. DSSP 3-class CE
        dssp_t = dssp_targets.to(device=dev, dtype=torch.long)
        dssp_valid = mask_b & (dssp_t != STATE_3DI_IGNORE_INDEX) & (dssp_t >= 0) & (dssp_t < 3)
        if bool(dssp_valid.any().item()):
            safe_dssp = torch.where(dssp_valid, dssp_t, torch.zeros_like(dssp_t))
            tok_ce = F.cross_entropy(
                dssp32.reshape(-1, 3), safe_dssp.reshape(-1), reduction="none"
            ).reshape_as(dssp_t)
            vf = dssp_valid.to(torch.float32)
            row_cnt = vf.sum(dim=1)
            row_mean = (tok_ce * vf).sum(dim=1) / row_cnt.clamp_min(1.0)
            w_sel = torch.where(row_cnt > 0.0, w, torch.zeros_like(w))
            total_loss = total_loss + (w_sel * row_mean).sum() / w_denom
            active_terms += 1

        # 2. HSE SmoothL1 regression
        hse_t = hse_targets.to(device=dev, dtype=torch.float32)
        hse_valid = mask_b & torch.isfinite(hse_t)
        if bool(hse_valid.any().item()):
            tok_hse = F.smooth_l1_loss(hse32, torch.where(hse_valid, hse_t, torch.zeros_like(hse_t)), beta=0.1, reduction="none")
            vf = hse_valid.to(torch.float32)
            row_cnt = vf.sum(dim=1)
            row_mean = (tok_hse * vf).sum(dim=1) / row_cnt.clamp_min(1.0)
            w_sel = torch.where(row_cnt > 0.0, w, torch.zeros_like(w))
            total_loss = total_loss + (w_sel * row_mean).sum() / w_denom
            active_terms += 1

        # 3. State3Di-v2 20-class CE
        s3di_t = state3di_targets.to(device=dev, dtype=torch.long)
        s3di_valid = (
            mask_b & (s3di_t != STATE_3DI_IGNORE_INDEX) & (s3di_t >= 0) & (s3di_t < NUM_STATE_3DI)
        )
        if bool(s3di_valid.any().item()):
            safe_3di = torch.where(s3di_valid, s3di_t, torch.zeros_like(s3di_t))
            tok_ce_3di = F.cross_entropy(
                s3di32.reshape(-1, NUM_STATE_3DI), safe_3di.reshape(-1), reduction="none"
            ).reshape_as(s3di_t)
            vf = s3di_valid.to(torch.float32)
            row_cnt = vf.sum(dim=1)
            row_mean = (tok_ce_3di * vf).sum(dim=1) / row_cnt.clamp_min(1.0)
            w_sel = torch.where(row_cnt > 0.0, w, torch.zeros_like(w))
            total_loss = total_loss + (w_sel * row_mean).sum() / w_denom
            active_terms += 1

        if active_terms == 0:
            return zero_anchor
        return total_loss / float(active_terms)


class TopoCrfModel(nn.Module):
    """Complete sorting, membrane topology & optional LOC10/MemAssoc4 model combining backbone + exact fp32 CRF."""

    def __init__(
        self,
        arch: ArchKind,
        backbone: nn.Module,
        grammar: CrfGrammar,
        *,
        min_tm_duration_aa: int = 1,
        use_tax_crf_bias: bool = False,
        use_loc10_head: bool = False,
        loc_head_bottleneck: int = PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
        loc_head_dropout: float = 0.0,
        use_loc_global_ctx: bool = False,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.backbone = backbone
        self.crf = PartialLabelCrf(
            grammar,
            min_tm_duration_aa=min_tm_duration_aa,
            use_tax_crf_bias=use_tax_crf_bias,
        )
        trunk_dim = int(
            getattr(
                backbone,
                "trunk_dim",
                getattr(backbone, "channels", 128),
            )
        )
        if isinstance(backbone, (ConvBiGruBackbone, ConvNeXtBiGruBackbone)):
            trunk_dim = backbone.gru.hidden_size * 2
        self.loc_head: Loc10MemAssocHead | None = (
            Loc10MemAssocHead(
                trunk_dim,
                bottleneck=loc_head_bottleneck,
                dropout=loc_head_dropout,
                use_global_ctx=use_loc_global_ctx,
            )
            if use_loc10_head
            else None
        )

    @property
    def min_tm_duration_aa(self) -> int:
        return self.crf.min_tm_duration_aa

    @property
    def in_channels(self) -> int:
        return int(getattr(self.backbone, "in_channels", FEATURE_DIM))

    @property
    def dilations(self) -> tuple[int, ...]:
        raw = getattr(self.backbone, "dilations", ())
        return tuple(int(d) for d in raw)

    @property
    def use_aux_cleavage_head(self) -> bool:
        return bool(getattr(self.backbone, "use_aux_cleavage_head", False))

    @property
    def use_multiscale_stem(self) -> bool:
        return bool(getattr(self.backbone, "use_multiscale_stem", False))

    @property
    def use_lupi_aux_heads(self) -> bool:
        return bool(getattr(self.backbone, "use_lupi_aux_heads", False))

    @property
    def use_latent_cs_crf(self) -> bool:
        return self.crf.grammar.is_latent23

    @property
    def use_tax_crf_bias(self) -> bool:
        return self.crf.use_tax_crf_bias

    @property
    def use_loc10_head(self) -> bool:
        return self.loc_head is not None

    @property
    def bigru_hidden(self) -> int:
        return int(getattr(self.backbone, "bigru_hidden", 0))

    @property
    def loc_head_bottleneck(self) -> int:
        return self.loc_head.bottleneck if self.loc_head is not None else 0

    @property
    def use_loc_global_ctx(self) -> bool:
        return self.loc_head.use_global_ctx if self.loc_head is not None else False

    def emit(self, features: Tensor, lengths: Tensor) -> Tensor:
        """Computes per-residue CRF emission logits [B, T, S] (0 aux-head FLOPs)."""
        out: Tensor = self.backbone(features, lengths)
        return out

    def emit_with_aux(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor | None]:
        """Computes (emissions [B, T, S], optional training-only aux cleavage logits [B, T])."""
        emissions, aux_logits, _ = self.emit_with_all_aux(features, lengths)
        return emissions, aux_logits

    def emit_with_all_aux(
        self, features: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor | None, LupiAuxLogits | None]:
        """Computes (emissions [B, T, S], optional aux cleavage logits, optional LUPI aux logits)."""
        if isinstance(self.backbone, (DilatedConvBackbone, ConvBiGruBackbone, ConvNeXtBiGruBackbone)):
            return self.backbone.forward_with_aux(features, lengths)
        return self.emit(features, lengths), None, None

    def forward_trunk_and_heads(
        self,
        features: Tensor,
        lengths: Tensor,
        lineage_tax6: Tensor | None = None,
        *,
        compute_aux: bool = False,
        detach_loc10_trunk: bool = False,
    ) -> tuple[Tensor, Tensor | None, LupiAuxLogits | None, Loc10HeadOutput | None]:
        """Runs shared trunk ONCE and evaluates CRF emissions, optional aux/LUPI heads, and decoupled LOC10 head."""
        if not isinstance(
            self.backbone, (DilatedConvBackbone, ConvBiGruBackbone, ConvNeXtBiGruBackbone)
        ):
            return self.emit(features, lengths), None, None, None
        h, mask_f = self.backbone.forward_features(features, lengths)
        emissions: Tensor = self.backbone.head(h) * mask_f
        aux_logits: Tensor | None = None
        lupi_logits: LupiAuxLogits | None = None
        if compute_aux:
            if self.backbone.aux_cleavage_head is not None:
                aux_logits = self.backbone.aux_cleavage_head(h).squeeze(-1) * mask_f.squeeze(-1)
            if self.backbone.lupi_heads is not None:
                lupi_logits = self.backbone.lupi_heads(h, mask_f)
        loc_out: Loc10HeadOutput | None = None
        if self.loc_head is not None:
            valid_mask = make_valid_mask(lengths, features.shape[1])
            tax_t = (
                lineage_tax6
                if lineage_tax6 is not None
                else torch.zeros((features.shape[0],), dtype=torch.long, device=features.device)
            )
            h_loc = h.detach() if detach_loc10_trunk else h
            loc_out = self.loc_head(h_loc, valid_mask, tax_t)
        return emissions, aux_logits, lupi_logits, loc_out

    def forward(
        self,
        features: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
        tier_weights: Tensor,
        *,
        lineage_tax6: Tensor | None = None,
    ) -> Tensor:
        emissions = self.emit(features, lengths)
        return self.crf.weighted_loss(
            emissions, label_masks, lengths, tier_weights, lineage_tax6=lineage_tax6
        )

    @torch.no_grad()
    def predict_viterbi(
        self,
        features: Tensor,
        lengths: Tensor,
        *,
        lineage_tax6: Tensor | None = None,
    ) -> list[list[int]]:
        emissions = self.emit(features, lengths)
        return self.crf.viterbi_decode(emissions, lengths, lineage_tax6=lineage_tax6)


def _resolve_dilations(
    default_dilations: tuple[int, ...],
    override: tuple[int, ...] | None,
) -> tuple[int, ...]:
    if override is None:
        return default_dilations
    resolved = tuple(int(d) for d in override)
    if not resolved or any(d < 1 for d in resolved):
        raise ValueError(f"dilations must be a non-empty tuple of positive ints, got {override!r}")
    return resolved


def build_model(
    arch: ArchKind,
    grammar: CrfGrammar,
    *,
    in_channels: int = FEATURE_DIM,
    dropout: float = 0.1,
    dilations: tuple[int, ...] | None = None,
    use_multiscale_stem: bool = False,
    use_aux_cleavage_head: bool = False,
    use_lupi_aux_heads: bool = False,
    min_tm_duration_aa: int = 1,
    use_tax_crf_bias: bool = False,
    use_loc10_head: bool = False,
    bigru_hidden: int = 0,
    loc_head_bottleneck: int = PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    loc_head_dropout: float = 0.0,
    use_loc_global_ctx: bool = False,
) -> TopoCrfModel:
    """Instantiates a candidate architecture with exact target param/FLOP budget."""
    if in_channels < 1:
        raise ValueError(f"in_channels must be >= 1, got {in_channels}")
    num_states = grammar.num_states
    eff_tax_bias = use_tax_crf_bias
    eff_loc10 = use_loc10_head
    backbone: nn.Module
    if arch is ArchKind.A1:
        backbone = DilatedConvBackbone(
            in_channels=in_channels,
            channels=128,
            dilations=_resolve_dilations((1, 2, 4, 8, 16, 32), dilations),
            kernel_size=7,
            expand=2,
            dropout=dropout,
            se_blocks=frozenset(),
            use_multiscale_stem=use_multiscale_stem,
            use_aux_cleavage_head=use_aux_cleavage_head,
            use_lupi_aux_heads=use_lupi_aux_heads,
            num_states=num_states,
        )
    elif arch in (ArchKind.A1_V2, ArchKind.A1_V2_LOC10, ArchKind.A1_V2_BIGRU_LOC10):
        resolved_d = _resolve_dilations((1, 2, 4, 8, 16, 32), dilations)
        ctx_blocks = frozenset(idx for idx in (1, 3, 5) if idx < len(resolved_d))
        eff_multiscale = True if arch in (ArchKind.A1_V2_LOC10, ArchKind.A1_V2_BIGRU_LOC10) else use_multiscale_stem
        if arch in (ArchKind.A1_V2_LOC10, ArchKind.A1_V2_BIGRU_LOC10):
            eff_tax_bias = True
            eff_loc10 = True
        eff_bigru = (
            (bigru_hidden if bigru_hidden > 0 else 64)
            if arch is ArchKind.A1_V2_BIGRU_LOC10
            else bigru_hidden
        )
        if arch is ArchKind.A1_V2_LOC10 and eff_bigru != 0:
            raise ValueError(
                f"ArchKind.A1_V2_LOC10 forbids bigru_hidden != 0 (got {eff_bigru}); "
                "use ArchKind.A1_V2_BIGRU_LOC10"
            )
        backbone = DilatedConvBackbone(
            in_channels=in_channels,
            channels=128,
            dilations=resolved_d,
            kernel_size=7,
            expand=2,
            dropout=dropout,
            se_blocks=frozenset(),
            global_ctx_blocks=ctx_blocks,
            global_ctx_bottleneck=16,
            use_multiscale_stem=eff_multiscale,
            use_aux_cleavage_head=use_aux_cleavage_head,
            use_lupi_aux_heads=use_lupi_aux_heads,
            num_states=num_states,
            bigru_hidden=eff_bigru,
        )
    elif arch is ArchKind.A2:
        backbone = DilatedConvBackbone(
            in_channels=in_channels,
            channels=128,
            dilations=_resolve_dilations((1, 2, 4, 8, 16, 32), dilations),
            kernel_size=7,
            expand=2,
            dropout=dropout,
            se_blocks=frozenset({1, 3, 5}),
            se_bottleneck=16,
            use_multiscale_stem=use_multiscale_stem,
            use_aux_cleavage_head=use_aux_cleavage_head,
            use_lupi_aux_heads=use_lupi_aux_heads,
            num_states=num_states,
        )
    elif arch is ArchKind.B:
        backbone = ConvBiGruBackbone(
            in_channels=in_channels,
            stem_channels=128,
            gru_hidden=200,
            dropout=dropout,
            use_aux_cleavage_head=use_aux_cleavage_head,
            use_lupi_aux_heads=use_lupi_aux_heads,
            num_states=num_states,
        )
    elif arch is ArchKind.A2_LARGE:
        backbone = DilatedConvBackbone(
            in_channels=in_channels,
            channels=192,
            dilations=_resolve_dilations((1, 2, 4, 8, 16, 32, 4), dilations),
            kernel_size=7,
            expand=2,
            dropout=dropout,
            se_blocks=frozenset({1, 3, 5, 6}),
            se_bottleneck=24,
            use_multiscale_stem=use_multiscale_stem,
            use_aux_cleavage_head=use_aux_cleavage_head,
            use_lupi_aux_heads=use_lupi_aux_heads,
            num_states=num_states,
        )
    elif arch is ArchKind.CONV_BIGRU:
        backbone = ConvNeXtBiGruBackbone(
            in_channels=in_channels,
            channels=128,
            dilations=_resolve_dilations((1, 2, 4, 8), dilations),
            kernel_size=7,
            expand=2,
            gru_hidden=128,
            dropout=dropout,
            use_aux_cleavage_head=use_aux_cleavage_head,
            use_lupi_aux_heads=use_lupi_aux_heads,
            num_states=num_states,
        )
    else:
        assert_never(arch)
    return TopoCrfModel(
        arch=arch,
        backbone=backbone,
        grammar=grammar,
        min_tm_duration_aa=min_tm_duration_aa,
        use_tax_crf_bias=eff_tax_bias,
        use_loc10_head=eff_loc10,
        loc_head_bottleneck=loc_head_bottleneck,
        loc_head_dropout=loc_head_dropout,
        use_loc_global_ctx=use_loc_global_ctx,
    )


def _is_training_only_aux_param(name: str) -> bool:
    return "aux_cleavage_head" in name or "lupi_heads" in name or "lupi_" in name


def count_parameters(model: nn.Module) -> int:
    """Returns exact total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_inference_parameters(model: nn.Module) -> int:
    """Returns exact inference parameter count (excluding training-only aux cleavage & LUPI heads)."""
    return sum(
        p.numel()
        for name, p in model.named_parameters()
        if p.requires_grad and not _is_training_only_aux_param(name)
    )


class ModelComputeBudgetDict(TypedDict):
    """Typed JSON representation of ModelComputeBudget."""

    arch: str
    in_channels: int
    seq_len: int
    inference_params: int
    total_params: int
    aux_only_params: int
    fp32_inference_bytes: int
    fp32_inference_kib: float
    mflops_k1: float
    flops_ratio_vs_v1_a1: float
    params_ratio_vs_v1_a1: float


@dataclass(frozen=True, slots=True)
class ModelComputeBudget:
    """Exact fp32 inference parameter, byte, and L=seq_len K=1 MFLOPs compute budget."""

    arch: str
    in_channels: int
    seq_len: int
    inference_params: int
    total_params: int
    aux_only_params: int
    fp32_inference_bytes: int
    mflops_k1: float
    flops_ratio_vs_v1_a1: float
    params_ratio_vs_v1_a1: float

    def to_dict(self) -> ModelComputeBudgetDict:
        return {
            "arch": self.arch,
            "in_channels": self.in_channels,
            "seq_len": self.seq_len,
            "inference_params": self.inference_params,
            "total_params": self.total_params,
            "aux_only_params": self.aux_only_params,
            "fp32_inference_bytes": self.fp32_inference_bytes,
            "fp32_inference_kib": self.fp32_inference_bytes / 1024.0,
            "mflops_k1": self.mflops_k1,
            "flops_ratio_vs_v1_a1": self.flops_ratio_vs_v1_a1,
            "params_ratio_vs_v1_a1": self.params_ratio_vs_v1_a1,
        }


def compute_model_flops_and_budget(
    model: TopoCrfModel,
    *,
    seq_len: int = 400,
) -> ModelComputeBudget:
    """Computes exact fp32 inference FLOPs (2 FLOPs/MAC) for L=seq_len, K=1 (0 aux/LUPI FLOPs)."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    total_params = count_parameters(model)
    inf_params = count_inference_parameters(model)
    aux_params = total_params - inf_params

    bb = model.backbone
    flops = 0.0
    if isinstance(bb, DilatedConvBackbone):
        c = bb.channels
        exp_c = c * bb.expand
        if bb.use_multiscale_stem:
            assert bb.stem_k3 is not None and bb.stem_k9 is not None
            flops += 2.0 * seq_len * bb.in_channels * bb.stem_k3.out_channels * 3
            flops += 2.0 * seq_len * bb.in_channels * bb.stem_k9.out_channels * 9
        else:
            flops += 2.0 * seq_len * bb.in_channels * c * 5
        for blk in bb.blocks:
            assert isinstance(blk, DilatedDepthwiseBlock)
            flops += 2.0 * seq_len * c * bb.kernel_size
            flops += 2.0 * seq_len * c * exp_c
            flops += 2.0 * seq_len * exp_c * c
            if blk.se is not None:
                b_se = blk.se.bottleneck
                flops += 2.0 * (3 * c * b_se + b_se * c) + seq_len * c
            if blk.global_ctx is not None:
                b_gc = blk.global_ctx.bottleneck
                flops += 2.0 * (2 * c * b_gc + b_gc * (2 * c)) + 2.0 * seq_len * c
        if bb.gru is not None:
            h_gru = bb.gru.hidden_size
            flops += 2.0 * seq_len * 2 * 3 * (c * h_gru + h_gru * h_gru)
        flops += 2.0 * seq_len * bb.trunk_dim * bb.num_states
    elif isinstance(bb, ConvBiGruBackbone):
        half = bb.stem_k3.out_channels
        rest = bb.stem_k9.out_channels
        stem_c = half + rest
        h = bb.gru.hidden_size
        flops += 2.0 * seq_len * bb.in_channels * half * 3
        flops += 2.0 * seq_len * bb.in_channels * rest * 9
        flops += 2.0 * seq_len * 2 * 3 * (stem_c * h + h * h)
        flops += 2.0 * seq_len * (2 * h) * bb.num_states
    elif isinstance(bb, ConvNeXtBiGruBackbone):
        c = bb.channels
        exp_c = c * bb.expand
        half = bb.stem_k3.out_channels
        rest = bb.stem_k9.out_channels
        h = bb.gru.hidden_size
        flops += 2.0 * seq_len * bb.in_channels * half * 3
        flops += 2.0 * seq_len * bb.in_channels * rest * 9
        for _blk in bb.blocks:
            flops += 2.0 * seq_len * c * bb.kernel_size
            flops += 2.0 * seq_len * c * exp_c
            flops += 2.0 * seq_len * exp_c * c
        flops += 2.0 * seq_len * 2 * 3 * (c * h + h * h)
        flops += 2.0 * seq_len * (2 * h) * bb.num_states
    else:
        raise ValueError(f"Unsupported backbone for FLOP accounting: {type(bb).__name__}")

    if model.loc_head is not None:
        d_tr = model.loc_head.in_dim
        bn_loc = model.loc_head.bottleneck
        flops += 2.0 * seq_len * d_tr * PVTOPO_NUM_LOC_CLASSES  # attn_proj
        flops += 2.0 * seq_len * d_tr * PVTOPO_NUM_LOC_CLASSES  # attention pooling
        flops += 2.0 * PVTOPO_NUM_LOC_CLASSES * ((d_tr + LINEAGE_TAX6_CHANNELS) * bn_loc + bn_loc)
        flops += 2.0 * ((2 * d_tr + LINEAGE_TAX6_CHANNELS) * bn_loc + bn_loc * PVTOPO_NUM_MEM_ASSOC)

    mflops = flops * 1.0e-6
    ref_mflops = V1_A1_L400_MFLOPS * (float(seq_len) / 400.0)
    return ModelComputeBudget(
        arch=model.arch.value,
        in_channels=model.in_channels,
        seq_len=seq_len,
        inference_params=inf_params,
        total_params=total_params,
        aux_only_params=aux_params,
        fp32_inference_bytes=inf_params * 4,
        mflops_k1=mflops,
        flops_ratio_vs_v1_a1=mflops / ref_mflops,
        params_ratio_vs_v1_a1=float(inf_params) / float(V1_A1_NUM_PARAMS),
    )
