# SPDX-License-Identifier: AGPL-3.0-or-later
"""Four strictly length-invariant neural architectures (A1, A2, B, A2-Large) + 13-state CRF."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .constants import ArchKind, FEATURE_DIM, NUM_CRF_STATES
from .crf import CrfGrammar, PartialLabelCrf

_NEG_POOL_FILL = -1.0e9


def make_valid_mask(lengths: Tensor, t_max: int) -> Tensor:
    """Returns boolean valid-residue mask [B, T_max]."""
    steps = torch.arange(t_max, device=lengths.device)
    return steps.unsqueeze(0) < lengths.unsqueeze(1)


class LengthInvariantSEGate(nn.Module):
    """Length-invariant Squeeze-Excitation gate: Global Max + N-term (0..80 aa) Mean/Max Pool."""

    def __init__(self, channels: int, bottleneck: int = 16, nterm_window: int = 80) -> None:
        super().__init__()
        self.channels = channels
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
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Linear(channels * expand, channels)
        self.se = LengthInvariantSEGate(channels, bottleneck=se_bottleneck) if use_se else None

    def forward(self, x: Tensor, valid_mask: Tensor, mask_f: Tensor) -> Tensor:
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.ln(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        h = h * mask_f
        if self.se is not None:
            h = self.se(h, valid_mask)
        return (x + h) * mask_f


class DilatedConvBackbone(nn.Module):
    """Multi-scale dilated depthwise-separable Conv1D backbone (A1, A2, A2-Large)."""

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
        num_states: int = NUM_CRF_STATES,
    ) -> None:
        super().__init__()
        self.stem_conv = nn.Conv1d(in_channels, channels, kernel_size=5, padding=2)
        self.stem_ln = nn.LayerNorm(channels)
        self.stem_drop = nn.Dropout(dropout)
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
                )
                for idx, d in enumerate(dilations)
            ]
        )
        self.out_ln = nn.LayerNorm(channels)
        self.head = nn.Linear(channels, num_states)

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        t_max = features.shape[1]
        valid_mask = make_valid_mask(lengths, t_max)
        mask_f = valid_mask.unsqueeze(-1).to(features.dtype)

        x = features * mask_f
        x = self.stem_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.stem_drop(F.gelu(self.stem_ln(x))) * mask_f
        for block in self.blocks:
            x = block(x, valid_mask, mask_f)
        x = self.out_ln(x) * mask_f
        return self.head(x) * mask_f


class ConvBiGruBackbone(nn.Module):
    """Multi-scale local Conv1D stem (k=3, 9) + 1-layer pack-padded Bidirectional GRU (B)."""

    def __init__(
        self,
        *,
        in_channels: int = FEATURE_DIM,
        stem_channels: int = 128,
        gru_hidden: int = 200,
        dropout: float = 0.1,
        num_states: int = NUM_CRF_STATES,
    ) -> None:
        super().__init__()
        half = stem_channels // 2
        self.stem_k3 = nn.Conv1d(in_channels, half, kernel_size=3, padding=1)
        self.stem_k9 = nn.Conv1d(in_channels, stem_channels - half, kernel_size=9, padding=4)
        self.stem_ln = nn.LayerNorm(stem_channels)
        self.stem_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=stem_channels,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_ln = nn.LayerNorm(gru_hidden * 2)
        self.out_drop = nn.Dropout(dropout)
        self.head = nn.Linear(gru_hidden * 2, num_states)

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        t_max = features.shape[1]
        valid_mask = make_valid_mask(lengths, t_max)
        mask_f = valid_mask.unsqueeze(-1).to(features.dtype)

        x_in = (features * mask_f).transpose(1, 2)
        h3 = self.stem_k3(x_in)
        h9 = self.stem_k9(x_in)
        h = torch.cat([h3, h9], dim=1).transpose(1, 2)
        h = self.stem_drop(F.gelu(self.stem_ln(h))) * mask_f

        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths.to("cpu"), batch_first=True, enforce_sorted=False
        )
        gru_out, _ = self.gru(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(
            gru_out, batch_first=True, total_length=t_max
        )
        unpacked = self.out_drop(F.gelu(self.out_ln(unpacked))) * mask_f
        return self.head(unpacked) * mask_f


class TopoCrfModel(nn.Module):
    """Complete sorting & membrane topology model combining backbone + exact fp32 CRF."""

    def __init__(self, arch: ArchKind, backbone: nn.Module, grammar: CrfGrammar) -> None:
        super().__init__()
        self.arch = arch
        self.backbone = backbone
        self.crf = PartialLabelCrf(grammar)

    def emit(self, features: Tensor, lengths: Tensor) -> Tensor:
        """Computes per-residue CRF emission logits [B, T, 13]."""
        return self.backbone(features, lengths)

    def forward(
        self,
        features: Tensor,
        label_masks: Tensor,
        lengths: Tensor,
        tier_weights: Tensor,
    ) -> Tensor:
        emissions = self.emit(features, lengths)
        return self.crf.weighted_loss(emissions, label_masks, lengths, tier_weights)

    @torch.no_grad()
    def predict_viterbi(self, features: Tensor, lengths: Tensor) -> list[list[int]]:
        emissions = self.emit(features, lengths)
        return self.crf.viterbi_decode(emissions, lengths)


def build_model(
    arch: ArchKind,
    grammar: CrfGrammar,
    *,
    dropout: float = 0.1,
) -> TopoCrfModel:
    """Instantiates one of the 4 Stage-1 candidate architectures with exact target param budget."""
    if arch is ArchKind.A1:
        backbone: nn.Module = DilatedConvBackbone(
            channels=128,
            dilations=(1, 2, 4, 8, 16, 32),
            kernel_size=7,
            expand=2,
            dropout=dropout,
            se_blocks=frozenset(),
        )
    elif arch is ArchKind.A2:
        backbone = DilatedConvBackbone(
            channels=128,
            dilations=(1, 2, 4, 8, 16, 32),
            kernel_size=7,
            expand=2,
            dropout=dropout,
            se_blocks=frozenset({1, 3, 5}),
            se_bottleneck=16,
        )
    elif arch is ArchKind.B:
        backbone = ConvBiGruBackbone(
            stem_channels=128,
            gru_hidden=200,
            dropout=dropout,
        )
    elif arch is ArchKind.A2_LARGE:
        backbone = DilatedConvBackbone(
            channels=192,
            dilations=(1, 2, 4, 8, 16, 32, 4),
            kernel_size=7,
            expand=2,
            dropout=dropout,
            se_blocks=frozenset({1, 3, 5, 6}),
            se_bottleneck=24,
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return TopoCrfModel(arch=arch, backbone=backbone, grammar=grammar)


def count_parameters(model: nn.Module) -> int:
    """Returns exact total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
