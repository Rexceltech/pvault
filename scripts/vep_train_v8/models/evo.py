# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone `PVVEP08` `EvoTowerV6` (`4L d=160`, `238D` with pure-`LW-I-7` `#34`, optional `hopfield_rank=0`, optional `91D` BLOSUM62 PCA-4, `0` aux heads)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..constants import (
    EVO_V6_MODEL_ARCH,
    EVO_V8_OFF_BOLTZ_B4,
    EVO_V8_OFF_BOLTZ_B16,
    EVO_V8_OFF_CLADE_DEPTH,
    EVO_V8_OFF_CLADE_JUMP,
    EVO_V8_OFF_DH,
    EVO_V8_OFF_E_IND,
    EVO_V8_OFF_GAUSS_DCA_SUMMARY,
    EVO_V8_OFF_HAS_MSA_COL,
    EVO_V8_OFF_JSD,
    EVO_V8_OFF_SCALARS,
    EVO_V8_OFF_SHELL_NEFF,
    EVO_V8_OFF_SHELL_PRES,
    EVO_V8_OFF_TIER_NEFF,
    NUM_AA_CHANNELS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_PHYLO_SHELLS_V4,
    PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN,
    PVVEP08_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP08_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP08_DEFAULT_CTMC_K,
    PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP08_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP08_DEFAULT_HOPFIELD_RANK,
    PVVEP08_DEFAULT_J_LOW_RANK,
    PVVEP08_DEFAULT_JS_SHRINK_K,
    PVVEP08_DEFAULT_LN_EPS,
    PVVEP08_DEFAULT_PSSM_SKIP_EPS,
    PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP08_DEFAULT_PSSM_SKIP_MAX_SCALE,
    PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    PVVEP08_EVO_DEFAULT_D_MODEL,
    PVVEP08_EVO_DEFAULT_K_NEIGHBORS,
    PVVEP08_EVO_DEFAULT_NUM_LAYERS,
    PVVEP08_EVO_NODE_IN_DIM,
    PVVEP08_EVO_SKIP_GATE_IN_DIM,
    VEP_DEFAULT_MAX_REL_POS,
    TowerKind,
    compute_evo_v6_edge_in_dim,
)
from ..data.batching import EvoV6Batch, EvoV6PackedBatch, EvoV6PaddedBatch
from .evo_skips import (
    apply_sym_expm_gamma4_matvec,
    build_blosum62_ctmc_init,
    build_ctmc_offdiag_buffers,
    build_ctmc_pi_and_m,
    compute_active_tier_neff_packed,
    compute_active_tier_neff_padded,
    compute_evo_v6_edge_features_packed_torch,
    compute_evo_v6_edge_features_torch,
    compute_yang_gamma4_rates_lut,
    get_yang_gamma4_lut_cpu,
)
from .layers import (
    EdgeGatedMpnnLayer,
    Fp32LayerNorm,
    MpnnLayerConfig,
    TowerOutput,
    TriuSymSkewIndex,
    build_flat_edge_idx,
    mpnn_layer_forward_packed,
    scatter_canonical_j_to_dense_masked,
)


@dataclass(frozen=True, slots=True)
class EvoV6Config:
    """BLIS-aligned configuration for standalone `PVVEP08` `EvoTowerV6` (`4L d=160, 218D, 75/91D`)."""

    hidden_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL
    msg_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL * 2
    ffn_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL * 4
    j_head_hidden: int = PVVEP08_EVO_DEFAULT_D_MODEL * 2
    global_ctx_bottleneck: int = 16
    num_layers: int = PVVEP08_EVO_DEFAULT_NUM_LAYERS
    k_neighbors: int = PVVEP08_EVO_DEFAULT_K_NEIGHBORS
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS
    dropout: float = 0.1
    ln_eps: float = PVVEP08_DEFAULT_LN_EPS
    j_low_rank: int = PVVEP08_DEFAULT_J_LOW_RANK
    hopfield_rank: int = PVVEP08_DEFAULT_HOPFIELD_RANK
    pssm_skip_eps: float = PVVEP08_DEFAULT_PSSM_SKIP_EPS
    pssm_skip_max_scale: float = PVVEP08_DEFAULT_PSSM_SKIP_MAX_SCALE
    pssm_skip_hidden: int = PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN
    clade_skip_max_scale: float = PVVEP08_DEFAULT_CLADE_SKIP_MAX_SCALE
    clade_skip_hidden: int = PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN
    boltz_skip_max_scale: float = PVVEP08_DEFAULT_BOLTZ_SKIP_MAX_SCALE
    boltz_skip_hidden: int = PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN
    use_gauss_dca_skip: bool = False
    gauss_dca_skip_hidden: int = PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN
    gauss_dca_skip_max_scale: float = PVVEP08_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE
    ctmc_k: float = PVVEP08_DEFAULT_CTMC_K
    js_shrink_k: float = PVVEP08_DEFAULT_JS_SHRINK_K
    use_blosum_pca4_edge: bool = False

    def __post_init__(self) -> None:
        if not (1 <= int(self.j_low_rank) <= NUM_AA_CHANNELS):
            raise ValueError(f"EvoV6Config.j_low_rank must be in 1..={NUM_AA_CHANNELS}, got {self.j_low_rank}")
        if not (0 <= int(self.hopfield_rank) <= 8):
            raise ValueError(f"EvoV6Config.hopfield_rank must be in 0..=8, got {self.hopfield_rank}")

    @classmethod
    def for_hidden_dim(
        cls, hidden_dim: int = PVVEP08_EVO_DEFAULT_D_MODEL, *, num_layers: int = PVVEP08_EVO_DEFAULT_NUM_LAYERS,
        k_neighbors: int = PVVEP08_EVO_DEFAULT_K_NEIGHBORS, max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
        dropout: float = 0.1, j_low_rank: int = PVVEP08_DEFAULT_J_LOW_RANK,
        hopfield_rank: int = PVVEP08_DEFAULT_HOPFIELD_RANK, use_gauss_dca_skip: bool = False,
        use_blosum_pca4_edge: bool = False, ctmc_k: float = PVVEP08_DEFAULT_CTMC_K,
        js_shrink_k: float = PVVEP08_DEFAULT_JS_SHRINK_K,
    ) -> EvoV6Config:
        return cls(
            hidden_dim=hidden_dim, msg_dim=hidden_dim * 2, ffn_dim=hidden_dim * 4, j_head_hidden=hidden_dim * 2,
            num_layers=num_layers, k_neighbors=k_neighbors, max_rel_pos=max_rel_pos, dropout=dropout,
            j_low_rank=j_low_rank, hopfield_rank=hopfield_rank, use_gauss_dca_skip=use_gauss_dca_skip,
            use_blosum_pca4_edge=use_blosum_pca4_edge, ctmc_k=ctmc_k, js_shrink_k=js_shrink_k,
        )

    @property
    def node_in_dim(self) -> int:
        return PVVEP08_EVO_NODE_IN_DIM

    @property
    def edge_in_dim(self) -> int:
        return compute_evo_v6_edge_in_dim(self.max_rel_pos, use_blosum_pca4=self.use_blosum_pca4_edge)

    @property
    def model_arch(self) -> str:
        return EVO_V6_MODEL_ARCH

    def as_mpnn_cfg(self) -> MpnnLayerConfig:
        return MpnnLayerConfig(self.hidden_dim, self.msg_dim, self.ffn_dim, self.global_ctx_bottleneck, self.dropout, self.ln_eps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_arch": EVO_V6_MODEL_ARCH, "tower_kind": TowerKind.EVO_V6.value,
            "hidden_dim": self.hidden_dim, "msg_dim": self.msg_dim, "ffn_dim": self.ffn_dim,
            "j_head_hidden": self.j_head_hidden, "global_ctx_bottleneck": self.global_ctx_bottleneck,
            "num_layers": self.num_layers, "k_neighbors": self.k_neighbors, "max_rel_pos": self.max_rel_pos,
            "dropout": float(self.dropout), "ln_eps": float(self.ln_eps),
            "j_low_rank": self.j_low_rank, "hopfield_rank": self.hopfield_rank,
            "pssm_skip_eps": float(self.pssm_skip_eps), "pssm_skip_max_scale": float(self.pssm_skip_max_scale),
            "pssm_skip_hidden": self.pssm_skip_hidden, "clade_skip_max_scale": float(self.clade_skip_max_scale),
            "clade_skip_hidden": self.clade_skip_hidden, "boltz_skip_max_scale": float(self.boltz_skip_max_scale),
            "boltz_skip_hidden": self.boltz_skip_hidden, "use_gauss_dca_skip": bool(self.use_gauss_dca_skip),
            "gauss_dca_skip_hidden": self.gauss_dca_skip_hidden,
            "gauss_dca_skip_max_scale": float(self.gauss_dca_skip_max_scale),
            "ctmc_k": float(self.ctmc_k), "js_shrink_k": float(self.js_shrink_k),
            "use_blosum_pca4_edge": bool(self.use_blosum_pca4_edge),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvoV6Config:
        return cls(
            hidden_dim=int(data["hidden_dim"]), msg_dim=int(data["msg_dim"]), ffn_dim=int(data["ffn_dim"]),
            j_head_hidden=int(data["j_head_hidden"]), global_ctx_bottleneck=int(data["global_ctx_bottleneck"]),
            num_layers=int(data.get("num_layers", PVVEP08_EVO_DEFAULT_NUM_LAYERS)),
            k_neighbors=int(data.get("k_neighbors", PVVEP08_EVO_DEFAULT_K_NEIGHBORS)),
            max_rel_pos=int(data.get("max_rel_pos", VEP_DEFAULT_MAX_REL_POS)),
            dropout=float(data.get("dropout", 0.1)), ln_eps=float(data.get("ln_eps", PVVEP08_DEFAULT_LN_EPS)),
            j_low_rank=int(data.get("j_low_rank", PVVEP08_DEFAULT_J_LOW_RANK)),
            hopfield_rank=int(data.get("hopfield_rank", PVVEP08_DEFAULT_HOPFIELD_RANK)),
            pssm_skip_eps=float(data.get("pssm_skip_eps", PVVEP08_DEFAULT_PSSM_SKIP_EPS)),
            pssm_skip_max_scale=float(data.get("pssm_skip_max_scale", PVVEP08_DEFAULT_PSSM_SKIP_MAX_SCALE)),
            pssm_skip_hidden=int(data.get("pssm_skip_hidden", PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN)),
            clade_skip_max_scale=float(data.get("clade_skip_max_scale", PVVEP08_DEFAULT_CLADE_SKIP_MAX_SCALE)),
            clade_skip_hidden=int(data.get("clade_skip_hidden", PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN)),
            boltz_skip_max_scale=float(data.get("boltz_skip_max_scale", PVVEP08_DEFAULT_BOLTZ_SKIP_MAX_SCALE)),
            boltz_skip_hidden=int(data.get("boltz_skip_hidden", PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN)),
            use_gauss_dca_skip=bool(data.get("use_gauss_dca_skip", False)),
            gauss_dca_skip_hidden=int(data.get("gauss_dca_skip_hidden", PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN)),
            gauss_dca_skip_max_scale=float(data.get("gauss_dca_skip_max_scale", PVVEP08_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE)),
            ctmc_k=float(data.get("ctmc_k", PVVEP08_DEFAULT_CTMC_K)),
            js_shrink_k=float(data.get("js_shrink_k", PVVEP08_DEFAULT_JS_SHRINK_K)),
            use_blosum_pca4_edge=bool(data.get("use_blosum_pca4_edge", False)),
        )


class EvoTowerV6(nn.Module):
    """Standalone `PVVEP08` `EvoTowerV6` (`4L d=160`, clean `218D`, SymInt-clean packed/padded forward, `0` aux heads)."""

    _ctmc_offdiag_idx: Tensor
    _ctmc_offdiag_mask: Tensor
    _yang_gamma4_lut: Tensor

    def __init__(self, cfg: EvoV6Config | None = None) -> None:
        super().__init__()
        self.cfg = EvoV6Config() if cfg is None else cfg
        d, eps, r = self.cfg.hidden_dim, self.cfg.ln_eps, int(self.cfg.j_low_rank)
        mpnn_cfg = self.cfg.as_mpnn_cfg()
        self.node_proj = nn.Linear(self.cfg.node_in_dim, d)
        self.node_ln = Fp32LayerNorm(d, eps=eps)
        self.edge_proj = nn.Linear(self.cfg.edge_in_dim, d)
        self.edge_ln = Fp32LayerNorm(d, eps=eps)
        self.layers = nn.ModuleList([EdgeGatedMpnnLayer(mpnn_cfg) for _ in range(self.cfg.num_layers)])
        self.out_node_ln = Fp32LayerNorm(d, eps=eps)
        self.out_edge_ln = Fp32LayerNorm(d, eps=eps)

        self.head_h = nn.Linear(d, NUM_AA_CHANNELS)
        self.head_j1 = nn.Linear(d, self.cfg.j_head_hidden)
        self.j_u = nn.Parameter(torch.randn(NUM_AA_CHANNELS, r) * (float(r) ** -0.5))
        self.head_c_sym = nn.Linear(self.cfg.j_head_hidden, (r * (r + 1)) // 2, bias=True)
        anti_dim = (r * (r - 1)) // 2
        self.head_c_anti: nn.Linear | None = nn.Linear(self.cfg.j_head_hidden, anti_dim, bias=False) if anti_dim > 0 else None
        self.triu_r = TriuSymSkewIndex(r)

        r_phy = int(self.cfg.hopfield_rank)
        self.head_hopfield: nn.Linear | None = nn.Linear(d, NUM_AA_CHANNELS * r_phy) if r_phy > 0 else None
        self.hopfield_gamma_raw: nn.Parameter | None = nn.Parameter(torch.full((r_phy,), -2.0)) if r_phy > 0 else None
        self.head_indel_hmm = nn.Linear(d, NUM_INDEL_HMM_CHANNELS)
        self.head_ins_aa = nn.Linear(d, NUM_AA_CHANNELS)

        self.pssm_shell_logits = nn.Parameter(torch.zeros(NUM_PHYLO_SHELLS_V4))
        self.pssm_gate_fc1 = nn.Linear(PVVEP08_EVO_SKIP_GATE_IN_DIM, self.cfg.pssm_skip_hidden)
        self.pssm_gate_fc2 = nn.Linear(self.cfg.pssm_skip_hidden, 1)
        nn.init.constant_(self.pssm_gate_fc2.bias, -1.1)

        pi_init, s_raw_init = build_blosum62_ctmc_init()
        self.ctmc_pi_logits = nn.Parameter(pi_init)
        self.ctmc_s_raw_sym = nn.Parameter(s_raw_init)
        self.ctmc_alpha_raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.9)), dtype=torch.float32))
        self.ctmc_tau = nn.Parameter(torch.tensor([math.log(math.expm1(1.0)), 0.0, 0.0], dtype=torch.float32))
        off_idx, off_mask = build_ctmc_offdiag_buffers()
        self.register_buffer("_ctmc_offdiag_idx", off_idx, persistent=False)
        self.register_buffer("_ctmc_offdiag_mask", off_mask, persistent=False)
        self.register_buffer("_yang_gamma4_lut", get_yang_gamma4_lut_cpu(), persistent=False)

        self.clade_gate_fc1 = nn.Linear(PVVEP08_EVO_SKIP_GATE_IN_DIM, self.cfg.clade_skip_hidden)
        self.clade_gate_fc2 = nn.Linear(self.cfg.clade_skip_hidden, 2)
        nn.init.zeros_(self.clade_gate_fc2.bias)

        self.boltz_gate_fc1 = nn.Linear(PVVEP08_EVO_SKIP_GATE_IN_DIM, self.cfg.boltz_skip_hidden)
        self.boltz_gate_fc2 = nn.Linear(self.cfg.boltz_skip_hidden, PVVEP08_EVO_BOLTZ_GATE_OUT_DIM)
        nn.init.constant_(self.boltz_gate_fc2.bias, -1.1)

        if self.cfg.use_gauss_dca_skip:
            self.gauss_dca_gate_fc1: nn.Linear | None = nn.Linear(PVVEP08_EVO_SKIP_GATE_IN_DIM, self.cfg.gauss_dca_skip_hidden)
            self.gauss_dca_gate_fc2: nn.Linear | None = nn.Linear(self.cfg.gauss_dca_skip_hidden, 1)
            nn.init.constant_(self.gauss_dca_gate_fc2.bias, -1.1)
        else:
            self.gauss_dca_gate_fc1 = None
            self.gauss_dca_gate_fc2 = None

    def _compute_site_skips(self, nf32: Tensor, res_mask: Tensor, neff_col: Tensor) -> tuple[Tensor, Tensor]:
        with torch.amp.autocast(device_type=nf32.device.type, enabled=False):
            rm = res_mask.to(torch.bool)
            has_col = nf32[..., EVO_V8_OFF_HAS_MSA_COL] > 0.5
            sh_pres = nf32[..., EVO_V8_OFF_SHELL_PRES : EVO_V8_OFF_SHELL_PRES + NUM_PHYLO_SHELLS_V4] > 0.5
            pair_pres = (sh_pres[..., :-1] & sh_pres[..., 1:]).to(torch.float32)
            pair_cnt = pair_pres.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mean_jsd = (nf32[..., EVO_V8_OFF_JSD : EVO_V8_OFF_JSD + 4] * pair_pres).sum(dim=-1, keepdim=True) / pair_cnt
            mean_dh = (nf32[..., EVO_V8_OFF_DH : EVO_V8_OFF_DH + 4] * pair_pres).sum(dim=-1, keepdim=True) / pair_cnt
            gate_in = torch.cat((
                nf32[..., EVO_V8_OFF_SHELL_NEFF : EVO_V8_OFF_SHELL_NEFF + NUM_PHYLO_SHELLS_V4],
                nf32[..., EVO_V8_OFF_TIER_NEFF : EVO_V8_OFF_TIER_NEFF + 1],
                nf32[..., EVO_V8_OFF_SCALARS : EVO_V8_OFF_SCALARS + 1],
                nf32[..., EVO_V8_OFF_SCALARS + 2 : EVO_V8_OFF_SCALARS + 3],
                mean_jsd, mean_dh,
            ), dim=-1)

            lead = nf32.shape[:-1]
            shells_sq = nf32[..., : NUM_PHYLO_SHELLS_V4 * NUM_AA_CHANNELS].reshape(*lead, NUM_PHYLO_SHELLS_V4, NUM_AA_CHANNELS)
            shells = (shells_sq * shells_sq).clamp_min(0.0)
            sh_logits = self.pssm_shell_logits.to(torch.float32).view(*([1] * len(lead)), NUM_PHYLO_SHELLS_V4)
            masked_l = torch.where(sh_pres, sh_logits.expand(*lead, NUM_PHYLO_SHELLS_V4), torch.full((*lead, NUM_PHYLO_SHELLS_V4), -1.0e9, device=nf32.device, dtype=torch.float32))
            w_sh = F.softmax(masked_l, dim=-1) * sh_pres.to(torch.float32)
            w_sh = w_sh / w_sh.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
            p_bar = (shells * w_sh.unsqueeze(-1)).sum(dim=-2).clamp_min(0.0)
            p_sum = p_bar.sum(dim=-1, keepdim=True)
            p_norm = torch.where(p_sum > 1.0e-6, p_bar / p_sum.clamp_min(1.0e-6), torch.full_like(p_bar, 1.0 / float(NUM_AA_CHANNELS)))

            gap_f = nf32[..., EVO_V8_OFF_SCALARS + 2].clamp(0.0, 1.0)
            tau = self.ctmc_tau.to(torch.float32)
            t_i = (float(self.cfg.ctmc_k) / (neff_col.to(torch.float32) * (1.0 - gap_f) + float(self.cfg.ctmc_k))) * F.softplus(tau[0] + tau[1] * mean_jsd.squeeze(-1) + tau[2] * mean_dh.squeeze(-1))
            rates = compute_yang_gamma4_rates_lut(F.softplus(self.ctmc_alpha_raw.to(torch.float32)) + 0.1, self._yang_gamma4_lut)
            pi, m_mat = build_ctmc_pi_and_m(self.ctmc_pi_logits, self.ctmc_s_raw_sym, self._ctmc_offdiag_idx, self._ctmc_offdiag_mask)
            y_flat = apply_sym_expm_gamma4_matvec((p_norm * torch.rsqrt(pi)).reshape(-1, NUM_AA_CHANNELS), m_mat, t_i.reshape(-1), rates)
            p_smooth = (y_flat.reshape(*lead, NUM_AA_CHANNELS) * torch.sqrt(pi)).clamp_min(0.0)
            log_p = torch.log(p_smooth + float(self.cfg.pssm_skip_eps))
            g_pssm = float(self.cfg.pssm_skip_max_scale) * torch.sigmoid(self.pssm_gate_fc2(F.gelu(self.pssm_gate_fc1(gate_in))))
            ctmc_skip = (g_pssm * (log_p - log_p.mean(dim=-1, keepdim=True))) * (rm & has_col & sh_pres.any(dim=-1)).unsqueeze(-1).to(torch.float32)

            c_j, c_d = nf32[..., EVO_V8_OFF_CLADE_JUMP : EVO_V8_OFF_CLADE_JUMP + 20], nf32[..., EVO_V8_OFF_CLADE_DEPTH : EVO_V8_OFF_CLADE_DEPTH + 20]
            g_cl = float(self.cfg.clade_skip_max_scale) * torch.tanh(self.clade_gate_fc2(F.gelu(self.clade_gate_fc1(gate_in))))
            clade_skip = (
                g_cl[..., 0:1] * ((c_j - c_j.mean(dim=-1, keepdim=True)) * (rm & has_col & (c_j.abs().sum(dim=-1) > 1.0e-6)).unsqueeze(-1).to(torch.float32))
                + g_cl[..., 1:2] * ((c_d - c_d.mean(dim=-1, keepdim=True)) * (rm & has_col & (c_d.abs().sum(dim=-1) > 1.0e-6)).unsqueeze(-1).to(torch.float32))
            )

            b4 = nf32[..., EVO_V8_OFF_BOLTZ_B4 : EVO_V8_OFF_BOLTZ_B4 + 20]
            b16 = nf32[..., EVO_V8_OFF_BOLTZ_B16 : EVO_V8_OFF_BOLTZ_B16 + 20]
            e_ind = nf32[..., EVO_V8_OFF_E_IND : EVO_V8_OFF_E_IND + 20]
            g_bo = float(self.cfg.boltz_skip_max_scale) * torch.sigmoid(self.boltz_gate_fc2(F.gelu(self.boltz_gate_fc1(gate_in))))
            boltz_skip = (
                g_bo[..., 0:1] * ((b4 - b4.mean(dim=-1, keepdim=True)) * (rm & has_col & (b4.abs().sum(dim=-1) > 1.0e-6)).unsqueeze(-1).to(torch.float32))
                + g_bo[..., 1:2] * ((b16 - b16.mean(dim=-1, keepdim=True)) * (rm & has_col & (b16.abs().sum(dim=-1) > 1.0e-6)).unsqueeze(-1).to(torch.float32))
                + g_bo[..., 2:3] * ((e_ind - e_ind.mean(dim=-1, keepdim=True)) * (rm & has_col & (e_ind.abs().sum(dim=-1) > 1.0e-6)).unsqueeze(-1).to(torch.float32))
            )

            h_skip_raw = ctmc_skip + clade_skip + boltz_skip
            return (h_skip_raw - h_skip_raw.mean(dim=-1, keepdim=True)) * rm.unsqueeze(-1).to(torch.float32), gate_in

    def _compute_gauss_dca_site_gate(self, nf32: Tensor, res_mask: Tensor, gate_in: Tensor) -> Tensor:
        assert self.gauss_dca_gate_fc1 is not None and self.gauss_dca_gate_fc2 is not None
        with torch.amp.autocast(device_type=nf32.device.type, enabled=False):
            active = res_mask.to(torch.bool) & (nf32[..., EVO_V8_OFF_HAS_MSA_COL] > 0.5) & (nf32[..., EVO_V8_OFF_GAUSS_DCA_SUMMARY] > 0.5)
            h1 = F.gelu(torch.matmul(gate_in.to(torch.float32), self.gauss_dca_gate_fc1.weight.to(torch.float32).transpose(0, 1)) + self.gauss_dca_gate_fc1.bias.to(torch.float32))
            logits = (torch.matmul(h1, self.gauss_dca_gate_fc2.weight.to(torch.float32).transpose(0, 1)) + self.gauss_dca_gate_fc2.bias.to(torch.float32)).squeeze(-1)
            return float(self.cfg.gauss_dca_skip_max_scale) * torch.sigmoid(logits) * active.to(torch.float32)

    def _compute_canonical_lowrank_j(self, e_flat: Tensor, pair_e_fwd: Tensor, pair_e_rev: Tensor, pair_mask: Tensor) -> tuple[Tensor, Tensor]:
        with torch.amp.autocast(device_type=e_flat.device.type, enabled=False):
            u_raw = self.j_u.to(torch.float32)
            u_dc = u_raw - u_raw.mean(dim=0, keepdim=True)
            if pair_e_fwd.shape[0] == 0:
                return u_dc, torch.zeros((0, int(self.cfg.j_low_rank), int(self.cfg.j_low_rank)), device=e_flat.device, dtype=torch.float32)
            u_both = F.gelu(self.head_j1(F.embedding(torch.cat([pair_e_fwd, pair_e_rev], dim=0), e_flat.to(torch.float32))))
            u_fwd, u_rev = u_both.chunk(2, dim=0)
            c_sym = self.head_c_sym(0.5 * (u_fwd + u_rev))
            c_anti = self.head_c_anti(0.5 * (u_fwd - u_rev)) if self.head_c_anti is not None else None
            return u_dc, self.triu_r.reconstruct(c_sym, c_anti) * pair_mask.to(torch.float32)[:, None, None]

    def forward_packed(self, batch: EvoV6PackedBatch, *, materialize_dense_j: bool = False) -> TowerOutput:
        rm, em, bid = batch["res_mask"].to(torch.bool), batch["edge_mask"].to(torch.bool), batch["batch_id"].to(torch.long)
        num_prot, k, n_pad = batch["lengths"].shape[0], batch["nbr_local_idx"].shape[1], rm.shape[0]
        nf32 = batch["node_feat"].to(torch.float32)
        edge_in = compute_evo_v6_edge_features_packed_torch(
            batch["local_pos"], batch["nbr_local_idx"], em, batch["rev_edge_slot"], batch["apc_mi_val"],
            batch["gauss_dca_frob"], batch["is_local_seq"], batch.get("gauss_dca_edge_stats"), batch.get("blosum_pca4_edge"),
            max_rel_pos=self.cfg.max_rel_pos, use_blosum_pca4=self.cfg.use_blosum_pca4_edge,
        )
        h = self.node_ln(self.node_proj(nf32 * rm.unsqueeze(-1).to(torch.float32))) * rm.unsqueeze(-1).to(torch.float32)
        e = self.edge_ln(self.edge_proj(edge_in)) * em.unsqueeze(-1).to(torch.float32)
        for layer in self.layers:
            assert isinstance(layer, EdgeGatedMpnnLayer)
            h, e = mpnn_layer_forward_packed(layer, h, e, batch["flat_edge_idx"], rm, em, bid, num_prot)
        h_out, e_out = self.out_node_ln(h) * rm.unsqueeze(-1).to(h.dtype), self.out_edge_ln(e) * em.unsqueeze(-1).to(e.dtype)

        with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
            rm_f, h32 = rm.unsqueeze(-1).to(torch.float32), h_out.to(torch.float32)
            neff_col, neff_prot = compute_active_tier_neff_packed(nf32, rm, bid, num_prot)
            h_gnn_raw = self.head_h(h32)
            h_gnn = (h_gnn_raw - h_gnn_raw.mean(dim=-1, keepdim=True)) * rm_f
            pef, per, pb, pm = batch["pair_e_fwd"].to(torch.long), batch["pair_e_rev"].to(torch.long), batch["pair_b"].to(torch.long), batch["pair_mask"].to(torch.bool)
            j_u_dc, j_c_p_un = self._compute_canonical_lowrank_j(e_out.reshape(n_pad * k, -1), pef, per, pm)
            s_j_b = neff_prot / (neff_prot + float(self.cfg.js_shrink_k))
            j_c_p = j_c_p_un * s_j_b.index_select(0, pb)[:, None, None]
            h_skip, gate_in = self._compute_site_skips(nf32, rm, neff_col)
            hop_w: Tensor | None = None
            hop_g: Tensor | None = None
            if self.head_hopfield is not None and self.hopfield_gamma_raw is not None:
                w_raw = self.head_hopfield(h32).reshape(n_pad, NUM_AA_CHANNELS, int(self.cfg.hopfield_rank))
                hop_w = (w_raw - w_raw.mean(dim=-2, keepdim=True)) * rm_f.unsqueeze(-1)
                hop_g = F.softplus(self.hopfield_gamma_raw.to(torch.float32)).unsqueeze(0) * (s_j_b / torch.sqrt(batch["lengths"].to(device=h_out.device, dtype=torch.float32).clamp_min(1.0))).unsqueeze(-1)

            gdca_sc: Tensor | None = None
            if self.cfg.use_gauss_dca_skip:
                gs = self._compute_gauss_dca_site_gate(nf32, rm, gate_in)
                gdca_sc = 0.5 * (gs.index_select(0, batch["gdca_u"].to(torch.long)) + gs.index_select(0, batch["gdca_v"].to(torch.long))) * s_j_b.index_select(0, batch["gdca_b"].to(torch.long))
            j_ij: Tensor | None = None
            if materialize_dense_j:
                j_flat = torch.zeros((n_pad * k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), device=h_out.device, dtype=torch.float32)
                if pef.numel() > 0:
                    j_p = torch.matmul(torch.matmul(j_u_dc.unsqueeze(0), j_c_p), j_u_dc.transpose(0, 1).unsqueeze(0)) * pm.to(torch.float32)[:, None, None]
                    j_flat.index_add_(0, pef, j_p)
                    j_flat.index_add_(0, per, j_p.transpose(-1, -2))
                if self.cfg.use_gauss_dca_skip and gdca_sc is not None and gdca_sc.numel() > 0:
                    gj = batch["gdca_j"].to(torch.float32) * gdca_sc[:, None, None]
                    j_flat.index_add_(0, batch["gdca_e_fwd"].to(torch.long), gj)
                    j_flat.index_add_(0, batch["gdca_e_rev"].to(torch.long), gj.transpose(-1, -2))
                j_ij = j_flat.reshape(n_pad, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS)
            return TowerOutput(
                h_i=h_gnn + h_skip, j_ij=j_ij, indel_hmm_logits=self.head_indel_hmm(h32) * rm_f,
                ins_aa_logits=self.head_ins_aa(h32) * rm_f, h_gnn=h_gnn, h_skip=h_skip,
                j_u_dc=j_u_dc, j_c_p=j_c_p, j_c_p_unshrunk=j_c_p_un, hopfield_w=hop_w,
                hopfield_gamma_eff=hop_g, hopfield_gamma_raw=self.hopfield_gamma_raw,
                gdca_pair_scale_eff=gdca_sc, is_packed=True,
            )

    def forward_padded(self, batch: EvoV6PaddedBatch, *, materialize_dense_j: bool | None = None) -> TowerOutput:
        rm, nbr_idx, em = batch["res_mask"].to(torch.bool), batch["nbr_idx"], batch["edge_mask"].to(torch.bool)
        bsz, seq_len, k = nbr_idx.shape
        nf32 = batch["node_feat"].to(torch.float32)
        edge_in = compute_evo_v6_edge_features_torch(
            nbr_idx, em, batch["rev_edge_slot"], batch["apc_mi_val"], batch["gauss_dca_frob"], batch["is_local_seq"],
            batch.get("gauss_dca_edge_stats"), batch.get("blosum_pca4_edge"),
            max_rel_pos=self.cfg.max_rel_pos, use_blosum_pca4=self.cfg.use_blosum_pca4_edge,
        )
        h = self.node_ln(self.node_proj(nf32 * rm.unsqueeze(-1).to(torch.float32))) * rm.unsqueeze(-1).to(torch.float32)
        e = self.edge_ln(self.edge_proj(edge_in)) * em.unsqueeze(-1).to(torch.float32)
        fei = build_flat_edge_idx(nbr_idx, em)
        for layer in self.layers:
            assert isinstance(layer, EdgeGatedMpnnLayer)
            h, e = layer(h, e, nbr_idx, rm, em, flat_edge_idx=fei)
        h_out, e_out = self.out_node_ln(h) * rm.unsqueeze(-1).to(h.dtype), self.out_edge_ln(e) * em.unsqueeze(-1).to(e.dtype)
        do_mat = (not self.training) if materialize_dense_j is None else bool(materialize_dense_j)

        with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
            rm_f, h32 = rm.unsqueeze(-1).to(torch.float32), h_out.to(torch.float32)
            neff_col, neff_prot = compute_active_tier_neff_padded(nf32, rm)
            h_gnn_raw = self.head_h(h32)
            h_gnn = (h_gnn_raw - h_gnn_raw.mean(dim=-1, keepdim=True)) * rm_f
            pef, per, pb, pm = batch["pair_e_fwd"].to(torch.long), batch["pair_e_rev"].to(torch.long), batch["pair_b"].to(torch.long), batch["pair_mask"].to(torch.bool)
            j_u_dc, j_c_p_un = self._compute_canonical_lowrank_j(e_out.reshape(bsz * seq_len * k, -1), pef, per, pm)
            s_j_b = neff_prot / (neff_prot + float(self.cfg.js_shrink_k))
            j_c_p = j_c_p_un * s_j_b.index_select(0, pb)[:, None, None]
            h_skip, gate_in = self._compute_site_skips(nf32, rm, neff_col)
            hop_w = None
            hop_g = None
            if self.head_hopfield is not None and self.hopfield_gamma_raw is not None:
                w_raw = self.head_hopfield(h32).reshape(bsz, seq_len, NUM_AA_CHANNELS, int(self.cfg.hopfield_rank))
                hop_w = (w_raw - w_raw.mean(dim=-2, keepdim=True)) * rm_f.unsqueeze(-1)
                hop_g = F.softplus(self.hopfield_gamma_raw.to(torch.float32)).unsqueeze(0) * (s_j_b / torch.sqrt(rm.to(torch.float32).sum(dim=1).clamp_min(1.0))).unsqueeze(-1)

            gdca_sc: Tensor | None = None
            if self.cfg.use_gauss_dca_skip:
                g_flat = self._compute_gauss_dca_site_gate(nf32, rm, gate_in).reshape(-1)
                gu = batch["gdca_u"].to(torch.long)
                gdca_sc = (
                    0.5 * (g_flat.index_select(0, gu) + g_flat.index_select(0, batch["gdca_v"].to(torch.long))) * s_j_b.index_select(0, batch["gdca_b"].to(torch.long))
                    if gu.numel() > 0 else g_flat.new_zeros((0,))
                )
            j_ij: Tensor | None = None
            j_ij_un: Tensor | None = None
            if do_mat:
                if pef.numel() > 0:
                    j_ij = scatter_canonical_j_to_dense_masked(torch.matmul(torch.matmul(j_u_dc.unsqueeze(0), j_c_p), j_u_dc.transpose(0, 1).unsqueeze(0)), pef, per, pm, bsz, seq_len, k)
                    j_ij_un = scatter_canonical_j_to_dense_masked(torch.matmul(torch.matmul(j_u_dc.unsqueeze(0), j_c_p_un), j_u_dc.transpose(0, 1).unsqueeze(0)), pef, per, pm, bsz, seq_len, k)
                else:
                    j_ij = j_ij_un = torch.zeros((bsz, seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), device=h_out.device, dtype=torch.float32)
                if self.cfg.use_gauss_dca_skip and gdca_sc is not None and gdca_sc.numel() > 0:
                    jf = j_ij.reshape(bsz * seq_len * k, NUM_AA_CHANNELS, NUM_AA_CHANNELS).clone()
                    gj = batch["gdca_j"].to(torch.float32) * gdca_sc[:, None, None]
                    jf.index_add_(0, batch["gdca_e_fwd"].to(torch.long), gj)
                    jf.index_add_(0, batch["gdca_e_rev"].to(torch.long), gj.transpose(-1, -2))
                    j_ij = jf.reshape(bsz, seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS)
            return TowerOutput(
                h_i=h_gnn + h_skip, j_ij=j_ij, indel_hmm_logits=self.head_indel_hmm(h32) * rm_f,
                ins_aa_logits=self.head_ins_aa(h32) * rm_f, h_gnn=h_gnn, h_skip=h_skip,
                j_ij_unshrunk=j_ij_un, j_u_dc=j_u_dc, j_c_p=j_c_p, j_c_p_unshrunk=j_c_p_un,
                hopfield_w=hop_w, hopfield_gamma_eff=hop_g, hopfield_gamma_raw=self.hopfield_gamma_raw,
                gdca_pair_scale_eff=gdca_sc, is_packed=False,
            )

    def forward(self, batch: EvoV6Batch, *, materialize_dense_j: bool | None = None) -> TowerOutput:
        if batch["is_packed"]:
            return self.forward_packed(batch, materialize_dense_j=False if materialize_dense_j is None else bool(materialize_dense_j))
        return self.forward_padded(batch, materialize_dense_j=materialize_dense_j)
