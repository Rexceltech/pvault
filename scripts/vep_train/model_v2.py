# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent Dual-Tower Potts GNN (`PVVEP02`) trained over `PVVSHD02` 33-section shards.

Implements:
- `Struct3dTowerV2` (`d=128, 4L`, `2,225,660` inference params = `8.490 MiB` fp32):
  Pure-3D inverse-folding Potts tower (`76`-dim node inputs, `483`-dim 3D edge inputs,
  ZERO MSA inputs) with dual-mask static BioAssembly 1 partner-chain k-NN message passing,
  seam-free partner torsions, `PV3DCOF2` pocket conditioning, sequence-free `closure_3d`/SS
  features, Potts query-edge quarantine, 4-state affine Durbin Profile-HMM & 20-AA insertion
  heads, and 5 training-only privileged auxiliary heads.
- `EvoTowerV2` (`d=128, 3L`, `1,675,340` inference params = `6.391 MiB` fp32):
  Pure-MSA evolutionary Potts tower (`119`-dim node inputs including `evo_clade_jump` and
  `evo_clade_depth`, lightweight `69`-dim evolutionary edges over `G_evo_msa`, ZERO 3D inputs,
  ZERO 3D RBFs, ZERO `compute_geom_features_torch` calls) with atomic complete column masking
  and strict anti-copy supervision (`w_potts_wt == 0.0`).
- WT-free per-protein centered conditional-logit RMS-normalized linear late fusion with exact
  orphan fallback (`g(0) == 0.0`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .constants import (
    AuxPresenceFlags,
    BLOSUM62_20X20_SCORES,
    CofactorPocketBits,
    INDEL_SS_CA_BRIDGE_VALID_BIT,
    INDEL_SS_CLASS_MAX,
    MAX_HOMOLOGS,
    MAX_PARTNER_RESIDUES,
    ModalityRegime,
    MsaDepthTier,
    MsaSupervisionPolicy,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_AUX_CONT_CHANNELS,
    NUM_CLOSURE_3D_CHANNELS,
    NUM_COFACTOR_GEOM_CHANNELS,
    NUM_DEPTH_TIERS,
    NUM_INDEL_HMM_CHANNELS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS,
    NUM_PVTOPO_STATES,
    NUM_TIER_SCALAR_CHANNELS,
    PVVEP02_DEFAULT_EVO_CTMC_K,
    PVVEP02_DEFAULT_FUSION_CONS_LAMBDA,
    PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
    PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_JS_SHRINK_K,
    PVVEP02_DEFAULT_PSSM_BLOSUM_K,
    PVVEP02_EVO_GEMME_WTFREE_DIM,
    PVVEP02_EVO_NODE_IN_DIM_V3,
    PVVEP_DEFAULT_LN_EPS,
    ResidueAuxBits,
    SHALLOWEST_PHYLO_SHELL_IDX,
    STATE3DI_UNMODELED_CODE,
    StructureModality,
    UNKNOWN_OR_GAP_AA_U8,
    VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS,
    VEP_DEFAULT_NUM_RBF,
    VEP_NUM_FUNC_SITE_CHANNELS,
    VEP_NUM_PAIR_ATOMS,
    VEP_RBF_D_MAX,
    VEP_RBF_D_MIN,
    VEP_SE3_EDGE_DIM,
    VEP_TORSION_DIM,
)
from .dataset import ApcMiCsrView, PvvshdSampleView
from .features import (
    DualGraphConfig,
    ModalityDropoutConfig,
    PAIR_25_DST_ATOM,
    PAIR_25_SRC_ATOM,
    _FRAME_EPS,
    _dihedral_sin_cos_torch,
    _sample_msa_col_mask_numpy,
    _select_msa_tier,
    _thin_shell_profile_multinomial_numpy,
    apply_symmetric_3d_edge_dropout_numpy,
    build_dual_graph_numpy,
)
from .model import (
    EdgeGatedMpnnLayer,
    Fp32LayerNorm,
    VepModelConfig,
    _build_flat_edge_idx,
    _gather_node_neighbors,
    potts_conditional_logits,
    score_single_mutant_delta_e,
    symmetrize_and_gauge_potts,
)

# ---------------------------------------------------------------------------
# Architecture Constants & Closed Domain Enums
# ---------------------------------------------------------------------------

STRUCT3D_V2_MODEL_ARCH: str = "pvvep02_struct3d"
EVO_V2_MODEL_ARCH: str = "pvvep02_evo"
V2_MODEL_ARCHES: tuple[str, ...] = (STRUCT3D_V2_MODEL_ARCH, EVO_V2_MODEL_ARCH)

# Struct3dTowerV2 exact channel layout (zero MSA inputs!)
STRUCT3D_V2_GEOM_DIM: int = 35
STRUCT3D_V2_POS_DIM: int = 6
STRUCT3D_V2_COFACTOR_BITS_DIM: int = 10
STRUCT3D_V2_COFACTOR_GEOM_DIM: int = NUM_COFACTOR_GEOM_CHANNELS  # 2
STRUCT3D_V2_COFACTOR_DIM: int = STRUCT3D_V2_COFACTOR_BITS_DIM + STRUCT3D_V2_COFACTOR_GEOM_DIM  # 12
STRUCT3D_V2_CLOSURE_DIM: int = NUM_CLOSURE_3D_CHANNELS  # 5
STRUCT3D_V2_SS_CLASS_DIM: int = INDEL_SS_CLASS_MAX + 1  # 7 (classes 0..=6)
STRUCT3D_V2_CLOSURE_SS_DIM: int = STRUCT3D_V2_CLOSURE_DIM + STRUCT3D_V2_SS_CLASS_DIM + 1  # 13
STRUCT3D_V2_PARTNER_FLAG_DIM: int = 1
STRUCT3D_V2_BASE_NODE_DIM: int = (
    STRUCT3D_V2_GEOM_DIM
    + STRUCT3D_V2_POS_DIM
    + STRUCT3D_V2_COFACTOR_DIM
    + STRUCT3D_V2_CLOSURE_SS_DIM
    + STRUCT3D_V2_PARTNER_FLAG_DIM
)  # 67
STRUCT3D_V2_NODE_IN_DIM: int = STRUCT3D_V2_BASE_NODE_DIM + VEP_TORSION_DIM  # 76
STRUCT3D_V2_EDGE_SCALAR_DIM: int = 3  # [has_3d_edge, is_reciprocal, same_chain]

# Exact channel offsets inside `Struct3dTowerV2` 67-dim base node features:
_S3D_OFF_GEOM: int = 0
_S3D_OFF_COORD_MASK: int = 34
_S3D_OFF_POS: int = 35
_S3D_OFF_COFACTOR: int = 41
_S3D_OFF_CLOSURE_SS: int = 53
_S3D_OFF_IS_PARTNER: int = 66
assert _S3D_OFF_IS_PARTNER + 1 == STRUCT3D_V2_BASE_NODE_DIM

# EvoTowerV2 exact channel layout (zero 3D inputs!)
EVO_V2_MSA_SHELL_DIM: int = 73  # 60 shells + 3 present + 3 shell_neff + 1 tier_neff + 4 scalars + 1 has_col + 1 has_prot
EVO_V2_CLADE_JUMP_DIM: int = NUM_AA_CHANNELS  # 20
EVO_V2_CLADE_DEPTH_DIM: int = NUM_AA_CHANNELS  # 20
EVO_V2_MSA_ALL_DIM: int = EVO_V2_MSA_SHELL_DIM + EVO_V2_CLADE_JUMP_DIM + EVO_V2_CLADE_DEPTH_DIM  # 113
EVO_V2_POS_DIM: int = 6
EVO_V2_NODE_IN_DIM: int = EVO_V2_MSA_ALL_DIM + EVO_V2_POS_DIM  # 119
EVO_V3_GEMME_EPI_OFF: int = EVO_V2_NODE_IN_DIM  # 119..139
EVO_V3_GEMME_IND_OFF: int = EVO_V2_NODE_IN_DIM + NUM_AA_CHANNELS  # 139..159
EVO_V3_GEMME_WTFREE_DIM: int = PVVEP02_EVO_GEMME_WTFREE_DIM  # 40
EVO_V3_NODE_IN_DIM: int = PVVEP02_EVO_NODE_IN_DIM_V3  # 159
EVO_V3_GEMME_CLAMP_ABS: float = 20.0
EVO_V2_EDGE_SCALAR_DIM: int = 4  # [apc_mi_val, has_apc_mi, is_local_seq, is_reciprocal]

V2_DEFAULT_PARTNER_K_NEIGHBORS: int = 8
V2_DEFAULT_PARTNER_CUTOFF_ANGSTROM: float = VEP_RBF_D_MAX
V2_DEFAULT_NEFF_RAMP_K: float = 8.0
V2_DEFAULT_FUSION_WEIGHT: float = 0.75
_KL_EPS: float = 1.0e-7

V2_LOSS_TERM_KEYS: tuple[str, ...] = (
    "total",
    "potts_wt_nll",
    "potts_homolog_nll",
    "deep_msa_kl",
    "indel_hmm_bce",
    "ins_aa_kl",
    "gauge_l2",
    "h_gnn_l2",
    "unmasked_wt_kl",
    "aux_interface",
    "aux_func_sites",
    "aux_dynamics",
    "aux_pvtopo",
    "aux_phylo_rate",
    "aux_burial_hse",
    "aux_dssp_ss",
)


class IndependentTowerKind(str, Enum):
    """Closed discriminant for strictly independent `PVVEP02` towers."""

    STRUCT_3D = "struct3d"
    EVO_MSA = "evo"

    @property
    def model_arch(self) -> str:
        return STRUCT3D_V2_MODEL_ARCH if self is IndependentTowerKind.STRUCT_3D else EVO_V2_MODEL_ARCH


TOWER_KIND_CHOICES: tuple[str, ...] = tuple(k.value for k in IndependentTowerKind)


class V2SelectMetric(str, Enum):
    """Lower-is-better tower-specific anti-copy checkpoint selection criterion."""

    STRUCT3D_WT_NLL = "struct3d_wt_nll"
    STRUCT3D_HOMOLOG_PLUS_KL = "struct3d_homolog_plus_kl"
    EVO_MASKED_COMPOSITE = "evo_masked_composite"
    EVO_HOMOLOG_NLL = "evo_homolog_nll"


V2_SELECT_METRIC_CHOICES: tuple[str, ...] = tuple(m.value for m in V2SelectMetric)


def default_select_metric_for_tower(tower_kind: IndependentTowerKind) -> V2SelectMetric:
    if tower_kind is IndependentTowerKind.STRUCT_3D:
        return V2SelectMetric.STRUCT3D_WT_NLL
    return V2SelectMetric.EVO_MASKED_COMPOSITE


def validate_select_metric_for_tower(
    tower_kind: IndependentTowerKind,
    select_metric: V2SelectMetric | str,
) -> V2SelectMetric:
    metric = select_metric if isinstance(select_metric, V2SelectMetric) else V2SelectMetric(str(select_metric))
    if tower_kind is IndependentTowerKind.STRUCT_3D and metric not in (
        V2SelectMetric.STRUCT3D_WT_NLL,
        V2SelectMetric.STRUCT3D_HOMOLOG_PLUS_KL,
    ):
        raise ValueError(
            f"Struct3dTowerV2 requires select_metric in "
            f"{(V2SelectMetric.STRUCT3D_WT_NLL.value, V2SelectMetric.STRUCT3D_HOMOLOG_PLUS_KL.value)}, "
            f"got {metric.value!r}"
        )
    if tower_kind is IndependentTowerKind.EVO_MSA and metric not in (
        V2SelectMetric.EVO_MASKED_COMPOSITE,
        V2SelectMetric.EVO_HOMOLOG_NLL,
    ):
        raise ValueError(
            f"EvoTowerV2 requires select_metric in "
            f"{(V2SelectMetric.EVO_MASKED_COMPOSITE.value, V2SelectMetric.EVO_HOMOLOG_NLL.value)}, "
            f"got {metric.value!r}"
        )
    return metric


# ---------------------------------------------------------------------------
# Typed BLIS-Aligned Tower Configurations
# ---------------------------------------------------------------------------


def _validate_blis_dims(
    hidden_dim: int,
    msg_dim: int,
    ffn_dim: int,
    j_head_hidden: int,
    global_ctx_bottleneck: int,
) -> None:
    for name, val in (
        ("hidden_dim", hidden_dim),
        ("msg_dim", msg_dim),
        ("ffn_dim", ffn_dim),
        ("j_head_hidden", j_head_hidden),
        ("global_ctx_bottleneck", global_ctx_bottleneck),
    ):
        if val < 16 or (val % 16) != 0:
            raise ValueError(f"{name} must be >= 16 and divisible by 16 for BLIS 16-lane parity, got {val}")


@dataclass(frozen=True)
class Struct3dTowerV2Config:
    """Typed BLIS-aligned configuration for `Struct3dTowerV2` (`d=128, 4L` = `8.490 MiB` fp32)."""

    hidden_dim: int = 128
    msg_dim: int = 256
    ffn_dim: int = 512
    j_head_hidden: int = 256
    global_ctx_bottleneck: int = 16
    num_layers: int = 4
    k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS
    partner_k_neighbors: int = V2_DEFAULT_PARTNER_K_NEIGHBORS
    max_partner_nodes: int = MAX_PARTNER_RESIDUES
    partner_cutoff_angstrom: float = V2_DEFAULT_PARTNER_CUTOFF_ANGSTROM
    num_rbf: int = VEP_DEFAULT_NUM_RBF
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS
    dropout: float = 0.1
    ln_eps: float = PVVEP_DEFAULT_LN_EPS

    def __post_init__(self) -> None:
        _validate_blis_dims(
            self.hidden_dim,
            self.msg_dim,
            self.ffn_dim,
            self.j_head_hidden,
            self.global_ctx_bottleneck,
        )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.k_neighbors < 4:
            raise ValueError(f"k_neighbors must be >= 4, got {self.k_neighbors}")
        if self.partner_k_neighbors < 0:
            raise ValueError(f"partner_k_neighbors must be >= 0, got {self.partner_k_neighbors}")
        if self.max_partner_nodes < 0 or self.max_partner_nodes > MAX_PARTNER_RESIDUES:
            raise ValueError(f"max_partner_nodes must be in [0, {MAX_PARTNER_RESIDUES}], got {self.max_partner_nodes}")
        if not math.isfinite(self.partner_cutoff_angstrom) or self.partner_cutoff_angstrom <= 0.0:
            raise ValueError(f"partner_cutoff_angstrom must be finite > 0, got {self.partner_cutoff_angstrom}")
        if self.num_rbf < 4:
            raise ValueError(f"num_rbf must be >= 4, got {self.num_rbf}")
        if self.max_rel_pos < 4:
            raise ValueError(f"max_rel_pos must be >= 4, got {self.max_rel_pos}")
        if not math.isfinite(self.dropout) or self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not math.isfinite(self.ln_eps) or self.ln_eps <= 0.0:
            raise ValueError(f"ln_eps must be finite > 0, got {self.ln_eps}")

    @classmethod
    def for_hidden_dim(
        cls,
        hidden_dim: int = 128,
        *,
        num_layers: int = 4,
        k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS,
        partner_k_neighbors: int = V2_DEFAULT_PARTNER_K_NEIGHBORS,
        max_partner_nodes: int = MAX_PARTNER_RESIDUES,
        partner_cutoff_angstrom: float = V2_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
        num_rbf: int = VEP_DEFAULT_NUM_RBF,
        max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
        dropout: float = 0.1,
    ) -> Struct3dTowerV2Config:
        return cls(
            hidden_dim=hidden_dim,
            msg_dim=hidden_dim * 2,
            ffn_dim=hidden_dim * 4,
            j_head_hidden=hidden_dim * 2,
            global_ctx_bottleneck=16,
            num_layers=num_layers,
            k_neighbors=k_neighbors,
            partner_k_neighbors=partner_k_neighbors,
            max_partner_nodes=max_partner_nodes,
            partner_cutoff_angstrom=partner_cutoff_angstrom,
            num_rbf=num_rbf,
            max_rel_pos=max_rel_pos,
            dropout=dropout,
        )

    @property
    def node_in_dim(self) -> int:
        return STRUCT3D_V2_NODE_IN_DIM

    @property
    def edge_in_dim(self) -> int:
        return (
            VEP_NUM_PAIR_ATOMS * int(self.num_rbf)
            + VEP_SE3_EDGE_DIM
            + (2 * int(self.max_rel_pos) + 1)
            + STRUCT3D_V2_EDGE_SCALAR_DIM
        )

    @property
    def total_k_neighbors(self) -> int:
        return int(self.k_neighbors) + int(self.partner_k_neighbors)

    def as_mpnn_cfg(self) -> VepModelConfig:
        return VepModelConfig(
            hidden_dim=self.hidden_dim,
            msg_dim=self.msg_dim,
            ffn_dim=self.ffn_dim,
            j_head_hidden=self.j_head_hidden,
            global_ctx_bottleneck=self.global_ctx_bottleneck,
            num_layers=self.num_layers,
            k_neighbors=self.k_neighbors,
            num_rbf=self.num_rbf,
            max_rel_pos=self.max_rel_pos,
            dropout=self.dropout,
            ln_eps=self.ln_eps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_arch": STRUCT3D_V2_MODEL_ARCH,
            "tower_kind": IndependentTowerKind.STRUCT_3D.value,
            "hidden_dim": self.hidden_dim,
            "msg_dim": self.msg_dim,
            "ffn_dim": self.ffn_dim,
            "j_head_hidden": self.j_head_hidden,
            "global_ctx_bottleneck": self.global_ctx_bottleneck,
            "num_layers": self.num_layers,
            "k_neighbors": self.k_neighbors,
            "partner_k_neighbors": self.partner_k_neighbors,
            "max_partner_nodes": self.max_partner_nodes,
            "partner_cutoff_angstrom": self.partner_cutoff_angstrom,
            "num_rbf": self.num_rbf,
            "max_rel_pos": self.max_rel_pos,
            "dropout": self.dropout,
            "ln_eps": self.ln_eps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Struct3dTowerV2Config:
        return cls(
            hidden_dim=int(data["hidden_dim"]),
            msg_dim=int(data["msg_dim"]),
            ffn_dim=int(data["ffn_dim"]),
            j_head_hidden=int(data["j_head_hidden"]),
            global_ctx_bottleneck=int(data["global_ctx_bottleneck"]),
            num_layers=int(data["num_layers"]),
            k_neighbors=int(data["k_neighbors"]),
            partner_k_neighbors=int(data.get("partner_k_neighbors", V2_DEFAULT_PARTNER_K_NEIGHBORS)),
            max_partner_nodes=int(data.get("max_partner_nodes", MAX_PARTNER_RESIDUES)),
            partner_cutoff_angstrom=float(data.get("partner_cutoff_angstrom", V2_DEFAULT_PARTNER_CUTOFF_ANGSTROM)),
            num_rbf=int(data["num_rbf"]),
            max_rel_pos=int(data["max_rel_pos"]),
            dropout=float(data.get("dropout", 0.1)),
            ln_eps=float(data.get("ln_eps", PVVEP_DEFAULT_LN_EPS)),
        )


@dataclass(frozen=True)
class EvoTowerV2Config:
    """Typed BLIS-aligned configuration for `EvoTowerV2` (`d=128, 3L` = `6.391 MiB` fp32)."""

    hidden_dim: int = 128
    msg_dim: int = 256
    ffn_dim: int = 512
    j_head_hidden: int = 256
    global_ctx_bottleneck: int = 16
    num_layers: int = 3
    k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS
    dropout: float = 0.1
    ln_eps: float = PVVEP_DEFAULT_LN_EPS
    use_pssm_skip: bool = False
    pssm_skip_eps: float = 1.0e-3
    pssm_skip_max_scale: float = 2.0
    pssm_skip_hidden: int = 16
    use_pssm_blosum: bool = False
    pssm_blosum_k: float = PVVEP02_DEFAULT_PSSM_BLOSUM_K
    use_js_shrink: bool = False
    js_shrink_k: float = PVVEP02_DEFAULT_JS_SHRINK_K
    use_clade_skip: bool = False
    clade_skip_max_scale: float = 2.0
    clade_skip_hidden: int = 16
    # EvoTowerV3 extensions (100% backward-compatible defaults)
    use_gemme_wtfree: bool = False
    gemme_skip_hidden: int = PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN
    gemme_skip_max_scale: float = PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE
    use_pssm_ctmc: bool = False
    ctmc_k: float = PVVEP02_DEFAULT_EVO_CTMC_K
    use_fast_potts: bool = False
    j_low_rank: int = 0
    # EvoTowerV3.1 training-only privileged 3D auxiliary heads (dropped at .pvvep export, 0 B binary cost)
    use_priv3d_aux: bool = False

    def __post_init__(self) -> None:
        _validate_blis_dims(
            self.hidden_dim,
            self.msg_dim,
            self.ffn_dim,
            self.j_head_hidden,
            self.global_ctx_bottleneck,
        )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.k_neighbors < 4:
            raise ValueError(f"k_neighbors must be >= 4, got {self.k_neighbors}")
        if self.max_rel_pos < 4:
            raise ValueError(f"max_rel_pos must be >= 4, got {self.max_rel_pos}")
        if not math.isfinite(self.dropout) or self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not math.isfinite(self.ln_eps) or self.ln_eps <= 0.0:
            raise ValueError(f"ln_eps must be finite > 0, got {self.ln_eps}")
        if not math.isfinite(self.pssm_skip_eps) or self.pssm_skip_eps <= 0.0:
            raise ValueError(f"pssm_skip_eps must be finite > 0, got {self.pssm_skip_eps}")
        if not math.isfinite(self.pssm_skip_max_scale) or self.pssm_skip_max_scale <= 0.0:
            raise ValueError(f"pssm_skip_max_scale must be finite > 0, got {self.pssm_skip_max_scale}")
        if self.pssm_skip_hidden < 1:
            raise ValueError(f"pssm_skip_hidden must be >= 1, got {self.pssm_skip_hidden}")
        if self.use_pssm_blosum and not self.use_pssm_skip:
            raise ValueError("use_pssm_blosum=True requires use_pssm_skip=True")
        if self.use_pssm_ctmc and not self.use_pssm_skip:
            raise ValueError("use_pssm_ctmc=True requires use_pssm_skip=True")
        if self.use_pssm_ctmc and self.use_pssm_blosum:
            raise ValueError("use_pssm_ctmc=True is mutually exclusive with use_pssm_blosum=True")
        if not math.isfinite(self.pssm_blosum_k) or self.pssm_blosum_k <= 0.0:
            raise ValueError(f"pssm_blosum_k must be finite > 0, got {self.pssm_blosum_k}")
        if not math.isfinite(self.ctmc_k) or self.ctmc_k <= 0.0:
            raise ValueError(f"ctmc_k must be finite > 0, got {self.ctmc_k}")
        if not math.isfinite(self.js_shrink_k) or self.js_shrink_k <= 0.0:
            raise ValueError(f"js_shrink_k must be finite > 0, got {self.js_shrink_k}")
        if not math.isfinite(self.clade_skip_max_scale) or self.clade_skip_max_scale <= 0.0:
            raise ValueError(f"clade_skip_max_scale must be finite > 0, got {self.clade_skip_max_scale}")
        if self.clade_skip_hidden < 1:
            raise ValueError(f"clade_skip_hidden must be >= 1, got {self.clade_skip_hidden}")
        if not math.isfinite(self.gemme_skip_max_scale) or self.gemme_skip_max_scale <= 0.0:
            raise ValueError(f"gemme_skip_max_scale must be finite > 0, got {self.gemme_skip_max_scale}")
        if self.gemme_skip_hidden < 1:
            raise ValueError(f"gemme_skip_hidden must be >= 1, got {self.gemme_skip_hidden}")
        if self.j_low_rank < 0 or self.j_low_rank > NUM_AA_CHANNELS:
            raise ValueError(f"j_low_rank must be in 0..={NUM_AA_CHANNELS}, got {self.j_low_rank}")

    @classmethod
    def for_hidden_dim(
        cls,
        hidden_dim: int = 128,
        *,
        num_layers: int = 3,
        k_neighbors: int = VEP_DEFAULT_K_NEIGHBORS,
        max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
        dropout: float = 0.1,
        use_pssm_skip: bool = False,
        use_pssm_blosum: bool = False,
        pssm_blosum_k: float = PVVEP02_DEFAULT_PSSM_BLOSUM_K,
        use_js_shrink: bool = False,
        js_shrink_k: float = PVVEP02_DEFAULT_JS_SHRINK_K,
        use_clade_skip: bool = False,
        use_gemme_wtfree: bool = False,
        gemme_skip_hidden: int = PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN,
        gemme_skip_max_scale: float = PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE,
        use_pssm_ctmc: bool = False,
        ctmc_k: float = PVVEP02_DEFAULT_EVO_CTMC_K,
        use_fast_potts: bool = False,
        j_low_rank: int = 0,
        use_priv3d_aux: bool = False,
    ) -> EvoTowerV2Config:
        return cls(
            hidden_dim=hidden_dim,
            msg_dim=hidden_dim * 2,
            ffn_dim=hidden_dim * 4,
            j_head_hidden=hidden_dim * 2,
            global_ctx_bottleneck=16,
            num_layers=num_layers,
            k_neighbors=k_neighbors,
            max_rel_pos=max_rel_pos,
            dropout=dropout,
            use_pssm_skip=use_pssm_skip,
            use_pssm_blosum=use_pssm_blosum,
            pssm_blosum_k=pssm_blosum_k,
            use_js_shrink=use_js_shrink,
            js_shrink_k=js_shrink_k,
            use_clade_skip=use_clade_skip,
            use_gemme_wtfree=use_gemme_wtfree,
            gemme_skip_hidden=gemme_skip_hidden,
            gemme_skip_max_scale=gemme_skip_max_scale,
            use_pssm_ctmc=use_pssm_ctmc,
            ctmc_k=ctmc_k,
            use_fast_potts=use_fast_potts,
            j_low_rank=j_low_rank,
            use_priv3d_aux=use_priv3d_aux,
        )

    @property
    def node_in_dim(self) -> int:
        return EVO_V3_NODE_IN_DIM if self.use_gemme_wtfree else EVO_V2_NODE_IN_DIM

    @property
    def edge_in_dim(self) -> int:
        return (2 * int(self.max_rel_pos) + 1) + EVO_V2_EDGE_SCALAR_DIM

    def as_mpnn_cfg(self) -> VepModelConfig:
        return VepModelConfig(
            hidden_dim=self.hidden_dim,
            msg_dim=self.msg_dim,
            ffn_dim=self.ffn_dim,
            j_head_hidden=self.j_head_hidden,
            global_ctx_bottleneck=self.global_ctx_bottleneck,
            num_layers=self.num_layers,
            k_neighbors=self.k_neighbors,
            num_rbf=VEP_DEFAULT_NUM_RBF,
            max_rel_pos=self.max_rel_pos,
            dropout=self.dropout,
            ln_eps=self.ln_eps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_arch": EVO_V2_MODEL_ARCH,
            "tower_kind": IndependentTowerKind.EVO_MSA.value,
            "hidden_dim": self.hidden_dim,
            "msg_dim": self.msg_dim,
            "ffn_dim": self.ffn_dim,
            "j_head_hidden": self.j_head_hidden,
            "global_ctx_bottleneck": self.global_ctx_bottleneck,
            "num_layers": self.num_layers,
            "k_neighbors": self.k_neighbors,
            "max_rel_pos": self.max_rel_pos,
            "dropout": self.dropout,
            "ln_eps": self.ln_eps,
            "use_pssm_skip": self.use_pssm_skip,
            "pssm_skip_eps": self.pssm_skip_eps,
            "pssm_skip_max_scale": self.pssm_skip_max_scale,
            "pssm_skip_hidden": self.pssm_skip_hidden,
            "use_pssm_blosum": self.use_pssm_blosum,
            "pssm_blosum_k": self.pssm_blosum_k,
            "use_js_shrink": self.use_js_shrink,
            "js_shrink_k": self.js_shrink_k,
            "use_clade_skip": self.use_clade_skip,
            "clade_skip_max_scale": self.clade_skip_max_scale,
            "clade_skip_hidden": self.clade_skip_hidden,
            "use_gemme_wtfree": self.use_gemme_wtfree,
            "gemme_skip_hidden": self.gemme_skip_hidden,
            "gemme_skip_max_scale": self.gemme_skip_max_scale,
            "use_pssm_ctmc": self.use_pssm_ctmc,
            "ctmc_k": self.ctmc_k,
            "use_fast_potts": self.use_fast_potts,
            "j_low_rank": self.j_low_rank,
            "use_priv3d_aux": self.use_priv3d_aux,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvoTowerV2Config:
        return cls(
            hidden_dim=int(data["hidden_dim"]),
            msg_dim=int(data["msg_dim"]),
            ffn_dim=int(data["ffn_dim"]),
            j_head_hidden=int(data["j_head_hidden"]),
            global_ctx_bottleneck=int(data["global_ctx_bottleneck"]),
            num_layers=int(data["num_layers"]),
            k_neighbors=int(data["k_neighbors"]),
            max_rel_pos=int(data["max_rel_pos"]),
            dropout=float(data.get("dropout", 0.1)),
            ln_eps=float(data.get("ln_eps", PVVEP_DEFAULT_LN_EPS)),
            use_pssm_skip=bool(data.get("use_pssm_skip", False)),
            pssm_skip_eps=float(data.get("pssm_skip_eps", 1.0e-3)),
            pssm_skip_max_scale=float(data.get("pssm_skip_max_scale", 2.0)),
            pssm_skip_hidden=int(data.get("pssm_skip_hidden", 16)),
            use_pssm_blosum=bool(data.get("use_pssm_blosum", False)),
            pssm_blosum_k=float(data.get("pssm_blosum_k", PVVEP02_DEFAULT_PSSM_BLOSUM_K)),
            use_js_shrink=bool(data.get("use_js_shrink", False)),
            js_shrink_k=float(data.get("js_shrink_k", PVVEP02_DEFAULT_JS_SHRINK_K)),
            use_clade_skip=bool(data.get("use_clade_skip", False)),
            clade_skip_max_scale=float(data.get("clade_skip_max_scale", 2.0)),
            clade_skip_hidden=int(data.get("clade_skip_hidden", 16)),
            use_gemme_wtfree=bool(data.get("use_gemme_wtfree", False)),
            gemme_skip_hidden=int(data.get("gemme_skip_hidden", PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN)),
            gemme_skip_max_scale=float(data.get("gemme_skip_max_scale", PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE)),
            use_pssm_ctmc=bool(data.get("use_pssm_ctmc", False)),
            ctmc_k=float(data.get("ctmc_k", PVVEP02_DEFAULT_EVO_CTMC_K)),
            use_fast_potts=bool(data.get("use_fast_potts", False)),
            j_low_rank=int(data.get("j_low_rank", 0)),
            use_priv3d_aux=bool(data.get("use_priv3d_aux", False)),
        )


@dataclass(frozen=True)
class TowerV2Outputs:
    """Complete fp32 Potts, affine Profile-HMM, insertion emission, and optional aux outputs."""

    h_i: Tensor  # [B, L_q, 20] fp32 zero-sum site fields
    J_ij: Tensor | None  # [B, L_q, K_q, 20, 20] fp32 (None in fast-Potts training mode)
    indel_hmm_logits: Tensor  # [B, L_q, 4] fp32 [M->D, D->D, M->I, I->I]
    ins_aa_logits: Tensor  # [B, L_q, 20] fp32 insertion emission logits
    aux: dict[str, Tensor]  # train-only privileged aux predictions (empty for EvoTowerV2 / eval)
    h_gnn: Tensor | None = None  # [B, L_q, 20] fp32 gauge-centered head_h(h_out) BEFORE skips (EvoTowerV2)
    h_skip: Tensor | None = None  # [B, L_q, 20] fp32 gauge-centered pssm_skip + clade_skip + gemme_skip (EvoTowerV2)
    j_ij_unshrunk: Tensor | None = None  # [B, L_q, K_q, 20, 20] fp32 pre-shrink J_ij (EvoTowerV2)
    # Canonical-pair / low-rank fast-Potts representations (Speedups A/B/C; zero dense [B,L,K,20,20] in train!)
    j_p: Tensor | None = None  # [P, 20, 20] fp32 shrunk canonical couplings (Arm A fast-Potts)
    j_p_unshrunk: Tensor | None = None  # [P, 20, 20] fp32 pre-shrink canonical couplings (Arm A fast-Potts)
    j_u_dc: Tensor | None = None  # [20, r] fp32 zero-sum shared AA factors (Arm B low-rank)
    j_c_p: Tensor | None = None  # [P, r, r] fp32 shrunk canonical edge cores (Arm B low-rank)
    j_c_p_unshrunk: Tensor | None = None  # [P, r, r] fp32 pre-shrink canonical edge cores (Arm B low-rank)


# ---------------------------------------------------------------------------
# On-Device Seam-Free 3D Geometry & Dual-Mask MPNN Layer
# ---------------------------------------------------------------------------


def compute_struct3d_v2_geom_torch(
    coord_n_ca_c_o: Tensor,  # [B, N_max, 4, 3] (query [0..L_b) + partner [L_b..L_b+P_b))
    coord_mask: Tensor,  # [B, N_max] bool
    torsion_pair_contig: Tensor,  # [B, N_max - 1] bool (strictly False at L-1->L seam & partner breaks)
    nbr_idx: Tensor,  # [B, L_q_max, K_tot] long in [0, N_max)
    edge_mask: Tensor,  # [B, L_q_max, K_tot] bool
    has_3d_edge: Tensor,  # [B, L_q_max, K_tot] bool
    rev_edge_slot: Tensor,  # [B, L_q_max, K_tot] long (-1 on partner / non-reciprocal edges)
    same_chain: Tensor,  # [B, L_q_max, K_tot] float32 (1.0 query-query, 0.0 query-partner)
    *,
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    pair_src_atoms: Tensor | None = None,
    pair_dst_atoms: Tensor | None = None,
    rbf_mu: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Exact fp32 3D geometry for `Struct3dTowerV2`: `(torsions[B, N_max, 9], edge_in[B, L_q_max, K_tot, 483])`.

    Guarantees:
    - Backbone torsions use `torsion_pair_contig` which is strictly `False` at every
      query-partner seam `(L_b - 1 -> L_b)` and every partner chain/residue discontinuity.
    - Query-to-partner edges (`same_chain < 0.5`) pin `rel_pos` to `+max_rel_pos` (`2 * max_rel_pos`
      one-hot bucket), set `same_chain = 0.0`, and never have `rev_edge_slot >= 0`.
    """
    device = coord_n_ca_c_o.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, n_max, _, _ = coord_n_ca_c_o.shape
        _, l_q_max, k_tot = nbr_idx.shape
        cm = coord_mask.to(torch.bool)
        zero_f = torch.zeros((), device=device, dtype=torch.float32)
        coords = torch.where(cm[:, :, None, None], coord_n_ca_c_o.to(torch.float32), zero_f)
        n_xyz = coords[:, :, 0, :]
        ca_xyz = coords[:, :, 1, :]
        c_xyz = coords[:, :, 2, :]
        o_xyz = coords[:, :, 3, :]

        # Dauparas virtual C_beta matching `features.py` bit-for-bit
        b = ca_xyz - n_xyz
        c = c_xyz - ca_xyz
        a = torch.linalg.cross(b, c, dim=-1)
        cb_xyz = -0.582_734_3 * a + 0.568_028_3 * b - 0.540_674_7 * c + ca_xyz
        atoms5 = torch.stack([n_xyz, ca_xyz, c_xyz, o_xyz, cb_xyz], dim=2)  # [B, N_max, 5, 3]

        # Seam-free fp32 backbone torsions over [0..N_max) guarded strictly by `torsion_pair_contig`
        torsions = torch.zeros((bsz, n_max, VEP_TORSION_DIM), device=device, dtype=torch.float32)
        if n_max >= 2:
            pair_b = torsion_pair_contig.to(device=device, dtype=torch.bool) & cm[:, :-1] & cm[:, 1:]
            pair_f = pair_b.to(torch.float32)

            s_phi, c_phi = _dihedral_sin_cos_torch(c_xyz[:, :-1], n_xyz[:, 1:], ca_xyz[:, 1:], c_xyz[:, 1:])
            torsions[:, 1:, 0] = torch.where(pair_b, s_phi, zero_f)
            torsions[:, 1:, 1] = torch.where(pair_b, c_phi, zero_f)
            torsions[:, 1:, 6] = pair_f

            s_psi, c_psi = _dihedral_sin_cos_torch(n_xyz[:, :-1], ca_xyz[:, :-1], c_xyz[:, :-1], n_xyz[:, 1:])
            torsions[:, :-1, 2] = torch.where(pair_b, s_psi, zero_f)
            torsions[:, :-1, 3] = torch.where(pair_b, c_psi, zero_f)
            torsions[:, :-1, 7] = pair_f

            s_omg, c_omg = _dihedral_sin_cos_torch(ca_xyz[:, :-1], c_xyz[:, :-1], n_xyz[:, 1:], ca_xyz[:, 1:])
            torsions[:, 1:, 4] = torch.where(pair_b, s_omg, zero_f)
            torsions[:, 1:, 5] = torch.where(pair_b, c_omg, zero_f)
            torsions[:, 1:, 8] = pair_f

        # Local SE(3) residue frames for all active nodes (query + partner)
        u1 = c_xyz - ca_xyz
        e1 = u1 / torch.sqrt((u1 * u1).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        u2 = n_xyz - ca_xyz
        v2 = u2 - (u2 * e1).sum(dim=-1, keepdim=True) * e1
        e2 = v2 / torch.sqrt((v2 * v2).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        e3 = torch.linalg.cross(e1, e2, dim=-1)
        frames = torch.stack([e1, e2, e3], dim=-1)  # [B, N_max, 3, 3]
        frames = torch.where(cm[:, :, None, None], frames, zero_f)

        # Edge features strictly for query source nodes [0..L_q_max) -> target nodes in [0..N_max)
        safe_j = torch.where(edge_mask, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
        safe_j = safe_j.clamp(0, max(n_max - 1, 0))
        b_idx = torch.arange(bsz, device=device, dtype=torch.long)[:, None, None]
        h3d_f = (has_3d_edge.to(torch.bool) & edge_mask).to(torch.float32)
        em_f = edge_mask.to(torch.float32)

        src_atoms = (
            pair_src_atoms
            if pair_src_atoms is not None
            else torch.tensor(PAIR_25_SRC_ATOM, device=device, dtype=torch.long)
        )
        dst_atoms = (
            pair_dst_atoms
            if pair_dst_atoms is not None
            else torch.tensor(PAIR_25_DST_ATOM, device=device, dtype=torch.long)
        )
        atoms_i = atoms5[:, :l_q_max, src_atoms, :].unsqueeze(2)  # [B, L_q, 1, 25, 3]
        atoms_j_all = atoms5[b_idx, safe_j]  # [B, L_q, K_tot, 5, 3]
        atoms_j = atoms_j_all[:, :, :, dst_atoms, :]  # [B, L_q, K_tot, 25, 3]
        diff = atoms_i - atoms_j
        dists = torch.sqrt((diff * diff).sum(dim=-1) + _FRAME_EPS)  # [B, L_q, K_tot, 25]

        d_mu = (
            rbf_mu
            if rbf_mu is not None
            else torch.linspace(VEP_RBF_D_MIN, VEP_RBF_D_MAX, num_rbf, device=device, dtype=torch.float32)
        )
        d_sigma = (VEP_RBF_D_MAX - VEP_RBF_D_MIN) / float(num_rbf)
        rbf = torch.exp(-(((dists.unsqueeze(-1) - d_mu) / d_sigma) ** 2))
        rbf = rbf.reshape(bsz, l_q_max, k_tot, VEP_NUM_PAIR_ATOMS * num_rbf) * h3d_f.unsqueeze(-1)

        frames_q = frames[:, :l_q_max]  # [B, L_q, 3, 3]
        ca_q = ca_xyz[:, :l_q_max]  # [B, L_q, 3]

        ca_j = ca_xyz[b_idx, safe_j]
        d_ca = ca_j - ca_q.unsqueeze(2)
        d_ca_unit = d_ca / torch.sqrt((d_ca * d_ca).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        dir_ca = torch.einsum("blij,blki->blkj", frames_q, d_ca_unit)

        cb_j = cb_xyz[b_idx, safe_j]
        d_cb = cb_j - ca_q.unsqueeze(2)
        d_cb_unit = d_cb / torch.sqrt((d_cb * d_cb).sum(dim=-1, keepdim=True) + _FRAME_EPS)
        dir_cb = torch.einsum("blij,blki->blkj", frames_q, d_cb_unit)

        frames_j = frames[b_idx, safe_j]
        rel_rot = torch.einsum("blai,blkaj->blkij", frames_q, frames_j).reshape(bsz, l_q_max, k_tot, 9)
        se3_feat = torch.cat([dir_ca, dir_cb, rel_rot], dim=-1) * h3d_f.unsqueeze(-1)

        # Relative position one-hot: pin inter-chain query->partner edges (`same_chain < 0.5`) to `+max_rel_pos`
        n_pos_bins = 2 * max_rel_pos + 1
        pos_i = torch.arange(l_q_max, device=device, dtype=torch.long)[None, :, None]
        rel_pos_same = (safe_j - pos_i).clamp(-max_rel_pos, max_rel_pos) + max_rel_pos
        same_chain_b = (same_chain.to(torch.float32) > 0.5) & edge_mask
        rel_pos_bin = torch.where(
            same_chain_b,
            rel_pos_same,
            torch.full_like(rel_pos_same, 2 * max_rel_pos),
        )
        rel_onehot = F.one_hot(rel_pos_bin, num_classes=n_pos_bins).to(torch.float32) * em_f.unsqueeze(-1)

        is_recip = ((rev_edge_slot >= 0) & edge_mask & same_chain_b).to(torch.float32)
        same_chain_f = same_chain_b.to(torch.float32)
        scalars = torch.stack([h3d_f, is_recip, same_chain_f], dim=-1)

        edge_in = torch.cat([rbf, se3_feat, rel_onehot, scalars], dim=-1)
        return torsions, edge_in


def _build_flat_edge_idx_rect(nbr_idx: Tensor, edge_mask: Tensor, n_max: int) -> Tensor:
    """Flattened `[B, L_q, K]` neighbor indices into `[B * N_max]` avoiding row-0 atomic contention."""
    bsz, l_q, _ = nbr_idx.shape
    device = nbr_idx.device
    batch_offsets = (torch.arange(bsz, device=device, dtype=torch.long) * n_max)[:, None, None]
    self_idx = batch_offsets + torch.arange(l_q, device=device, dtype=torch.long)[None, :, None]
    safe_nbr = nbr_idx.to(torch.long).clamp(0, max(n_max - 1, 0))
    return torch.where(edge_mask, batch_offsets + safe_nbr, self_idx)


class DualMaskEdgeGatedMpnnLayer(EdgeGatedMpnnLayer):
    """Exact BLIS `EdgeGatedMpnnLayer` with dual-mask static partner node retention (`INV-V2-PARTNER-LIFECYCLE-2`).

    Has the exact same parameter set as `EdgeGatedMpnnLayer`. Query nodes `[0..L_q_max)` receive
    full message passing, `MaskedGlobalContextGate` (pooled strictly over `query_mask`), and FFN
    updates; partner nodes `[L_b..L_b+P_b)` retain their static `h_partner_init` embeddings across
    every layer so both node messages AND edge updates see live partner context in layers `1..4`.
    """

    def forward_dual_mask(
        self,
        h: Tensor,  # [B, N_max, D]
        e: Tensor,  # [B, L_q_max, K_tot, D]
        h_partner_init: Tensor,  # [B, N_max, D] static partner embeddings (0 on query/pad)
        nbr_idx: Tensor,  # [B, L_q_max, K_tot] long in [0, N_max)
        query_mask: Tensor,  # [B, N_max] bool
        active_node_mask: Tensor,  # [B, N_max] bool (query_mask | partner_mask)
        edge_mask: Tensor,  # [B, L_q_max, K_tot] bool
        flat_edge_idx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        n_max = h.shape[1]
        l_q_max = e.shape[1]
        query_mask_q = query_mask[:, :l_q_max]
        query_mask_qf = query_mask_q.unsqueeze(-1).to(h.dtype)
        active_mask_f = active_node_mask.unsqueeze(-1).to(h.dtype)
        edge_mask_f = edge_mask.unsqueeze(-1).to(e.dtype)
        if flat_edge_idx is None:
            flat_edge_idx = _build_flat_edge_idx_rect(nbr_idx, edge_mask, n_max)

        # 1. Factored edge-gated node message (gathers from BOTH query & static partner nodes)
        h_n = self.norm_node(h)
        e_n = self.norm_edge(e)
        h_n_q = h_n[:, :l_q_max]
        m_self = self.w1_self(h_n_q).unsqueeze(2)
        m_nbr = _gather_node_neighbors(self.w1_nbr(h_n), flat_edge_idx)
        m_edge = self.w1_edge(e_n)
        m_mid = F.gelu(self.w2(F.gelu(m_self + m_nbr + m_edge)))
        m_val = self.w3(m_mid)
        m_gate = torch.sigmoid(self.w_gate(m_mid))

        deg = edge_mask_f.sum(dim=2).clamp_min(1.0)
        dh = ((m_gate * m_val) * edge_mask_f).sum(dim=2) / deg
        h_q = (h[:, :l_q_max] + self.drop(dh)) * query_mask_qf

        # 2. Padding- & partner-isolated global context FiLM gate (pools & FiLMs strictly over query_mask)
        h_q = self.global_ctx(h_q, query_mask_q)

        # 3. Query node FFN
        h_ffn = self.ffn2(self.drop(F.gelu(self.ffn1(self.norm_ffn(h_q)))))
        h_q = (h_q + self.drop(h_ffn)) * query_mask_qf

        # Recombine updated query nodes with static partner embeddings BEFORE edge update
        if n_max > l_q_max:
            h_q_pad = F.pad(h_q, (0, 0, 0, n_max - l_q_max))
        else:
            h_q_pad = h_q
        h = torch.where(query_mask.unsqueeze(-1), h_q_pad, h_partner_init) * active_mask_f

        # 4. Factored edge update (refreshed query nodes + live static partner embeddings)
        h_en = self.norm_edge_node(h)
        e_self = self.e1_self(h_en[:, :l_q_max]).unsqueeze(2)
        e_nbr = _gather_node_neighbors(self.e1_nbr(h_en), flat_edge_idx)
        de = self.e2(F.gelu(e_self + e_nbr + self.e1_edge(e_n)))
        e = (e + self.drop(de)) * edge_mask_f
        return h, e


# ---------------------------------------------------------------------------
# Independent Towers: Struct3dTowerV2 & EvoTowerV2
# ---------------------------------------------------------------------------


def quarantine_struct3d_query_edges(
    nbr_idx: Tensor,  # [B, L_q, K_tot]
    edge_mask: Tensor,  # [B, L_q, K_tot] bool
    rev_edge_slot: Tensor,  # [B, L_q, K_tot] long
    same_chain: Tensor,  # [B, L_q, K_tot] float32
    query_lengths: Tensor,  # [B] long
    k_query: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Enforces Potts query-edge quarantine (`INV-V2-PARTNER-LIFECYCLE-2`).

    Slices strictly to `[0..k_query)` and masks out any edge with `nbr_idx >= L_b` or
    `same_chain <= 0.5`, clamping neighbor indices to `0` and invalidating non-query
    reciprocal slots so partner indices can NEVER enter `head_j`, `symmetrize_and_gauge_potts`,
    or any Potts/loss gather.
    """
    nbr_q_raw = nbr_idx[:, :, :k_query].to(torch.long)
    em_q_raw = edge_mask[:, :, :k_query].to(torch.bool)
    rev_q_raw = rev_edge_slot[:, :, :k_query].to(torch.long)
    sc_q_raw = same_chain[:, :, :k_query].to(torch.float32)

    q_len_b = query_lengths.to(device=nbr_idx.device, dtype=torch.long)[:, None, None]
    query_edge_mask = em_q_raw & (nbr_q_raw >= 0) & (nbr_q_raw < q_len_b) & (sc_q_raw > 0.5)
    nbr_idx_query = torch.where(query_edge_mask, nbr_q_raw, torch.zeros_like(nbr_q_raw))
    rev_ok = query_edge_mask & (rev_q_raw >= 0) & (rev_q_raw < k_query)
    rev_slot_query = torch.where(rev_ok, rev_q_raw, torch.full_like(rev_q_raw, -1))
    return nbr_idx_query, query_edge_mask, rev_slot_query


class Struct3dTowerV2(nn.Module):
    """Pure-3D independent Potts GNN (`pvvep02_struct3d`, `2,225,660` inference params at `d=128, 4L`).

    Consumes ZERO MSA inputs. Supports BioAssembly 1 static partner-chain message passing,
    `PV3DCOF2` pocket conditioning, sequence-free `closure_3d`/SS geometry, 4-state affine
    Durbin Profile-HMM & 20-AA insertion heads, and 5 training-only auxiliary heads.
    """

    def __init__(self, cfg: Struct3dTowerV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        eps = cfg.ln_eps
        mpnn_cfg = cfg.as_mpnn_cfg()

        self.node_proj = nn.Linear(cfg.node_in_dim, d)
        self.node_ln = Fp32LayerNorm(d, eps=eps)
        self.edge_proj = nn.Linear(cfg.edge_in_dim, d)
        self.edge_ln = Fp32LayerNorm(d, eps=eps)

        self.layers = nn.ModuleList([DualMaskEdgeGatedMpnnLayer(mpnn_cfg) for _ in range(cfg.num_layers)])

        self.out_node_ln = Fp32LayerNorm(d, eps=eps)
        self.out_edge_ln = Fp32LayerNorm(d, eps=eps)

        # Inference heads
        self.head_h = nn.Linear(d, NUM_AA_CHANNELS)
        self.head_j1 = nn.Linear(d, cfg.j_head_hidden)
        self.head_j2 = nn.Linear(cfg.j_head_hidden, NUM_AA_CHANNELS * NUM_AA_CHANNELS)
        self.head_indel_hmm = nn.Linear(d, NUM_INDEL_HMM_CHANNELS)
        self.head_ins_aa = nn.Linear(d, NUM_AA_CHANNELS)

        # Non-persistent fp32 geometry buffers (zero state_dict overhead)
        self.register_buffer("_pair_src_atoms", torch.tensor(PAIR_25_SRC_ATOM, dtype=torch.long), persistent=False)
        self.register_buffer("_pair_dst_atoms", torch.tensor(PAIR_25_DST_ATOM, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_rbf_mu",
            torch.linspace(VEP_RBF_D_MIN, VEP_RBF_D_MAX, cfg.num_rbf, dtype=torch.float32),
            persistent=False,
        )

        # 5 training-only privileged auxiliary heads (0 inference bytes / FLOPs)
        self.aux_interface = nn.Linear(d, 1)
        self.aux_func_sites = nn.Linear(d, VEP_NUM_FUNC_SITE_CHANNELS)
        self.aux_dynamics = nn.Linear(d, 2)
        self.aux_pvtopo = nn.Linear(d, NUM_PVTOPO_STATES)
        self.aux_phylo_rate = nn.Linear(d, NUM_KINGDOM_RATE_CHANNELS)

    def encode_backbone(
        self,
        base_node_feat: Tensor,  # [B, N_max, 67]
        coord_n_ca_c_o: Tensor,  # [B, N_max, 4, 3]
        coord_mask: Tensor,  # [B, N_max] bool
        torsion_pair_contig: Tensor,  # [B, N_max - 1] bool
        query_mask: Tensor,  # [B, N_max] bool
        partner_mask: Tensor,  # [B, N_max] bool
        nbr_idx: Tensor,  # [B, L_q_max, K_tot] long
        edge_mask: Tensor,  # [B, L_q_max, K_tot] bool
        has_3d_edge: Tensor,  # [B, L_q_max, K_tot] bool
        rev_edge_slot: Tensor,  # [B, L_q_max, K_tot] long
        same_chain: Tensor,  # [B, L_q_max, K_tot] float32
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Runs on-device fp32 seam-free geometry + dual-mask 4-layer MPNN.

        Returns `(h_out_query [B, L_q_max, D], e_out_all [B, L_q_max, K_tot, D], h_final_all [B, N_max, D])`.
        """
        l_q_max = nbr_idx.shape[1]
        n_max = base_node_feat.shape[1]
        active_node_mask = query_mask.to(torch.bool) | partner_mask.to(torch.bool)

        torsions, edge_in = compute_struct3d_v2_geom_torch(
            coord_n_ca_c_o=coord_n_ca_c_o,
            coord_mask=coord_mask,
            torsion_pair_contig=torsion_pair_contig,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            has_3d_edge=has_3d_edge,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
            num_rbf=self.cfg.num_rbf,
            max_rel_pos=self.cfg.max_rel_pos,
            pair_src_atoms=self._pair_src_atoms,
            pair_dst_atoms=self._pair_dst_atoms,
            rbf_mu=self._rbf_mu,
        )

        active_f32 = active_node_mask.unsqueeze(-1).to(torch.float32)
        node_in = torch.cat([base_node_feat.to(torch.float32), torsions], dim=-1) * active_f32
        edge_in = edge_in * edge_mask.unsqueeze(-1).to(torch.float32)

        h_init = self.node_ln(self.node_proj(node_in))
        h_init = h_init * active_node_mask.unsqueeze(-1).to(h_init.dtype)
        h_partner_init = h_init * partner_mask.to(torch.bool).unsqueeze(-1).to(h_init.dtype)

        e = self.edge_ln(self.edge_proj(edge_in))
        e = e * edge_mask.unsqueeze(-1).to(e.dtype)

        h = h_init
        flat_edge_idx = _build_flat_edge_idx_rect(nbr_idx, edge_mask, n_max)
        for layer in self.layers:
            h, e = layer.forward_dual_mask(
                h=h,
                e=e,
                h_partner_init=h_partner_init,
                nbr_idx=nbr_idx,
                query_mask=query_mask,
                active_node_mask=active_node_mask,
                edge_mask=edge_mask,
                flat_edge_idx=flat_edge_idx,
            )

        query_mask_q = query_mask[:, :l_q_max]
        h_out_q = self.out_node_ln(h[:, :l_q_max]) * query_mask_q.unsqueeze(-1).to(h.dtype)
        e_out = self.out_edge_ln(e) * edge_mask.unsqueeze(-1).to(e.dtype)
        return h_out_q, e_out, h

    def forward(
        self,
        batch: dict[str, Any],
        *,
        return_aux: bool = False,
    ) -> TowerV2Outputs:
        """Pure-3D forward strictly isolated from MSA features, `aa_u8`, and all targets."""
        query_mask = batch["query_mask"].to(torch.bool)
        partner_mask = batch["partner_mask"].to(torch.bool)
        nbr_idx = batch["nbr_idx"]
        edge_mask = batch["edge_mask"].to(torch.bool)
        rev_edge_slot = batch["rev_edge_slot"]
        same_chain = batch["same_chain"]
        query_lengths = batch["query_lengths"]

        l_q_max = nbr_idx.shape[1]
        k_q = int(self.cfg.k_neighbors)
        query_mask_q = query_mask[:, :l_q_max]

        h_out_q, e_out_all, _ = self.encode_backbone(
            base_node_feat=batch["base_node_feat"],
            coord_n_ca_c_o=batch["coord_n_ca_c_o"],
            coord_mask=batch["coord_mask"],
            torsion_pair_contig=batch["torsion_pair_contig"],
            query_mask=query_mask,
            partner_mask=partner_mask,
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            has_3d_edge=batch["has_3d_edge"],
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
        )

        # Potts query-edge quarantine: slice strictly to [0..K_q) and reject any j >= L_b or same_chain == 0
        nbr_q, q_edge_mask, rev_q = quarantine_struct3d_query_edges(
            nbr_idx=nbr_idx,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            same_chain=same_chain,
            query_lengths=query_lengths,
            k_query=k_q,
        )
        e_out_q = e_out_all[:, :, :k_q] * q_edge_mask.unsqueeze(-1).to(e_out_all.dtype)

        h_raw = self.head_h(h_out_q)
        j_raw = self.head_j2(F.gelu(self.head_j1(e_out_q)))
        h_i, j_ij = symmetrize_and_gauge_potts(
            h_raw=h_raw,
            j_raw=j_raw,
            nbr_idx=nbr_q,
            rev_edge_slot=rev_q,
            res_mask=query_mask_q,
            edge_mask=q_edge_mask,
        )

        with torch.amp.autocast(device_type=h_out_q.device.type, enabled=False):
            h32 = h_out_q.to(torch.float32)
            q_f = query_mask_q.unsqueeze(-1).to(torch.float32)
            indel_hmm_logits = self.head_indel_hmm(h32) * q_f
            ins_aa_logits = self.head_ins_aa(h32) * q_f

            aux_dict: dict[str, Tensor] = {}
            if return_aux:
                aux_dict = {
                    "interface_logits": self.aux_interface(h32).squeeze(-1) * query_mask_q.to(torch.float32),
                    "func_site_logits": self.aux_func_sites(h32) * q_f,
                    "dynamics_pred": self.aux_dynamics(h32) * q_f,
                    "pvtopo_logits": self.aux_pvtopo(h32) * q_f,
                    "phylo_rate_pred": self.aux_phylo_rate(h32) * q_f,
                }

        return TowerV2Outputs(
            h_i=h_i,
            J_ij=j_ij,
            indel_hmm_logits=indel_hmm_logits,
            ins_aa_logits=ins_aa_logits,
            aux=aux_dict,
        )


def compute_evo_v2_edge_features_torch(
    nbr_idx: Tensor,  # [B, L, K] long
    edge_mask: Tensor,  # [B, L, K] bool
    rev_edge_slot: Tensor,  # [B, L, K] long
    apc_mi_val: Tensor,  # [B, L, K] float32
    is_local_seq: Tensor,  # [B, L, K] float32
    *,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> Tensor:
    """Lightweight fp32 evolutionary edge features `[B, L, K, 69]` (ZERO 3D geometry / RBFs)."""
    device = nbr_idx.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        _, seq_len, _ = nbr_idx.shape
        em = edge_mask.to(torch.bool)
        em_f = em.to(torch.float32)
        safe_j = torch.where(em, nbr_idx.to(torch.long), torch.zeros_like(nbr_idx, dtype=torch.long))
        safe_j = safe_j.clamp(0, max(seq_len - 1, 0))

        n_pos_bins = 2 * int(max_rel_pos) + 1
        pos_i = torch.arange(seq_len, device=device, dtype=torch.long)[None, :, None]
        rel_pos = (safe_j - pos_i).clamp(-max_rel_pos, max_rel_pos) + max_rel_pos
        rel_onehot = F.one_hot(rel_pos, num_classes=n_pos_bins).to(torch.float32) * em_f.unsqueeze(-1)

        zero_f = torch.zeros((), device=device, dtype=torch.float32)
        apc_clean = torch.where(em, apc_mi_val.to(torch.float32), zero_f)
        has_apc = ((apc_clean > 0.0) & em).to(torch.float32)
        local_f = torch.where(em, is_local_seq.to(torch.float32), zero_f)
        is_recip = ((rev_edge_slot >= 0) & em).to(torch.float32)
        scalars = torch.stack([apc_clean, has_apc, local_f, is_recip], dim=-1)
        return torch.cat([rel_onehot, scalars], dim=-1)


def _compute_active_tier_neff_torch(
    node_feat: Tensor,  # [B, L, 119] or [B, L, 159]
    res_mask: Tensor,  # [B, L] bool
) -> tuple[Tensor, Tensor]:
    """Single source of truth for active-tier `N_eff` (`INV-V21-NEFF-PARITY`).

    Derives per-column `neff_col = expm1(6.0 * clamp(nf[..., 66], 0.0, 2.0))` strictly masked by
    `valid_col = res_mask & (nf[..., 71] > 0.5)` (`0.0` on absent/masked/padded columns), and
    protein-level `neff_prot = max_i(neff_col[b, i])` (`0.0` on orphans).
    """
    with torch.amp.autocast(device_type=node_feat.device.type, enabled=False):
        nf32 = node_feat.to(torch.float32)
        valid_col = res_mask.to(torch.bool) & (nf32[..., 71] > 0.5)
        zeros = torch.zeros_like(nf32[..., 66])
        raw_log = torch.where(valid_col, nf32[..., 66], zeros).clamp(0.0, 2.0)
        neff_col = torch.where(valid_col, torch.expm1(6.0 * raw_log), zeros)
        neff_prot = neff_col.max(dim=1).values
        return neff_col, neff_prot


# ---------------------------------------------------------------------------
# EvoTowerV3 Reversible CTMC Prior & Degeneracy-Safe Fréchet Backward
# ---------------------------------------------------------------------------


def _build_blosum62_ctmc_init() -> tuple[Tensor, Tensor]:
    """Builds empirical non-degenerate BLOSUM62-derived `(pi_logits [20], s_raw_sym [190])` init."""
    b62 = np.asarray(BLOSUM62_20X20_SCORES, dtype=np.float64)
    s_target = np.exp(b62 * (math.log(2.0) / 2.0))
    triu_r, triu_c = np.triu_indices(NUM_AA_CHANNELS, k=1)
    s_vals = np.maximum(s_target[triu_r, triu_c], 1.0e-5)
    # Exact inverse of softplus(x) = log(1 + exp(x)) = s_val -> x = log(expm1(s_val))
    s_raw = np.log(np.expm1(s_vals)).astype(np.float32)
    pi_logits = np.zeros((NUM_AA_CHANNELS,), dtype=np.float32)
    return torch.from_numpy(pi_logits), torch.from_numpy(s_raw)


def _build_ctmc_offdiag_buffers() -> tuple[Tensor, Tensor]:
    """Precomputes branchless `[400]` scatter-free gather index & zero-diag mask for symmetric `S`."""
    idx_mat = torch.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=torch.long)
    mask_mat = torch.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=torch.float32)
    triu_r, triu_c = torch.triu_indices(NUM_AA_CHANNELS, NUM_AA_CHANNELS, offset=1)
    for k in range(int(triu_r.numel())):
        r = int(triu_r[k])
        c = int(triu_c[k])
        idx_mat[r, c] = k
        idx_mat[c, r] = k
        mask_mat[r, c] = 1.0
        mask_mat[c, r] = 1.0
    return idx_mat.reshape(-1), mask_mat.reshape(-1)


class _SymExpmMatvecFn(torch.autograd.Function):
    """Exact degeneracy-safe symmetric matrix-exponential matvec `y_n = x_n exp(t_n M)` (`INV-V30-CTMC-REVERSIBILITY`).

    Eigendecomposes symmetric `M = V diag(lam) V^T` (`lam <= 0`) in forward and computes exact reverse-mode
    Fréchet derivative via the divided-difference kernel `K_ab(t) = (exp(t*lam_a) - exp(t*lam_b)) / (lam_a - lam_b)`
    collapsing smoothly to `t * exp(t * 0.5*(lam_a + lam_b))` whenever `|lam_a - lam_b| < 1e-5` using
    rank-1 separable BLAS GEMMs (zero `[N, 20, 20]` tensor allocation, `0` TorchDynamo graph breaks).
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, mat_m: Tensor, t: Tensor) -> Tensor:
        m_sym = 0.5 * (mat_m + mat_m.transpose(-1, -2))
        lam, vecs = torch.linalg.eigh(m_sym)
        lam = lam.clamp_max(0.0)
        x_tilde = x @ vecs  # [N, A]
        exp_t = torch.exp(t.unsqueeze(-1) * lam.unsqueeze(0))  # [N, A]
        y = (x_tilde * exp_t) @ vecs.transpose(-1, -2)  # [N, A]
        ctx.save_for_backward(vecs, lam, x_tilde, exp_t, t)
        return y

    @staticmethod
    def backward(ctx: Any, grad_y: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        vecs, lam, x_tilde, exp_t, t = ctx.saved_tensors
        g_tilde = grad_y @ vecs  # [N, A]

        grad_x: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_x = (g_tilde * exp_t) @ vecs.transpose(-1, -2)

        grad_m: Tensor | None = None
        if ctx.needs_input_grad[1]:
            diff_lam = lam.unsqueeze(1) - lam.unsqueeze(0)  # [A, A]
            near_deg = diff_lam.abs() < 1.0e-5
            safe_diff = torch.where(near_deg, torch.ones_like(diff_lam), diff_lam)
            w_off = (
                ((x_tilde * exp_t).transpose(0, 1) @ g_tilde)
                - (x_tilde.transpose(0, 1) @ (g_tilde * exp_t))
            ) / safe_diff
            exp_half = torch.exp(0.5 * t.unsqueeze(-1) * lam.unsqueeze(0))
            w_deg = (t.unsqueeze(-1) * x_tilde * exp_half).transpose(0, 1) @ (g_tilde * exp_half)
            w_mat = torch.where(near_deg, w_deg, w_off)
            w_sym = 0.5 * (w_mat + w_mat.transpose(0, 1))
            grad_m = vecs @ w_sym @ vecs.transpose(0, 1)

        grad_t: Tensor | None = None
        if ctx.needs_input_grad[2]:
            grad_t = (x_tilde * g_tilde * lam.unsqueeze(0) * exp_t).sum(dim=-1)

        return grad_x, grad_m, grad_t


def _build_ctmc_pi_and_m(
    pi_logits: Tensor,  # [20]
    s_raw_sym: Tensor,  # [190]
    offdiag_idx: Tensor,  # [400] long
    offdiag_mask: Tensor,  # [400] fp32
) -> tuple[Tensor, Tensor]:
    """Constructs stationary `pi [20]` and unit-rate symmetric similarity matrix `M = D^{1/2} Q D^{-1/2}` `[20, 20]`."""
    pi_raw = F.softmax(pi_logits.to(torch.float32), dim=-1)
    pi = pi_raw.clamp_min(1.0e-6)
    pi = pi / pi.sum()

    s_pos = F.softplus(s_raw_sym.to(torch.float32)).clamp_min(1.0e-6)
    s_mat = (s_pos.index_select(0, offdiag_idx) * offdiag_mask).reshape(NUM_AA_CHANNELS, NUM_AA_CHANNELS)

    q_off = s_mat * pi.unsqueeze(0)
    q_diag = -q_off.sum(dim=1)
    rate = (-(pi * q_diag).sum()).clamp_min(1.0e-6)

    sqrt_pi = torch.sqrt(pi)
    m_off = (sqrt_pi.unsqueeze(1) * s_mat * sqrt_pi.unsqueeze(0)) / rate
    m_mat = m_off + torch.diag(q_diag / rate)
    return pi, m_mat


# ---------------------------------------------------------------------------
# GPU Speedups A, B, and C: Canonical Pairs, Fused (1+H) Potts & Low-Rank J
# ---------------------------------------------------------------------------


class TriuSymSkewIndex(nn.Module):
    """Constant index buffers mapping compact upper-triangular `(n*(n+1)/2, n*(n-1)/2)` <-> `[n, n]`."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = int(n)
        sym_r, sym_c = torch.triu_indices(self.n, self.n, offset=0)
        skew_r, skew_c = torch.triu_indices(self.n, self.n, offset=1)
        self.register_buffer("sym_r", sym_r, persistent=False)
        self.register_buffer("sym_c", sym_c, persistent=False)
        self.register_buffer("skew_r", skew_r, persistent=False)
        self.register_buffer("skew_c", skew_c, persistent=False)

        sym_lookup = torch.empty((self.n, self.n), dtype=torch.long)
        for idx in range(int(sym_r.numel())):
            r, c = int(sym_r[idx]), int(sym_c[idx])
            sym_lookup[r, c] = idx
            sym_lookup[c, r] = idx

        skew_lookup = torch.zeros((self.n, self.n), dtype=torch.long)
        skew_sign = torch.zeros((self.n, self.n), dtype=torch.float32)
        for idx in range(int(skew_r.numel())):
            r, c = int(skew_r[idx]), int(skew_c[idx])
            skew_lookup[r, c] = idx
            skew_lookup[c, r] = idx
            skew_sign[r, c] = 1.0
            skew_sign[c, r] = -1.0

        self.register_buffer("sym_expand_flat", sym_lookup.reshape(-1), persistent=False)
        self.register_buffer("skew_expand_flat", skew_lookup.reshape(-1), persistent=False)
        self.register_buffer("skew_sign_flat", skew_sign.reshape(-1), persistent=False)

    def reconstruct(self, y_sym: Tensor, y_skew: Tensor | None = None) -> Tensor:
        """Reconstructs `[..., n, n]` matrix from `y_sym [..., n*(n+1)/2]` and optional `y_skew [..., n*(n-1)/2]`."""
        lead = y_sym.shape[:-1]
        full = y_sym.index_select(-1, self.sym_expand_flat)
        if y_skew is not None and int(self.skew_r.numel()) > 0:
            skew_part = y_skew.index_select(-1, self.skew_expand_flat) * self.skew_sign_flat.to(y_skew.dtype)
            full = full + skew_part
        return full.reshape(*lead, self.n, self.n)


def extract_canonical_reciprocal_pairs_numpy(
    nbr_idx: np.ndarray,  # [B, L, K] int
    rev_edge_slot: np.ndarray,  # [B, L, K] int (-1 if non-reciprocal)
    edge_mask: np.ndarray,  # [B, L, K] bool
) -> dict[str, Tensor]:
    """Pre-extracts canonical undirected reciprocal pairs `(i < j)` on CPU with `P >= 1` dummy fallback.

    When no reciprocal edges exist (`P == 0`), emits a single masked entry (`pair_mask = [False]`)
    so `P >= 1` is always a backed SymInt (`0` TorchDynamo graph breaks under `dynamic=True`).
    """
    _, seq_len, k = nbr_idx.shape
    i_grid = np.arange(seq_len, dtype=np.int64)[None, :, None]
    canon_mask = (rev_edge_slot >= 0) & edge_mask & (i_grid < nbr_idx)
    flat_e_fwd = np.flatnonzero(canon_mask)

    if flat_e_fwd.size == 0:
        return {
            "pair_u": torch.zeros((1,), dtype=torch.long),
            "pair_v": torch.zeros((1,), dtype=torch.long),
            "pair_e_fwd": torch.zeros((1,), dtype=torch.long),
            "pair_e_rev": torch.zeros((1,), dtype=torch.long),
            "pair_b": torch.zeros((1,), dtype=torch.long),
            "pair_mask": torch.zeros((1,), dtype=torch.bool),
        }

    lk = seq_len * k
    b_idx = flat_e_fwd // lk
    i_idx = (flat_e_fwd % lk) // k
    j_idx = nbr_idx.reshape(-1)[flat_e_fwd].astype(np.int64, copy=False)
    s_rev = rev_edge_slot.reshape(-1)[flat_e_fwd].astype(np.int64, copy=False)

    pair_u = b_idx * seq_len + i_idx
    pair_v = b_idx * seq_len + j_idx
    pair_e_rev = pair_v * k + s_rev
    pair_mask = np.ones((flat_e_fwd.size,), dtype=np.bool_)

    return {
        "pair_u": torch.from_numpy(pair_u),
        "pair_v": torch.from_numpy(pair_v),
        "pair_e_fwd": torch.from_numpy(flat_e_fwd),
        "pair_e_rev": torch.from_numpy(pair_e_rev),
        "pair_b": torch.from_numpy(b_idx),
        "pair_mask": torch.from_numpy(pair_mask),
    }


def _extract_canonical_reciprocal_pairs_torch(
    nbr_idx: Tensor,  # [B, L, K]
    rev_edge_slot: Tensor,  # [B, L, K]
    edge_mask: Tensor,  # [B, L, K]
) -> dict[str, Tensor]:
    """On-device fallback pair extractor for callers constructing raw dicts outside `collate_evo_v2_batch`."""
    device = nbr_idx.device
    _, seq_len, k = nbr_idx.shape
    nbr_l = nbr_idx.to(torch.long)
    rev_l = rev_edge_slot.to(torch.long)
    em = edge_mask.to(torch.bool)
    i_grid = torch.arange(seq_len, device=device, dtype=torch.long)[None, :, None]
    canon_mask = (rev_l >= 0) & em & (i_grid < nbr_l)
    b_idx, i_idx, s_fwd = torch.nonzero(canon_mask, as_tuple=True)
    if b_idx.numel() == 0:
        return {
            "pair_u": torch.zeros((1,), device=device, dtype=torch.long),
            "pair_v": torch.zeros((1,), device=device, dtype=torch.long),
            "pair_e_fwd": torch.zeros((1,), device=device, dtype=torch.long),
            "pair_e_rev": torch.zeros((1,), device=device, dtype=torch.long),
            "pair_b": torch.zeros((1,), device=device, dtype=torch.long),
            "pair_mask": torch.zeros((1,), device=device, dtype=torch.bool),
        }
    j_idx = nbr_l[b_idx, i_idx, s_fwd]
    s_rev = rev_l[b_idx, i_idx, s_fwd]
    pair_u = b_idx * seq_len + i_idx
    pair_v = b_idx * seq_len + j_idx
    return {
        "pair_u": pair_u,
        "pair_v": pair_v,
        "pair_e_fwd": pair_u * k + s_fwd,
        "pair_e_rev": pair_v * k + s_rev,
        "pair_b": b_idx,
        "pair_mask": torch.ones_like(pair_u, dtype=torch.bool),
    }


def scatter_canonical_j_to_dense_masked(
    j_p: Tensor,  # [P, 20, 20] fp32
    pair_e_fwd: Tensor,  # [P] long
    pair_e_rev: Tensor,  # [P] long
    pair_mask: Tensor,  # [P] bool
    bsz: int,
    seq_len: int,
    k: int,
) -> Tensor:
    """Scatters canonical `J_p [P, 20, 20]` back to dense `[B, L, K, 20, 20]` (safe when `pair_mask` is all-False)."""
    j_m = j_p.to(torch.float32) * pair_mask.to(torch.float32)[:, None, None]
    j_flat = j_m.new_zeros((bsz * seq_len * k, NUM_AA_CHANNELS, NUM_AA_CHANNELS))
    j_flat = j_flat.index_add(0, pair_e_fwd, j_m)
    j_flat = j_flat.index_add(0, pair_e_rev, j_m.transpose(-1, -2))
    return j_flat.reshape(bsz, seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS)


def potts_conditional_logits_multi(
    h_i: Tensor,  # [B, L, 20] fp32
    J_ij: Tensor,  # [B, L, K, 20, 20] fp32
    nbr_idx: Tensor,  # [B, L, K] long
    edge_mask: Tensor,  # [B, L, K] bool
    all_seqs: Tensor,  # [B, S, L] long (`S = 1 + H`)
) -> Tensor:
    """Speedup A: single-pass fused `(1 + H)` conditional Potts logits `[B, S, L, 20]` from dense `J_ij`."""
    device = h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, seq_len, k = nbr_idx.shape
        num_slots = all_seqs.shape[1]
        em = edge_mask.to(torch.bool)
        batch_offsets = (torch.arange(bsz, device=device, dtype=torch.long) * seq_len)[:, None, None]
        safe_flat_j = torch.where(em, batch_offsets + nbr_idx.to(torch.long), batch_offsets)

        seqs_bls = all_seqs.transpose(1, 2).reshape(bsz * seq_len, num_slots)
        nbr_aa = seqs_bls[safe_flat_j]  # [B, L, K, S]
        valid_nbr_aa = em.unsqueeze(-1) & (nbr_aa >= 0) & (nbr_aa < NUM_AA_CHANNELS)
        safe_aa = torch.where(valid_nbr_aa, nbr_aa.to(torch.long), torch.zeros_like(nbr_aa, dtype=torch.long))

        gather_idx = safe_aa.unsqueeze(3).expand(bsz, seq_len, k, NUM_AA_CHANNELS, num_slots)
        j_cols = torch.gather(J_ij.to(torch.float32), dim=-1, index=gather_idx)
        j_sum = (j_cols * valid_nbr_aa.unsqueeze(3).to(torch.float32)).sum(dim=2)
        return h_i.to(torch.float32).unsqueeze(1) + j_sum.permute(0, 3, 1, 2)


def potts_conditional_logits_canonical_multi(
    h_i: Tensor,  # [B, L, 20] fp32
    j_p: Tensor,  # [P, 20, 20] fp32 (already zeroed on `~pair_mask`)
    pair_u: Tensor,  # [P] long
    pair_v: Tensor,  # [P] long
    all_seqs: Tensor,  # [B, S, L] long
) -> Tensor:
    """Combined A+B: fused `(1 + H)` conditional Potts logits directly from canonical `J_p [P, 20, 20]`."""
    device = h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, seq_len, _ = h_i.shape
        num_slots = all_seqs.shape[1]
        p_cnt = j_p.shape[0]
        j32 = j_p.to(torch.float32)

        seqs_bls = all_seqs.transpose(1, 2).reshape(bsz * seq_len, num_slots)
        aa_u = seqs_bls[pair_u]  # [P, S]
        aa_v = seqs_bls[pair_v]  # [P, S]

        valid_u = (aa_u >= 0) & (aa_u < NUM_AA_CHANNELS)
        valid_v = (aa_v >= 0) & (aa_v < NUM_AA_CHANNELS)
        safe_u = torch.where(valid_u, aa_u.to(torch.long), torch.zeros_like(aa_u, dtype=torch.long))
        safe_v = torch.where(valid_v, aa_v.to(torch.long), torch.zeros_like(aa_v, dtype=torch.long))

        idx_v = safe_v.unsqueeze(1).expand(p_cnt, NUM_AA_CHANNELS, num_slots)
        contrib_u = torch.gather(j32, dim=2, index=idx_v) * valid_v.unsqueeze(1).to(torch.float32)

        idx_u = safe_u.unsqueeze(2).expand(p_cnt, num_slots, NUM_AA_CHANNELS)
        contrib_v = (
            torch.gather(j32, dim=1, index=idx_u) * valid_u.unsqueeze(2).to(torch.float32)
        ).transpose(1, 2)

        j_sum = j32.new_zeros((bsz * seq_len, NUM_AA_CHANNELS, num_slots))
        j_sum = j_sum.index_add(0, pair_u, contrib_u)
        j_sum = j_sum.index_add(0, pair_v, contrib_v)

        j_sum_bsla = j_sum.reshape(bsz, seq_len, NUM_AA_CHANNELS, num_slots).permute(0, 3, 1, 2)
        return h_i.to(torch.float32).unsqueeze(1) + j_sum_bsla


def potts_conditional_logits_lowrank_multi(
    h_i: Tensor,  # [B, L, 20] fp32
    u_dc: Tensor,  # [20, r] fp32 zero-sum factors
    c_p: Tensor,  # [P, r, r] fp32 (already zeroed on `~pair_mask`)
    pair_u: Tensor,  # [P] long
    pair_v: Tensor,  # [P] long
    all_seqs: Tensor,  # [B, S, L] long
) -> Tensor:
    """Speedup C: direct `O(r)` fused `(1 + H)` conditional Potts logits without materializing `[P, 20, 20]`."""
    device = h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bsz, seq_len, _ = h_i.shape
        num_slots = all_seqs.shape[1]
        r = u_dc.shape[1]
        u32 = u_dc.to(torch.float32)
        c32 = c_p.to(torch.float32)

        u_pad = torch.cat([u32, u32.new_zeros((1, r))], dim=0)  # [21, r]
        seqs_bls = all_seqs.transpose(1, 2).reshape(bsz * seq_len, num_slots)
        valid_seq = (seqs_bls >= 0) & (seqs_bls < NUM_AA_CHANNELS)
        safe_seq = torch.where(
            valid_seq, seqs_bls.to(torch.long), torch.full_like(seqs_bls, NUM_AA_CHANNELS, dtype=torch.long)
        )

        node_u = F.embedding(safe_seq, u_pad)  # [B*L, S, r]
        node_u_flat = node_u.reshape(bsz * seq_len, num_slots * r)
        eu = F.embedding(pair_u, node_u_flat).reshape(-1, num_slots, r)
        ev = F.embedding(pair_v, node_u_flat).reshape(-1, num_slots, r)

        msg_to_u = torch.bmm(ev, c32.transpose(-1, -2))  # [P, S, r]
        msg_to_v = torch.bmm(eu, c32)  # [P, S, r]

        z_node = c32.new_zeros((bsz * seq_len, num_slots, r))
        z_node = z_node.index_add(0, pair_u, msg_to_u)
        z_node = z_node.index_add(0, pair_v, msg_to_v)

        j_sum = (
            torch.matmul(z_node, u32.transpose(0, 1))
            .reshape(bsz, seq_len, num_slots, NUM_AA_CHANNELS)
            .permute(0, 2, 1, 3)
        )
        return h_i.to(torch.float32).unsqueeze(1) + j_sum


def canonical_j_l2_masked(j_p_unshrunk: Tensor, pair_mask: Tensor) -> Tensor:
    """Exact Potts coupling L2 over canonical pairs matching dense `(j_ij**2).sum() / (recip_cnt * 400)`."""
    pm_f = pair_mask.to(torch.float32)
    j32 = j_p_unshrunk.to(torch.float32) * pm_f[:, None, None]
    p_valid = pm_f.sum()
    return (j32 * j32).sum() / (p_valid * float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)).clamp_min(1.0)


def lowrank_exact_j_l2_masked(u_dc: Tensor, c_p_unshrunk: Tensor, pair_mask: Tensor) -> Tensor:
    """Exact `||U_dc C_p U_dc^T||_F^2 / (P * 400)` via `O(r^3)` Gram trace `tr(G C_p G C_p^T)`."""
    pm_f = pair_mask.to(torch.float32)
    u32 = u_dc.to(torch.float32)
    c32 = c_p_unshrunk.to(torch.float32) * pm_f[:, None, None]
    gram = u32.transpose(0, 1) @ u32  # [r, r]
    cg = torch.matmul(c32, gram)  # [P, r, r]
    gc = torch.matmul(gram, c32)  # [P, r, r]
    frob_sq_sum = (cg * gc).sum()
    p_valid = pm_f.sum()
    return frob_sq_sum / (p_valid * float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)).clamp_min(1.0)


def potts_wt_and_homolog_nll_from_cond_multi(
    cond_all: Tensor,  # [B, 1+H_sel, L, 20] fp32
    res_mask: Tensor,  # [B, L] bool
    aa_u8: Tensor,  # [B, L] long
    homolog_aa: Tensor,  # [B, H_sel, L] long
    homolog_valid: Tensor,  # [B, H_sel] bool
    has_msa: Tensor,  # [B] bool
    site_weight: Tensor | None = None,
    w_potts_wt: float = 1.0,
    wt_label_smoothing: float = 0.0,
    w_homolog_nll: float = 0.5,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact fp32 WT + Multi-Homolog Potts pseudolikelihood from fused `[B, 1+H_sel, L, 20]` logits."""
    device = cond_all.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        log_p_all = F.log_softmax(cond_all.to(torch.float32), dim=-1)

        wt_log_p = log_p_all[:, 0, :, :]
        wt_valid = res_mask & (aa_u8 >= 0) & (aa_u8 < NUM_AA_CHANNELS)
        safe_wt = torch.where(wt_valid, aa_u8, torch.zeros_like(aa_u8))
        wt_nll_tok = -torch.gather(wt_log_p, dim=-1, index=safe_wt.unsqueeze(-1)).squeeze(-1)
        wt_vf = wt_valid.to(torch.float32)
        wt_cnt = wt_vf.sum().clamp_min(1.0)
        potts_wt_nll = (wt_nll_tok * wt_vf).sum() / wt_cnt

        if w_potts_wt > 0.0:
            if wt_label_smoothing > 0.0:
                eps_ls = float(wt_label_smoothing)
                uniform_nll = -wt_log_p.mean(dim=-1)
                wt_tok_loss = (1.0 - eps_ls) * wt_nll_tok + eps_ls * uniform_nll
                weighted_wt = float(w_potts_wt) * ((wt_tok_loss * wt_vf).sum() / wt_cnt)
            else:
                weighted_wt = float(w_potts_wt) * potts_wt_nll
        else:
            weighted_wt = cond_all.sum() * 0.0

        if w_homolog_nll > 0.0 and homolog_aa.shape[1] > 0:
            hom_log_p = log_p_all[:, 1:, :, :]
            row_ok = homolog_valid & has_msa.unsqueeze(1)
            n_valid_hom_slots = row_ok.to(torch.float32).sum(dim=1)
            inv_hom_slots = (1.0 / n_valid_hom_slots.clamp_min(1.0)).view(-1, 1, 1)

            h_valid = (
                res_mask.unsqueeze(1)
                & row_ok.unsqueeze(2)
                & (homolog_aa >= 0)
                & (homolog_aa < NUM_AA_CHANNELS)
            )
            safe_h = torch.where(h_valid, homolog_aa, torch.zeros_like(homolog_aa))
            h_nll = -torch.gather(hom_log_p, dim=-1, index=safe_h.unsqueeze(-1)).squeeze(-1)
            hf = h_valid.to(torch.float32) * inv_hom_slots
            if site_weight is not None:
                hf = hf * site_weight.unsqueeze(1)
            potts_homolog_nll = (h_nll * hf).sum() / hf.sum().clamp_min(1.0)
        else:
            potts_homolog_nll = cond_all.sum() * 0.0

        return wt_log_p, potts_wt_nll, weighted_wt, potts_homolog_nll


class EvoTowerV2(nn.Module):
    """Pure-MSA independent Potts GNN (`pvvep02_evo`, `v2.0` / `v2.1` / `v3.0` `EvoTowerV3`).

    Consumes ZERO 3D coordinates, ZERO 3D RBFs, ZERO `compute_geom_features_torch` calls,
    and has ZERO 3D auxiliary heads.
    """

    def __init__(self, cfg: EvoTowerV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        eps = cfg.ln_eps
        mpnn_cfg = cfg.as_mpnn_cfg()

        self.node_proj = nn.Linear(cfg.node_in_dim, d)
        self.node_ln = Fp32LayerNorm(d, eps=eps)
        self.edge_proj = nn.Linear(cfg.edge_in_dim, d)
        self.edge_ln = Fp32LayerNorm(d, eps=eps)

        self.layers = nn.ModuleList([EdgeGatedMpnnLayer(mpnn_cfg) for _ in range(cfg.num_layers)])

        self.out_node_ln = Fp32LayerNorm(d, eps=eps)
        self.out_edge_ln = Fp32LayerNorm(d, eps=eps)

        self.head_h = nn.Linear(d, NUM_AA_CHANNELS)
        self.head_j1 = nn.Linear(d, cfg.j_head_hidden)

        # Coupling projection head: Legacy dense | Arm A fast canonical (210+190) | Arm B low-rank bilinear
        self.head_j2: nn.Linear | None = None
        self.head_j2_sym: nn.Linear | None = None
        self.head_j2_anti: nn.Linear | None = None
        self.triu_20: TriuSymSkewIndex | None = None
        self.j_u: nn.Parameter | None = None
        self.head_c_sym: nn.Linear | None = None
        self.head_c_anti: nn.Linear | None = None
        self.triu_r: TriuSymSkewIndex | None = None

        if cfg.j_low_rank > 0:
            r = int(cfg.j_low_rank)
            sym_dim = (r * (r + 1)) // 2
            anti_dim = (r * (r - 1)) // 2
            self.j_u = nn.Parameter(torch.randn(NUM_AA_CHANNELS, r) * (float(r) ** -0.5))
            self.head_c_sym = nn.Linear(cfg.j_head_hidden, sym_dim, bias=True)
            self.head_c_anti = nn.Linear(cfg.j_head_hidden, anti_dim, bias=False) if anti_dim > 0 else None
            self.triu_r = TriuSymSkewIndex(r)
        elif cfg.use_fast_potts:
            sym_dim_20 = (NUM_AA_CHANNELS * (NUM_AA_CHANNELS + 1)) // 2  # 210
            anti_dim_20 = (NUM_AA_CHANNELS * (NUM_AA_CHANNELS - 1)) // 2  # 190
            self.head_j2_sym = nn.Linear(cfg.j_head_hidden, sym_dim_20, bias=True)
            self.head_j2_anti = nn.Linear(cfg.j_head_hidden, anti_dim_20, bias=False)
            self.triu_20 = TriuSymSkewIndex(NUM_AA_CHANNELS)
        else:
            self.head_j2 = nn.Linear(cfg.j_head_hidden, NUM_AA_CHANNELS * NUM_AA_CHANNELS)

        self.head_indel_hmm = nn.Linear(d, NUM_INDEL_HMM_CHANNELS)
        self.head_ins_aa = nn.Linear(d, NUM_AA_CHANNELS)

        if cfg.use_pssm_skip:
            # Depth- & t_jet-gated 3-shell E_indep log-profile skip (+132 params, +528 B fp32).
            # Strictly zeroed whenever has_msa_col == 0 (masked/padded) to preserve INV-V2-ANTI-COPY-3.
            self.pssm_shell_logits: nn.Parameter | None = nn.Parameter(torch.zeros(NUM_PHYLO_SHELLS))
            self.pssm_gate_fc1: nn.Linear | None = nn.Linear(6, cfg.pssm_skip_hidden)
            self.pssm_gate_fc2: nn.Linear | None = nn.Linear(cfg.pssm_skip_hidden, 1)
            nn.init.constant_(self.pssm_gate_fc2.bias, -1.1)  # 2.0 * sigmoid(-1.1) ~= 0.50 warm start
        else:
            self.pssm_shell_logits = None
            self.pssm_gate_fc1 = None
            self.pssm_gate_fc2 = None

        if cfg.use_pssm_blosum:
            # Depth-adaptive 20x20 BLOSUM62-initialized substitution kernel (+400 params, +1,600 B fp32).
            blosum_init = torch.tensor(BLOSUM62_20X20_SCORES, dtype=torch.float32) * (math.log(2.0) / 2.0)
            self.pssm_blosum_logits: nn.Parameter | None = nn.Parameter(blosum_init)
        else:
            self.pssm_blosum_logits = None

        if cfg.use_pssm_ctmc:
            # Per-site reversible CTMC exp(t_i Q) prior (20 stationary + 190 symmetric exchangeability params).
            pi_init, s_raw_init = _build_blosum62_ctmc_init()
            self.ctmc_pi_logits: nn.Parameter | None = nn.Parameter(pi_init)
            self.ctmc_s_raw_sym: nn.Parameter | None = nn.Parameter(s_raw_init)
            off_idx, off_mask = _build_ctmc_offdiag_buffers()
            self.register_buffer("_ctmc_offdiag_idx", off_idx, persistent=False)
            self.register_buffer("_ctmc_offdiag_mask", off_mask, persistent=False)
        else:
            self.ctmc_pi_logits = None
            self.ctmc_s_raw_sym = None

        if cfg.use_clade_skip:
            # Signed depth- & t_jet-gated GEMME-style E_comb clade-jump/depth skip (+146 params, +584 B fp32).
            # Uses node_feat[73:93] (evo_clade_jump) and [93:113] (evo_clade_depth); strictly 0 on masked cols.
            self.clade_gate_fc1: nn.Linear | None = nn.Linear(6, cfg.clade_skip_hidden)
            self.clade_gate_fc2: nn.Linear | None = nn.Linear(cfg.clade_skip_hidden, 2)
            nn.init.zeros_(self.clade_gate_fc2.bias)
        else:
            self.clade_gate_fc1 = None
            self.clade_gate_fc2 = None

        if cfg.use_gemme_wtfree:
            # Non-negative bounded depth- & t_jet-gated WT-free GEMME (E_epi + E_ind) skip (+146 params).
            # Uses node_feat[119:139] (e_epi_wtfree) and [139:159] (e_ind_wtfree); strictly 0 on masked/missing cols.
            self.gemme_gate_fc1: nn.Linear | None = nn.Linear(6, cfg.gemme_skip_hidden)
            self.gemme_gate_fc2: nn.Linear | None = nn.Linear(cfg.gemme_skip_hidden, 2)
            nn.init.constant_(self.gemme_gate_fc2.bias, -1.1)
        else:
            self.gemme_gate_fc1 = None
            self.gemme_gate_fc2 = None

        if cfg.use_priv3d_aux:
            # 7 training-only privileged 3D auxiliary heads (strictly dropped at .pvvep export -> 0 B runtime).
            self.aux_interface: nn.Linear | None = nn.Linear(d, 1)
            self.aux_func_sites: nn.Linear | None = nn.Linear(d, VEP_NUM_FUNC_SITE_CHANNELS)
            self.aux_dynamics: nn.Linear | None = nn.Linear(d, 2)
            self.aux_pvtopo: nn.Linear | None = nn.Linear(d, NUM_PVTOPO_STATES)
            self.aux_phylo_rate: nn.Linear | None = nn.Linear(d, NUM_KINGDOM_RATE_CHANNELS)
            self.aux_burial_hse: nn.Linear | None = nn.Linear(d, 2)
            self.aux_dssp_ss: nn.Linear | None = nn.Linear(d, 4)
        else:
            self.aux_interface = None
            self.aux_func_sites = None
            self.aux_dynamics = None
            self.aux_pvtopo = None
            self.aux_phylo_rate = None
            self.aux_burial_hse = None
            self.aux_dssp_ss = None

    def _compute_pssm_skip_logits(
        self,
        node_feat: Tensor,  # [B, L, 119] or [B, L, 159]
        res_mask: Tensor,  # [B, L] bool
        neff_col: Tensor | None = None,  # [B, L] fp32 active-tier N_eff
    ) -> Tensor:
        """Computes fp32 depth- & t_jet-gated 3-shell zero-mean log-profile skip (0 on masked cols)."""
        assert self.pssm_shell_logits is not None
        assert self.pssm_gate_fc1 is not None
        assert self.pssm_gate_fc2 is not None
        with torch.amp.autocast(device_type=node_feat.device.type, enabled=False):
            nf32 = node_feat.to(torch.float32)
            b_sz, l_sz, _ = nf32.shape
            shells = nf32[..., : NUM_PHYLO_SHELLS * NUM_AA_CHANNELS].reshape(
                b_sz, l_sz, NUM_PHYLO_SHELLS, NUM_AA_CHANNELS
            )
            shell_present = nf32[..., 60:63] > 0.5
            any_shell = shell_present.any(dim=-1)
            has_col = nf32[..., 71] > 0.5
            active = res_mask.to(torch.bool) & has_col & any_shell

            shell_logits = self.pssm_shell_logits.to(torch.float32).view(1, 1, NUM_PHYLO_SHELLS)
            masked_logits = torch.where(
                shell_present,
                shell_logits.expand(b_sz, l_sz, NUM_PHYLO_SHELLS),
                torch.full((b_sz, l_sz, NUM_PHYLO_SHELLS), -1.0e9, device=nf32.device, dtype=torch.float32),
            )
            w_sh = F.softmax(masked_logits, dim=-1) * shell_present.to(torch.float32)
            w_sh = w_sh / w_sh.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)

            p_bar = (shells * w_sh.unsqueeze(-1)).sum(dim=-2).clamp_min(0.0)
            p_sum = p_bar.sum(dim=-1, keepdim=True)
            p_norm = torch.where(
                p_sum > 1.0e-6,
                p_bar / p_sum.clamp_min(1.0e-6),
                torch.full_like(p_bar, 1.0 / float(NUM_AA_CHANNELS)),
            )
            if self.cfg.use_pssm_blosum:
                assert self.pssm_blosum_logits is not None
                if neff_col is None:
                    neff_col, _ = _compute_active_tier_neff_torch(nf32, res_mask)
                k_blosum = float(self.cfg.pssm_blosum_k)
                lam = (k_blosum / (neff_col.to(torch.float32) + k_blosum)).unsqueeze(-1)
                s_mat = F.softmax(self.pssm_blosum_logits.to(torch.float32), dim=-1)
                p_smooth = (1.0 - lam) * p_norm + lam * torch.matmul(p_norm, s_mat)
            elif self.cfg.use_pssm_ctmc:
                assert self.ctmc_pi_logits is not None
                assert self.ctmc_s_raw_sym is not None
                if neff_col is None:
                    neff_col, _ = _compute_active_tier_neff_torch(nf32, res_mask)
                gap_frac_i = nf32[..., 69].clamp(0.0, 1.0)
                neff_site = neff_col.to(torch.float32) * (1.0 - gap_frac_i)
                k_ctmc = float(self.cfg.ctmc_k)
                t_i = k_ctmc / (neff_site + k_ctmc)  # [B, L]
                pi, m_mat = _build_ctmc_pi_and_m(
                    self.ctmc_pi_logits,
                    self.ctmc_s_raw_sym,
                    self._ctmc_offdiag_idx,
                    self._ctmc_offdiag_mask,
                )
                pi_sqrt = torch.sqrt(pi)
                pi_inv_sqrt = torch.rsqrt(pi)
                x_flat = (p_norm * pi_inv_sqrt).reshape(-1, NUM_AA_CHANNELS)
                t_flat = t_i.reshape(-1)
                y_flat = _SymExpmMatvecFn.apply(x_flat, m_mat, t_flat)
                p_smooth = (y_flat.reshape(b_sz, l_sz, NUM_AA_CHANNELS) * pi_sqrt).clamp_min(0.0)
            else:
                p_smooth = p_norm
            log_p = torch.log(p_smooth + float(self.cfg.pssm_skip_eps))
            log_p_centered = log_p - log_p.mean(dim=-1, keepdim=True)

            # Gate inputs: [shell_log1p_neff(3), tier_log1p_neff(1), t_jet(1), gap_frac(1)]
            gate_in = torch.cat((nf32[..., 63:68], nf32[..., 69:70]), dim=-1)
            gate = float(self.cfg.pssm_skip_max_scale) * torch.sigmoid(
                self.pssm_gate_fc2(F.gelu(self.pssm_gate_fc1(gate_in)))
            )
            return (gate * log_p_centered) * active.unsqueeze(-1).to(torch.float32)

    def _compute_clade_skip_logits(
        self,
        node_feat: Tensor,  # [B, L, 119] or [B, L, 159]
        res_mask: Tensor,  # [B, L] bool
    ) -> Tensor:
        """Computes fp32 signed depth- & t_jet-gated clade-jump/depth skip (exact 0 on masked cols)."""
        assert self.clade_gate_fc1 is not None
        assert self.clade_gate_fc2 is not None
        with torch.amp.autocast(device_type=node_feat.device.type, enabled=False):
            nf32 = node_feat.to(torch.float32)
            has_col = nf32[..., 71] > 0.5
            c_jump = nf32[..., EVO_V2_MSA_SHELL_DIM : EVO_V2_MSA_SHELL_DIM + NUM_AA_CHANNELS]
            c_depth = nf32[
                ...,
                EVO_V2_MSA_SHELL_DIM + EVO_V2_CLADE_JUMP_DIM : EVO_V2_MSA_SHELL_DIM
                + EVO_V2_CLADE_JUMP_DIM
                + NUM_AA_CHANNELS,
            ]
            has_jump = c_jump.abs().sum(dim=-1) > 1.0e-6
            has_depth = c_depth.abs().sum(dim=-1) > 1.0e-6
            active_j = (res_mask.to(torch.bool) & has_col & has_jump).unsqueeze(-1).to(torch.float32)
            active_d = (res_mask.to(torch.bool) & has_col & has_depth).unsqueeze(-1).to(torch.float32)

            jump_centered = (c_jump - c_jump.mean(dim=-1, keepdim=True)) * active_j
            depth_centered = (c_depth - c_depth.mean(dim=-1, keepdim=True)) * active_d

            gate_in = torch.cat((nf32[..., 63:68], nf32[..., 69:70]), dim=-1)
            gates = float(self.cfg.clade_skip_max_scale) * torch.tanh(
                self.clade_gate_fc2(F.gelu(self.clade_gate_fc1(gate_in)))
            )
            g_jump = gates[..., 0:1]
            g_depth = gates[..., 1:2]
            return g_jump * jump_centered + g_depth * depth_centered

    def _compute_gemme_skip_logits(
        self,
        node_feat: Tensor,  # [B, L, 159]
        res_mask: Tensor,  # [B, L] bool
    ) -> Tensor:
        """Computes fp32 non-negative bounded depth- & t_jet-gated WT-free GEMME skip (exact 0 on masked/missing cols)."""
        assert self.gemme_gate_fc1 is not None
        assert self.gemme_gate_fc2 is not None
        with torch.amp.autocast(device_type=node_feat.device.type, enabled=False):
            nf32 = node_feat.to(torch.float32)
            has_col = nf32[..., 71] > 0.5
            e_epi = nf32[..., EVO_V3_GEMME_EPI_OFF : EVO_V3_GEMME_EPI_OFF + NUM_AA_CHANNELS]
            e_ind = nf32[..., EVO_V3_GEMME_IND_OFF : EVO_V3_GEMME_IND_OFF + NUM_AA_CHANNELS]
            has_epi = e_epi.abs().sum(dim=-1) > 1.0e-6
            has_ind = e_ind.abs().sum(dim=-1) > 1.0e-6
            active_epi = (res_mask.to(torch.bool) & has_col & has_epi).unsqueeze(-1).to(torch.float32)
            active_ind = (res_mask.to(torch.bool) & has_col & has_ind).unsqueeze(-1).to(torch.float32)

            epi_centered = (e_epi - e_epi.mean(dim=-1, keepdim=True)) * active_epi
            ind_centered = (e_ind - e_ind.mean(dim=-1, keepdim=True)) * active_ind

            gate_in = torch.cat((nf32[..., 63:68], nf32[..., 69:70]), dim=-1)
            gates = float(self.cfg.gemme_skip_max_scale) * torch.sigmoid(
                self.gemme_gate_fc2(F.gelu(self.gemme_gate_fc1(gate_in)))
            )
            g_epi = gates[..., 0:1]
            g_ind = gates[..., 1:2]
            return g_epi * epi_centered + g_ind * ind_centered

    def _compute_canonical_j_arm_a(
        self,
        e_out: Tensor,  # [B, L, K, D]
        pair_e_fwd: Tensor,  # [P] long
        pair_e_rev: Tensor,  # [P] long
        pair_mask: Tensor,  # [P] bool
    ) -> Tensor:
        """Speedup B (Arm A): canonical `210+190` pre-double-centered `head_j2` -> `J_p [P, 20, 20]`."""
        assert self.head_j2_sym is not None
        assert self.head_j2_anti is not None
        assert self.triu_20 is not None
        with torch.amp.autocast(device_type=e_out.device.type, enabled=False):
            d = e_out.shape[-1]
            h_j = self.head_j1.out_features
            e_flat = e_out.reshape(-1, d).to(torch.float32)
            e_both = F.embedding(torch.cat([pair_e_fwd, pair_e_rev], dim=0), e_flat)  # [2*P, D]
            u_both = F.gelu(self.head_j1(e_both))  # [2*P, H_j]
            p_cnt = pair_e_fwd.shape[0]
            u_fwd = u_both[:p_cnt]
            u_rev = u_both[p_cnt:]

            u_plus = 0.5 * (u_fwd + u_rev)
            u_minus = 0.5 * (u_fwd - u_rev)

            # Pre-double-center symmetric (210) & skew-symmetric (190) weights ONCE per batch
            w_sym_full = (
                self.head_j2_sym.weight.to(torch.float32)
                .index_select(0, self.triu_20.sym_expand_flat)
                .reshape(NUM_AA_CHANNELS, NUM_AA_CHANNELS, h_j)
            )
            w_sym_dc = w_sym_full - w_sym_full.mean(dim=1, keepdim=True)
            w_sym_dc = w_sym_dc - w_sym_dc.mean(dim=0, keepdim=True)
            w_sym_dc_210 = w_sym_dc[self.triu_20.sym_r, self.triu_20.sym_c]

            assert self.head_j2_sym.bias is not None
            b_sym_full = (
                self.head_j2_sym.bias.to(torch.float32)
                .index_select(0, self.triu_20.sym_expand_flat)
                .reshape(NUM_AA_CHANNELS, NUM_AA_CHANNELS)
            )
            b_sym_dc = b_sym_full - b_sym_full.mean(dim=1, keepdim=True)
            b_sym_dc = b_sym_dc - b_sym_dc.mean(dim=0, keepdim=True)
            b_sym_dc_210 = b_sym_dc[self.triu_20.sym_r, self.triu_20.sym_c]

            w_anti_full = (
                self.head_j2_anti.weight.to(torch.float32).index_select(0, self.triu_20.skew_expand_flat)
                * self.triu_20.skew_sign_flat.unsqueeze(1)
            ).reshape(NUM_AA_CHANNELS, NUM_AA_CHANNELS, h_j)
            w_anti_dc = w_anti_full - w_anti_full.mean(dim=1, keepdim=True)
            w_anti_dc = w_anti_dc - w_anti_dc.mean(dim=0, keepdim=True)
            w_anti_dc_190 = w_anti_dc[self.triu_20.skew_r, self.triu_20.skew_c]

            y_sym = F.linear(u_plus, w_sym_dc_210, b_sym_dc_210)
            y_anti = F.linear(u_minus, w_anti_dc_190, None)
            j_p = self.triu_20.reconstruct(y_sym, y_anti)
            return j_p * pair_mask.to(torch.float32)[:, None, None]

    def _compute_canonical_j_arm_b(
        self,
        e_out: Tensor,  # [B, L, K, D]
        pair_e_fwd: Tensor,  # [P] long
        pair_e_rev: Tensor,  # [P] long
        pair_mask: Tensor,  # [P] bool
    ) -> tuple[Tensor, Tensor]:
        """Speedup C (Arm B): low-rank centered bilinear `(U_dc [20, r], C_p [P, r, r])`."""
        assert self.j_u is not None
        assert self.head_c_sym is not None
        assert self.triu_r is not None
        with torch.amp.autocast(device_type=e_out.device.type, enabled=False):
            d = e_out.shape[-1]
            e_flat = e_out.reshape(-1, d).to(torch.float32)
            e_both = F.embedding(torch.cat([pair_e_fwd, pair_e_rev], dim=0), e_flat)
            u_both = F.gelu(self.head_j1(e_both))
            p_cnt = pair_e_fwd.shape[0]
            u_fwd = u_both[:p_cnt]
            u_rev = u_both[p_cnt:]

            u_plus = 0.5 * (u_fwd + u_rev)
            c_sym = self.head_c_sym(u_plus)
            if self.head_c_anti is not None:
                u_minus = 0.5 * (u_fwd - u_rev)
                c_anti: Tensor | None = self.head_c_anti(u_minus)
            else:
                c_anti = None

            c_p = self.triu_r.reconstruct(c_sym, c_anti) * pair_mask.to(torch.float32)[:, None, None]
            u_raw = self.j_u.to(torch.float32)
            u_dc = u_raw - u_raw.mean(dim=0, keepdim=True)
            return u_dc, c_p

    def encode_backbone(
        self,
        node_feat: Tensor,  # [B, L, 119] or [B, L, 159]
        nbr_idx: Tensor,  # [B, L, K] long
        res_mask: Tensor,  # [B, L] bool
        edge_mask: Tensor,  # [B, L, K] bool
        rev_edge_slot: Tensor,  # [B, L, K] long
        apc_mi_val: Tensor,  # [B, L, K] float32
        is_local_seq: Tensor,  # [B, L, K] float32
    ) -> tuple[Tensor, Tensor]:
        rm = res_mask.to(torch.bool)
        em = edge_mask.to(torch.bool)
        node_in = node_feat.to(torch.float32) * rm.unsqueeze(-1).to(torch.float32)
        edge_in = compute_evo_v2_edge_features_torch(
            nbr_idx=nbr_idx,
            edge_mask=em,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=apc_mi_val,
            is_local_seq=is_local_seq,
            max_rel_pos=self.cfg.max_rel_pos,
        )

        h = self.node_ln(self.node_proj(node_in))
        h = h * rm.unsqueeze(-1).to(h.dtype)
        e = self.edge_ln(self.edge_proj(edge_in))
        e = e * em.unsqueeze(-1).to(e.dtype)

        flat_edge_idx = _build_flat_edge_idx(nbr_idx, em)
        for layer in self.layers:
            h, e = layer(h, e, nbr_idx, rm, em, flat_edge_idx=flat_edge_idx)

        h_out = self.out_node_ln(h) * rm.unsqueeze(-1).to(h.dtype)
        e_out = self.out_edge_ln(e) * em.unsqueeze(-1).to(e.dtype)
        return h_out, e_out

    def forward(
        self,
        batch: dict[str, Any],
        *,
        return_aux: bool = False,
        materialize_dense_j: bool | None = None,
    ) -> TowerV2Outputs:
        """Pure-MSA forward strictly isolated from 3D coordinates, `aa_u8`, and all targets."""
        res_mask = batch["res_mask"].to(torch.bool)
        nbr_idx = batch["nbr_idx"]
        edge_mask = batch["edge_mask"].to(torch.bool)
        rev_edge_slot = batch["rev_edge_slot"]
        bsz, seq_len, k = nbr_idx.shape

        h_out, e_out = self.encode_backbone(
            node_feat=batch["node_feat"],
            nbr_idx=nbr_idx,
            res_mask=res_mask,
            edge_mask=edge_mask,
            rev_edge_slot=rev_edge_slot,
            apc_mi_val=batch["apc_mi_val"],
            is_local_seq=batch["is_local_seq"],
        )

        h_gnn_raw = self.head_h(h_out)
        use_canonical_j = (self.cfg.j_low_rank > 0) or self.cfg.use_fast_potts
        do_materialize = (not self.training) if materialize_dense_j is None else bool(materialize_dense_j)

        j_ij: Tensor | None = None
        j_ij_unshrunk: Tensor | None = None
        j_p: Tensor | None = None
        j_p_unshrunk: Tensor | None = None
        j_u_dc: Tensor | None = None
        j_c_p: Tensor | None = None
        j_c_p_unshrunk: Tensor | None = None

        with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
            rm_f = res_mask.unsqueeze(-1).to(torch.float32)
            neff_col: Tensor | None = None
            neff_prot: Tensor | None = None
            if self.cfg.use_pssm_blosum or self.cfg.use_pssm_ctmc or self.cfg.use_js_shrink:
                neff_col, neff_prot = _compute_active_tier_neff_torch(batch["node_feat"], res_mask)

            if use_canonical_j:
                h_gnn_32 = h_gnn_raw.to(torch.float32)
                h_gnn = (h_gnn_32 - h_gnn_32.mean(dim=-1, keepdim=True)) * rm_f

                if (
                    "pair_e_fwd" in batch
                    and "pair_e_rev" in batch
                    and "pair_b" in batch
                    and "pair_mask" in batch
                ):
                    pair_e_fwd = batch["pair_e_fwd"].to(torch.long)
                    pair_e_rev = batch["pair_e_rev"].to(torch.long)
                    pair_b = batch["pair_b"].to(torch.long)
                    pair_mask = batch["pair_mask"].to(torch.bool)
                else:
                    pairs = _extract_canonical_reciprocal_pairs_torch(nbr_idx, rev_edge_slot, edge_mask)
                    pair_e_fwd = pairs["pair_e_fwd"]
                    pair_e_rev = pairs["pair_e_rev"]
                    pair_b = pairs["pair_b"]
                    pair_mask = pairs["pair_mask"]

                if self.cfg.j_low_rank > 0:
                    j_u_dc, j_c_p_unshrunk = self._compute_canonical_j_arm_b(
                        e_out, pair_e_fwd, pair_e_rev, pair_mask
                    )
                    if self.cfg.use_js_shrink:
                        assert neff_prot is not None
                        k_js = float(self.cfg.js_shrink_k)
                        s_j_b = neff_prot / (neff_prot + k_js)
                        s_j_p = s_j_b.index_select(0, pair_b)
                        j_c_p = j_c_p_unshrunk * s_j_p[:, None, None]
                    else:
                        j_c_p = j_c_p_unshrunk

                    if do_materialize:
                        j_p_mat = torch.matmul(
                            torch.matmul(j_u_dc.unsqueeze(0), j_c_p),
                            j_u_dc.transpose(0, 1).unsqueeze(0),
                        )
                        j_ij = scatter_canonical_j_to_dense_masked(
                            j_p_mat, pair_e_fwd, pair_e_rev, pair_mask, bsz, seq_len, k
                        )
                        if self.cfg.use_js_shrink:
                            j_p_un_mat = torch.matmul(
                                torch.matmul(j_u_dc.unsqueeze(0), j_c_p_unshrunk),
                                j_u_dc.transpose(0, 1).unsqueeze(0),
                            )
                            j_ij_unshrunk = scatter_canonical_j_to_dense_masked(
                                j_p_un_mat, pair_e_fwd, pair_e_rev, pair_mask, bsz, seq_len, k
                            )
                        else:
                            j_ij_unshrunk = j_ij
                else:
                    j_p_unshrunk = self._compute_canonical_j_arm_a(e_out, pair_e_fwd, pair_e_rev, pair_mask)
                    if self.cfg.use_js_shrink:
                        assert neff_prot is not None
                        k_js = float(self.cfg.js_shrink_k)
                        s_j_b = neff_prot / (neff_prot + k_js)
                        s_j_p = s_j_b.index_select(0, pair_b)
                        j_p = j_p_unshrunk * s_j_p[:, None, None]
                    else:
                        j_p = j_p_unshrunk

                    if do_materialize:
                        j_ij = scatter_canonical_j_to_dense_masked(
                            j_p, pair_e_fwd, pair_e_rev, pair_mask, bsz, seq_len, k
                        )
                        if self.cfg.use_js_shrink:
                            j_ij_unshrunk = scatter_canonical_j_to_dense_masked(
                                j_p_unshrunk, pair_e_fwd, pair_e_rev, pair_mask, bsz, seq_len, k
                            )
                        else:
                            j_ij_unshrunk = j_ij
            else:
                assert self.head_j2 is not None
                j_raw = self.head_j2(F.gelu(self.head_j1(e_out)))
                h_gnn, j_ij_unshrunk = symmetrize_and_gauge_potts(
                    h_raw=h_gnn_raw,
                    j_raw=j_raw,
                    nbr_idx=nbr_idx,
                    rev_edge_slot=rev_edge_slot,
                    res_mask=res_mask,
                    edge_mask=edge_mask,
                )
                if self.cfg.use_js_shrink:
                    assert neff_prot is not None
                    k_js = float(self.cfg.js_shrink_k)
                    s_j = (neff_prot / (neff_prot + k_js)).view(-1, 1, 1, 1, 1)
                    j_ij = s_j * j_ij_unshrunk
                else:
                    j_ij = j_ij_unshrunk

            h_skip_raw: Tensor | None = None
            if self.cfg.use_pssm_skip:
                h_skip_raw = self._compute_pssm_skip_logits(batch["node_feat"], res_mask, neff_col=neff_col)
            if self.cfg.use_clade_skip:
                clade_skip = self._compute_clade_skip_logits(batch["node_feat"], res_mask)
                h_skip_raw = clade_skip if h_skip_raw is None else (h_skip_raw + clade_skip)
            if self.cfg.use_gemme_wtfree:
                gemme_skip = self._compute_gemme_skip_logits(batch["node_feat"], res_mask)
                h_skip_raw = gemme_skip if h_skip_raw is None else (h_skip_raw + gemme_skip)

            if h_skip_raw is not None:
                h_skip = (h_skip_raw - h_skip_raw.mean(dim=-1, keepdim=True)) * rm_f
                h_i = h_gnn + h_skip
            else:
                h_skip = torch.zeros_like(h_gnn)
                h_i = h_gnn

            h32 = h_out.to(torch.float32)
            indel_hmm_logits = self.head_indel_hmm(h32) * rm_f
            ins_aa_logits = self.head_ins_aa(h32) * rm_f

            aux_dict: dict[str, Tensor] = {}
            if return_aux and self.cfg.use_priv3d_aux:
                assert self.aux_interface is not None
                assert self.aux_func_sites is not None
                assert self.aux_dynamics is not None
                assert self.aux_pvtopo is not None
                assert self.aux_phylo_rate is not None
                assert self.aux_burial_hse is not None
                assert self.aux_dssp_ss is not None
                aux_dict = {
                    "interface_logits": self.aux_interface(h32).squeeze(-1) * res_mask.to(torch.float32),
                    "func_site_logits": self.aux_func_sites(h32) * rm_f,
                    "dynamics_pred": self.aux_dynamics(h32) * rm_f,
                    "pvtopo_logits": self.aux_pvtopo(h32) * rm_f,
                    "phylo_rate_pred": self.aux_phylo_rate(h32) * rm_f,
                    "burial_hse_pred": self.aux_burial_hse(h32) * rm_f,
                    "dssp_ss_logits": self.aux_dssp_ss(h32) * rm_f,
                }

        return TowerV2Outputs(
            h_i=h_i,
            J_ij=j_ij,
            indel_hmm_logits=indel_hmm_logits,
            ins_aa_logits=ins_aa_logits,
            aux=aux_dict,
            h_gnn=h_gnn,
            h_skip=h_skip,
            j_ij_unshrunk=j_ij_unshrunk,
            j_p=j_p,
            j_p_unshrunk=j_p_unshrunk,
            j_u_dc=j_u_dc,
            j_c_p=j_c_p,
            j_c_p_unshrunk=j_c_p_unshrunk,
        )


def count_v2_parameters(model: nn.Module) -> dict[str, Any]:
    """Counts total, inference-only, training-only aux parameters, and fp32 MiB footprint."""
    unwrapped = getattr(model, "_orig_mod", model)
    total = 0
    aux = 0
    for name, p in unwrapped.named_parameters():
        n = int(p.numel())
        total += n
        if name.startswith("aux_") or ".aux_" in name:
            aux += n
    inf = total - aux
    return {
        "total_params": total,
        "inference_params": inf,
        "aux_params": aux,
        "inference_mib_fp32": round(float(inf * 4) / float(1024 * 1024), 4),
    }


# ---------------------------------------------------------------------------
# PVVSHD02 Sample Builders & Collators (Strict Modality Isolation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Struct3dV2SampleRecord:
    """Pure-3D `PVVSHD02` sample record with optional BioAssembly 1 partner nodes."""

    accession: str
    stratum: int
    aux_flags: int
    has_msa: bool
    n_eff_full: float
    query_len: int
    partner_len: int
    base_node_feat: np.ndarray  # [L_q + P, 67] float32 (ZERO MSA / WT / PVTOPO / BFactor!)
    coord_n_ca_c_o: np.ndarray  # [L_q + P, 4, 3] float32
    coord_mask: np.ndarray  # [L_q + P] bool
    torsion_pair_contig: np.ndarray  # [max(L_q + P - 1, 0)] bool
    nbr_idx: np.ndarray  # [L_q, K_q + K_p] int32 in [0, L_q + P)
    edge_mask: np.ndarray  # [L_q, K_q + K_p] bool
    has_3d_edge: np.ndarray  # [L_q, K_q + K_p] bool
    rev_edge_slot: np.ndarray  # [L_q, K_q + K_p] int16 (-1 on partner/non-recip)
    same_chain: np.ndarray  # [L_q, K_q + K_p] float32 (1.0 query-query, 0.0 query-partner)
    # Query-only targets (NEVER passed to encoder!)
    aa_u8: np.ndarray  # [L_q] uint8
    homolog_aa_u8: np.ndarray  # [MAX_HOMOLOGS, L_q] uint8
    homolog_valid: np.ndarray  # [MAX_HOMOLOGS] bool
    deep_aa_target: np.ndarray  # [L_q, 20] float32
    deep_msa_valid: np.ndarray  # [L_q] bool
    deep_t_jet: np.ndarray  # [L_q] float32
    indel_hmm_trans: np.ndarray  # [L_q, 4] float32
    indel_hmm_valid: np.ndarray  # [L_q] uint8
    indel_ins_aa_u8: np.ndarray  # [L_q, 20] uint8
    aux_site_flags: np.ndarray  # [L_q] uint16
    aux_cont: np.ndarray  # [L_q, 4] float32
    pvtopo_target: np.ndarray  # [L_q, 13] float32
    phylo_kingdom_rate: np.ndarray  # [L_q, 2] float32


@dataclass(frozen=True)
class EvoV2SampleRecord:
    """Pure-MSA `PVVSHD02` sample record (ZERO 3D coordinates, ZERO 3D geometry!)."""

    accession: str
    stratum: int
    aux_flags: int
    has_msa: bool
    n_eff_full: float
    seq_len: int
    node_feat: np.ndarray  # [L, 119] float32 (ZERO 3D / WT / PVTOPO!)
    nbr_idx: np.ndarray  # [L, K] int32
    edge_mask: np.ndarray  # [L, K] bool
    rev_edge_slot: np.ndarray  # [L, K] int16
    apc_mi_val: np.ndarray  # [L, K] float32
    is_local_seq: np.ndarray  # [L, K] float32
    # Targets & anti-copy supervision masks (NEVER passed to encoder!)
    aa_u8: np.ndarray  # [L] uint8
    homolog_aa_u8: np.ndarray  # [MAX_HOMOLOGS, L] uint8
    homolog_valid: np.ndarray  # [MAX_HOMOLOGS] bool
    deep_aa_target: np.ndarray  # [L, 20] float32
    deep_msa_valid: np.ndarray  # [L] bool
    deep_t_jet: np.ndarray  # [L] float32
    indel_hmm_trans: np.ndarray  # [L, 4] float32
    indel_hmm_valid: np.ndarray  # [L] uint8
    indel_ins_aa_u8: np.ndarray  # [L, 20] uint8
    aux_site_flags: np.ndarray  # [L] uint16
    msa_col_masked: np.ndarray  # [L] bool
    is_superres_tier: bool
    # Optional training-only privileged 3D supervision targets (NEVER fed into EvoTower inputs!)
    aux_cont: np.ndarray | None = None  # [L, 4] float32
    pvtopo_target: np.ndarray | None = None  # [L, 13] float32
    phylo_kingdom_rate: np.ndarray | None = None  # [L, 2] float32
    burial_hse_target: np.ndarray | None = None  # [L, 2] float32
    dssp_ss_target: np.ndarray | None = None  # [L] uint8
    coord_mask_3d: np.ndarray | None = None  # [L] bool


def _extract_v2_targets(
    sample: PvvshdSampleView,
    sl: slice,
    crop_len: int,
    aux_flags: int,
) -> dict[str, np.ndarray]:
    """Extracts strictly target-only arrays for query slice `sl` (never fed to encoders)."""
    aa_u8 = np.array(sample.aa_u8[sl], dtype=np.uint8, copy=True)
    homolog_aa = np.full((MAX_HOMOLOGS, crop_len), UNKNOWN_OR_GAP_AA_U8, dtype=np.uint8)
    homolog_valid = np.zeros(MAX_HOMOLOGS, dtype=np.bool_)
    if sample.homolog_aa_u8 is not None and sample.homolog_aa_u8.shape[0] > 0:
        n_h = min(int(sample.homolog_aa_u8.shape[0]), MAX_HOMOLOGS)
        homolog_aa[:n_h] = sample.homolog_aa_u8[:n_h, sl]
        homolog_valid[:n_h] = True

    aux_site_flags = np.array(sample.aux_site_flags_u16[sl], dtype=np.uint16, copy=True)
    aux_cont = sample.aux_cont_f16[sl].astype(np.float32)

    has_msa = (sample.deep_aa_target_f16 is not None) and ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
    if sample.deep_aa_target_f16 is not None and has_msa:
        deep_aa = np.nan_to_num(sample.deep_aa_target_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        deep_aa = np.clip(deep_aa, 0.0, 1.0)
        deep_sum = deep_aa.sum(axis=-1)
        deep_valid = ((aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0) & (deep_sum > 0.5)
        deep_aa = np.where(deep_valid[:, None], deep_aa / np.maximum(deep_sum[:, None], 1.0e-8), 0.0).astype(
            np.float32
        )
    else:
        deep_aa = np.zeros((crop_len, NUM_AA_CHANNELS), dtype=np.float32)
        deep_valid = np.zeros(crop_len, dtype=np.bool_)

    deep_t_jet = np.zeros(crop_len, dtype=np.float32)
    if has_msa:
        full_scalars = sample.tier_scalars_f16(MsaDepthTier.FULL)
        if full_scalars is not None:
            raw_tjet = full_scalars[sl, 0].astype(np.float32)
            has_col = (aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
            tjet_ok = has_col & np.isfinite(raw_tjet)
            deep_t_jet = np.clip(np.where(tjet_ok, raw_tjet, 0.0), 0.0, 1.0).astype(np.float32)

    if sample.indel_hmm_trans_f16 is not None and sample.indel_hmm_valid_u8 is not None and has_msa:
        indel_hmm_trans = np.nan_to_num(
            sample.indel_hmm_trans_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        indel_hmm_trans = np.clip(indel_hmm_trans, 0.0, 1.0).astype(np.float32)
        indel_hmm_valid = np.array(sample.indel_hmm_valid_u8[sl], dtype=np.uint8, copy=True)
    else:
        indel_hmm_trans = np.zeros((crop_len, NUM_INDEL_HMM_CHANNELS), dtype=np.float32)
        indel_hmm_valid = np.zeros(crop_len, dtype=np.uint8)

    if sample.indel_ins_aa_u8 is not None and has_msa:
        indel_ins_aa_u8 = np.array(sample.indel_ins_aa_u8[sl], dtype=np.uint8, copy=True)
    else:
        indel_ins_aa_u8 = np.zeros((crop_len, NUM_AA_CHANNELS), dtype=np.uint8)

    if sample.pvtopo_posteriors_f16 is not None:
        pvtopo = np.nan_to_num(sample.pvtopo_posteriors_f16[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        pvtopo = np.clip(pvtopo, 0.0, 1.0)
        pv_sum = pvtopo.sum(axis=-1, keepdims=True)
        pvtopo = np.where(pv_sum > 0.5, pvtopo / np.maximum(pv_sum, 1.0e-8), 0.0).astype(np.float32)
    else:
        pvtopo = np.zeros((crop_len, NUM_PVTOPO_STATES), dtype=np.float32)

    if sample.phylo_kingdom_rate_f16 is not None:
        krate = sample.phylo_kingdom_rate_f16[sl].astype(np.float32)
    else:
        krate = np.zeros((crop_len, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32)

    return {
        "aa_u8": aa_u8,
        "homolog_aa_u8": homolog_aa,
        "homolog_valid": homolog_valid,
        "deep_aa_target": deep_aa,
        "deep_msa_valid": deep_valid,
        "deep_t_jet": deep_t_jet,
        "indel_hmm_trans": indel_hmm_trans,
        "indel_hmm_valid": indel_hmm_valid,
        "indel_ins_aa_u8": indel_ins_aa_u8,
        "aux_site_flags": aux_site_flags,
        "aux_cont": aux_cont,
        "pvtopo_target": pvtopo,
        "phylo_kingdom_rate": krate,
    }


def _compute_query_to_partner_knn(
    query_ca: np.ndarray,  # [L_q, 3] float32
    query_cmask: np.ndarray,  # [L_q] bool
    partner_ca: np.ndarray,  # [P, 3] float32
    partner_cmask: np.ndarray,  # [P] bool
    *,
    partner_k: int,
    cutoff_angstrom: float,
    partner_offset_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Finds up to `partner_k` nearest partner nodes within `cutoff_angstrom` for each modeled query residue.

    Returns `(p_nbr_idx [L_q, partner_k] int32, p_edge_mask [L_q, partner_k] bool)` where valid
    neighbor indices are offset by `partner_offset_idx = L_q` into `[L_q, L_q + P)`.
    """
    l_q = int(query_ca.shape[0])
    p_len = int(partner_ca.shape[0])
    nbr_out = np.zeros((l_q, partner_k), dtype=np.int32)
    mask_out = np.zeros((l_q, partner_k), dtype=np.bool_)
    if partner_k <= 0 or l_q == 0 or p_len == 0 or (not np.any(query_cmask)) or (not np.any(partner_cmask)):
        return nbr_out, mask_out

    q_ca = np.where(query_cmask[:, None], query_ca.astype(np.float32), 0.0)
    p_ca = np.where(partner_cmask[:, None], partner_ca.astype(np.float32), 0.0)
    q_sq = np.sum(q_ca * q_ca, axis=1, dtype=np.float32)
    p_sq = np.sum(p_ca * p_ca, axis=1, dtype=np.float32)
    d2 = np.maximum(q_sq[:, None] + p_sq[None, :] - 2.0 * (q_ca @ p_ca.T), 0.0)

    cutoff_sq = np.float32(cutoff_angstrom * cutoff_angstrom)
    pair_ok = query_cmask[:, None] & partner_cmask[None, :] & (d2 <= cutoff_sq)
    d2_masked = np.where(pair_ok, d2, np.float32(np.inf))

    k_avail = min(partner_k, p_len)
    if p_len > k_avail:
        part = np.argpartition(d2_masked, kth=k_avail - 1, axis=1)[:, :k_avail]
        part_d2 = np.take_along_axis(d2_masked, part, axis=1)
        sub_ord = np.argsort(part_d2.astype(np.float64) + part.astype(np.float64) * 1.0e-12, axis=1)
        sel_p = np.take_along_axis(part, sub_ord, axis=1).astype(np.int32)
        sel_d2 = np.take_along_axis(part_d2, sub_ord, axis=1)
    else:
        sub_ord = np.argsort(
            d2_masked.astype(np.float64) + np.arange(p_len, dtype=np.float64)[None, :] * 1.0e-12,
            axis=1,
        )[:, :k_avail]
        sel_p = sub_ord.astype(np.int32)
        sel_d2 = np.take_along_axis(d2_masked, sub_ord, axis=1)

    sel_valid = np.isfinite(sel_d2)
    nbr_out[:, :k_avail] = np.where(sel_valid, sel_p + int(partner_offset_idx), 0).astype(np.int32)
    mask_out[:, :k_avail] = sel_valid
    return nbr_out, mask_out


def build_struct3d_v2_sample_numpy(
    sample: PvvshdSampleView,
    *,
    is_training: bool,
    model_cfg: Struct3dTowerV2Config = Struct3dTowerV2Config(),
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(),
    partner_dropout_prob: float = 0.50,
    pocket_dropout_prob: float = 0.50,
    rng: np.random.Generator | None = None,
) -> Struct3dV2SampleRecord:
    """Builds a pure-3D `PVVSHD02` sample record (ZERO MSA inputs, seam-free partner torsions)."""
    rec = sample.record
    orig_len = int(rec["seq_len"])
    aux_flags = int(rec["aux_flags"])
    stratum = int(rec["stratum"])
    modality = int(rec["modality"])
    has_msa = (sample.deep_aa_target_f16 is not None) and ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
    n_eff_full = float(
        np.nan_to_num(np.float32(rec["n_eff_tier_f16"][int(MsaDepthTier.FULL)]), nan=0.0, posinf=1.0e4, neginf=0.0)
    )
    if not has_msa:
        n_eff_full = 0.0

    # Random contiguous crop during training (`<= max_train_crop_len`), uncropped during eval (`<= 2048`).
    if is_training and orig_len > dropout_cfg.max_train_crop_len:
        crop_len = int(dropout_cfg.max_train_crop_len)
        crop_start = int(rng.integers(0, orig_len - crop_len + 1)) if rng is not None else 0
    else:
        crop_len = orig_len
        crop_start = 0
    crop_end = crop_start + crop_len
    sl = slice(crop_start, crop_end)

    # ---- Query 3D Backbone Coordinates (conformer sampling + continuous Gaussian noise) ----
    sigma_noise = 0.0
    if sample.coord_n_ca_c_o_f32 is not None and sample.coord_mask_u8 is not None:
        num_conf = int(rec["num_conformers"])
        if (
            is_training
            and dropout_cfg.sample_random_conformer
            and rng is not None
            and num_conf > 1
            and sample.sec_conf_n_ca_c_o_f32 is not None
            and sample.sec_conf_mask_u8 is not None
        ):
            conf_idx = int(rng.integers(0, num_conf))
            if conf_idx == 0:
                raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl], dtype=np.float32, copy=True)
                raw_cmask = np.array(sample.coord_mask_u8[sl], dtype=np.bool_, copy=True)
            else:
                raw_coord = np.array(sample.sec_conf_n_ca_c_o_f32[conf_idx - 1, sl], dtype=np.float32, copy=True)
                raw_cmask = np.array(sample.sec_conf_mask_u8[conf_idx - 1, sl], dtype=np.bool_, copy=True)
        else:
            raw_coord = np.array(sample.coord_n_ca_c_o_f32[sl], dtype=np.float32, copy=True)
            raw_cmask = np.array(sample.coord_mask_u8[sl], dtype=np.bool_, copy=True)

        q_coords = raw_coord.reshape(crop_len, 4, 3)
        q_cmask = raw_cmask & np.all(np.isfinite(q_coords), axis=(1, 2))
        q_coords = np.where(q_cmask[:, None, None], q_coords, 0.0).astype(np.float32)

        if is_training and rng is not None and dropout_cfg.coord_noise_max_angstrom > 0.0:
            lo = max(dropout_cfg.coord_noise_min_angstrom, 1.0e-6)
            hi = max(dropout_cfg.coord_noise_max_angstrom, lo)
            sigma_noise = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            q_noise = rng.normal(0.0, sigma_noise, size=q_coords.shape).astype(np.float32)
            q_coords = np.where(q_cmask[:, None, None], q_coords + q_noise, 0.0)
    else:
        q_coords = np.zeros((crop_len, 4, 3), dtype=np.float32)
        q_cmask = np.zeros(crop_len, dtype=np.bool_)

    # ---- Deterministic Per-Complex Partner Dropout & Per-Protein Pocket Dropout ----
    # Strictly disabled (`0.0`) at evaluation time (`INV-V2-FINITE-DROP-6`).
    drop_partner = bool(
        is_training and rng is not None and partner_dropout_prob > 0.0 and float(rng.random()) < partner_dropout_prob
    )
    drop_pocket = bool(
        is_training and rng is not None and pocket_dropout_prob > 0.0 and float(rng.random()) < pocket_dropout_prob
    )

    # ---- BioAssembly 1 Partner Nodes [0..P) ----
    if (
        (not drop_partner)
        and model_cfg.max_partner_nodes > 0
        and model_cfg.partner_k_neighbors > 0
        and sample.partner_coord_n_ca_c_o_f32 is not None
        and sample.partner_meta_u32 is not None
        and len(sample.partner_meta_u32) > 0
    ):
        p_len = min(int(len(sample.partner_meta_u32)), int(model_cfg.max_partner_nodes))
        p_coords = np.array(sample.partner_coord_n_ca_c_o_f32[:p_len], dtype=np.float32, copy=True).reshape(p_len, 4, 3)
        p_meta = np.array(sample.partner_meta_u32[:p_len], dtype=np.uint32, copy=True)
        p_cmask = np.all(np.isfinite(p_coords), axis=(1, 2))
        p_coords = np.where(p_cmask[:, None, None], p_coords, 0.0).astype(np.float32)
        if sigma_noise > 0.0 and rng is not None:
            p_noise = rng.normal(0.0, sigma_noise, size=p_coords.shape).astype(np.float32)
            p_coords = np.where(p_cmask[:, None, None], p_coords + p_noise, 0.0)
    else:
        p_len = 0
        p_coords = np.zeros((0, 4, 3), dtype=np.float32)
        p_meta = np.zeros((0,), dtype=np.uint32)
        p_cmask = np.zeros((0,), dtype=np.bool_)

    total_nodes = crop_len + p_len
    base_node = np.zeros((total_nodes, STRUCT3D_V2_BASE_NODE_DIM), dtype=np.float32)

    # ---- Query Base Node Features [0..L_q, 67] ----
    q_cm_f = q_cmask.astype(np.float32)
    off = 0
    # Block 1: 35 canonical 3D local geom channels (ZERO experimental B-factor!)
    if np.any(q_cmask):
        if sample.dssp_3di_u8 is not None:
            packed = sample.dssp_3di_u8[sl]
            dssp_code = np.where(q_cmask, packed & 0x03, 0)
            s3di_code = np.where(
                q_cmask,
                np.minimum((packed >> 2) & 0x1F, STATE3DI_UNMODELED_CODE),
                STATE3DI_UNMODELED_CODE,
            )
        else:
            dssp_code = np.zeros(crop_len, dtype=np.uint8)
            s3di_code = np.full(crop_len, STATE3DI_UNMODELED_CODE, dtype=np.uint8)

        if is_training and rng is not None and dropout_cfg.token_3di_drop_prob > 0.0:
            drop_3di = q_cmask & (rng.random(crop_len) < dropout_cfg.token_3di_drop_prob)
            dssp_code = np.where(drop_3di, 0, dssp_code)
            s3di_code = np.where(drop_3di, STATE3DI_UNMODELED_CODE, s3di_code)

        rows_idx = np.arange(crop_len)
        base_node[rows_idx, off + dssp_code] = q_cm_f
        off += 4
        base_node[rows_idx, off + s3di_code] = q_cm_f
        off += 22

        if sample.hse_up_down_f16 is not None:
            hse = np.nan_to_num(sample.hse_up_down_f16[sl].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            base_node[:crop_len, off : off + 2] = np.clip(hse, 0.0, 1.0) * q_cm_f[:, None]
        off += 2

        if modality == int(StructureModality.ALPHAFOLD) and sample.coord_qual_f16 is not None:
            plddt = np.nan_to_num(sample.coord_qual_f16[sl].astype(np.float32), nan=0.0, posinf=100.0, neginf=0.0)
            base_node[:crop_len, off] = np.clip(plddt / 100.0, 0.0, 1.0) * q_cm_f
            base_node[:crop_len, off + 1] = q_cm_f
        off += 2

        mod_clamped = modality if 0 <= modality <= 2 else 0
        base_node[:crop_len, off + mod_clamped] = q_cm_f
        off += 3
        if modality == int(StructureModality.EXPERIMENTAL):
            res_h = int(rec["resolution_hundredths"])
            if res_h > 0:
                base_node[:crop_len, off] = min(float(res_h) / 400.0, 1.0) * q_cm_f
        off += 1
        base_node[:crop_len, off] = q_cm_f
        off += 1
    else:
        off += STRUCT3D_V2_GEOM_DIM
    assert off == _S3D_OFF_POS

    # Block 2: 6 1D full-sequence positional encodings
    pos_orig = np.arange(crop_start, crop_end, dtype=np.float32)
    dist_c = np.float32(max(orig_len - 1, 1)) - pos_orig
    base_node[:crop_len, off + 0] = np.exp(-pos_orig / 10.0)
    base_node[:crop_len, off + 1] = np.exp(-pos_orig / 40.0)
    base_node[:crop_len, off + 2] = np.exp(-dist_c / 10.0)
    base_node[:crop_len, off + 3] = np.exp(-dist_c / 40.0)
    base_node[:crop_len, off + 4] = pos_orig / np.float32(max(orig_len - 1, 1))
    base_node[:crop_len, off + 5] = np.float32(math.log1p(orig_len) / 8.0)
    off += STRUCT3D_V2_POS_DIM
    assert off == _S3D_OFF_COFACTOR

    # Block 3: 12 PV3DCOF2 pocket conditioning channels (10 bits + 2 geom scalars)
    if (
        (not drop_pocket)
        and np.any(q_cmask)
        and sample.cofactor_class_mask_u16 is not None
        and sample.cofactor_geom_f16 is not None
    ):
        cof_mask_u16 = sample.cofactor_class_mask_u16[sl].astype(np.uint16) & np.uint16(CofactorPocketBits.KNOWN_MASK)
        for bit in range(STRUCT3D_V2_COFACTOR_BITS_DIM):
            base_node[:crop_len, off + bit] = (((cof_mask_u16 >> bit) & 1) != 0).astype(np.float32) * q_cm_f
        cof_g = np.nan_to_num(sample.cofactor_geom_f16[sl].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        has_any_cof = (cof_mask_u16 != 0).astype(np.float32) * q_cm_f
        base_node[:crop_len, off + 10 : off + 12] = np.clip(cof_g, 0.0, 1.0) * has_any_cof[:, None]
    off += STRUCT3D_V2_COFACTOR_DIM
    assert off == _S3D_OFF_CLOSURE_SS

    # Block 4: 13 sequence-free closure_3d (5) + indel_ss_class one-hot (7) + ca_bridge_valid (1)
    if np.any(q_cmask) and sample.closure_3d_f16 is not None and sample.indel_ss_class_u8 is not None:
        cl_raw = np.nan_to_num(sample.closure_3d_f16[sl].astype(np.float32), nan=0.0, posinf=1.5, neginf=0.0)
        cl_clean = np.empty((crop_len, STRUCT3D_V2_CLOSURE_DIM), dtype=np.float32)
        cl_clean[:, :2] = np.clip(cl_raw[:, :2], 0.0, 1.5)
        cl_clean[:, 2:] = np.clip(cl_raw[:, 2:], 0.0, 1.0)
        base_node[:crop_len, off : off + STRUCT3D_V2_CLOSURE_DIM] = cl_clean * q_cm_f[:, None]

        ss_raw = sample.indel_ss_class_u8[sl]
        ss_cls = np.minimum(ss_raw & 0x7F, INDEL_SS_CLASS_MAX)
        rows_idx = np.arange(crop_len)
        base_node[rows_idx, off + STRUCT3D_V2_CLOSURE_DIM + ss_cls] = q_cm_f
        ca_bridge = ((ss_raw & INDEL_SS_CA_BRIDGE_VALID_BIT) != 0).astype(np.float32) * q_cm_f
        base_node[:crop_len, off + STRUCT3D_V2_CLOSURE_DIM + STRUCT3D_V2_SS_CLASS_DIM] = ca_bridge
    off += STRUCT3D_V2_CLOSURE_SS_DIM
    assert off == _S3D_OFF_IS_PARTNER

    # Block 5: explicit `is_partner_node` indicator (0.0 on query, 1.0 on partner)
    base_node[:crop_len, _S3D_OFF_IS_PARTNER] = 0.0
    if p_len > 0:
        p_cm_f = p_cmask.astype(np.float32)
        # Partner nodes receive strictly pure geometry: coord_mask=1.0, is_partner_node=1.0, all query channels=0.0
        base_node[crop_len:, _S3D_OFF_COORD_MASK] = p_cm_f
        base_node[crop_len:, _S3D_OFF_IS_PARTNER] = p_cm_f

    # ---- Concatenate Coordinates & Build Cross-Chain Seam-Free Torsion Contiguity Mask ----
    all_coords = np.concatenate([q_coords, p_coords], axis=0) if p_len > 0 else q_coords
    all_cmask = np.concatenate([q_cmask, p_cmask], axis=0) if p_len > 0 else q_cmask

    torsion_pair_contig = np.zeros(max(total_nodes - 1, 0), dtype=np.bool_)
    if crop_len >= 2:
        torsion_pair_contig[: crop_len - 1] = q_cmask[:-1] & q_cmask[1:]
    # Explicitly `False` at `crop_len - 1` (the `L-1 -> L` query-partner seam)!
    if p_len >= 2:
        p_chain = p_meta & np.uint32(0xFFFF)
        p_res = p_meta >> np.uint32(16)
        p_contig = (p_chain[1:] == p_chain[:-1]) & (p_res[1:] == p_res[:-1] + np.uint32(1)) & p_cmask[:-1] & p_cmask[1:]
        torsion_pair_contig[crop_len : crop_len + p_len - 1] = p_contig

    # ---- Query-Query 3D Graph [0..K_q) + Query-Partner 3D Edges [K_q..K_q+K_p) ----
    graph_cfg = DualGraphConfig.for_k(
        k_neighbors=model_cfg.k_neighbors,
        num_rbf=model_cfg.num_rbf,
        max_rel_pos=model_cfg.max_rel_pos,
    )
    nbr_q, mask_q, h3d_q, rev_q, _ = build_dual_graph_numpy(
        seq_len=crop_len,
        regime=ModalityRegime.STRUCT_3D_ONLY,
        ca_coords=q_coords[:, 1, :],
        coord_mask=q_cmask,
        apc_csr=None,
        crop_start=crop_start,
        graph_cfg=graph_cfg,
    )
    if is_training and rng is not None and dropout_cfg.edge_3d_drop_prob > 0.0:
        zero_apc = np.zeros((crop_len, model_cfg.k_neighbors), dtype=np.float32)
        nbr_q, mask_q, h3d_q, rev_q, _ = apply_symmetric_3d_edge_dropout_numpy(
            nbr_q, mask_q, h3d_q, rev_q, zero_apc, dropout_cfg.edge_3d_drop_prob, rng
        )

    k_q = int(model_cfg.k_neighbors)
    k_p = int(model_cfg.partner_k_neighbors)
    k_tot = k_q + k_p
    nbr_idx = np.zeros((crop_len, k_tot), dtype=np.int32)
    edge_mask = np.zeros((crop_len, k_tot), dtype=np.bool_)
    has_3d_edge = np.zeros((crop_len, k_tot), dtype=np.bool_)
    rev_edge_slot = np.full((crop_len, k_tot), -1, dtype=np.int16)
    same_chain = np.zeros((crop_len, k_tot), dtype=np.float32)

    nbr_idx[:, :k_q] = nbr_q
    edge_mask[:, :k_q] = mask_q
    has_3d_edge[:, :k_q] = h3d_q
    rev_edge_slot[:, :k_q] = rev_q
    same_chain[:, :k_q] = mask_q.astype(np.float32)

    if k_p > 0 and p_len > 0:
        p_nbr, p_mask = _compute_query_to_partner_knn(
            query_ca=q_coords[:, 1, :],
            query_cmask=q_cmask,
            partner_ca=p_coords[:, 1, :],
            partner_cmask=p_cmask,
            partner_k=k_p,
            cutoff_angstrom=model_cfg.partner_cutoff_angstrom,
            partner_offset_idx=crop_len,
        )
        nbr_idx[:, k_q:] = p_nbr
        edge_mask[:, k_q:] = p_mask
        has_3d_edge[:, k_q:] = p_mask
        # rev_edge_slot[:, k_q:] remains -1; same_chain[:, k_q:] remains 0.0

    tgt = _extract_v2_targets(sample, sl, crop_len, aux_flags)
    return Struct3dV2SampleRecord(
        accession=sample.accession,
        stratum=stratum,
        aux_flags=aux_flags,
        has_msa=has_msa,
        n_eff_full=n_eff_full,
        query_len=crop_len,
        partner_len=p_len,
        base_node_feat=base_node,
        coord_n_ca_c_o=all_coords,
        coord_mask=all_cmask,
        torsion_pair_contig=torsion_pair_contig,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        has_3d_edge=has_3d_edge,
        rev_edge_slot=rev_edge_slot,
        same_chain=same_chain,
        aa_u8=tgt["aa_u8"],
        homolog_aa_u8=tgt["homolog_aa_u8"],
        homolog_valid=tgt["homolog_valid"],
        deep_aa_target=tgt["deep_aa_target"],
        deep_msa_valid=tgt["deep_msa_valid"],
        deep_t_jet=tgt["deep_t_jet"],
        indel_hmm_trans=tgt["indel_hmm_trans"],
        indel_hmm_valid=tgt["indel_hmm_valid"],
        indel_ins_aa_u8=tgt["indel_ins_aa_u8"],
        aux_site_flags=tgt["aux_site_flags"],
        aux_cont=tgt["aux_cont"],
        pvtopo_target=tgt["pvtopo_target"],
        phylo_kingdom_rate=tgt["phylo_kingdom_rate"],
    )


def build_evo_v2_sample_numpy(
    sample: PvvshdSampleView,
    *,
    is_training: bool,
    model_cfg: EvoTowerV2Config = EvoTowerV2Config(),
    dropout_cfg: ModalityDropoutConfig = ModalityDropoutConfig(
        msa_col_mask_prob=0.25,
        shallow_shell_drop_prob=0.50,
    ),
    rng: np.random.Generator | None = None,
    eval_msa_col_mask_prob: float = 0.0,
) -> EvoV2SampleRecord:
    """Builds a pure-MSA `PVVSHD02` sample record (ZERO 3D inputs, atomic complete column masking)."""
    rec = sample.record
    orig_len = int(rec["seq_len"])
    aux_flags = int(rec["aux_flags"])
    stratum = int(rec["stratum"])
    has_msa = (sample.deep_aa_target_f16 is not None) and ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
    n_eff_full = float(
        np.nan_to_num(np.float32(rec["n_eff_tier_f16"][int(MsaDepthTier.FULL)]), nan=0.0, posinf=1.0e4, neginf=0.0)
    )
    if not has_msa:
        n_eff_full = 0.0

    if is_training and orig_len > dropout_cfg.max_train_crop_len:
        crop_len = int(dropout_cfg.max_train_crop_len)
        crop_start = int(rng.integers(0, orig_len - crop_len + 1)) if rng is not None else 0
    else:
        crop_len = orig_len
        crop_start = 0
    crop_end = crop_start + crop_len
    sl = slice(crop_start, crop_end)

    node_dim = int(model_cfg.node_in_dim)
    node_feat = np.zeros((crop_len, node_dim), dtype=np.float32)
    msa_col_masked = np.zeros(crop_len, dtype=np.bool_)
    is_superres_tier = False
    apc_csr: ApcMiCsrView | None = None
    col_f = np.zeros(crop_len, dtype=np.float32)
    msa_tier: MsaDepthTier = MsaDepthTier.FULL

    off = 0
    if has_msa:
        msa_tier = _select_msa_tier(rec, is_training=is_training, dropout_cfg=dropout_cfg, rng=rng)
        col_flags = sample.aux_site_flags_u16[sl]
        col_valid = (col_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
        if is_training and rng is not None and dropout_cfg.msa_col_mask_prob > 0.0:
            raw_masked = _sample_msa_col_mask_numpy(
                crop_len=crop_len,
                mask_prob=dropout_cfg.msa_col_mask_prob,
                span_mask_frac=dropout_cfg.msa_span_mask_frac,
                rng=rng,
            )
            col_active = col_valid & (~raw_masked)
            msa_col_masked = col_valid & raw_masked
        elif (not is_training) and rng is not None and eval_msa_col_mask_prob > 0.0:
            raw_masked = rng.random(crop_len) < eval_msa_col_mask_prob
            col_active = col_valid & (~raw_masked)
            msa_col_masked = col_valid & raw_masked
        else:
            col_active = col_valid
        col_f = col_active.astype(np.float32)

        drop_shallow_shell = bool(
            is_training
            and rng is not None
            and dropout_cfg.shallow_shell_drop_prob > 0.0
            and float(rng.random()) < dropout_cfg.shallow_shell_drop_prob
        )

        t_idx = int(msa_tier)
        dt_idx = int(rec["tier_dedup_map"][t_idx])
        full_dt_idx = int(rec["tier_dedup_map"][int(MsaDepthTier.FULL)])
        is_superres_tier = bool(
            msa_tier != MsaDepthTier.FULL
            and dt_idx != NO_TIER_SLOT
            and full_dt_idx != NO_TIER_SLOT
            and dt_idx != full_dt_idx
        )
        shell_log1p_all = np.nan_to_num(
            np.asarray(rec["shell_log1p_neff_f16"], dtype=np.float32),
            nan=0.0,
            posinf=12.0,
            neginf=0.0,
        )
        tier_neff = float(
            np.nan_to_num(np.float32(rec["n_eff_tier_f16"][t_idx]), nan=0.0, posinf=1.0e4, neginf=0.0)
        )
        has_dt_slot = dt_idx != NO_TIER_SLOT and 0 <= dt_idx < NUM_DEPTH_TIERS
        shell_log1p_eff = [
            max(float(shell_log1p_all[dt_idx * NUM_PHYLO_SHELLS + sh]), 0.0) if has_dt_slot else 0.0
            for sh in range(NUM_PHYLO_SHELLS)
        ]

        thin_shell_draws: list[int] | None = None
        tier_neff_eff = max(tier_neff, 0.0)
        if (
            is_training
            and rng is not None
            and dropout_cfg.msa_depth_thin_prob > 0.0
            and tier_neff_eff > 4.0
            and float(rng.random()) < dropout_cfg.msa_depth_thin_prob
        ):
            n_sub = float(math.exp(rng.uniform(math.log(2.0), math.log(tier_neff_eff))))
            thin_ratio = n_sub / tier_neff_eff
            tier_neff_eff = n_sub
            thin_shell_draws = []
            for sh in range(NUM_PHYLO_SHELLS):
                sh_neff_orig = math.expm1(shell_log1p_eff[sh])
                if sh_neff_orig > 0.0:
                    n_draw = int(round(sh_neff_orig * thin_ratio))
                    thin_shell_draws.append(n_draw)
                    shell_log1p_eff[sh] = math.log1p(float(n_draw)) if n_draw > 0 else 0.0
                else:
                    thin_shell_draws.append(int(round(n_sub)))

        tier_log1p_scaled = min(math.log1p(max(tier_neff_eff, 0.0)) / 6.0, 2.0)

        # 73 canonical ExcludeAnchor 3-shell MSA channels
        shell_present_base = off + NUM_PHYLO_SHELLS * NUM_AA_CHANNELS
        for sh in range(NUM_PHYLO_SHELLS):
            if not (drop_shallow_shell and sh == SHALLOWEST_PHYLO_SHELL_IDX):
                sh_prof = sample.shell_profile_u8(msa_tier, sh)
                if sh_prof is not None:
                    prof_f = sh_prof[sl].astype(np.float32) * (1.0 / 255.0)
                    sh_has = (sh_prof[sl].sum(axis=1) > 0) & col_active
                    if thin_shell_draws is not None and rng is not None and thin_shell_draws[sh] > 0:
                        prof_f = _thin_shell_profile_multinomial_numpy(prof_f, sh_has, thin_shell_draws[sh], rng)
                    node_feat[:, off : off + NUM_AA_CHANNELS] = prof_f * col_f[:, None]
                    node_feat[:, shell_present_base + sh] = sh_has.astype(np.float32)
            off += NUM_AA_CHANNELS
        off += NUM_PHYLO_SHELLS  # shell_present (3)

        if has_dt_slot:
            for sh in range(NUM_PHYLO_SHELLS):
                if drop_shallow_shell and sh == SHALLOWEST_PHYLO_SHELL_IDX:
                    continue
                node_feat[:, off + sh] = min(max(shell_log1p_eff[sh], 0.0) / 6.0, 2.0) * col_f
        off += NUM_PHYLO_SHELLS  # shell_log1p_neff (3)

        node_feat[:, off] = tier_log1p_scaled * col_f
        off += 1  # tier_log1p_neff (1)

        t_scalars = sample.tier_scalars_f16(msa_tier)
        if t_scalars is not None:
            sc_f = np.nan_to_num(t_scalars[sl].astype(np.float32), nan=0.0, posinf=5.0, neginf=0.0)
            node_feat[:, off : off + NUM_TIER_SCALAR_CHANNELS] = np.clip(sc_f, -5.0, 5.0) * col_f[:, None]
        off += NUM_TIER_SCALAR_CHANNELS  # tier_scalars (4)

        # has_msa_col (1) + has_msa_protein (1, zeroed on masked columns for atomic 113-ch masking!)
        node_feat[:, off] = col_f
        node_feat[:, off + 1] = (~msa_col_masked).astype(np.float32)
        off += 2
        assert off == EVO_V2_MSA_SHELL_DIM

        # PVVSHD02 evolutionary clade-jump (20) + clade-depth (20) — atomically zeroed on masked columns!
        c_jump = sample.evo_clade_jump_u8(msa_tier)
        if c_jump is not None:
            node_feat[:, off : off + NUM_AA_CHANNELS] = (
                c_jump[sl].astype(np.float32) * (1.0 / 255.0) * col_f[:, None]
            )
        off += EVO_V2_CLADE_JUMP_DIM

        c_depth = sample.evo_clade_depth_u8(msa_tier)
        if c_depth is not None:
            node_feat[:, off : off + NUM_AA_CHANNELS] = (
                c_depth[sl].astype(np.float32) * (1.0 / 255.0) * col_f[:, None]
            )
        off += EVO_V2_CLADE_DEPTH_DIM

        # Defensive atomic zero guarantee on all 113 evolutionary channels whenever msa_col_masked[i] == True
        if np.any(msa_col_masked):
            node_feat[msa_col_masked, :EVO_V2_MSA_ALL_DIM] = 0.0

        apc_csr = sample.apc_mi_csr(msa_tier)
    else:
        off += EVO_V2_MSA_ALL_DIM
    assert off == EVO_V2_MSA_ALL_DIM

    # 6 1D full-sequence positional channels (preserved even on masked columns)
    pos_orig = np.arange(crop_start, crop_end, dtype=np.float32)
    dist_c = np.float32(max(orig_len - 1, 1)) - pos_orig
    node_feat[:, off + 0] = np.exp(-pos_orig / 10.0)
    node_feat[:, off + 1] = np.exp(-pos_orig / 40.0)
    node_feat[:, off + 2] = np.exp(-dist_c / 10.0)
    node_feat[:, off + 3] = np.exp(-dist_c / 40.0)
    node_feat[:, off + 4] = pos_orig / np.float32(max(orig_len - 1, 1))
    node_feat[:, off + 5] = np.float32(math.log1p(orig_len) / 8.0)
    off += EVO_V2_POS_DIM
    assert off == EVO_V2_NODE_IN_DIM

    # Optional EvoTowerV3 WT-free LOO GEMME features [119..139) e_epi_wtfree + [139..159) e_ind_wtfree
    # Strictly zeroed on masked MSA columns (`msa_col_masked == True`) AND missing columns (`!has_msa_col`).
    if model_cfg.use_gemme_wtfree:
        if has_msa:
            g_epi = sample.gemme_epi_wtfree_f16(msa_tier)
            if g_epi is not None:
                epi_f = np.nan_to_num(
                    g_epi[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                node_feat[:, EVO_V3_GEMME_EPI_OFF : EVO_V3_GEMME_EPI_OFF + NUM_AA_CHANNELS] = (
                    np.clip(epi_f, -EVO_V3_GEMME_CLAMP_ABS, EVO_V3_GEMME_CLAMP_ABS) * col_f[:, None]
                )
            g_ind = sample.gemme_ind_wtfree_f16(msa_tier)
            if g_ind is not None:
                ind_f = np.nan_to_num(
                    g_ind[sl].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                node_feat[:, EVO_V3_GEMME_IND_OFF : EVO_V3_GEMME_IND_OFF + NUM_AA_CHANNELS] = (
                    np.clip(ind_f, -EVO_V3_GEMME_CLAMP_ABS, EVO_V3_GEMME_CLAMP_ABS) * col_f[:, None]
                )
            if np.any(msa_col_masked):
                node_feat[msa_col_masked, EVO_V3_GEMME_EPI_OFF:EVO_V3_NODE_IN_DIM] = 0.0
        off += EVO_V3_GEMME_WTFREE_DIM
    assert off == node_dim

    # Pure evolutionary graph G_evo_msa (`12` local seq + `20` top APC-MI; ZERO 3D!)
    graph_cfg = DualGraphConfig.for_k(
        k_neighbors=model_cfg.k_neighbors,
        max_rel_pos=model_cfg.max_rel_pos,
    )
    nbr_idx, edge_mask, _, rev_edge_slot, apc_mi_val = build_dual_graph_numpy(
        seq_len=crop_len,
        regime=ModalityRegime.MSA_ONLY,
        ca_coords=None,
        coord_mask=None,
        apc_csr=apc_csr,
        crop_start=crop_start,
        graph_cfg=graph_cfg,
    )
    local_radius = max(graph_cfg.msa_local_k // 2, 1)
    row_i = np.arange(crop_len, dtype=np.int32)[:, None]
    is_local_seq = (edge_mask & (np.abs(nbr_idx - row_i) <= local_radius)).astype(np.float32)

    tgt = _extract_v2_targets(sample, sl, crop_len, aux_flags)
    has_3d_coords = (aux_flags & int(AuxPresenceFlags.HAS_3D_COORDS)) != 0
    if has_3d_coords and sample.coord_mask_u8 is not None:
        coord_mask_3d = sample.coord_mask_u8[sl] > 0
    else:
        coord_mask_3d = np.zeros(crop_len, dtype=np.bool_)
    if has_3d_coords and sample.hse_up_down_f16 is not None:
        burial_hse_target = np.clip(
            np.nan_to_num(sample.hse_up_down_f16[sl].astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
    else:
        burial_hse_target = np.zeros((crop_len, 2), dtype=np.float32)
    if has_3d_coords and sample.dssp_3di_u8 is not None:
        dssp_ss_target = (sample.dssp_3di_u8[sl] & 0x03).astype(np.uint8)
    else:
        dssp_ss_target = np.zeros(crop_len, dtype=np.uint8)
    return EvoV2SampleRecord(
        accession=sample.accession,
        stratum=stratum,
        aux_flags=aux_flags,
        has_msa=has_msa,
        n_eff_full=n_eff_full,
        seq_len=crop_len,
        node_feat=node_feat,
        nbr_idx=nbr_idx,
        edge_mask=edge_mask,
        rev_edge_slot=rev_edge_slot,
        apc_mi_val=apc_mi_val,
        is_local_seq=is_local_seq,
        aa_u8=tgt["aa_u8"],
        homolog_aa_u8=tgt["homolog_aa_u8"],
        homolog_valid=tgt["homolog_valid"],
        deep_aa_target=tgt["deep_aa_target"],
        deep_msa_valid=tgt["deep_msa_valid"],
        deep_t_jet=tgt["deep_t_jet"],
        indel_hmm_trans=tgt["indel_hmm_trans"],
        indel_hmm_valid=tgt["indel_hmm_valid"],
        indel_ins_aa_u8=tgt["indel_ins_aa_u8"],
        aux_site_flags=tgt["aux_site_flags"],
        msa_col_masked=msa_col_masked,
        is_superres_tier=is_superres_tier,
        aux_cont=tgt["aux_cont"],
        pvtopo_target=tgt["pvtopo_target"],
        phylo_kingdom_rate=tgt["phylo_kingdom_rate"],
        burial_hse_target=burial_hse_target,
        dssp_ss_target=dssp_ss_target,
        coord_mask_3d=coord_mask_3d,
    )


def collate_struct3d_v2_batch(items: list[Struct3dV2SampleRecord]) -> dict[str, Any]:
    """Collates `Struct3dV2SampleRecord`s into contiguous padded PyTorch tensors with dual masks."""
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty Struct3dV2 batch")
    l_q_max = max(it.query_len for it in items)
    n_max = max(it.query_len + it.partner_len for it in items)
    k_tot = int(items[0].nbr_idx.shape[1])

    base_node = np.zeros((bsz, n_max, STRUCT3D_V2_BASE_NODE_DIM), dtype=np.float32)
    coords = np.zeros((bsz, n_max, 4, 3), dtype=np.float32)
    coord_mask = np.zeros((bsz, n_max), dtype=np.bool_)
    torsion_pair_contig = np.zeros((bsz, max(n_max - 1, 0)), dtype=np.bool_)
    query_mask = np.zeros((bsz, n_max), dtype=np.bool_)
    partner_mask = np.zeros((bsz, n_max), dtype=np.bool_)

    nbr_idx = np.zeros((bsz, l_q_max, k_tot), dtype=np.int64)
    edge_mask = np.zeros((bsz, l_q_max, k_tot), dtype=np.bool_)
    has_3d_edge = np.zeros((bsz, l_q_max, k_tot), dtype=np.bool_)
    rev_edge_slot = np.full((bsz, l_q_max, k_tot), -1, dtype=np.int64)
    same_chain = np.zeros((bsz, l_q_max, k_tot), dtype=np.float32)

    aa_u8 = np.full((bsz, l_q_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_aa = np.full((bsz, MAX_HOMOLOGS, l_q_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_valid = np.zeros((bsz, MAX_HOMOLOGS), dtype=np.bool_)
    deep_aa = np.zeros((bsz, l_q_max, NUM_AA_CHANNELS), dtype=np.float32)
    deep_msa_valid = np.zeros((bsz, l_q_max), dtype=np.bool_)
    deep_t_jet = np.zeros((bsz, l_q_max), dtype=np.float32)
    indel_hmm_trans = np.zeros((bsz, l_q_max, NUM_INDEL_HMM_CHANNELS), dtype=np.float32)
    indel_hmm_valid = np.zeros((bsz, l_q_max), dtype=np.int64)
    indel_ins_aa = np.zeros((bsz, l_q_max, NUM_AA_CHANNELS), dtype=np.int64)
    aux_site_flags = np.zeros((bsz, l_q_max), dtype=np.int32)
    aux_cont = np.zeros((bsz, l_q_max, NUM_AUX_CONT_CHANNELS), dtype=np.float32)
    pvtopo_target = np.zeros((bsz, l_q_max, NUM_PVTOPO_STATES), dtype=np.float32)
    phylo_krate = np.zeros((bsz, l_q_max, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32)

    query_lengths = np.zeros(bsz, dtype=np.int64)
    partner_lengths = np.zeros(bsz, dtype=np.int64)
    has_msa = np.zeros(bsz, dtype=np.bool_)
    n_eff_full = np.zeros(bsz, dtype=np.float32)
    aux_flags = np.zeros(bsz, dtype=np.int64)
    strata = np.zeros(bsz, dtype=np.int64)
    accessions: list[str] = []

    for b, it in enumerate(items):
        lq = it.query_len
        lp = it.partner_len
        nt = lq + lp
        base_node[b, :nt] = it.base_node_feat
        coords[b, :nt] = it.coord_n_ca_c_o
        coord_mask[b, :nt] = it.coord_mask
        if nt >= 2:
            torsion_pair_contig[b, : nt - 1] = it.torsion_pair_contig
        query_mask[b, :lq] = True
        if lp > 0:
            partner_mask[b, lq:nt] = True

        nbr_idx[b, :lq] = it.nbr_idx
        edge_mask[b, :lq] = it.edge_mask
        has_3d_edge[b, :lq] = it.has_3d_edge
        rev_edge_slot[b, :lq] = it.rev_edge_slot
        same_chain[b, :lq] = it.same_chain

        aa_u8[b, :lq] = it.aa_u8
        homolog_aa[b, :, :lq] = it.homolog_aa_u8
        homolog_valid[b] = it.homolog_valid
        deep_aa[b, :lq] = it.deep_aa_target
        deep_msa_valid[b, :lq] = it.deep_msa_valid
        deep_t_jet[b, :lq] = it.deep_t_jet
        indel_hmm_trans[b, :lq] = it.indel_hmm_trans
        indel_hmm_valid[b, :lq] = it.indel_hmm_valid
        indel_ins_aa[b, :lq] = it.indel_ins_aa_u8
        aux_site_flags[b, :lq] = it.aux_site_flags.astype(np.int32)
        aux_cont[b, :lq] = it.aux_cont
        pvtopo_target[b, :lq] = it.pvtopo_target
        phylo_krate[b, :lq] = it.phylo_kingdom_rate

        query_lengths[b] = lq
        partner_lengths[b] = lp
        has_msa[b] = it.has_msa
        n_eff_full[b] = it.n_eff_full
        aux_flags[b] = int(it.aux_flags)
        strata[b] = int(it.stratum)
        accessions.append(it.accession)

    return {
        "accessions": accessions,
        "lengths": torch.from_numpy(query_lengths),
        "query_lengths": torch.from_numpy(query_lengths),
        "partner_lengths": torch.from_numpy(partner_lengths),
        "strata": torch.from_numpy(strata),
        "aux_flags": torch.from_numpy(aux_flags),
        "has_msa": torch.from_numpy(has_msa),
        "n_eff_full": torch.from_numpy(n_eff_full),
        "res_mask": torch.from_numpy(query_mask[:, :l_q_max].copy()),
        "query_mask": torch.from_numpy(query_mask),
        "partner_mask": torch.from_numpy(partner_mask),
        "base_node_feat": torch.from_numpy(base_node),
        "coord_n_ca_c_o": torch.from_numpy(coords),
        "coord_mask": torch.from_numpy(coord_mask),
        "torsion_pair_contig": torch.from_numpy(torsion_pair_contig),
        "nbr_idx": torch.from_numpy(nbr_idx),
        "edge_mask": torch.from_numpy(edge_mask),
        "has_3d_edge": torch.from_numpy(has_3d_edge),
        "rev_edge_slot": torch.from_numpy(rev_edge_slot),
        "same_chain": torch.from_numpy(same_chain),
        "aa_u8": torch.from_numpy(aa_u8),
        "homolog_aa_u8": torch.from_numpy(homolog_aa),
        "homolog_valid": torch.from_numpy(homolog_valid),
        "deep_aa_target": torch.from_numpy(deep_aa),
        "deep_msa_valid": torch.from_numpy(deep_msa_valid),
        "deep_t_jet": torch.from_numpy(deep_t_jet),
        "indel_hmm_trans": torch.from_numpy(indel_hmm_trans),
        "indel_hmm_valid": torch.from_numpy(indel_hmm_valid),
        "indel_ins_aa_u8": torch.from_numpy(indel_ins_aa),
        "aux_site_flags": torch.from_numpy(aux_site_flags),
        "aux_cont": torch.from_numpy(aux_cont),
        "pvtopo_target": torch.from_numpy(pvtopo_target),
        "phylo_kingdom_rate": torch.from_numpy(phylo_krate),
    }


def collate_evo_v2_batch(items: list[EvoV2SampleRecord]) -> dict[str, Any]:
    """Collates `EvoV2SampleRecord`s into contiguous padded PyTorch tensors (ZERO 3D keys)."""
    bsz = len(items)
    if bsz == 0:
        raise ValueError("Cannot collate empty EvoV2 batch")
    l_max = max(it.seq_len for it in items)
    k = int(items[0].nbr_idx.shape[1])
    node_dim = int(items[0].node_feat.shape[1])

    node_feat = np.zeros((bsz, l_max, node_dim), dtype=np.float32)
    res_mask = np.zeros((bsz, l_max), dtype=np.bool_)
    nbr_idx = np.zeros((bsz, l_max, k), dtype=np.int64)
    edge_mask = np.zeros((bsz, l_max, k), dtype=np.bool_)
    rev_edge_slot = np.full((bsz, l_max, k), -1, dtype=np.int64)
    apc_mi_val = np.zeros((bsz, l_max, k), dtype=np.float32)
    is_local_seq = np.zeros((bsz, l_max, k), dtype=np.float32)

    aa_u8 = np.full((bsz, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_aa = np.full((bsz, MAX_HOMOLOGS, l_max), UNKNOWN_OR_GAP_AA_U8, dtype=np.int64)
    homolog_valid = np.zeros((bsz, MAX_HOMOLOGS), dtype=np.bool_)
    deep_aa = np.zeros((bsz, l_max, NUM_AA_CHANNELS), dtype=np.float32)
    deep_msa_valid = np.zeros((bsz, l_max), dtype=np.bool_)
    deep_t_jet = np.zeros((bsz, l_max), dtype=np.float32)
    indel_hmm_trans = np.zeros((bsz, l_max, NUM_INDEL_HMM_CHANNELS), dtype=np.float32)
    indel_hmm_valid = np.zeros((bsz, l_max), dtype=np.int64)
    indel_ins_aa = np.zeros((bsz, l_max, NUM_AA_CHANNELS), dtype=np.int64)
    aux_site_flags = np.zeros((bsz, l_max), dtype=np.int32)
    aux_cont = np.zeros((bsz, l_max, NUM_AUX_CONT_CHANNELS), dtype=np.float32)
    pvtopo_target = np.zeros((bsz, l_max, NUM_PVTOPO_STATES), dtype=np.float32)
    phylo_krate = np.zeros((bsz, l_max, NUM_KINGDOM_RATE_CHANNELS), dtype=np.float32)
    burial_hse_target = np.zeros((bsz, l_max, 2), dtype=np.float32)
    dssp_ss_target = np.zeros((bsz, l_max), dtype=np.int64)
    coord_mask_3d = np.zeros((bsz, l_max), dtype=np.bool_)
    msa_col_masked = np.zeros((bsz, l_max), dtype=np.bool_)
    is_superres_tier = np.zeros(bsz, dtype=np.bool_)

    lengths = np.zeros(bsz, dtype=np.int64)
    has_msa = np.zeros(bsz, dtype=np.bool_)
    n_eff_full = np.zeros(bsz, dtype=np.float32)
    aux_flags = np.zeros(bsz, dtype=np.int64)
    strata = np.zeros(bsz, dtype=np.int64)
    accessions: list[str] = []

    for b, it in enumerate(items):
        l = it.seq_len
        node_feat[b, :l] = it.node_feat
        res_mask[b, :l] = True
        nbr_idx[b, :l] = it.nbr_idx
        edge_mask[b, :l] = it.edge_mask
        rev_edge_slot[b, :l] = it.rev_edge_slot
        apc_mi_val[b, :l] = it.apc_mi_val
        is_local_seq[b, :l] = it.is_local_seq

        aa_u8[b, :l] = it.aa_u8
        homolog_aa[b, :, :l] = it.homolog_aa_u8
        homolog_valid[b] = it.homolog_valid
        deep_aa[b, :l] = it.deep_aa_target
        deep_msa_valid[b, :l] = it.deep_msa_valid
        deep_t_jet[b, :l] = it.deep_t_jet
        indel_hmm_trans[b, :l] = it.indel_hmm_trans
        indel_hmm_valid[b, :l] = it.indel_hmm_valid
        indel_ins_aa[b, :l] = it.indel_ins_aa_u8
        aux_site_flags[b, :l] = it.aux_site_flags.astype(np.int32)
        if it.aux_cont is not None:
            aux_cont[b, :l] = it.aux_cont
        if it.pvtopo_target is not None:
            pvtopo_target[b, :l] = it.pvtopo_target
        if it.phylo_kingdom_rate is not None:
            phylo_krate[b, :l] = it.phylo_kingdom_rate
        if it.burial_hse_target is not None:
            burial_hse_target[b, :l] = it.burial_hse_target
        if it.dssp_ss_target is not None:
            dssp_ss_target[b, :l] = it.dssp_ss_target.astype(np.int64)
        if it.coord_mask_3d is not None:
            coord_mask_3d[b, :l] = it.coord_mask_3d
        msa_col_masked[b, :l] = it.msa_col_masked
        is_superres_tier[b] = it.is_superres_tier

        lengths[b] = l
        has_msa[b] = it.has_msa
        n_eff_full[b] = it.n_eff_full
        aux_flags[b] = int(it.aux_flags)
        strata[b] = int(it.stratum)
        accessions.append(it.accession)

    canon_pairs = extract_canonical_reciprocal_pairs_numpy(nbr_idx, rev_edge_slot, edge_mask)
    return {
        "accessions": accessions,
        "lengths": torch.from_numpy(lengths),
        "strata": torch.from_numpy(strata),
        "aux_flags": torch.from_numpy(aux_flags),
        "has_msa": torch.from_numpy(has_msa),
        "n_eff_full": torch.from_numpy(n_eff_full),
        "res_mask": torch.from_numpy(res_mask),
        "node_feat": torch.from_numpy(node_feat),
        "nbr_idx": torch.from_numpy(nbr_idx),
        "edge_mask": torch.from_numpy(edge_mask),
        "rev_edge_slot": torch.from_numpy(rev_edge_slot),
        "apc_mi_val": torch.from_numpy(apc_mi_val),
        "is_local_seq": torch.from_numpy(is_local_seq),
        "aa_u8": torch.from_numpy(aa_u8),
        "homolog_aa_u8": torch.from_numpy(homolog_aa),
        "homolog_valid": torch.from_numpy(homolog_valid),
        "deep_aa_target": torch.from_numpy(deep_aa),
        "deep_msa_valid": torch.from_numpy(deep_msa_valid),
        "deep_t_jet": torch.from_numpy(deep_t_jet),
        "indel_hmm_trans": torch.from_numpy(indel_hmm_trans),
        "indel_hmm_valid": torch.from_numpy(indel_hmm_valid),
        "indel_ins_aa_u8": torch.from_numpy(indel_ins_aa),
        "aux_site_flags": torch.from_numpy(aux_site_flags),
        "aux_cont": torch.from_numpy(aux_cont),
        "pvtopo_target": torch.from_numpy(pvtopo_target),
        "phylo_kingdom_rate": torch.from_numpy(phylo_krate),
        "burial_hse_target": torch.from_numpy(burial_hse_target),
        "dssp_ss_target": torch.from_numpy(dssp_ss_target),
        "coord_mask_3d": torch.from_numpy(coord_mask_3d),
        "msa_col_masked": torch.from_numpy(msa_col_masked),
        "is_superres_tier": torch.from_numpy(is_superres_tier),
        **canon_pairs,
    }


# ---------------------------------------------------------------------------
# Independent Tower Losses (`V2LossWeights`, `V2LossBreakdown`, `compute_v2_tower_losses`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V2LossWeights:
    """Typed per-tower loss weights with strict anti-copy enforcement."""

    w_potts_wt: float = 1.0
    wt_label_smoothing: float = 0.08
    w_homolog_nll: float = 1.0
    w_deep_msa_kl: float = 1.0
    w_indel_hmm: float = 0.25
    w_ins_aa: float = 0.15
    w_gauge_l2: float = 1.0e-4
    # Optional asymmetric Potts L2 overrides (matching v1.2/Phase-1: w_h_l2=1e-3, w_j_l2=2e-2).
    # When None, falls back to symmetric `w_gauge_l2`.
    w_h_l2: float | None = None
    w_j_l2: float | None = None
    # v2.1 EvoTower residual-only L2 (applied strictly to h_gnn, skips unpenalized) & Arm B WT-context anchor
    w_h_gnn_l2: float = 0.0
    w_unmasked_wt_kl: float = 0.0
    tjet_loss_alpha: float = 1.0
    msa_supervision_policy: MsaSupervisionPolicy = MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY
    # 5 training-only privileged auxiliary heads (Struct3dTowerV2 only)
    w_aux_interface: float = 0.10
    w_aux_func_sites: float = 0.15
    w_aux_dynamics: float = 0.10
    w_aux_pvtopo: float = 0.10
    w_aux_phylo_rate: float = 0.05
    w_aux_burial_hse: float = 0.0
    w_aux_dssp_ss: float = 0.0
    interface_pos_weight: float = 4.0
    func_site_pos_weight: float = 8.0

    def __post_init__(self) -> None:
        if not isinstance(self.msa_supervision_policy, MsaSupervisionPolicy):
            raise ValueError(f"msa_supervision_policy must be MsaSupervisionPolicy, got {self.msa_supervision_policy!r}")
        for k, v in asdict(self).items():
            if k == "msa_supervision_policy":
                continue
            if k in ("w_h_l2", "w_j_l2") and v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0.0:
                raise ValueError(f"Loss weight {k} must be finite >= 0.0, got {v!r}")
        if self.wt_label_smoothing >= 1.0:
            raise ValueError(f"wt_label_smoothing must be in [0, 1), got {self.wt_label_smoothing!r}")
        if self.interface_pos_weight <= 0.0 or self.func_site_pos_weight <= 0.0:
            raise ValueError("pos_weight values must be > 0.0")

    @property
    def effective_w_h_l2(self) -> float:
        return float(self.w_gauge_l2 if self.w_h_l2 is None else self.w_h_l2)

    @property
    def effective_w_j_l2(self) -> float:
        return float(self.w_gauge_l2 if self.w_j_l2 is None else self.w_j_l2)

    @classmethod
    def for_tower(cls, tower_kind: IndependentTowerKind) -> V2LossWeights:
        if tower_kind is IndependentTowerKind.STRUCT_3D:
            # Proven v1.2 / Phase-1 3D calibration preventing WT crystal over-sharpening (PM-06).
            return cls(
                w_potts_wt=1.0,
                wt_label_smoothing=0.08,
                w_homolog_nll=1.0,
                w_deep_msa_kl=1.0,
                w_indel_hmm=0.25,
                w_ins_aa=0.15,
                w_gauge_l2=1.0e-4,
                w_h_l2=1.0e-3,
                w_j_l2=2.0e-2,
                tjet_loss_alpha=1.0,
                msa_supervision_policy=MsaSupervisionPolicy.ALL_VALID_TOKENS,
                w_aux_interface=0.10,
                w_aux_func_sites=0.15,
                w_aux_dynamics=0.10,
                w_aux_pvtopo=0.10,
                w_aux_phylo_rate=0.05,
            )
        return cls(
            w_potts_wt=0.0,
            wt_label_smoothing=0.0,
            w_homolog_nll=1.0,
            w_deep_msa_kl=0.50,
            w_indel_hmm=0.25,
            w_ins_aa=0.15,
            w_gauge_l2=1.0e-4,
            w_h_l2=None,
            w_j_l2=None,
            tjet_loss_alpha=1.0,
            msa_supervision_policy=MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY,
            w_aux_interface=0.0,
            w_aux_func_sites=0.0,
            w_aux_dynamics=0.0,
            w_aux_pvtopo=0.0,
            w_aux_phylo_rate=0.0,
        )

    def any_aux_enabled(self) -> bool:
        return (
            self.w_aux_interface > 0.0
            or self.w_aux_func_sites > 0.0
            or self.w_aux_dynamics > 0.0
            or self.w_aux_pvtopo > 0.0
            or self.w_aux_phylo_rate > 0.0
            or self.w_aux_burial_hse > 0.0
            or self.w_aux_dssp_ss > 0.0
        )

    def to_dict(self) -> dict[str, float | str]:
        out: dict[str, float | str] = asdict(self)
        out["msa_supervision_policy"] = self.msa_supervision_policy.value
        return out


@dataclass(frozen=True)
class V2LossBreakdown:
    """Total differentiable fp32 loss + per-term scalar telemetry."""

    total: Tensor
    potts_wt_nll: Tensor
    potts_homolog_nll: Tensor
    deep_msa_kl: Tensor
    indel_hmm_bce: Tensor
    ins_aa_kl: Tensor
    gauge_l2: Tensor
    h_gnn_l2: Tensor
    unmasked_wt_kl: Tensor
    aux_interface: Tensor
    aux_func_sites: Tensor
    aux_dynamics: Tensor
    aux_pvtopo: Tensor
    aux_phylo_rate: Tensor
    aux_burial_hse: Tensor
    aux_dssp_ss: Tensor

    def as_detached_tensor(self) -> Tensor:
        return torch.stack(
            [
                self.total.detach(),
                self.potts_wt_nll.detach(),
                self.potts_homolog_nll.detach(),
                self.deep_msa_kl.detach(),
                self.indel_hmm_bce.detach(),
                self.ins_aa_kl.detach(),
                self.gauge_l2.detach(),
                self.h_gnn_l2.detach(),
                self.unmasked_wt_kl.detach(),
                self.aux_interface.detach(),
                self.aux_func_sites.detach(),
                self.aux_dynamics.detach(),
                self.aux_pvtopo.detach(),
                self.aux_phylo_rate.detach(),
                self.aux_burial_hse.detach(),
                self.aux_dssp_ss.detach(),
            ]
        ).to(torch.float32)

    def as_float_dict(self) -> dict[str, float]:
        vals = self.as_detached_tensor().cpu().tolist()
        return {k: float(v) for k, v in zip(V2_LOSS_TERM_KEYS, vals)}


def _zero_grad_scalar(ref: Tensor) -> Tensor:
    return ref.sum() * 0.0


def compute_v2_tower_losses(
    outputs: TowerV2Outputs,
    batch: dict[str, Any],
    weights: V2LossWeights,
    *,
    tower_kind: IndependentTowerKind,
    active_homolog_slots: tuple[int, ...] | None = None,
) -> V2LossBreakdown:
    """Computes exact fp32 independent tower losses with strict anti-copy & query-edge quarantine."""
    if tower_kind is IndependentTowerKind.EVO_MSA:
        if weights.w_potts_wt != 0.0:
            raise ValueError(
                f"INV-V2-ANTI-COPY-3 violation: EvoTowerV2 requires w_potts_wt == 0.0, got {weights.w_potts_wt}"
            )
        if weights.msa_supervision_policy is not MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY:
            raise ValueError(
                f"INV-V2-ANTI-COPY-3 violation: EvoTowerV2 requires "
                f"MsaSupervisionPolicy.NO_UNMASKED_FULL_COPY, got {weights.msa_supervision_policy}"
            )

    device = outputs.h_i.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        h_i = outputs.h_i.to(torch.float32)
        indel_hmm_logits = outputs.indel_hmm_logits.to(torch.float32)
        ins_aa_logits = outputs.ins_aa_logits.to(torch.float32)

        use_lowrank_fast = (
            outputs.J_ij is None
            and outputs.j_u_dc is not None
            and outputs.j_c_p is not None
        )
        use_canon_dense_fast = (
            outputs.J_ij is None
            and (not use_lowrank_fast)
            and outputs.j_p is not None
        )
        j_ij: Tensor | None = outputs.J_ij.to(torch.float32) if outputs.J_ij is not None else None

        res_mask = batch["res_mask"].to(device=device, dtype=torch.bool)
        if tower_kind is IndependentTowerKind.STRUCT_3D:
            assert j_ij is not None
            k_q = int(j_ij.shape[2])
            nbr_idx, edge_mask, rev_edge_slot = quarantine_struct3d_query_edges(
                nbr_idx=batch["nbr_idx"].to(device=device),
                edge_mask=batch["edge_mask"].to(device=device),
                rev_edge_slot=batch["rev_edge_slot"].to(device=device),
                same_chain=batch["same_chain"].to(device=device),
                query_lengths=batch["query_lengths"].to(device=device),
                k_query=k_q,
            )
        else:
            nbr_idx = batch["nbr_idx"].to(device=device, dtype=torch.long)
            edge_mask = batch["edge_mask"].to(device=device, dtype=torch.bool)
            rev_edge_slot = batch["rev_edge_slot"].to(device=device, dtype=torch.long)

        if use_lowrank_fast or use_canon_dense_fast:
            if "pair_u" in batch and "pair_v" in batch and "pair_mask" in batch:
                pair_u: Tensor | None = batch["pair_u"].to(device=device, dtype=torch.long)
                pair_v: Tensor | None = batch["pair_v"].to(device=device, dtype=torch.long)
                pair_mask: Tensor | None = batch["pair_mask"].to(device=device, dtype=torch.bool)
            else:
                pairs = _extract_canonical_reciprocal_pairs_torch(nbr_idx, rev_edge_slot, edge_mask)
                pair_u = pairs["pair_u"]
                pair_v = pairs["pair_v"]
                pair_mask = pairs["pair_mask"]
        else:
            pair_u = None
            pair_v = None
            pair_mask = None

        aa_u8 = batch["aa_u8"].to(device=device, dtype=torch.long)
        has_msa = batch["has_msa"].to(device=device, dtype=torch.bool)
        aux_flags = batch["aux_flags"].to(device=device, dtype=torch.long)
        aux_site_flags = batch["aux_site_flags"].to(device=device, dtype=torch.long)

        # Anti-copy supervision mask strictly for EvoTowerV2 (pure-3D has zero MSA inputs so no copy shortcut)
        if tower_kind is IndependentTowerKind.EVO_MSA:
            if batch.get("msa_col_masked") is None or batch.get("is_superres_tier") is None:
                raise ValueError("EvoTowerV2 loss requires 'msa_col_masked' and 'is_superres_tier' tensors")
            msa_col_masked = batch["msa_col_masked"].to(device=device, dtype=torch.bool)
            is_superres_tier = batch["is_superres_tier"].to(device=device, dtype=torch.bool)
            anti_copy_mask: Tensor | None = msa_col_masked | is_superres_tier.unsqueeze(1)
        else:
            anti_copy_mask = None

        # Target-only deep t_jet weighting (`1 + alpha * deep_t_jet`) for homolog NLL & deep MSA KL
        if weights.tjet_loss_alpha > 0.0 and batch.get("deep_t_jet") is not None:
            raw_tjet = batch["deep_t_jet"].to(device=device, dtype=torch.float32)
            safe_tjet = torch.where(torch.isfinite(raw_tjet), raw_tjet, torch.zeros_like(raw_tjet)).clamp(0.0, 1.0)
            site_weight: Tensor | None = 1.0 + float(weights.tjet_loss_alpha) * safe_tjet
        else:
            site_weight = None

        # 1 + 2. Fused `(1 + H)` WT + Multi-Homolog Potts Pseudolikelihood (Speedups A / A+B / C)
        homolog_aa_full = batch["homolog_aa_u8"].to(device=device, dtype=torch.long)
        homolog_valid_full = batch["homolog_valid"].to(device=device, dtype=torch.bool)
        if weights.w_homolog_nll > 0.0:
            if active_homolog_slots is None:
                hom_aa_sel = homolog_aa_full
                hom_val_sel = homolog_valid_full
            elif len(active_homolog_slots) == 0:
                hom_aa_sel = homolog_aa_full[:, :0, :]
                hom_val_sel = homolog_valid_full[:, :0]
            elif tuple(active_homolog_slots) == tuple(range(int(homolog_aa_full.shape[1]))):
                hom_aa_sel = homolog_aa_full
                hom_val_sel = homolog_valid_full
            else:
                slot_idx = list(active_homolog_slots)
                hom_aa_sel = homolog_aa_full[:, slot_idx, :]
                hom_val_sel = homolog_valid_full[:, slot_idx]
        else:
            hom_aa_sel = homolog_aa_full[:, :0, :]
            hom_val_sel = homolog_valid_full[:, :0]

        if hom_aa_sel.shape[1] > 0:
            all_seqs = torch.cat([aa_u8.unsqueeze(1), hom_aa_sel], dim=1)  # [B, 1+H_sel, L]
        else:
            all_seqs = aa_u8.unsqueeze(1)  # [B, 1, L]

        if use_lowrank_fast:
            assert outputs.j_u_dc is not None and outputs.j_c_p is not None
            assert pair_u is not None and pair_v is not None
            cond_all = potts_conditional_logits_lowrank_multi(
                h_i, outputs.j_u_dc, outputs.j_c_p, pair_u, pair_v, all_seqs
            )
        elif use_canon_dense_fast:
            assert outputs.j_p is not None
            assert pair_u is not None and pair_v is not None
            cond_all = potts_conditional_logits_canonical_multi(
                h_i, outputs.j_p, pair_u, pair_v, all_seqs
            )
        else:
            assert j_ij is not None
            cond_all = potts_conditional_logits_multi(h_i, j_ij, nbr_idx, edge_mask, all_seqs)

        wt_cond = cond_all[:, 0, :, :]
        wt_log_p, potts_wt_nll, weighted_wt, potts_homolog_nll = potts_wt_and_homolog_nll_from_cond_multi(
            cond_all=cond_all,
            res_mask=res_mask,
            aa_u8=aa_u8,
            homolog_aa=hom_aa_sel,
            homolog_valid=hom_val_sel,
            has_msa=has_msa,
            site_weight=site_weight,
            w_potts_wt=weights.w_potts_wt,
            wt_label_smoothing=weights.wt_label_smoothing,
            w_homolog_nll=weights.w_homolog_nll,
        )

        # 3. Clade-Balanced Deep-MSA KL Divergence (`has_msa`; strictly masked/superres on EvoTowerV2)
        deep_aa_raw = batch["deep_aa_target"].to(device=device, dtype=torch.float32)
        deep_valid = (
            batch["deep_msa_valid"].to(device=device, dtype=torch.bool)
            & res_mask
            & has_msa.unsqueeze(1)
            & torch.all(torch.isfinite(deep_aa_raw), dim=-1)
        )
        if anti_copy_mask is not None:
            deep_valid = deep_valid & anti_copy_mask
        if weights.w_deep_msa_kl > 0.0:
            safe_q = torch.where(deep_valid.unsqueeze(-1), deep_aa_raw.clamp(0.0, 1.0), torch.zeros_like(deep_aa_raw))
            q_c = safe_q.clamp_min(_KL_EPS)
            kl_site = torch.where(
                safe_q > 0.0,
                safe_q * (torch.log(q_c) - wt_log_p),
                torch.zeros_like(wt_log_p),
            ).sum(dim=-1)
            df = deep_valid.to(torch.float32)
            if site_weight is not None:
                df = df * site_weight
            deep_msa_kl = (kl_site * df).sum() / df.sum().clamp_min(1.0)
        else:
            deep_msa_kl = _zero_grad_scalar(wt_cond)

        # 4. Affine Durbin Profile-HMM 4-ch BCE gated strictly by `indel_hmm_valid_u8` bits 0..3
        has_msa_col = (aux_site_flags & int(ResidueAuxBits.HAS_MSA_COL)) != 0
        indel_hmm_raw = batch["indel_hmm_trans"].to(device=device, dtype=torch.float32)
        indel_hmm_v_u8 = batch["indel_hmm_valid"].to(device=device, dtype=torch.long)
        bit_shifts = torch.arange(NUM_INDEL_HMM_CHANNELS, device=device, dtype=torch.long)
        bit_mask = ((indel_hmm_v_u8.unsqueeze(-1) >> bit_shifts) & 1) != 0
        indel_base_ok = res_mask & has_msa.unsqueeze(1) & has_msa_col
        if anti_copy_mask is not None:
            indel_base_ok = indel_base_ok & anti_copy_mask
        indel_valid_4 = indel_base_ok.unsqueeze(-1) & bit_mask & torch.isfinite(indel_hmm_raw)

        if weights.w_indel_hmm > 0.0:
            safe_hmm = torch.where(indel_valid_4, indel_hmm_raw, torch.zeros_like(indel_hmm_raw)).clamp(0.0, 1.0)
            bce_4 = F.binary_cross_entropy_with_logits(indel_hmm_logits, safe_hmm, reduction="none")
            vf_4 = indel_valid_4.to(torch.float32)
            indel_hmm_bce = (bce_4 * vf_4).sum() / vf_4.sum().clamp_min(1.0)
        else:
            indel_hmm_bce = _zero_grad_scalar(indel_hmm_logits)

        # 5. Insertion AA 20-ch KL gated strictly by `row_sum == 255`
        ins_aa_u8 = batch["indel_ins_aa_u8"].to(device=device, dtype=torch.long)
        ins_valid = indel_base_ok & (ins_aa_u8.sum(dim=-1) == 255)
        if weights.w_ins_aa > 0.0:
            q_ins = torch.where(
                ins_valid.unsqueeze(-1),
                ins_aa_u8.to(torch.float32) * (1.0 / 255.0),
                torch.zeros_like(ins_aa_logits),
            )
            ins_lp = F.log_softmax(ins_aa_logits, dim=-1)
            q_ins_c = q_ins.clamp_min(_KL_EPS)
            ins_kl_site = torch.where(
                q_ins > 0.0,
                q_ins * (torch.log(q_ins_c) - ins_lp),
                torch.zeros_like(ins_lp),
            ).sum(dim=-1)
            ivf = ins_valid.to(torch.float32)
            ins_aa_kl = (ins_kl_site * ivf).sum() / ivf.sum().clamp_min(1.0)
        else:
            ins_aa_kl = _zero_grad_scalar(ins_aa_logits)

        # 6. Potts Gauge L2 (`h_i` over valid query residues + pre-shrink `J_ij` over reciprocal query edges)
        eff_w_h = weights.effective_w_h_l2
        eff_w_j = weights.effective_w_j_l2
        if eff_w_h > 0.0 or eff_w_j > 0.0:
            rf = res_mask.to(torch.float32)
            h_l2 = ((h_i * h_i) * rf.unsqueeze(-1)).sum() / (rf.sum() * float(NUM_AA_CHANNELS)).clamp_min(1.0)
            if use_lowrank_fast:
                assert outputs.j_u_dc is not None and pair_mask is not None
                c_for_l2 = outputs.j_c_p_unshrunk if outputs.j_c_p_unshrunk is not None else outputs.j_c_p
                assert c_for_l2 is not None
                j_l2 = lowrank_exact_j_l2_masked(outputs.j_u_dc, c_for_l2, pair_mask)
            elif use_canon_dense_fast:
                assert pair_mask is not None
                jp_for_l2 = outputs.j_p_unshrunk if outputs.j_p_unshrunk is not None else outputs.j_p
                assert jp_for_l2 is not None
                j_l2 = canonical_j_l2_masked(jp_for_l2, pair_mask)
            else:
                assert j_ij is not None
                recip_mask = (rev_edge_slot >= 0) & edge_mask
                recip_cnt = recip_mask.to(torch.float32).sum()
                j_for_l2 = outputs.j_ij_unshrunk.to(torch.float32) if outputs.j_ij_unshrunk is not None else j_ij
                j_l2 = (j_for_l2 * j_for_l2).sum() / (
                    recip_cnt * float(NUM_AA_CHANNELS * NUM_AA_CHANNELS)
                ).clamp_min(1.0)
            gauge_l2 = h_l2 + j_l2
            weighted_gauge_l2 = _zero_grad_scalar(h_i)
            if eff_w_h > 0.0:
                weighted_gauge_l2 = weighted_gauge_l2 + eff_w_h * h_l2
            if eff_w_j > 0.0:
                weighted_gauge_l2 = weighted_gauge_l2 + eff_w_j * j_l2
        else:
            gauge_l2 = _zero_grad_scalar(h_i)
            weighted_gauge_l2 = gauge_l2

        # 6b. Residual-only `h_gnn` L2 (`EvoTowerV2.1/V3`: leaves pssm_skip, clade_skip, gemme_skip unpenalized!)
        if weights.w_h_gnn_l2 > 0.0 and outputs.h_gnn is not None:
            h_gnn32 = outputs.h_gnn.to(torch.float32)
            rf_g = res_mask.to(torch.float32)
            h_gnn_l2 = ((h_gnn32 * h_gnn32) * rf_g.unsqueeze(-1)).sum() / (
                rf_g.sum() * float(NUM_AA_CHANNELS)
            ).clamp_min(1.0)
            weighted_h_gnn_l2 = weights.w_h_gnn_l2 * h_gnn_l2
        else:
            h_gnn_l2 = _zero_grad_scalar(h_i)
            weighted_h_gnn_l2 = _zero_grad_scalar(h_i)

        # 6c. Arm B Skip-Coherent WT-Background Anchor (`INV-V21-ANTI-COPY`, strictly unmasked FULL-tier)
        if (
            weights.w_unmasked_wt_kl > 0.0
            and anti_copy_mask is not None
            and outputs.h_gnn is not None
            and outputs.h_skip is not None
        ):
            m_unmasked = res_mask & has_msa.unsqueeze(1) & has_msa_col & (~anti_copy_mask)
            h_skip_det = outputs.h_skip.detach().to(torch.float32)
            h_det_skip = outputs.h_gnn.to(torch.float32) + h_skip_det
            if use_lowrank_fast:
                assert outputs.j_u_dc is not None and outputs.j_c_p is not None
                assert pair_u is not None and pair_v is not None
                cond_wt_det_skip = potts_conditional_logits_lowrank_multi(
                    h_det_skip, outputs.j_u_dc, outputs.j_c_p, pair_u, pair_v, aa_u8.unsqueeze(1)
                )[:, 0, :, :]
            elif use_canon_dense_fast:
                assert outputs.j_p is not None
                assert pair_u is not None and pair_v is not None
                cond_wt_det_skip = potts_conditional_logits_canonical_multi(
                    h_det_skip, outputs.j_p, pair_u, pair_v, aa_u8.unsqueeze(1)
                )[:, 0, :, :]
            else:
                assert j_ij is not None
                cond_wt_det_skip = potts_conditional_logits(h_det_skip, j_ij, nbr_idx, edge_mask, aa_u8)
            log_q_skip = F.log_softmax(h_skip_det, dim=-1)
            q_skip = log_q_skip.exp()
            log_p_cond = F.log_softmax(cond_wt_det_skip, dim=-1)
            kl_wt_site = (q_skip * (log_q_skip - log_p_cond)).sum(dim=-1)
            uf = m_unmasked.to(torch.float32)
            if site_weight is not None:
                uf = uf * site_weight
            unmasked_wt_kl = (kl_wt_site * uf).sum() / uf.sum().clamp_min(1.0)
            weighted_unmasked_wt_kl = weights.w_unmasked_wt_kl * unmasked_wt_kl
        else:
            unmasked_wt_kl = _zero_grad_scalar(h_i)
            weighted_unmasked_wt_kl = _zero_grad_scalar(h_i)

        # 7. Training-Only Privileged Auxiliary Heads (Struct3dTowerV2 & EvoTowerV3.1)
        aux_interface = _zero_grad_scalar(h_i)
        aux_func_sites = _zero_grad_scalar(h_i)
        aux_dynamics = _zero_grad_scalar(h_i)
        aux_pvtopo = _zero_grad_scalar(h_i)
        aux_phylo_rate = _zero_grad_scalar(h_i)
        aux_burial_hse = _zero_grad_scalar(h_i)
        aux_dssp_ss = _zero_grad_scalar(h_i)

        if outputs.aux:
            aux = outputs.aux
            aux_cont = batch["aux_cont"].to(device=device, dtype=torch.float32)

            if weights.w_aux_interface > 0.0 and "interface_logits" in aux:
                m_if = res_mask & ((aux_flags & int(AuxPresenceFlags.BIOASSEMBLY_INTERFACE)) != 0).unsqueeze(1)
                y_if = ((aux_site_flags & int(ResidueAuxBits.BIOASSEMBLY_INTERFACE)) != 0).to(torch.float32)
                pw = aux["interface_logits"].new_tensor(weights.interface_pos_weight)
                lmap = F.binary_cross_entropy_with_logits(
                    aux["interface_logits"].to(torch.float32), y_if, pos_weight=pw, reduction="none"
                )
                mf = m_if.to(torch.float32)
                aux_interface = (lmap * mf).sum() / mf.sum().clamp_min(1.0)

            if weights.w_aux_func_sites > 0.0 and "func_site_logits" in aux:
                m_bio = res_mask & ((aux_flags & int(AuxPresenceFlags.BIOLIP2_LIGAND_METAL)) != 0).unsqueeze(1)
                m_sp = res_mask & ((aux_flags & int(AuxPresenceFlags.SPROT_ACTIVE_SITE)) != 0).unsqueeze(1)
                fmask = torch.stack([m_bio, m_bio, m_sp, m_sp, m_sp, m_sp, m_sp], dim=-1)
                bits = (
                    int(ResidueAuxBits.BIOLIP2_LIGAND),
                    int(ResidueAuxBits.BIOLIP2_METAL),
                    int(ResidueAuxBits.SPROT_ACT_SITE),
                    int(ResidueAuxBits.SPROT_BINDING),
                    int(ResidueAuxBits.SPROT_DISULFID),
                    int(ResidueAuxBits.SPROT_PTM),
                    int(ResidueAuxBits.SPROT_NUCLEIC_BIND),
                )
                y_f = torch.stack([((aux_site_flags & b) != 0).to(torch.float32) for b in bits], dim=-1)
                pw = aux["func_site_logits"].new_tensor(weights.func_site_pos_weight)
                lmap = F.binary_cross_entropy_with_logits(
                    aux["func_site_logits"].to(torch.float32), y_f, pos_weight=pw, reduction="none"
                )
                mf = fmask.to(torch.float32)
                aux_func_sites = (lmap * mf).sum() / mf.sum().clamp_min(1.0)

            if weights.w_aux_dynamics > 0.0 and "dynamics_pred" in aux:
                dyn_raw = aux_cont[:, :, 0:2]
                m_rmsf = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.CONFORMER_RMSF)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.RMSF_VALID)) != 0)
                    & torch.isfinite(dyn_raw[:, :, 0])
                )
                m_bfac = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.NORM_BFACTOR)) != 0).unsqueeze(1)
                    & ((aux_site_flags & int(ResidueAuxBits.BFACTOR_VALID)) != 0)
                    & torch.isfinite(dyn_raw[:, :, 1])
                )
                dmask = torch.stack([m_rmsf, m_bfac], dim=-1)
                safe_d = torch.where(dmask, dyn_raw, torch.zeros_like(dyn_raw)).clamp(-10.0, 20.0)
                lmap = F.smooth_l1_loss(aux["dynamics_pred"].to(torch.float32), safe_d, beta=0.5, reduction="none")
                mf = dmask.to(torch.float32)
                aux_dynamics = (lmap * mf).sum() / mf.sum().clamp_min(1.0)

            if weights.w_aux_pvtopo > 0.0 and "pvtopo_logits" in aux:
                pv_raw = batch["pvtopo_target"].to(device=device, dtype=torch.float32)
                pv_fin = torch.all(torch.isfinite(pv_raw), dim=-1)
                safe_pre = torch.where(pv_fin.unsqueeze(-1), pv_raw, torch.zeros_like(pv_raw))
                m_pv = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.PVTOPO_V2)) != 0).unsqueeze(1)
                    & pv_fin
                    & (safe_pre.sum(dim=-1) > 0.5)
                )
                safe_pv = torch.where(m_pv.unsqueeze(-1), safe_pre.clamp(0.0, 1.0), torch.zeros_like(pv_raw))
                lp = F.log_softmax(aux["pvtopo_logits"].to(torch.float32), dim=-1)
                q_c = safe_pv.clamp_min(_KL_EPS)
                kl = torch.where(safe_pv > 0.0, safe_pv * (torch.log(q_c) - lp), torch.zeros_like(lp)).sum(dim=-1)
                mf = m_pv.to(torch.float32)
                aux_pvtopo = (kl * mf).sum() / mf.sum().clamp_min(1.0)

            if weights.w_aux_phylo_rate > 0.0 and "phylo_rate_pred" in aux:
                kr_raw = batch["phylo_kingdom_rate"].to(device=device, dtype=torch.float32)
                m_kr = (
                    res_mask
                    & ((aux_flags & int(AuxPresenceFlags.PHYLO_KINGDOM_RATE)) != 0).unsqueeze(1)
                    & has_msa_col
                    & torch.all(torch.isfinite(kr_raw), dim=-1)
                )
                krm = m_kr.unsqueeze(-1)
                safe_kr = torch.where(krm, kr_raw, torch.zeros_like(kr_raw)).clamp(-10.0, 10.0)
                lmap = F.smooth_l1_loss(aux["phylo_rate_pred"].to(torch.float32), safe_kr, beta=0.5, reduction="none")
                mf = krm.to(torch.float32)
                aux_phylo_rate = (lmap * mf).sum() / (mf.sum() * 2.0).clamp_min(1.0)

            if weights.w_aux_burial_hse > 0.0 and "burial_hse_pred" in aux and "burial_hse_target" in batch:
                hse_raw = batch["burial_hse_target"].to(device=device, dtype=torch.float32)
                cm3d = batch["coord_mask_3d"].to(device=device, dtype=torch.bool)
                m_hse = (
                    res_mask
                    & cm3d
                    & ((aux_flags & int(AuxPresenceFlags.HAS_3D_GEOM_TRACKS)) != 0).unsqueeze(1)
                    & torch.all(torch.isfinite(hse_raw), dim=-1)
                )
                hsem = m_hse.unsqueeze(-1)
                safe_hse = torch.where(hsem, hse_raw.clamp(0.0, 1.0), torch.zeros_like(hse_raw))
                lmap = F.smooth_l1_loss(aux["burial_hse_pred"].to(torch.float32), safe_hse, beta=0.1, reduction="none")
                mf = hsem.to(torch.float32)
                aux_burial_hse = (lmap * mf).sum() / (mf.sum() * 2.0).clamp_min(1.0)

            if weights.w_aux_dssp_ss > 0.0 and "dssp_ss_logits" in aux and "dssp_ss_target" in batch:
                ss_tgt = batch["dssp_ss_target"].to(device=device, dtype=torch.long)
                cm3d = batch["coord_mask_3d"].to(device=device, dtype=torch.bool)
                m_ss = (
                    res_mask
                    & cm3d
                    & ((aux_flags & int(AuxPresenceFlags.HAS_3D_GEOM_TRACKS)) != 0).unsqueeze(1)
                    & (ss_tgt >= 0)
                    & (ss_tgt < 4)
                )
                safe_ss = torch.where(m_ss, ss_tgt, torch.zeros_like(ss_tgt))
                ss_ce = F.cross_entropy(
                    aux["dssp_ss_logits"].to(torch.float32).reshape(-1, 4),
                    safe_ss.reshape(-1),
                    reduction="none",
                ).reshape_as(ss_tgt)
                mf = m_ss.to(torch.float32)
                aux_dssp_ss = (ss_ce * mf).sum() / mf.sum().clamp_min(1.0)

        total = (
            weighted_wt
            + weights.w_homolog_nll * potts_homolog_nll
            + weights.w_deep_msa_kl * deep_msa_kl
            + weights.w_indel_hmm * indel_hmm_bce
            + weights.w_ins_aa * ins_aa_kl
            + weighted_gauge_l2
            + weighted_h_gnn_l2
            + weighted_unmasked_wt_kl
            + weights.w_aux_interface * aux_interface
            + weights.w_aux_func_sites * aux_func_sites
            + weights.w_aux_dynamics * aux_dynamics
            + weights.w_aux_pvtopo * aux_pvtopo
            + weights.w_aux_phylo_rate * aux_phylo_rate
            + weights.w_aux_burial_hse * aux_burial_hse
            + weights.w_aux_dssp_ss * aux_dssp_ss
        )
        return V2LossBreakdown(
            total=total,
            potts_wt_nll=potts_wt_nll,
            potts_homolog_nll=potts_homolog_nll,
            deep_msa_kl=deep_msa_kl,
            indel_hmm_bce=indel_hmm_bce,
            ins_aa_kl=ins_aa_kl,
            gauge_l2=gauge_l2,
            h_gnn_l2=h_gnn_l2,
            unmasked_wt_kl=unmasked_wt_kl,
            aux_interface=aux_interface,
            aux_func_sites=aux_func_sites,
            aux_dynamics=aux_dynamics,
            aux_pvtopo=aux_pvtopo,
            aux_phylo_rate=aux_phylo_rate,
            aux_burial_hse=aux_burial_hse,
            aux_dssp_ss=aux_dssp_ss,
        )


# ---------------------------------------------------------------------------
# WT-Free Per-Protein RMS-Normalized Linear Late Fusion (`INV-V2-RMS-FUSION-5`)
# ---------------------------------------------------------------------------


def extract_struct3d_c3d_weights_torch(
    base_node_feat: Tensor,  # [B, N_max, 67] or [N_max, 67]
    query_len: int,
) -> Tensor:
    """Extracts per-residue 3D confidence `c_3d` (`0` if `!coord_mask`, `pLDDT/100` for AFDB, `1.0` for Exp)."""
    q_nf = base_node_feat[..., :query_len, :].to(torch.float32)
    has_plddt = q_nf[..., 29] > 0.5
    return torch.where(has_plddt, q_nf[..., 28].clamp(0.0, 1.0), q_nf[..., _S3D_OFF_COORD_MASK].clamp(0.0, 1.0))


def compute_tower_rms_scale(
    h_i: Tensor,  # [B, L, 20] or [L, 20]
    J_ij: Tensor,  # [B, L, K, 20, 20] or [L, K, 20, 20]
    nbr_idx: Tensor,  # [B, L, K] or [L, K]
    edge_mask: Tensor,  # [B, L, K] or [L, K]
    wt_aa_idx: Tensor,  # [B, L] or [L]
    res_mask: Tensor,  # [B, L] or [L]
    *,
    eps: float = 1.0e-6,
    min_scale: float = 1.0e-3,
    site_weights: Tensor | None = None,  # [B, L] or [L] optional confidence weights (C3dGatedAdditive)
) -> Tensor:
    """Computes per-protein WT-free centered conditional-logit RMS scale `sigma` strictly in fp32.

    When `site_weights is None` (used by `GLOBAL` and `PER_RESIDUE_CONVEX`, bit-identical to v2.0):
    `sigma = sqrt(mean_{res_mask, a}(z_c^2) + eps)` clamped `>= min_scale`.
    When `site_weights` is provided (used by `C3D_GATED_ADDITIVE`) and `sum(w_i * res_mask_i) > 0`:
    `sigma = sqrt((sum_i w_i * mean_a(z_c[i, a]^2)) / sum_i w_i + eps)` clamped `>= min_scale`
    (falling back to uniform over `res_mask` if `sum_w <= 0`).
    Returns `[B]` fp32 tensor (or scalar `[]` when input is unbatched).
    """
    unbatched = h_i.ndim == 2
    if unbatched:
        h_b = h_i.unsqueeze(0)
        j_b = J_ij.unsqueeze(0)
        n_b = nbr_idx.unsqueeze(0)
        e_b = edge_mask.unsqueeze(0)
        w_b = wt_aa_idx.unsqueeze(0)
        r_b = res_mask.unsqueeze(0)
        sw_b = site_weights.unsqueeze(0) if (site_weights is not None and site_weights.ndim == 1) else site_weights
    else:
        h_b, j_b, n_b, e_b, w_b, r_b, sw_b = h_i, J_ij, nbr_idx, edge_mask, wt_aa_idx, res_mask, site_weights

    with torch.amp.autocast(device_type=h_b.device.type, enabled=False):
        cond = potts_conditional_logits(
            h_b.to(torch.float32),
            j_b.to(torch.float32),
            n_b.to(torch.long),
            e_b.to(torch.bool),
            w_b.to(torch.long),
        )
        z_c = cond - cond.mean(dim=-1, keepdim=True)
        sq_site = (z_c * z_c).mean(dim=-1)  # [B, L]
        rf = r_b.to(device=h_b.device, dtype=torch.float32)
        u_mean_sq = (sq_site * rf).sum(dim=-1) / rf.sum(dim=-1).clamp_min(1.0)
        if sw_b is not None:
            sw32 = sw_b.to(device=h_b.device, dtype=torch.float32)
            sw_clean = torch.where(torch.isfinite(sw32), sw32, torch.zeros_like(sw32)).clamp_min(0.0) * rf
            sw_sum = sw_clean.sum(dim=-1)
            w_mean_sq = (sq_site * sw_clean).sum(dim=-1) / sw_sum.clamp_min(1.0e-12)
            mean_sq = torch.where(sw_sum > 0.0, w_mean_sq, u_mean_sq)
        else:
            mean_sq = u_mean_sq
        sigma = torch.sqrt(mean_sq + float(eps)).clamp_min(float(min_scale))
        return sigma[0] if unbatched else sigma


class V2FusionMode(str, Enum):
    """Zero-parameter Potts late-fusion mode combining independent `Struct3dTowerV2` and `EvoTowerV2`."""

    GLOBAL = "global"
    PER_RESIDUE_CONVEX = "per_residue_convex"
    C3D_GATED_ADDITIVE = "c3d_gated_additive"
    C3D_GATED_ADDITIVE_CONS = "c3d_gated_additive_cons"


def compute_shell_conservation_from_node_feat_numpy(node_feat: np.ndarray) -> np.ndarray:
    """Computes WT-free 3-shell conservation `shell_cons[i] = clamp(1 - H(p_bar_i)/ln(20), 0, 1)` (`INV-V30-CONS-LIVE-PARITY`).

    Weights the 3 shells by `w_sh = expm1(6.0 * clamp(nf[:, 63:66], 0.0, 2.0)) * shell_present`,
    with equal-present fallback when `sum(w_sh) <= 1e-6`, and explicit `0.0` when `!has_msa_col`
    or all 3 shell profiles are empty (`sum(p_bar_i) <= 1e-6`).
    """
    nf32 = np.asarray(node_feat, dtype=np.float32)
    seq_len = int(nf32.shape[0])
    if seq_len == 0:
        return np.zeros((0,), dtype=np.float32)
    shells = np.maximum(
        nf32[:, : NUM_PHYLO_SHELLS * NUM_AA_CHANNELS].reshape(seq_len, NUM_PHYLO_SHELLS, NUM_AA_CHANNELS),
        np.float32(0.0),
    )
    has_col = nf32[:, 71] > 0.5
    sh_pres = (nf32[:, 60:63] > 0.5) & has_col[:, None]
    sh_pres_f = sh_pres.astype(np.float32)
    raw_log = np.clip(
        np.nan_to_num(nf32[:, 63:66], nan=0.0, posinf=2.0, neginf=0.0),
        np.float32(0.0),
        np.float32(2.0),
    )
    w_sh = np.expm1(np.float32(6.0) * raw_log).astype(np.float32) * sh_pres_f
    w_sum = w_sh.sum(axis=-1, keepdims=True)
    pres_cnt = sh_pres_f.sum(axis=-1, keepdims=True)
    use_neff = w_sum > np.float32(1.0e-6)
    eff_w = np.where(
        use_neff,
        w_sh / np.maximum(w_sum, np.float32(1.0e-6)),
        np.where(pres_cnt > np.float32(0.0), sh_pres_f / np.maximum(pres_cnt, np.float32(1.0)), np.float32(0.0)),
    )
    p_bar = np.maximum((shells * eff_w[:, :, None]).sum(axis=1), np.float32(0.0))
    p_sum = p_bar.sum(axis=-1)
    valid = has_col & (p_sum > np.float32(1.0e-6))
    p_norm = np.where(valid[:, None], p_bar / np.maximum(p_sum[:, None], np.float32(1.0e-6)), np.float32(0.0))
    ent = -np.where(
        p_norm > np.float32(0.0),
        p_norm * np.log(np.maximum(p_norm, np.float32(1.0e-30))),
        np.float32(0.0),
    ).sum(axis=-1)
    inv_ln20 = np.float32(1.0 / math.log(float(NUM_AA_CHANNELS)))
    cons = np.clip(np.float32(1.0) - ent * inv_ln20, np.float32(0.0), np.float32(1.0))
    return np.where(valid, cons, np.float32(0.0)).astype(np.float32)


def compute_shell_conservation_from_sample_numpy(
    sample: PvvshdSampleView,
    *,
    tier: MsaDepthTier = MsaDepthTier.FULL,
) -> np.ndarray:
    """Computes exact `shell_cons[i]` directly from `PvvshdSampleView` 3-shell profiles (`INV-V30-CONS-LIVE-PARITY`)."""
    rec = sample.record
    seq_len = int(rec["seq_len"])
    aux_flags = int(rec["aux_flags"])
    has_msa = (sample.deep_aa_target_f16 is not None) and ((aux_flags & int(AuxPresenceFlags.HAS_MSA)) != 0)
    if (not has_msa) or seq_len == 0:
        return np.zeros((seq_len,), dtype=np.float32)
    dt_idx = int(rec["tier_dedup_map"][int(tier)])
    if dt_idx == NO_TIER_SLOT or not (0 <= dt_idx < NUM_DEPTH_TIERS):
        return np.zeros((seq_len,), dtype=np.float32)

    has_col = (sample.aux_site_flags_u16 & int(ResidueAuxBits.HAS_MSA_COL)) != 0
    shell_log1p_all = np.nan_to_num(
        np.asarray(rec["shell_log1p_neff_f16"], dtype=np.float32),
        nan=0.0,
        posinf=12.0,
        neginf=0.0,
    )
    shells = np.zeros((seq_len, NUM_PHYLO_SHELLS, NUM_AA_CHANNELS), dtype=np.float32)
    sh_pres = np.zeros((seq_len, NUM_PHYLO_SHELLS), dtype=np.bool_)
    w_sh = np.zeros((seq_len, NUM_PHYLO_SHELLS), dtype=np.float32)
    for sh in range(NUM_PHYLO_SHELLS):
        prof = sample.shell_profile_u8(tier, sh)
        if prof is not None:
            pres = (prof.sum(axis=1) > 0) & has_col
            shells[:, sh, :] = prof.astype(np.float32) * (1.0 / 255.0) * pres[:, None].astype(np.float32)
            sh_pres[:, sh] = pres
            raw_log = float(np.clip(shell_log1p_all[dt_idx * NUM_PHYLO_SHELLS + sh], 0.0, 12.0))
            w_sh[:, sh] = np.float32(math.expm1(raw_log)) * pres.astype(np.float32)

    sh_pres_f = sh_pres.astype(np.float32)
    w_sum = w_sh.sum(axis=-1, keepdims=True)
    pres_cnt = sh_pres_f.sum(axis=-1, keepdims=True)
    use_neff = w_sum > np.float32(1.0e-6)
    eff_w = np.where(
        use_neff,
        w_sh / np.maximum(w_sum, np.float32(1.0e-6)),
        np.where(pres_cnt > np.float32(0.0), sh_pres_f / np.maximum(pres_cnt, np.float32(1.0)), np.float32(0.0)),
    )
    p_bar = np.maximum((shells * eff_w[:, :, None]).sum(axis=1), np.float32(0.0))
    p_sum = p_bar.sum(axis=-1)
    valid = has_col & (p_sum > np.float32(1.0e-6))
    p_norm = np.where(valid[:, None], p_bar / np.maximum(p_sum[:, None], np.float32(1.0e-6)), np.float32(0.0))
    ent = -np.where(
        p_norm > np.float32(0.0),
        p_norm * np.log(np.maximum(p_norm, np.float32(1.0e-30))),
        np.float32(0.0),
    ).sum(axis=-1)
    inv_ln20 = np.float32(1.0 / math.log(float(NUM_AA_CHANNELS)))
    cons = np.clip(np.float32(1.0) - ent * inv_ln20, np.float32(0.0), np.float32(1.0))
    return np.where(valid, cons, np.float32(0.0)).astype(np.float32)


def compute_v2_neff_gate(
    n_eff_full: float,
    has_msa: bool,
    *,
    neff_ramp_k: float = V2_DEFAULT_NEFF_RAMP_K,
) -> float:
    """Parameter-free depth gate `g_p = neff / (neff + k)` with exact `g(0) == 0.0`."""
    if (not has_msa) or (not math.isfinite(float(n_eff_full))) or float(n_eff_full) <= 0.0:
        return 0.0
    neff = float(n_eff_full)
    return float(neff / (neff + float(neff_ramp_k)))


def compute_v2_per_residue_fusion_weights(
    coord_mask: np.ndarray,
    coord_qual_f16: np.ndarray | None,
    modality: int,
    gap_frac: np.ndarray | None,
    n_eff_full: float,
    has_msa: bool,
    *,
    fusion_weight: float = V2_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = V2_DEFAULT_NEFF_RAMP_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes zero-parameter per-residue convex weights `(alpha_3d [L], beta_evo [L])` in `fp32`.

    - Local 3D confidence `c_3d[i]`:
      - `0.0` whenever `coord_mask[i] == 0`.
      - `clip(pLDDT[i] / 100.0, 0.0, 1.0)` when `modality == StructureModality.ALPHAFOLD`.
      - `1.0` for experimental structures (`coord_qual_f16` stores z-scored B-factors, NEVER pLDDT).
    - Local MSA depth `g_evo[i]`:
      - `0.0` whenever `!has_msa`, `n_eff_full <= 0`, or non-finite.
      - `neff_i / (neff_i + k)` where `neff_i = n_eff_full * (1.0 - clip(gap_frac[i], 0.0, 1.0))`.
    - Convex normalization:
      - `alpha_3d[i] = c_3d[i] / (c_3d[i] + w * g_evo[i])`
      - `beta_evo[i] = (w * g_evo[i]) / (c_3d[i] + w * g_evo[i])`
      - Guarantees `alpha_3d + beta_evo == 1.0` wherever any modality is active, exact orphan
        fallback `(1.0, 0.0)` when `!has_msa` or `n_eff_full <= 0`, and exact missing-3D fallback
        `(0.0, 1.0)` when `coord_mask[i] == 0` and `g_evo[i] > 0`.
    """
    cm = (np.asarray(coord_mask, dtype=np.float32) > 0.5).astype(np.float32)
    seq_len = int(cm.shape[0])
    if int(modality) == int(StructureModality.ALPHAFOLD) and coord_qual_f16 is not None:
        q = np.nan_to_num(
            np.asarray(coord_qual_f16, dtype=np.float32),
            nan=0.0,
            posinf=100.0,
            neginf=0.0,
        )
        c_3d = cm * np.clip(q / 100.0, 0.0, 1.0)
    else:
        c_3d = cm

    w = float(fusion_weight)
    k = float(neff_ramp_k)
    if (not has_msa) or (not math.isfinite(float(n_eff_full))) or float(n_eff_full) <= 0.0 or w <= 0.0:
        return np.ones(seq_len, dtype=np.float32), np.zeros(seq_len, dtype=np.float32)

    if gap_frac is not None:
        gf = np.clip(np.nan_to_num(np.asarray(gap_frac, dtype=np.float32), nan=1.0), 0.0, 1.0)
    else:
        gf = np.zeros(seq_len, dtype=np.float32)
    neff_i = float(n_eff_full) * (1.0 - gf)
    w_evo = w * (neff_i / (neff_i + k))
    denom = c_3d + w_evo
    has_any = denom > 0.0
    safe_denom = np.where(has_any, denom, 1.0)
    alpha_3d = np.where(has_any, c_3d / safe_denom, 1.0).astype(np.float32)
    beta_evo = np.where(has_any, w_evo / safe_denom, 0.0).astype(np.float32)
    return alpha_3d, beta_evo


def compute_v2_c3d_gated_additive_fusion_weights(
    coord_mask: np.ndarray,
    coord_qual_f16: np.ndarray | None,
    modality: int,
    n_eff_full: float,
    has_msa: bool,
    *,
    fusion_weight: float = V2_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = V2_DEFAULT_NEFF_RAMP_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes `PM-08` protein-normalized `c_3d`-gated additive weights `(alpha_3d [L], beta_evo [L])` in `fp32`.

    - Local 3D confidence `c_3d[i]`:
      - `0.0` whenever `coord_mask[i] == 0`.
      - `clip(pLDDT[i] / 100.0, 0.0, 1.0)` when `modality == StructureModality.ALPHAFOLD`.
      - `1.0` for experimental structures (`coord_qual_f16` stores B-factors, NEVER pLDDT).
    - Protein-level depth gate `g_p = n_eff_full / (n_eff_full + neff_ramp_k)`:
      - Exact orphan fallback `(1.0, 0.0)` when `!has_msa`, `n_eff_full <= 0`, non-finite, or `w <= 0`.
    - Normalization (`INV-V21-FUSION-UNIFORMITY`):
      - `denom = 1.0 + w * g_p`
      - `alpha_3d[i] = c_3d[i] / denom`
      - `beta_evo[i] = (w * g_p) / denom` (strictly uniform across all residues; `alpha_3d[i] + beta_evo[i] <= 1.0`).
    """
    cm = (np.asarray(coord_mask, dtype=np.float32) > 0.5).astype(np.float32)
    seq_len = int(cm.shape[0])
    if int(modality) == int(StructureModality.ALPHAFOLD) and coord_qual_f16 is not None:
        q = np.nan_to_num(
            np.asarray(coord_qual_f16, dtype=np.float32),
            nan=0.0,
            posinf=100.0,
            neginf=0.0,
        )
        c_3d = cm * np.clip(q / 100.0, 0.0, 1.0)
    else:
        c_3d = cm

    w = float(fusion_weight)
    g_p = compute_v2_neff_gate(n_eff_full, has_msa, neff_ramp_k=neff_ramp_k)
    if g_p == 0.0 or (not math.isfinite(w)) or w <= 0.0:
        return np.ones(seq_len, dtype=np.float32), np.zeros(seq_len, dtype=np.float32)

    w_eff = w * g_p
    denom = np.float32(1.0 + w_eff)
    alpha_3d = (c_3d / denom).astype(np.float32)
    beta_evo = np.full(seq_len, np.float32(w_eff / float(denom)), dtype=np.float32)
    return alpha_3d, beta_evo


def compute_v2_c3d_gated_additive_cons_fusion_weights(
    coord_mask: np.ndarray,
    coord_qual_f16: np.ndarray | None,
    modality: int,
    shell_cons: np.ndarray | None,
    n_eff_full: float,
    has_msa: bool,
    *,
    fusion_weight: float = V2_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = V2_DEFAULT_NEFF_RAMP_K,
    fusion_cons_lambda: float = PVVEP02_DEFAULT_FUSION_CONS_LAMBDA,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes conservation-gated additive fusion weights `(alpha_3d [L], beta_evo [L])` (`fusion_mode = 3`).

    - `alpha_3d[i] = c_3d[i] / (1 + w * g_p)`
    - `beta_evo[i] = ((w * g_p) / (1 + w * g_p)) * ((1 - cons_lambda) + cons_lambda * shell_cons[i])`
    - Exact orphan fallback `(1.0, 0.0)` when `!has_msa`, `n_eff_full <= 0`, non-finite, or `w <= 0`.
    - Reduces bit-identically to `C3dGatedAdditive` (`fusion_mode = 2`) when `fusion_cons_lambda == 0.0`.
    """
    lam = float(fusion_cons_lambda)
    if (not math.isfinite(lam)) or lam < 0.0 or lam > 1.0:
        raise ValueError(f"fusion_cons_lambda must be finite in [0.0, 1.0], got {fusion_cons_lambda!r}")
    alpha_3d, beta_base = compute_v2_c3d_gated_additive_fusion_weights(
        coord_mask=coord_mask,
        coord_qual_f16=coord_qual_f16,
        modality=modality,
        n_eff_full=n_eff_full,
        has_msa=has_msa,
        fusion_weight=fusion_weight,
        neff_ramp_k=neff_ramp_k,
    )
    if lam == 0.0:
        return alpha_3d, beta_base
    seq_len = int(alpha_3d.shape[0])
    if shell_cons is None:
        cons_clean = np.zeros((seq_len,), dtype=np.float32)
    else:
        cons_clean = np.clip(
            np.nan_to_num(np.asarray(shell_cons, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0),
            np.float32(0.0),
            np.float32(1.0),
        )
    gate_cons = (np.float32(1.0 - lam) + np.float32(lam) * cons_clean).astype(np.float32)
    beta_evo = (beta_base * gate_cons).astype(np.float32)
    return alpha_3d, beta_evo


def score_independent_v2_late_fusion(
    delta_e_3d: Any,
    sigma_3d: float | Tensor,
    delta_e_evo: Any | None,
    sigma_evo: float | Tensor | None,
    n_eff_full: float,
    has_msa: bool,
    *,
    fusion_weight: float = V2_DEFAULT_FUSION_WEIGHT,
    neff_ramp_k: float = V2_DEFAULT_NEFF_RAMP_K,
    min_scale: float = 1.0e-3,
    fusion_mode: V2FusionMode | str = V2FusionMode.GLOBAL,
    alpha_3d: np.ndarray | None = None,
    beta_evo: np.ndarray | None = None,
) -> Any:
    """Computes exact WT-free RMS-normalized Potts late fusion.

    - `V2FusionMode.GLOBAL`:
      `ΔE_dual(m) = ΔE_3d(m) / sigma_3d + w * g_p(N_eff) * (ΔE_evo(m) / sigma_evo)`.
    - `V2FusionMode.PER_RESIDUE_CONVEX`:
      `ΔE_dual[i, a] = alpha_3d[i] * (ΔE_3d[i, a] / sigma_3d) + beta_evo[i] * (ΔE_evo[i, a] / sigma_evo)`
      with `alpha_3d[i] + beta_evo[i] == 1.0` (falling back to global convex if per-residue
      weights are omitted).

    Guarantees exact orphan fallback (`g_p == 0.0` => pure `ΔE_3d / sigma_3d`, zero `delta_e_evo`
    contact) whenever `!has_msa`, `n_eff_full <= 0.0`, or `n_eff_full` is non-finite.
    """
    mode = fusion_mode if isinstance(fusion_mode, V2FusionMode) else V2FusionMode(str(fusion_mode))
    g_p = compute_v2_neff_gate(n_eff_full, has_msa, neff_ramp_k=neff_ramp_k)
    s3d = max(float(sigma_3d.item() if isinstance(sigma_3d, Tensor) else sigma_3d), float(min_scale))
    norm_3d = delta_e_3d / s3d
    if g_p == 0.0 or delta_e_evo is None or sigma_evo is None:
        return norm_3d
    sevo = max(float(sigma_evo.item() if isinstance(sigma_evo, Tensor) else sigma_evo), float(min_scale))
    norm_evo = delta_e_evo / sevo
    if mode in (
        V2FusionMode.PER_RESIDUE_CONVEX,
        V2FusionMode.C3D_GATED_ADDITIVE,
        V2FusionMode.C3D_GATED_ADDITIVE_CONS,
    ):
        if alpha_3d is not None and beta_evo is not None:
            a3 = np.asarray(alpha_3d, dtype=np.float32)[:, None]
            be = np.asarray(beta_evo, dtype=np.float32)[:, None]
            if isinstance(norm_3d, Tensor):
                a3_t = torch.as_tensor(a3, device=norm_3d.device, dtype=norm_3d.dtype)
                be_t = torch.as_tensor(be, device=norm_3d.device, dtype=norm_3d.dtype)
                return a3_t * norm_3d + be_t * norm_evo
            return a3 * norm_3d + be * norm_evo
        w_eff = float(fusion_weight) * g_p
        return (norm_3d + w_eff * norm_evo) / (1.0 + w_eff)
    return norm_3d + (float(fusion_weight) * g_p) * norm_evo


# ---------------------------------------------------------------------------
# Checkpoint Loading & Single/Paired Scoring Helpers (`eval_disjoint_dev` & `train_v2`)
# ---------------------------------------------------------------------------


def clean_v2_state_dict(raw_sd: dict[str, Tensor]) -> dict[str, Tensor]:
    """Strips any `torch.compile` `_orig_mod.` prefixes cleanly."""
    cleaned: dict[str, Tensor] = {}
    for k, v in raw_sd.items():
        nk = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        nk = nk.replace("._orig_mod.", ".")
        cleaned[nk] = v
    return cleaned


def load_v2_tower_checkpoint_for_eval(
    ckpt_path: str | Path,
    *,
    payload: dict[str, Any] | None = None,
    use_raw_weights: bool = False,
    device_str: str = "auto",
    amp_mode: str = "none",
) -> tuple[Struct3dTowerV2 | EvoTowerV2, torch.device, dict[str, Any]]:
    """Loads an independent `pvvep02_struct3d` or `pvvep02_evo` checkpoint (EMA weights by default)."""
    cp = Path(ckpt_path)
    if payload is None:
        payload = torch.load(cp, map_location="cpu", weights_only=False)

    arch = payload.get("model_arch") or (payload.get("model_config") or {}).get("model_arch")
    if arch not in V2_MODEL_ARCHES:
        raise ValueError(f"Expected model_arch in {V2_MODEL_ARCHES}, got {arch!r}")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    raw_cfg = payload["model_config"]
    if arch == STRUCT3D_V2_MODEL_ARCH:
        cfg: Struct3dTowerV2Config | EvoTowerV2Config = Struct3dTowerV2Config.from_dict(raw_cfg)
        model: Struct3dTowerV2 | EvoTowerV2 = Struct3dTowerV2(cfg)
        tower_kind = IndependentTowerKind.STRUCT_3D
    else:
        cfg = EvoTowerV2Config.from_dict(raw_cfg)
        model = EvoTowerV2(cfg)
        tower_kind = IndependentTowerKind.EVO_MSA

    if use_raw_weights or payload.get("ema_state_dict") is None:
        raw_sd = payload["model_state_dict"]
        weights_source = "raw" if use_raw_weights else str(payload.get("weights_source", "raw"))
    else:
        raw_sd = payload["ema_state_dict"]
        weights_source = "ema"

    sd = clean_v2_state_dict(raw_sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    non_aux_missing = [k for k in missing if not k.startswith("aux_") and ".aux_" not in k]
    if non_aux_missing or unexpected:
        raise ValueError(
            f"V2 tower checkpoint mismatch ({arch}): missing={non_aux_missing}, unexpected={unexpected}"
        )
    model.to(device)
    model.eval()

    model_meta: dict[str, Any] = {
        "backend": f"pytorch_{arch}",
        "model_arch": arch,
        "tower_kind": tower_kind.value,
        "path": str(cp),
        "weights_source": weights_source,
        "epoch": payload.get("epoch"),
        "global_step": payload.get("global_step"),
        "select_metric_name": payload.get("select_metric_name"),
        "best_val_metric": payload.get("best_val_metric"),
        "device": str(device),
        "amp": amp_mode,
        "model_config": cfg.to_dict(),
        "param_counts": count_v2_parameters(model),
    }
    return model, device, model_meta


@torch.no_grad()
def score_struct3d_v2_samples_with_rms(
    model: Struct3dTowerV2,
    device: torch.device,
    samples: list[Struct3dV2SampleRecord],
    *,
    amp_mode: str = "none",
    max_tokens: int = 8_192,
    fusion_mode: V2FusionMode | str = V2FusionMode.PER_RESIDUE_CONVEX,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Scores `Struct3dV2SampleRecord`s returning `({acc: (delta_e[L,20], aa_u8[L])}, {acc: sigma_3d})`."""
    mode = fusion_mode if isinstance(fusion_mode, V2FusionMode) else V2FusionMode(str(fusion_mode))
    use_conf_rms = mode in (V2FusionMode.C3D_GATED_ADDITIVE, V2FusionMode.C3D_GATED_ADDITIVE_CONS)
    ordered = sorted(samples, key=lambda s: s.query_len + s.partner_len)
    batches: list[list[Struct3dV2SampleRecord]] = []
    cur: list[Struct3dV2SampleRecord] = []
    for s in ordered:
        s_eff = s.query_len + s.partner_len
        new_max = max((x.query_len + x.partner_len for x in cur), default=0)
        new_max = max(new_max, s_eff)
        if cur and (len(cur) + 1) * new_max > max_tokens:
            batches.append(cur)
            cur = [s]
        else:
            cur.append(s)
    if cur:
        batches.append(cur)

    use_bf16 = amp_mode == "bf16" and device.type == "cuda"
    score_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sigma_map: dict[str, float] = {}
    was_training = model.training
    model.eval()
    k_q = int(model.cfg.k_neighbors)
    try:
        for b_samples in batches:
            batch_cpu = collate_struct3d_v2_batch(b_samples)
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch_cpu.items()
            }
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(batch, return_aux=False)
            nbr_q, q_edge_mask, _ = quarantine_struct3d_query_edges(
                nbr_idx=batch["nbr_idx"],
                edge_mask=batch["edge_mask"],
                rev_edge_slot=batch["rev_edge_slot"],
                same_chain=batch["same_chain"],
                query_lengths=batch["query_lengths"],
                k_query=k_q,
            )
            de_batch = score_single_mutant_delta_e(
                outputs.h_i, outputs.J_ij, nbr_q, q_edge_mask, batch["aa_u8"]
            ).cpu().numpy()
            site_w = (
                extract_struct3d_c3d_weights_torch(batch["base_node_feat"], int(outputs.h_i.shape[1]))
                if use_conf_rms
                else None
            )
            sigmas = compute_tower_rms_scale(
                outputs.h_i,
                outputs.J_ij,
                nbr_q,
                q_edge_mask,
                batch["aa_u8"],
                batch["res_mask"],
                site_weights=site_w,
            ).cpu().tolist()
            for bi, s in enumerate(b_samples):
                score_map[s.accession] = (de_batch[bi, : s.query_len].copy(), s.aa_u8.copy())
                sigma_map[s.accession] = float(sigmas[bi])
    finally:
        if was_training:
            model.train()
    return score_map, sigma_map


@torch.no_grad()
def score_evo_v2_samples_with_rms(
    model: EvoTowerV2,
    device: torch.device,
    samples: list[EvoV2SampleRecord],
    *,
    amp_mode: str = "none",
    max_tokens: int = 8_192,
    fusion_mode: V2FusionMode | str = V2FusionMode.PER_RESIDUE_CONVEX,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Scores `EvoV2SampleRecord`s returning `({acc: (delta_e[L,20], aa_u8[L])}, {acc: sigma_evo})`."""
    mode = fusion_mode if isinstance(fusion_mode, V2FusionMode) else V2FusionMode(str(fusion_mode))
    use_conf_rms = mode in (V2FusionMode.C3D_GATED_ADDITIVE, V2FusionMode.C3D_GATED_ADDITIVE_CONS)
    ordered = sorted(samples, key=lambda s: s.seq_len)
    batches: list[list[EvoV2SampleRecord]] = []
    cur: list[EvoV2SampleRecord] = []
    for s in ordered:
        new_max = max((x.seq_len for x in cur), default=0)
        new_max = max(new_max, s.seq_len)
        if cur and (len(cur) + 1) * new_max > max_tokens:
            batches.append(cur)
            cur = [s]
        else:
            cur.append(s)
    if cur:
        batches.append(cur)

    use_bf16 = amp_mode == "bf16" and device.type == "cuda"
    score_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sigma_map: dict[str, float] = {}
    was_training = model.training
    model.eval()
    try:
        for b_samples in batches:
            batch_cpu = collate_evo_v2_batch(b_samples)
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch_cpu.items()
            }
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(batch, return_aux=False)
            de_batch = score_single_mutant_delta_e(
                outputs.h_i, outputs.J_ij, batch["nbr_idx"], batch["edge_mask"], batch["aa_u8"]
            ).cpu().numpy()
            site_w = (batch["node_feat"][..., 71] > 0.5).to(torch.float32) if use_conf_rms else None
            sigmas = compute_tower_rms_scale(
                outputs.h_i,
                outputs.J_ij,
                batch["nbr_idx"],
                batch["edge_mask"],
                batch["aa_u8"],
                batch["res_mask"],
                site_weights=site_w,
            ).cpu().tolist()
            for bi, s in enumerate(b_samples):
                score_map[s.accession] = (de_batch[bi, : s.seq_len].copy(), s.aa_u8.copy())
                sigma_map[s.accession] = float(sigmas[bi])
    finally:
        if was_training:
            model.train()
    return score_map, sigma_map
