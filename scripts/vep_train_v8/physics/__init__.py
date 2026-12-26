# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` `PVVEP08` analytical physics: 2-pass `v8.2` Additive Bayesian `PoE-F1` fusion,
6-site `sqrt(w_i w_j)` Hamiltonian, `UnifiedMdi` indel scoring, and `C0`/`C1`/`C2-fix-ins-bbvol-anmclos` 3D indel physics.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

from typing import Final

from .fusion import (
    EvoInferOutput,
    FusedTowerOutput,
    Struct3dInferOutput,
    compute_n_eff_div_numpy,
    compute_tower_cond_and_single_de_numpy,
    compute_tower_cond_w_numpy,
    eval_sqrtw_cross_dd_raw_nats_numpy,
    eval_sqrtw_md_coupling_raw_nats_numpy,
    eval_sqrtw_mm_epistasis_raw_nats_numpy,
    eval_sqrtw_subs_and_mm_raw_nats_numpy,
    fuse_pvvep08_towers_numpy,
    sanitize_potts_temp,
)
from .indel_hmm import (
    Indel3dSiteTrack,
    build_indel_3d_site_track_numpy,
    compute_afdb_packing_c3d_numpy,
    compute_nonlocal_ca10_counts_numpy,
    diff_wt_to_edit_span,
    durbin_forward_log_sum_exp_numpy,
    indel_transition_simplex_numpy,
    score_fused_indel_edit_unified_mdi_nats_numpy,
    score_pure_3d_indel_phys_nats_numpy,
    score_tower_deletion_span_sqrtw_nats_numpy,
    score_tower_insertion_span_unified_mdi_nats_numpy,
)
from .multiedit_gotoh import (
    GotohEditDecomposition,
    decompose_sequence_edits_gotoh_numpy,
    score_fused_sequence_edit_unified_mdi_nats_numpy,
)

__all__: Final[tuple[str, ...]] = (
    "EvoInferOutput",
    "FusedTowerOutput",
    "GotohEditDecomposition",
    "Indel3dSiteTrack",
    "Struct3dInferOutput",
    "build_indel_3d_site_track_numpy",
    "compute_afdb_packing_c3d_numpy",
    "compute_n_eff_div_numpy",
    "compute_nonlocal_ca10_counts_numpy",
    "compute_tower_cond_and_single_de_numpy",
    "compute_tower_cond_w_numpy",
    "decompose_sequence_edits_gotoh_numpy",
    "diff_wt_to_edit_span",
    "durbin_forward_log_sum_exp_numpy",
    "eval_sqrtw_cross_dd_raw_nats_numpy",
    "eval_sqrtw_md_coupling_raw_nats_numpy",
    "eval_sqrtw_mm_epistasis_raw_nats_numpy",
    "eval_sqrtw_subs_and_mm_raw_nats_numpy",
    "fuse_pvvep08_towers_numpy",
    "indel_transition_simplex_numpy",
    "sanitize_potts_temp",
    "score_fused_indel_edit_unified_mdi_nats_numpy",
    "score_fused_sequence_edit_unified_mdi_nats_numpy",
    "score_pure_3d_indel_phys_nats_numpy",
    "score_tower_deletion_span_sqrtw_nats_numpy",
    "score_tower_insertion_span_unified_mdi_nats_numpy",
)
