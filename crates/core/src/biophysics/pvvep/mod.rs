//! Zero-Copy Pure-Rust BLIS AVX2 `PVVEP08` Zero-OOF Dual-Tower Multimodal Potts Variant Effect
//! Predictor (`pvault_core::biophysics::pvvep`, `RM-178` / `RM-191`).
//!
//! Enforces `#![forbid(unsafe_code)]`, zero startup weight repacking over 64-byte-aligned BLIS
//! `[N/16, K, 16]` + `[N%16, K]` tensors, fail-closed two-stage proof-token validation
//! (`validate_pvvep08_bytes` -> $O(1)$ `Pvvep08WeightsView::from_validated_bytes`, rejecting
//! retired `PVVEP01`..=`PVVEP07` formats with [`PvvepError::RetiredFormat`]), L2-tiled
//! `Struct3dTowerV4` + `EvoTowerV6` forward passes, 0-parameter analytical `v8.2` Additive
//! Bayesian `PoE-F1` fusion, `UnifiedMdi` indel scoring, and Potts-guided construct optimization.

#![forbid(unsafe_code)]

pub mod features;
pub mod format_v2;
pub mod indel_scoring;
pub mod kernel_v2;
pub mod landscape_wire;
mod multiedit_gotoh;
pub mod optimize;
pub mod pvvep08_format;
pub mod pvvep08_fusion;
pub mod pvvep08_kernel;
pub mod struct_physics;
pub mod types;

#[cfg(test)]
mod pvvep08_tests;
#[cfg(test)]
mod tests_v2;

pub use crate::epistasis::Pvvep08IndelPhysMode;
pub use features::{DualGraphConfig, DualGraphTensors, build_dual_graph, dauparas_virtual_cb_xyz};
pub use format_v2::{
    AlignedPvvepBuf, Pvvep07BoltzSkipView, Pvvep07CladeSkipView, Pvvep07GaussDcaSkipConfig,
    Pvvep07GaussDcaSkipView, Pvvep07HeteroCtmcSkipView, Pvvep07HopfieldHeadView,
    Pvvep07LowRankCouplingView, Pvvep07Struct3dConfig, Pvvep07Struct3dMemberView,
    PvvepLayerNormView, PvvepLayerView, PvvepLinearView,
};
pub use indel_scoring::{
    AuditIndelPolicy, IndelSpan, IndelTransitionSimplex, RegisterShiftWindow,
    score_pvvep08_indel_edit_nats, score_pvvep08_indel_edit_span_unified_mdi_nats,
    score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d,
    score_pvvep08_indel_edit_span_unified_mdi_nats_with_audit_policy,
    score_pvvep08_sequence_edit_unified_mdi_nats_with_3d,
    score_pvvep08_sequence_edit_unified_mdi_nats_with_audit_policy,
};
pub use kernel_v2::{
    HopfieldGlobalMode, MatchedGaussDcaPair, Pvvep07Scratch, Pvvep07TowerOutput,
    apply_boltz_wt_gamma0_site, compute_evo_v4_cross_shell_jsd_dh_site,
    compute_gauss_dca_j_edge_stats, compute_pvvep07_tower_cond_logits,
    dequantize_gauss_dca_j_pair_double_centered, log_sigmoid_f64,
};
pub use landscape_wire::{
    FunctionalLockBits, PVVL_FLAG_COUPLINGS_TRUNCATED, PVVL_FLAG_HAS_COUPLINGS, PVVL_FLAG_HAS_EVO,
    PVVL_FLAG_HAS_GNM, PVVL_FLAG_HAS_HOPFIELD, PVVL_FLAG_HAS_INDEL_PARAMS, PVVL_FLAG_HAS_STRUCT3D,
    PVVL_FLAG_HOPFIELD_OMITTED, PVVL_KNOWN_FLAGS_MASK, PVVL01_GNM_CHANNELS, PVVL01_HEADER_BYTES,
    PVVL01_INDEL_SLAB_FLOATS_PER_SITE, PVVL01_MAGIC, PVVL01_MAX_HOPFIELD_RANK, PVVL01_VERSION,
    PvvlDecomposedScore, PvvlEncodeOptions, PvvlEncodeSpec, PvvlError, PvvlHeaderFlags,
    PvvlLandscapeView, PvvlRegime, RawPvvlCouplingEdge, RawPvvlHeader,
    compute_pvvl01_header_crc32c, encode_pvvl01,
};
pub use optimize::{
    CANONICAL_AA_MASK, MutationBudget, OptimizeConfig, OptimizeStrategy, OptimizedConstruct,
    PvvepOptimizeError, SiteConstraint, SiteMutation, optimize_constructs, pairwise_hamming,
};
pub use pvvep08_format::{
    Pvvep08Config, Pvvep08EvoConfig, Pvvep08EvoMemberView, Pvvep08FusionConfig,
    Pvvep08Struct3dMemberView, Pvvep08WeightsProof, Pvvep08WeightsView, RawPvvep08Header,
    SyntheticPvvep08Spec, build_synthetic_pvvep08_buf, compute_pvvep08_evo_member_stride_u64,
    compute_pvvep08_header_crc32c, compute_pvvep08_s3d_member_stride_u64, validate_pvvep08_bytes,
};
pub use pvvep08_fusion::{
    PVVEP08_DIV_SHELL_WEIGHTS, PVVEP08_V81_NEFF_RAMP_K, Pvvep07DecomposedVariantScore,
    Pvvep08FusedOutput, compute_pvvep08_n_eff_div, compute_pvvep08_tower_cond_w_f64,
    compute_v5_shell_conservation, eval_sqrtw_mm_epistasis_raw_nats_f64, fuse_pvvep08_towers,
    sanitize_potts_temp,
};
pub use pvvep08_kernel::{infer_pvvep08, run_pvvep08_evo_forward, run_pvvep08_struct3d_forward};
pub use struct_physics::{
    GNM_MAX_COMPONENT_SIZE, GNM_MIN_COMPONENT_SIZE, GnmSpectrumSummary, HELIX_BASIS_KCAL,
    KcalPerMol, MJ_1BODY_R_MINUS_MU, MJ_2BODY_J_DC, NUM_GNM_DYNAMICS_CHANNELS,
    POS_PHI_GLY_BASIS_KCAL, RT_300K_KCAL_PER_MOL, RtUnits, S3D_V4_INIT_LAMBDA_BB_INV_RT,
    S3D_V4_INIT_LAMBDA_MJ_H, S3D_V4_INIT_LAMBDA_MJ_J, S3D_V4_POS_PHI_GLY_KCAL, S3D_V4_SIN_15_DEG,
    SHEET_BASIS_KCAL, compute_bounded_gnm_dynamics, compute_pure_physics_ddg_f16,
};
pub use types::{
    BLOSUM62_PCA4_U, CofactorPocketBits, IndelRegisterPolicy, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS,
    NUM_PHYLO_SHELLS, NUM_PHYLO_SHELLS_V4, NUM_TIER_SCALAR_CHANNELS, NUM_TKF91_INDEL_CHANNELS,
    PVVEP_ALIGN, PVVEP_DEFAULT_LN_EPS, PVVEP_ENSEMBLE_MEAN_POTTS, PVVEP_MAX_DIM,
    PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS, PVVEP_MAX_MAX_REL_POS, PVVEP_MAX_NUM_RBF,
    PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN, PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_BOLTZ_WT_GAMMA0, PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE, PVVEP07_DEFAULT_CTMC_K,
    PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN, PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_HOPFIELD_RANK, PVVEP07_DEFAULT_INDEL_REG_BETA,
    PVVEP07_DEFAULT_INDEL_REG_HALF_WIN, PVVEP07_DEFAULT_J_LOW_RANK, PVVEP07_DEFAULT_JS_SHRINK_K,
    PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM, PVVEP07_DEFAULT_PSSM_SKIP_EPS,
    PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN, PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE, PVVEP07_DEFAULT_RMS_EPS,
    PVVEP07_DEFAULT_RMS_MIN_SCALE, PVVEP07_ENSEMBLE_MEAN_POTTS, PVVEP07_EVO_BOLTZ_CLAMP_ABS,
    PVVEP07_EVO_CTMC_NUM_GAMMA_RATES, PVVEP07_EVO_DEFAULT_K_NEIGHBORS,
    PVVEP07_EVO_DEFAULT_NUM_LAYERS, PVVEP07_EVO_EDGE_SCALAR_DIM,
    PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM, PVVEP07_EVO_NODE_IN_DIM, PVVEP07_EVO_SKIP_GATE_IN_DIM,
    PVVEP07_EVO_TKF91_CLAMP_ABS, PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP, PVVEP07_FLAG_HAS_EVO,
    PVVEP07_FLAG_HAS_STRUCT3D, PVVEP07_INDEL_SS_CA_BRIDGE_VALID_BIT, PVVEP07_INDEL_SS_CLASS_MAX,
    PVVEP07_KNOWN_FLAGS_MASK, PVVEP07_MAX_FILE_BYTES, PVVEP07_MAX_HOPFIELD_RANK,
    PVVEP07_MAX_INDEL_REG_HALF_WIN, PVVEP07_MAX_MEMBERS, PVVEP07_MAX_PARTNER_K_NEIGHBORS,
    PVVEP07_MAX_PARTNER_RESIDUES, PVVEP07_MAX_SKIP_HIDDEN, PVVEP07_NUM_CLOSURE_3D_CHANNELS,
    PVVEP07_NUM_COFACTOR_GEOM_CHANNELS, PVVEP07_NUM_INDEL_HMM_CHANNELS,
    PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS, PVVEP07_STRUCT3D_BASE_NODE_DIM,
    PVVEP07_STRUCT3D_EDGE_SCALAR_DIM, PVVEP07_STRUCT3D_NODE_IN_DIM,
    PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS, PVVEP07_WEIGHT_DTYPE_FP32_BLIS, PVVEP08_ALIGN,
    PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM, PVVEP08_EVO_BLOSUM_PCA4_RANK, PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    PVVEP08_EVO_NODE_IN_DIM, PVVEP08_HEADER_BYTES, PVVEP08_HEADER_RESERVED_BYTES, PVVEP08_MAGIC,
    PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN, PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS, PVVEP08_VERSION,
    Pvvep07EvoMsaInput, Pvvep07GaussDcaCsr, Pvvep07HeaderFlags, Pvvep07PartnerInput,
    Pvvep07ProteinInput, Pvvep07Struct3dExtra, Pvvep08FusionMode, Pvvep08Struct3dPhysSkipWeights,
    PvvepApcMiCsr, PvvepEnsembleMode, PvvepError, PvvepModalityRegime, PvvepStruct3dInput,
    PvvepStructureModality, RETIRED_PVVEP_MAGICS, STATE3DI_UNMODELED_CODE, UNKNOWN_OR_GAP_AA_U8,
    VEP_DEFAULT_K_NEIGHBORS, VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF, VEP_DUAL_3D_NEIGHBORS,
    VEP_DUAL_APCMI_NEIGHBORS, VEP_MSA_APCMI_NEIGHBORS, VEP_MSA_LOCAL_NEIGHBORS, VEP_NUM_PAIR_ATOMS,
    VEP_RBF_D_MAX, VEP_RBF_D_MIN, VEP_SE3_EDGE_DIM, VEP_TORSION_DIM,
    compute_pvvep07_evo_edge_in_dim, compute_pvvep07_struct3d_edge_in_dim,
    compute_pvvep08_evo_edge_in_dim, f16_bits_is_finite, f16_bits_to_f32, f32_to_f16_bits,
    is_retired_pvvep_magic, pack_dssp_3di_u8, quantize_simplex_20_u8, unpack_dssp_3di_u8,
};
