//! Zero-Copy Pure-Rust BLIS AVX2 `PVVEP01` Multimodal Potts Variant Effect Predictor
//! (`pvault_core::biophysics::pvvep`, `RM-178` Phase 3).
//!
//! Enforces `#![forbid(unsafe_code)]`, zero startup weight repacking over 64-byte-aligned BLIS
//! `[N/16, K, 16]` + `[N%16, K]` tensors, two-stage proof-token validation (`validate_pvvep_bytes`
//! -> $O(1)$ `PvvepWeightsView::from_validated_bytes`), L2-tiled `EdgeGatedMpnnLayer` forward
//! pass supporting any BLIS-aligned architecture (`d = 128`, `d = 160`, any `d % 16 == 0`) and
//! `K = 1..=5` ensemble members (`MEAN_POTTS_PARAMETERS`), reciprocal-pair tiled `J_ij`
//! double-centered symmetrization, and exact $O(L \cdot K)$ single-mutant, arbitrary multi-mutant,
//! and native indel scorers.

#![forbid(unsafe_code)]

pub mod features;
pub mod format;
pub mod format_v2;
pub mod fusion;
pub mod indel_scoring;
pub mod kernel;
pub mod kernel_v2;
pub mod optimize;
pub mod struct_physics;
pub mod types;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_v2;

pub use features::{
    DualGraphConfig, DualGraphTensors, build_base_node_features_into, build_dual_graph,
    compute_backbone_torsions_and_frames, compute_edge_feature_tile, dauparas_virtual_cb_xyz,
};
pub use format::{
    AlignedPvvepBuf, PvvepConfig, PvvepLayerNormView, PvvepLayerView, PvvepLinearView,
    PvvepMemberView, PvvepWeightsProof, PvvepWeightsView, RawPvvepHeader,
    build_synthetic_pvvep_buf, compute_header_crc32c, compute_member_stride_u64,
    validate_pvvep_bytes,
};
pub use format_v2::{
    Pvvep05BoltzSkipView, Pvvep05CladeSkipView, Pvvep05Config, Pvvep05EvoConfig,
    Pvvep05EvoMemberView, Pvvep05FusionConfig, Pvvep05GaussDcaSkipConfig, Pvvep05GaussDcaSkipView,
    Pvvep05HeteroCtmcSkipView, Pvvep05HopfieldHeadView, Pvvep05LowRankCouplingView,
    Pvvep05Struct3dConfig, Pvvep05Struct3dMemberView, Pvvep05WeightsProof, Pvvep05WeightsView,
    PvvepAnyWeightsProof, PvvepAnyWeightsView, RawPvvep05Header, SyntheticPvvep05Spec,
    build_synthetic_pvvep05_buf, compute_pvvep05_evo_member_stride_u64,
    compute_pvvep05_header_crc32c, compute_pvvep05_struct3d_member_stride_u64,
    validate_pvvep_any_bytes, validate_pvvep05_bytes,
};
pub use fusion::{
    Pvvep05DecomposedVariantScore, Pvvep05FusedOutput, compute_pvvep05_tower_rms_scale,
    compute_row_centered_weighted_rms_scale, compute_row_centered_weighted_rms_scale_with_var,
    compute_v5_c3d_gated_additive_cons_weights, compute_v5_neff_gate,
    compute_v5_shell_conservation, fuse_pvvep05_towers, score_pvvep05_multi_mutant,
    score_pvvep05_single_mutant, score_pvvep05_tower_multi_mutant_unscaled,
    score_pvvep05_tower_single_delta_e,
};
pub use indel_scoring::{
    IndelSpan, IndelTransitionSimplex, RegisterShiftWindow, score_pvvep05_indel_edit,
    score_pvvep05_indel_edit_span, score_pvvep05_indel_edit_span_unified_mdi,
    score_pvvep05_indel_edit_span_with_mode, score_pvvep05_indel_edit_with_mode,
};
pub use kernel::{
    PvvepPottsOutput, PvvepScratch, infer_pvvep, infer_pvvep_from_precomputed_graph,
    log_sigmoid_f64, resolve_pvvep_regime, score_indel_edit, score_multi_mutant_delta_e,
    score_single_mutant_delta_e,
};
pub use kernel_v2::{
    HopfieldGlobalMode, MatchedGaussDcaPair, PrecomputedEvoV4Input, PrecomputedStruct3dInput,
    Pvvep05Scratch, Pvvep05TowerOutput, apply_boltz_wt_gamma0_site,
    compute_evo_v4_cross_shell_jsd_dh_site, compute_pvvep05_tower_cond_logits,
    dequantize_gauss_dca_j_pair_double_centered, infer_pvvep05, run_pvvep05_evo_forward,
    run_pvvep05_evo_from_precomputed, run_pvvep05_struct3d_forward,
    run_pvvep05_struct3d_from_precomputed,
};
pub use optimize::{
    CANONICAL_AA_MASK, MutationBudget, OptimizeConfig, OptimizeStrategy, OptimizedConstruct,
    PvvepOptimizeError, SiteConstraint, SiteMutation, optimize_constructs, pairwise_hamming,
};
pub use struct_physics::{
    GNM_MAX_COMPONENT_SIZE, GNM_MIN_COMPONENT_SIZE, GnmSpectrumSummary, KcalPerMol,
    NUM_GNM_DYNAMICS_CHANNELS, RT_300K_KCAL_PER_MOL, RtUnits, compute_bounded_gnm_dynamics,
    compute_pure_physics_ddg_f16,
};
pub use types::{
    CofactorPocketBits, IndelRegisterPolicy, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS,
    NUM_PHYLO_SHELLS_V4, NUM_TIER_SCALAR_CHANNELS, NUM_TKF91_INDEL_CHANNELS, PVVEP_ALIGN,
    PVVEP_DEFAULT_LN_EPS, PVVEP_ENSEMBLE_MEAN_POTTS, PVVEP_HEADER_BYTES, PVVEP_MAGIC,
    PVVEP_MAX_DIM, PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS, PVVEP_MAX_MAX_REL_POS,
    PVVEP_MAX_MEMBERS, PVVEP_MAX_NUM_RBF, PVVEP_VERSION, PVVEP05_ALIGN,
    PVVEP05_DEFAULT_BOLTZ_SKIP_HIDDEN, PVVEP05_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP05_DEFAULT_BOLTZ_WT_GAMMA0, PVVEP05_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP05_DEFAULT_CLADE_SKIP_MAX_SCALE, PVVEP05_DEFAULT_CTMC_K,
    PVVEP05_DEFAULT_FUSION_AFDB_PACK_K, PVVEP05_DEFAULT_FUSION_CONS_LAMBDA,
    PVVEP05_DEFAULT_FUSION_GEMME_ALPHA_MAX, PVVEP05_DEFAULT_FUSION_GEMME_GAP_POWER,
    PVVEP05_DEFAULT_FUSION_GEMME_NEFF_MID, PVVEP05_DEFAULT_FUSION_MSA_IC_FLOOR,
    PVVEP05_DEFAULT_FUSION_PHYS_DDG_ALPHA, PVVEP05_DEFAULT_FUSION_WEIGHT,
    PVVEP05_DEFAULT_GAUSS_DCA_SKIP_HIDDEN, PVVEP05_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP05_DEFAULT_HOPFIELD_RANK, PVVEP05_DEFAULT_INDEL_MODE_HYBRID_S2,
    PVVEP05_DEFAULT_INDEL_MODE_PURE_POTTS, PVVEP05_DEFAULT_INDEL_MODE_UNIFIED_MDI,
    PVVEP05_DEFAULT_INDEL_REG_BETA, PVVEP05_DEFAULT_INDEL_REG_HALF_WIN, PVVEP05_DEFAULT_J_LOW_RANK,
    PVVEP05_DEFAULT_JS_SHRINK_K, PVVEP05_DEFAULT_NEFF_RAMP_K,
    PVVEP05_DEFAULT_PARTNER_CUTOFF_ANGSTROM, PVVEP05_DEFAULT_PARTNER_K_NEIGHBORS,
    PVVEP05_DEFAULT_PSSM_SKIP_EPS, PVVEP05_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP05_DEFAULT_PSSM_SKIP_MAX_SCALE, PVVEP05_DEFAULT_RMS_EPS, PVVEP05_DEFAULT_RMS_MIN_SCALE,
    PVVEP05_ENSEMBLE_MEAN_POTTS, PVVEP05_EVO_BOLTZ_CLAMP_ABS, PVVEP05_EVO_CTMC_NUM_GAMMA_RATES,
    PVVEP05_EVO_EDGE_SCALAR_DIM, PVVEP05_EVO_NODE_IN_DIM, PVVEP05_EVO_SKIP_GATE_IN_DIM,
    PVVEP05_EVO_TKF91_CLAMP_ABS, PVVEP05_FLAG_EVO_USE_GAUSS_DCA_SKIP, PVVEP05_FLAG_HAS_EVO,
    PVVEP05_FLAG_HAS_STRUCT3D, PVVEP05_HEADER_BYTES, PVVEP05_HEADER_RESERVED_BYTES,
    PVVEP05_INDEL_SS_CA_BRIDGE_VALID_BIT, PVVEP05_INDEL_SS_CLASS_MAX, PVVEP05_KNOWN_FLAGS_MASK,
    PVVEP05_MAGIC, PVVEP05_MAX_FILE_BYTES, PVVEP05_MAX_HOPFIELD_RANK,
    PVVEP05_MAX_INDEL_REG_HALF_WIN, PVVEP05_MAX_MEMBERS, PVVEP05_MAX_PARTNER_K_NEIGHBORS,
    PVVEP05_MAX_PARTNER_RESIDUES, PVVEP05_MAX_SKIP_HIDDEN, PVVEP05_NUM_CLOSURE_3D_CHANNELS,
    PVVEP05_NUM_COFACTOR_GEOM_CHANNELS, PVVEP05_NUM_INDEL_HMM_CHANNELS,
    PVVEP05_NUM_S3D_INDEL_HB_WEIGHTS, PVVEP05_STRUCT3D_BASE_NODE_DIM,
    PVVEP05_STRUCT3D_EDGE_SCALAR_DIM, PVVEP05_STRUCT3D_GNM_DIM, PVVEP05_STRUCT3D_NODE_IN_DIM,
    PVVEP05_VERSION, PVVEP05_WEIGHT_DTYPE_FP32_BLIS, Pvvep05DefaultIndelMode, Pvvep05EvoMsaInput,
    Pvvep05GaussDcaCsr, Pvvep05HeaderFlags, Pvvep05PartnerInput, Pvvep05ProteinInput,
    Pvvep05Struct3dExtra, PvvepApcMiCsr, PvvepEnsembleMode, PvvepError, PvvepModalityRegime,
    PvvepPhyloMsaInput, PvvepProteinInput, PvvepStruct3dInput, PvvepStructureModality,
    STATE3DI_UNMODELED_CODE, UNKNOWN_OR_GAP_AA_U8, VEP_BASE_NODE_DIM, VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF, VEP_DUAL_3D_NEIGHBORS, VEP_DUAL_APCMI_NEIGHBORS,
    VEP_EDGE_SCALAR_DIM, VEP_MSA_APCMI_NEIGHBORS, VEP_MSA_LOCAL_NEIGHBORS, VEP_NODE_IN_DIM,
    VEP_NUM_INDEL_CHANNELS, VEP_NUM_PAIR_ATOMS, VEP_RBF_D_MAX, VEP_RBF_D_MIN, VEP_SE3_EDGE_DIM,
    VEP_TORSION_DIM, compute_pvvep05_evo_edge_in_dim, compute_pvvep05_struct3d_edge_in_dim,
    compute_vep_edge_in_dim, f16_bits_is_finite, f16_bits_to_f32, f32_to_f16_bits,
    pack_dssp_3di_u8, quantize_simplex_20_u8, unpack_dssp_3di_u8,
};
