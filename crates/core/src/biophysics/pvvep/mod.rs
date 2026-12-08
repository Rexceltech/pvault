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
pub mod kernel;
pub mod kernel_v2;
pub mod optimize;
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
    Pvvep02CladeSkipView, Pvvep02Config, Pvvep02CouplingHeadView, Pvvep02EvoConfig,
    Pvvep02EvoMemberView, Pvvep02FusionConfig, Pvvep02GemmeSkipView, Pvvep02PssmBlosumConfig,
    Pvvep02PssmPriorView, Pvvep02PssmSkipView, Pvvep02Struct3dConfig, Pvvep02Struct3dMemberView,
    Pvvep02WeightsProof, Pvvep02WeightsView, PvvepAnyWeightsProof, PvvepAnyWeightsView,
    RawPvvep02Header, SyntheticPvvep02Spec, build_synthetic_pvvep02_buf,
    compute_pvvep02_evo_member_stride_u64, compute_pvvep02_header_crc32c,
    compute_pvvep02_struct3d_member_stride_u64, validate_pvvep_any_bytes, validate_pvvep02_bytes,
};
pub use kernel::{
    PvvepPottsOutput, PvvepScratch, infer_pvvep, infer_pvvep_from_precomputed_graph,
    log_sigmoid_f64, resolve_pvvep_regime, score_indel_edit, score_multi_mutant_delta_e,
    score_single_mutant_delta_e,
};
pub use kernel_v2::{
    Pvvep02FusedOutput, Pvvep02GemmeBlend, Pvvep02Scratch, Pvvep02TowerOutput,
    compute_pvvep02_matrix_rms_scale, compute_pvvep02_tower_rms_scale,
    compute_v2_c3d_gated_additive_cons_fusion_weights,
    compute_v2_c3d_gated_additive_fusion_weights, compute_v2_neff_gate,
    compute_v2_per_residue_fusion_weights, compute_v2_shell_conservation, fuse_pvvep02_towers,
    fuse_pvvep02_towers_with_gemme, infer_pvvep02, run_pvvep02_evo_forward,
    run_pvvep02_evo_from_precomputed, run_pvvep02_struct3d_forward,
    run_pvvep02_struct3d_from_precomputed, score_pvvep02_indel_edit, score_pvvep02_multi_mutant,
    score_pvvep02_single_mutant, score_pvvep02_tower_single_delta_e,
};
pub use optimize::{
    CANONICAL_AA_MASK, MutationBudget, OptimizeConfig, OptimizeStrategy, OptimizedConstruct,
    PvvepOptimizeError, SiteConstraint, SiteMutation, optimize_constructs, pairwise_hamming,
};
pub use types::{
    CofactorPocketBits, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS,
    NUM_TIER_SCALAR_CHANNELS, PVVEP_ALIGN, PVVEP_DEFAULT_LN_EPS, PVVEP_ENSEMBLE_MEAN_POTTS,
    PVVEP_HEADER_BYTES, PVVEP_MAGIC, PVVEP_MAX_DIM, PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS,
    PVVEP_MAX_MAX_REL_POS, PVVEP_MAX_MEMBERS, PVVEP_MAX_NUM_RBF, PVVEP_VERSION, PVVEP02_ALIGN,
    PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN, PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_EVO_CTMC_K, PVVEP02_DEFAULT_FUSION_CONS_LAMBDA,
    PVVEP02_DEFAULT_FUSION_GEMME_ALPHA, PVVEP02_DEFAULT_FUSION_WEIGHT,
    PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN, PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_JS_SHRINK_K, PVVEP02_DEFAULT_NEFF_RAMP_K,
    PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM, PVVEP02_DEFAULT_PARTNER_K_NEIGHBORS,
    PVVEP02_DEFAULT_PSSM_BLOSUM_K, PVVEP02_DEFAULT_PSSM_SKIP_EPS, PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE, PVVEP02_DEFAULT_RMS_EPS, PVVEP02_DEFAULT_RMS_MIN_SCALE,
    PVVEP02_ENSEMBLE_MEAN_POTTS, PVVEP02_EVO_CLADE_DEPTH_DIM, PVVEP02_EVO_CLADE_JUMP_DIM,
    PVVEP02_EVO_EDGE_SCALAR_DIM, PVVEP02_EVO_GEMME_CLAMP_ABS, PVVEP02_EVO_GEMME_WTFREE_DIM,
    PVVEP02_EVO_MSA_ALL_DIM, PVVEP02_EVO_MSA_SHELL_DIM, PVVEP02_EVO_NODE_IN_DIM,
    PVVEP02_EVO_NODE_IN_DIM_V3, PVVEP02_EVO_POS_DIM, PVVEP02_EVO_SKIP_GATE_IN_DIM,
    PVVEP02_FLAG_EVO_USE_CLADE_SKIP, PVVEP02_FLAG_EVO_USE_CTMC_PRIOR,
    PVVEP02_FLAG_EVO_USE_GEMME_WTFREE, PVVEP02_FLAG_EVO_USE_JS_SHRINK,
    PVVEP02_FLAG_EVO_USE_LOW_RANK_J, PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM,
    PVVEP02_FLAG_EVO_USE_PSSM_SKIP, PVVEP02_FLAG_HAS_EVO, PVVEP02_FLAG_HAS_STRUCT3D,
    PVVEP02_FUSION_C3D_GATED_ADDITIVE, PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS,
    PVVEP02_FUSION_GLOBAL, PVVEP02_FUSION_PER_RESIDUE_CONVEX, PVVEP02_HEADER_BYTES,
    PVVEP02_HEADER_RESERVED_BYTES, PVVEP02_INDEL_SS_CA_BRIDGE_VALID_BIT,
    PVVEP02_INDEL_SS_CLASS_MAX, PVVEP02_KNOWN_FLAGS_MASK, PVVEP02_MAGIC, PVVEP02_MAX_MEMBERS,
    PVVEP02_MAX_PARTNER_K_NEIGHBORS, PVVEP02_MAX_PARTNER_RESIDUES, PVVEP02_MAX_SKIP_HIDDEN,
    PVVEP02_NUM_CLOSURE_3D_CHANNELS, PVVEP02_NUM_COFACTOR_GEOM_CHANNELS,
    PVVEP02_NUM_INDEL_HMM_CHANNELS, PVVEP02_STRUCT3D_BASE_NODE_DIM,
    PVVEP02_STRUCT3D_EDGE_SCALAR_DIM, PVVEP02_STRUCT3D_NODE_IN_DIM, PVVEP02_VERSION,
    PVVEP02_WEIGHT_DTYPE_FP32_BLIS, Pvvep02EvoCladeExtra, Pvvep02FusionMode, Pvvep02PartnerInput,
    Pvvep02Struct3dExtra, PvvepApcMiCsr, PvvepEnsembleMode, PvvepError, PvvepModalityRegime,
    PvvepPhyloMsaInput, PvvepProteinInput, PvvepStruct3dInput, PvvepStructureModality,
    STATE3DI_UNMODELED_CODE, UNKNOWN_OR_GAP_AA_U8, VEP_BASE_NODE_DIM, VEP_DEFAULT_K_NEIGHBORS,
    VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF, VEP_DUAL_3D_NEIGHBORS, VEP_DUAL_APCMI_NEIGHBORS,
    VEP_EDGE_SCALAR_DIM, VEP_MSA_APCMI_NEIGHBORS, VEP_MSA_LOCAL_NEIGHBORS, VEP_NODE_IN_DIM,
    VEP_NUM_INDEL_CHANNELS, VEP_NUM_PAIR_ATOMS, VEP_RBF_D_MAX, VEP_RBF_D_MIN, VEP_SE3_EDGE_DIM,
    VEP_TORSION_DIM, compute_pvvep02_evo_edge_in_dim, compute_pvvep02_struct3d_edge_in_dim,
    compute_vep_edge_in_dim, f16_bits_is_finite, f16_bits_to_f32, f32_to_f16_bits,
    pack_dssp_3di_u8, quantize_simplex_20_u8, unpack_dssp_3di_u8,
};
