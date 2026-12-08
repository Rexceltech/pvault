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
    Pvvep04BoltzSkipView, Pvvep04CladeSkipView, Pvvep04Config, Pvvep04EvoConfig,
    Pvvep04EvoMemberView, Pvvep04FusionConfig, Pvvep04GaussDcaSkipConfig, Pvvep04GaussDcaSkipView,
    Pvvep04HeteroCtmcSkipView, Pvvep04HopfieldHeadView, Pvvep04LowRankCouplingView,
    Pvvep04Struct3dConfig, Pvvep04Struct3dMemberView, Pvvep04WeightsProof, Pvvep04WeightsView,
    PvvepAnyWeightsProof, PvvepAnyWeightsView, RawPvvep04Header, SyntheticPvvep04Spec,
    build_synthetic_pvvep04_buf, compute_pvvep04_evo_member_stride_u64,
    compute_pvvep04_header_crc32c, compute_pvvep04_struct3d_member_stride_u64,
    validate_pvvep_any_bytes, validate_pvvep04_bytes,
};
pub use kernel::{
    PvvepPottsOutput, PvvepScratch, infer_pvvep, infer_pvvep_from_precomputed_graph,
    log_sigmoid_f64, resolve_pvvep_regime, score_indel_edit, score_multi_mutant_delta_e,
    score_single_mutant_delta_e,
};
pub use kernel_v2::{
    HopfieldGlobalMode, MatchedGaussDcaPair, PrecomputedEvoV4Input, PrecomputedStruct3dInput,
    Pvvep04FusedOutput, Pvvep04Scratch, Pvvep04TowerOutput, apply_boltz_wt_gamma0_site,
    compute_evo_v4_cross_shell_jsd_dh_site, compute_pvvep04_tower_cond_logits,
    compute_pvvep04_tower_rms_scale, compute_v4_c3d_gated_additive_cons_weights,
    compute_v4_neff_gate, compute_v4_shell_conservation,
    dequantize_gauss_dca_j_pair_double_centered, fuse_pvvep04_towers, infer_pvvep04,
    run_pvvep04_evo_forward, run_pvvep04_evo_from_precomputed, run_pvvep04_struct3d_forward,
    run_pvvep04_struct3d_from_precomputed, score_pvvep04_indel_edit, score_pvvep04_multi_mutant,
    score_pvvep04_single_mutant, score_pvvep04_tower_multi_mutant_unscaled,
    score_pvvep04_tower_single_delta_e,
};
pub use optimize::{
    CANONICAL_AA_MASK, MutationBudget, OptimizeConfig, OptimizeStrategy, OptimizedConstruct,
    PvvepOptimizeError, SiteConstraint, SiteMutation, optimize_constructs, pairwise_hamming,
};
pub use types::{
    CofactorPocketBits, IndelRegisterPolicy, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS,
    NUM_PHYLO_SHELLS_V4, NUM_TIER_SCALAR_CHANNELS, NUM_TKF91_INDEL_CHANNELS, PVVEP_ALIGN,
    PVVEP_DEFAULT_LN_EPS, PVVEP_ENSEMBLE_MEAN_POTTS, PVVEP_HEADER_BYTES, PVVEP_MAGIC,
    PVVEP_MAX_DIM, PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS, PVVEP_MAX_MAX_REL_POS,
    PVVEP_MAX_MEMBERS, PVVEP_MAX_NUM_RBF, PVVEP_VERSION, PVVEP04_ALIGN,
    PVVEP04_DEFAULT_BOLTZ_SKIP_HIDDEN, PVVEP04_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP04_DEFAULT_BOLTZ_WT_GAMMA0, PVVEP04_DEFAULT_CLADE_SKIP_HIDDEN,
    PVVEP04_DEFAULT_CLADE_SKIP_MAX_SCALE, PVVEP04_DEFAULT_CTMC_K,
    PVVEP04_DEFAULT_FUSION_CONS_LAMBDA, PVVEP04_DEFAULT_FUSION_WEIGHT,
    PVVEP04_DEFAULT_GAUSS_DCA_SKIP_HIDDEN, PVVEP04_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE,
    PVVEP04_DEFAULT_HOPFIELD_RANK, PVVEP04_DEFAULT_INDEL_REG_BETA,
    PVVEP04_DEFAULT_INDEL_REG_HALF_WIN, PVVEP04_DEFAULT_J_LOW_RANK, PVVEP04_DEFAULT_JS_SHRINK_K,
    PVVEP04_DEFAULT_NEFF_RAMP_K, PVVEP04_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
    PVVEP04_DEFAULT_PARTNER_K_NEIGHBORS, PVVEP04_DEFAULT_PSSM_SKIP_EPS,
    PVVEP04_DEFAULT_PSSM_SKIP_HIDDEN, PVVEP04_DEFAULT_PSSM_SKIP_MAX_SCALE, PVVEP04_DEFAULT_RMS_EPS,
    PVVEP04_DEFAULT_RMS_MIN_SCALE, PVVEP04_ENSEMBLE_MEAN_POTTS, PVVEP04_EVO_BOLTZ_CLAMP_ABS,
    PVVEP04_EVO_CTMC_NUM_GAMMA_RATES, PVVEP04_EVO_EDGE_SCALAR_DIM, PVVEP04_EVO_NODE_IN_DIM,
    PVVEP04_EVO_SKIP_GATE_IN_DIM, PVVEP04_EVO_TKF91_CLAMP_ABS, PVVEP04_FLAG_EVO_USE_GAUSS_DCA_SKIP,
    PVVEP04_FLAG_HAS_EVO, PVVEP04_FLAG_HAS_STRUCT3D, PVVEP04_HEADER_BYTES,
    PVVEP04_HEADER_RESERVED_BYTES, PVVEP04_INDEL_SS_CA_BRIDGE_VALID_BIT,
    PVVEP04_INDEL_SS_CLASS_MAX, PVVEP04_KNOWN_FLAGS_MASK, PVVEP04_MAGIC, PVVEP04_MAX_FILE_BYTES,
    PVVEP04_MAX_HOPFIELD_RANK, PVVEP04_MAX_INDEL_REG_HALF_WIN, PVVEP04_MAX_MEMBERS,
    PVVEP04_MAX_PARTNER_K_NEIGHBORS, PVVEP04_MAX_PARTNER_RESIDUES, PVVEP04_MAX_SKIP_HIDDEN,
    PVVEP04_NUM_CLOSURE_3D_CHANNELS, PVVEP04_NUM_COFACTOR_GEOM_CHANNELS,
    PVVEP04_NUM_INDEL_HMM_CHANNELS, PVVEP04_STRUCT3D_BASE_NODE_DIM,
    PVVEP04_STRUCT3D_EDGE_SCALAR_DIM, PVVEP04_STRUCT3D_NODE_IN_DIM, PVVEP04_VERSION,
    PVVEP04_WEIGHT_DTYPE_FP32_BLIS, Pvvep04EvoMsaInput, Pvvep04GaussDcaCsr, Pvvep04HeaderFlags,
    Pvvep04PartnerInput, Pvvep04ProteinInput, Pvvep04Struct3dExtra, PvvepApcMiCsr,
    PvvepEnsembleMode, PvvepError, PvvepModalityRegime, PvvepPhyloMsaInput, PvvepProteinInput,
    PvvepStruct3dInput, PvvepStructureModality, STATE3DI_UNMODELED_CODE, UNKNOWN_OR_GAP_AA_U8,
    VEP_BASE_NODE_DIM, VEP_DEFAULT_K_NEIGHBORS, VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF,
    VEP_DUAL_3D_NEIGHBORS, VEP_DUAL_APCMI_NEIGHBORS, VEP_EDGE_SCALAR_DIM, VEP_MSA_APCMI_NEIGHBORS,
    VEP_MSA_LOCAL_NEIGHBORS, VEP_NODE_IN_DIM, VEP_NUM_INDEL_CHANNELS, VEP_NUM_PAIR_ATOMS,
    VEP_RBF_D_MAX, VEP_RBF_D_MIN, VEP_SE3_EDGE_DIM, VEP_TORSION_DIM,
    compute_pvvep04_evo_edge_in_dim, compute_pvvep04_struct3d_edge_in_dim, compute_vep_edge_in_dim,
    f16_bits_is_finite, f16_bits_to_f32, f32_to_f16_bits, pack_dssp_3di_u8, quantize_simplex_20_u8,
    unpack_dssp_3di_u8,
};
