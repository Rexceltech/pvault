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
pub mod kernel;
pub mod optimize;
pub mod types;

#[cfg(test)]
mod tests;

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
pub use kernel::{
    PvvepPottsOutput, PvvepScratch, infer_pvvep, infer_pvvep_from_precomputed_graph,
    log_sigmoid_f64, resolve_pvvep_regime, score_indel_edit, score_multi_mutant_delta_e,
    score_single_mutant_delta_e,
};
pub use optimize::{
    CANONICAL_AA_MASK, MutationBudget, OptimizeConfig, OptimizeStrategy, OptimizedConstruct,
    PvvepOptimizeError, SiteConstraint, SiteMutation, optimize_constructs, pairwise_hamming,
};
pub use types::{
    MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS, NUM_TIER_SCALAR_CHANNELS, PVVEP_ALIGN,
    PVVEP_DEFAULT_LN_EPS, PVVEP_ENSEMBLE_MEAN_POTTS, PVVEP_HEADER_BYTES, PVVEP_MAGIC,
    PVVEP_MAX_DIM, PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS, PVVEP_MAX_MAX_REL_POS,
    PVVEP_MAX_MEMBERS, PVVEP_MAX_NUM_RBF, PVVEP_VERSION, PvvepApcMiCsr, PvvepEnsembleMode,
    PvvepError, PvvepModalityRegime, PvvepPhyloMsaInput, PvvepProteinInput, PvvepStruct3dInput,
    PvvepStructureModality, STATE3DI_UNMODELED_CODE, UNKNOWN_OR_GAP_AA_U8, VEP_BASE_NODE_DIM,
    VEP_DEFAULT_K_NEIGHBORS, VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF, VEP_DUAL_3D_NEIGHBORS,
    VEP_DUAL_APCMI_NEIGHBORS, VEP_EDGE_SCALAR_DIM, VEP_MSA_APCMI_NEIGHBORS,
    VEP_MSA_LOCAL_NEIGHBORS, VEP_NODE_IN_DIM, VEP_NUM_INDEL_CHANNELS, VEP_NUM_PAIR_ATOMS,
    VEP_RBF_D_MAX, VEP_RBF_D_MIN, VEP_SE3_EDGE_DIM, VEP_TORSION_DIM, compute_vep_edge_in_dim,
    f16_bits_is_finite, f16_bits_to_f32, f32_to_f16_bits, pack_dssp_3di_u8, quantize_simplex_20_u8,
    unpack_dssp_3di_u8,
};
