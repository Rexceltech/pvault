//! Zero-Copy Pure-Rust SIMD/WASM `PVTOPO04` Neural Sorting & Membrane Topology Inference Engine
//! (`pvault_core::biophysics::pvtopo`, `INV-TOPO-RUST-INFERENCE-1`, `RM-194`).
//!
//! Enforces `#![forbid(unsafe_code)]`, zero startup weight repacking over 64-byte-aligned BLIS
//! `[N/16, K, 16]` and tap-first `[K, C]` tensors, 79-channel multimodal with 18-channel
//! `biophys_1d`, 6-bucket `LineageTax6`, and continuous `N_eff` input encoding, parallel
//! multi-scale (`k=3+9`) stem, `MaskedGlobalContextGate` `FiLM` context blocks, two-stage
//! proof-token validation (`validate_pvtopo_bytes` -> $O(1)$
//! `PvTopoWeightsView::from_validated_bytes`), reusable flat 1D `PvTopoScratch`, and exact `fp32`
//! 23-state Latent Region Sub-State semi-Markov CRF Viterbi and temperature-calibrated
//! Forward-Backward marginals collapsed to 13 canonical states.

#![forbid(unsafe_code)]

pub mod biophys_1d;
pub mod crf;
pub mod format;
pub mod kernel;
pub mod types;

#[cfg(test)]
mod tests;

pub use biophys_1d::{
    BIOPHYS_1D_CHANNELS, Biophys1dScratch, compute_biophys_1d_features,
    fill_biophys_1d_features_strided,
};
pub use crf::{
    CrfLattice, CrfPotentials, CrfScratch, DecodedCrfPathMetadata, collapse_latent_path_to_canon13,
    crf_class_log_partitions, crf_class_posteriors, crf_forward_backward,
    crf_forward_backward_lattice, crf_posterior_viterbi_canon13, crf_viterbi_decode,
    crf_viterbi_decode_lattice, decode_path_metadata,
};
pub use format::{
    A1V2StrideDims, AlignedPvTopoBuf, PvTopoBlockView, PvTopoConfig, PvTopoGlobalCtxView,
    PvTopoGrammar, PvTopoMemberView, PvTopoWeightsProof, PvTopoWeightsView, RawPvTopoHeader,
    SyntheticPvTopo04Spec, build_synthetic_a1v2_pvtopo_buf, build_synthetic_pvtopo04_buf,
    compute_a1v2_member_stride_u64, compute_header_crc32c, validate_pvtopo_bytes,
};
pub use kernel::{PvTopoScratch, build_features_into, infer_pvtopo, resolve_modality_regime};
pub use types::{
    CoarseTaxonomy, CrfState, LATENT23_TO_CANON13, LatentCrfState, LineageTax6,
    MembraneCrossingOrientation, ModalityRegime, PVTOPO_ALIGN, PVTOPO_ALL_VALID_CRF_MASK,
    PVTOPO_ALL_VALID_LATENT_CRF_MASK, PVTOPO_BIOPHYS_1D_CHANNELS, PVTOPO_CANONICAL_V4_FLAGS,
    PVTOPO_COARSE_TAX_CHANNELS, PVTOPO_DEFAULT_GLOBAL_CTX_BLOCK_MASK,
    PVTOPO_DEFAULT_GLOBAL_CTX_BOTTLENECK, PVTOPO_DEFAULT_MIN_TM_DURATION_AA, PVTOPO_FEATURE_DIM,
    PVTOPO_FLAG_BIOPHYS_1D, PVTOPO_FLAG_CONTINUOUS_NEFF, PVTOPO_FLAG_LATENT23_CRF,
    PVTOPO_FLAG_LINEAGE_TAX6, PVTOPO_FLAG_MULTISCALE_STEM, PVTOPO_HEADER_BYTES,
    PVTOPO_LINEAGE_TAX6_CHANNELS, PVTOPO_MAGIC, PVTOPO_MAX_BLOCKS, PVTOPO_MAX_CHANNELS,
    PVTOPO_MAX_EXPAND_RATIO, PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK, PVTOPO_MAX_KERNEL_SIZE,
    PVTOPO_MAX_MEMBERS, PVTOPO_MAX_MIN_TM_DURATION_AA, PVTOPO_MSA_CHANNELS, PVTOPO_NUM_AA_TOKENS,
    PVTOPO_NUM_CRF_STATES, PVTOPO_NUM_LATENT_CRF_STATES, PVTOPO_POS_ENC_CHANNELS,
    PVTOPO_STRUCT_3D_CHANNELS, PVTOPO_TEMP_MAX, PVTOPO_TEMP_MIN, PVTOPO_UNKNOWN_AA_U8,
    PVTOPO_VERSION, PVTOPO_VERSION_V4, PVTOPO_WEIGHT_DTYPE_F32, PvTopo3dInput, PvTopoArchId,
    PvTopoError, PvTopoInput, PvTopoMsaInput, PvTopoPrediction, PvTopoSequence,
    PvTopoSortingSignal, PvTopoSpan, TopoProteinClass, TopoSortingKind, neff_to_confidence,
};
