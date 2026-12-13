//! Zero-Copy Pure-Rust SIMD/WASM `PVTOPO01` Neural Sorting & Membrane Topology Inference Engine
//! (`pvault_core::biophysics::pvtopo`, `INV-TOPO-RUST-INFERENCE-1`).
//!
//! Enforces `#![forbid(unsafe_code)]`, zero startup weight repacking over 64-byte-aligned BLIS
//! `[N/16, K, 16]` and tap-first `[K, C]` tensors, two-stage proof-token validation (`validate_pvtopo_bytes`
//! -> $O(1)$ `PvTopoWeightsView::from_validated_bytes`), reusable flat 1D `PvTopoScratch`, and exact
//! `fp32` 13-state graph-disjoint CRF Viterbi + temperature-calibrated Forward-Backward marginals.

#![forbid(unsafe_code)]

pub mod crf;
pub mod format;
pub mod kernel;
pub mod types;

#[cfg(test)]
mod tests;

pub use crf::{
    CrfLattice, CrfPotentials, CrfScratch, DecodedCrfPathMetadata, crf_class_log_partitions,
    crf_class_posteriors, crf_forward_backward, crf_forward_backward_lattice, crf_viterbi_decode,
    crf_viterbi_decode_lattice, decode_path_metadata,
};
pub use format::{
    AlignedPvTopoBuf, PvTopoBlockView, PvTopoConfig, PvTopoGrammar, PvTopoMemberView,
    PvTopoWeightsProof, PvTopoWeightsView, RawPvTopoHeader, build_synthetic_a1_pvtopo_buf,
    build_synthetic_a1_pvtopo_buf_v2, compute_a1_member_stride_u64, compute_header_crc32c,
    validate_pvtopo_bytes,
};
pub use kernel::{PvTopoScratch, build_features_into, infer_pvtopo, resolve_modality_regime};
pub use types::{
    CoarseTaxonomy, CrfState, MembraneCrossingOrientation, ModalityRegime, PVTOPO_ALIGN,
    PVTOPO_ALL_VALID_CRF_MASK, PVTOPO_COARSE_TAX_CHANNELS, PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    PVTOPO_FEATURE_DIM, PVTOPO_HEADER_BYTES, PVTOPO_MAGIC, PVTOPO_MAX_BLOCKS, PVTOPO_MAX_CHANNELS,
    PVTOPO_MAX_EXPAND_RATIO, PVTOPO_MAX_KERNEL_SIZE, PVTOPO_MAX_MEMBERS,
    PVTOPO_MAX_MIN_TM_DURATION_AA, PVTOPO_MSA_CHANNELS, PVTOPO_NUM_AA_TOKENS,
    PVTOPO_NUM_CRF_STATES, PVTOPO_POS_ENC_CHANNELS, PVTOPO_STRUCT_3D_CHANNELS, PVTOPO_TEMP_MAX,
    PVTOPO_TEMP_MIN, PVTOPO_UNKNOWN_AA_U8, PVTOPO_VERSION, PVTOPO_VERSION_V1, PVTOPO_VERSION_V2,
    PvTopo3dInput, PvTopoArchId, PvTopoError, PvTopoInput, PvTopoMsaInput, PvTopoPrediction,
    PvTopoSequence, PvTopoSortingSignal, PvTopoSpan, TopoProteinClass, TopoSortingKind,
};
