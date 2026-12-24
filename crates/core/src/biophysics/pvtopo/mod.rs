//! Zero-Copy Pure-Rust SIMD/WASM `PVTOPO05` 4-in-1 Trafficking, Topology & 10-Compartment
//! Subcellular Localization Inference Engine (`pvault_core::biophysics::pvtopo`, `RM-197`).
//!
//! Enforces `#![forbid(unsafe_code)]`, zero startup weight repacking over 64-byte-aligned BLIS
//! `[N/16, K, 16]` and tap-first `[K, C]` tensors, `512 B` `RawPvTopo5Header` (`60` OOF
//! calibration temperatures), 87-channel multimodal input encoding (`23`-ch `biophys_1d` + `3`-ch
//! partial-missingness-safe PSSM profile + `6`-bucket `LineageTax6` + continuous `N_eff`),
//! parallel multi-scale (`k=3+9`) stem, `MaskedGlobalContextGate` `FiLM` context blocks,
//! optional 1-layer `BiGRU`, $O(1)$ `6×23` `LineageTax6 -> CRF` start prior, gauge-invariant
//! `18`-state `*_CS`-preserving semi-Markov Posterior-Viterbi decoding preserving canonical
//! `13`-state `state_posteriors`, and decoupled `Loc10MemAssocHead` (`LOC10` + `MemAssoc4` +
//! deterministic `motif_span` extraction) with zero steady-state heap churn.

#![forbid(unsafe_code)]

pub mod biophys_1d;
pub mod crf;
pub mod format;
pub mod kernel;
pub mod types;

#[cfg(test)]
mod tests;

pub use biophys_1d::{
    BIOPHYS_1D_CHANNELS, Biophys1dScratch, PSSM_PROFILE_CHANNELS, compute_biophys_1d_features,
    compute_pssm_profile_features, fill_biophys_1d_features_strided,
    fill_pssm_profile_features_strided,
};
pub use crf::{
    CrfLattice, CrfPotentials, CrfScratch, DecodedCrfPathMetadata, collapse_latent_path_to_canon13,
    collapse_state18_marginals_to_canon13, collapse_state18_path_to_canon13,
    crf_class_log_partitions, crf_class_posteriors, crf_forward_backward,
    crf_forward_backward_lattice, crf_forward_backward_state18_lattice,
    crf_posterior_viterbi_state18, crf_viterbi_decode, crf_viterbi_decode_lattice,
    decode_path_metadata,
};
pub use format::{
    AlignedPvTopoBuf, PvTopo5StrideDims, PvTopoBiGruView, PvTopoBlockView, PvTopoConfig,
    PvTopoGlobalCtxView, PvTopoGrammar, PvTopoLocHeadView, PvTopoMemberView,
    PvTopoTemperatureTables, PvTopoWeightsProof, PvTopoWeightsView, RawPvTopo5Header,
    SyntheticPvTopo05Spec, build_synthetic_pvtopo05_buf, build_synthetic_pvtopo05_from_spec,
    compute_header_crc32c, compute_pvtopo5_member_stride_u64, validate_pvtopo_bytes,
};
pub use kernel::{PvTopoScratch, build_features_into, infer_pvtopo, resolve_modality_regime};
pub use types::{
    CoarseTaxonomy, CrfState, LATENT23_TO_CANON13, LATENT23_TO_STATE18, LOC10_TAX_MASK,
    LatentCrfState, LineageTax6, Loc10Prediction, LocMotifSpan, MemAssoc4Prediction,
    MembraneAssociationKind, MembraneCrossingOrientation, ModalityRegime, PVTOPO_ALIGN,
    PVTOPO_ALL_VALID_CRF_MASK, PVTOPO_ALL_VALID_LATENT_CRF_MASK, PVTOPO_ALL_VALID_STATE18_MASK,
    PVTOPO_BIOPHYS_1D_CHANNELS, PVTOPO_COARSE_TAX_CHANNELS, PVTOPO_DEFAULT_GLOBAL_CTX_BLOCK_MASK,
    PVTOPO_DEFAULT_GLOBAL_CTX_BOTTLENECK, PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    PVTOPO_DEFAULT_MIN_TM_DURATION_AA, PVTOPO_FEATURE_DIM, PVTOPO_FLAG_BIOPHYS_1D,
    PVTOPO_FLAG_CONTINUOUS_NEFF, PVTOPO_FLAG_LATENT23_CRF, PVTOPO_FLAG_LINEAGE_TAX6,
    PVTOPO_FLAG_LOC10_GLOBAL_CTX, PVTOPO_FLAG_LOC10_MEMASSOC4, PVTOPO_FLAG_MULTISCALE_STEM,
    PVTOPO_FLAG_PSSM_PROFILE_3CH, PVTOPO_FLAG_STATE18_CS_DECODE, PVTOPO_FLAG_TAX_CRF_START_BIAS,
    PVTOPO_FLAG_V5_MOTIFS_23CH, PVTOPO_HEADER_BYTES, PVTOPO_HEADER_CRC_END,
    PVTOPO_HEADER_CRC_OFFSET, PVTOPO_LINEAGE_TAX6_CHANNELS, PVTOPO_LOC_MOTIF_THRESHOLD,
    PVTOPO_MAGIC, PVTOPO_MAX_BIGRU_HIDDEN, PVTOPO_MAX_BLOCKS, PVTOPO_MAX_CHANNELS,
    PVTOPO_MAX_EXPAND_RATIO, PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK, PVTOPO_MAX_KERNEL_SIZE,
    PVTOPO_MAX_LOC_HEAD_BOTTLENECK, PVTOPO_MAX_MEMBERS, PVTOPO_MAX_MIN_TM_DURATION_AA,
    PVTOPO_MOTIF_WINDOW_AA, PVTOPO_MSA_CHANNELS, PVTOPO_NUM_AA_TOKENS, PVTOPO_NUM_CRF_STATES,
    PVTOPO_NUM_CS_STATES, PVTOPO_NUM_LATENT_CRF_STATES, PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC, PVTOPO_NUM_STATE18_STATES, PVTOPO_POS_ENC_CHANNELS,
    PVTOPO_PSSM_PROFILE_CHANNELS, PVTOPO_STRUCT_3D_CHANNELS, PVTOPO_TEMP_MAX, PVTOPO_TEMP_MIN,
    PVTOPO_UNKNOWN_AA_U8, PVTOPO_V5_CANONICAL_FLAGS, PVTOPO_V5_VALID_FLAGS_MASK, PVTOPO_VERSION,
    PVTOPO_VERSION_V5, PVTOPO_WEIGHT_DTYPE_F32, PvTopo3dInput, PvTopoArchId, PvTopoError,
    PvTopoInput, PvTopoMsaInput, PvTopoPrediction, PvTopoSequence, PvTopoSortingSignal, PvTopoSpan,
    STATE18_CS_INDICES, STATE18_TO_CANON13, State18, SubcellularCompartment, TemperatureTableKind,
    TopoProteinClass, TopoSortingKind, neff_to_confidence,
};
