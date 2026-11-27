//! `pvault_core` (`pvault-core`): Zero-Copy Domain Types, BLOSUM62 Rank Bijection,
//! Bit-Packed Centroids, and Isomorphic `.a3m` Delta Algebra.

pub mod biophysics;
pub mod blosum;
pub mod column_stats;
pub mod delta;
pub mod dna;
pub mod epistasis;
pub mod packed;
pub mod predicates;
pub mod prosite;
pub mod roaring_view;
#[cfg(feature = "schema")]
mod schema_impls;
pub mod search;
pub mod sha256;
pub mod simd;
pub mod sort;
pub mod types;
pub mod wire;

pub use biophysics::{
    AaComposition, BLACK_MOULD_SHIFTED_HYDROPHOBICITY, BiophysicsMetric, BiophysicsSummaryDto,
    COILED_COIL_21_UNWEIGHTED_Q8_THRESHOLD, COILED_COIL_21_WEIGHTED_Q8_THRESHOLD,
    COILED_COIL_28_UNWEIGHTED_Q8_THRESHOLD, COILED_COIL_28_WEIGHTED_Q8_THRESHOLD,
    COILED_COIL_MIN_REPEAT_STEP, COILED_COIL_SHORT_WINDOW, COILED_COIL_STUTTER_HYSTERESIS_Q8,
    COILED_COIL_WINDOW, CoiledCoilOligomerState, CompiledBiophysPredicate,
    ConstructTopologyMetrics, CoreAnchorKind, DEFAULT_TERMINAL_WINDOW_LEN, DIWV,
    GURUPRASAD_DIWV_1990, HESSA_TM_COOP_THRESHOLD_MCAL, HESSA_TM_INIT_THRESHOLD_MCAL,
    HESSA_TM_MAX_LEN, HESSA_TM_MIN_LEN, KYTE_DOOLITTLE_HYDROPATHY, KYTE_DOOLITTLE_TM_WINDOW,
    LUPAS_MTIDK_UNWEIGHTED_Q8_32, LUPAS_MTIDK_WEIGHTED_Q8_32, LinearPiPredicate, MAX_SEQ_MW_DA,
    MAX_TERMINAL_WINDOW_LEN, MIN_SIGNAL_PEPTIDE_SEQ_LEN, MIN_TERMINAL_WINDOW_LEN,
    PROTEIN_SOL_LOW_THRESHOLD, PROTEIN_SOL_MIN_RESIDUES, PROTEIN_SOL_POP_AVG_SCALED,
    PYRROLYSINE_RESIDUE_MASS_DA, PackedSubwindowSlice, ProtectedCoreAnchor, Q74_ARG, Q74_ASP,
    Q74_C_TERM, Q74_N_TERM, RemovedFunctionalMotifDto, ResolvedSignalPeptide, SEG_IDR_WINDOW,
    SEG20_ENTROPY_DELTA_Q10, SEG20_LOW_COMPLEXITY_SUM_Q10, SP_SCAN_WINDOW, SP_UNPACK_WINDOW,
    SignalPeptideOverride, SignalPeptideProvenance, SoaBiophysView, SoaChunk64EvalCtx,
    SolubleCoreCropDto, TerminalBiophysMetrics, TerminalMetricKind, TerminusKind,
    TopologyComponentMask, TopologySpanDto, TopologySpanKind, black_mould_hydrophobicity,
    compute_hydropathy_window_19_profile, compute_soluble_core_crop,
    compute_soluble_core_crop_ignoring_tm, compute_soluble_core_crop_ignoring_tm_with_sp,
    compute_soluble_core_crop_with_anchors, compute_soluble_core_crop_with_anchors_and_sp,
    count_coiled_coils_28, count_coiled_coils_28_packed, count_tm_helices_19,
    count_tm_helices_19_packed_with_sp_hint, count_tm_helices_19_packed_with_sp_override,
    count_tm_helices_19_packed_with_termini, count_tm_helices_19_with_sp,
    eval_construct_topology_packed_with_sp, eval_construct_topology_packed_with_termini,
    eval_construct_topology_residues, eval_construct_topology_residues_with_sp,
    eval_terminal_biophysics_packed, eval_terminal_biophysics_residues,
    eval_terminal_biophysics_subwindow, hessa_segment_dg_kcal, hydropathy_window_19_at,
    inferred_len_bounds_for_mw, instability_index_packed_5bit, instability_index_residues,
    is_sap_hydrophobic_patch_center, longest_idr_seg20, longest_idr_seg20_packed_with_sp_hint,
    longest_idr_seg20_packed_with_sp_override, longest_idr_seg20_packed_with_termini,
    longest_idr_seg20_with_sp, max_hydropathy_window_19, member_cys_pct_q, member_mw_deca_da,
    min_seq_len_for_coiled_coils, protein_sol_scaled_solubility, quantize_centroid_mean_res_mass,
    residue_charge_ph74, resolve_signal_peptide_residues, signal_peptide_cleavage_pos,
    signal_peptide_cleavage_pos_packed,
};
pub use types::{
    CanonicalSpan1, DomainLocusId, MutagenesisSpanInput, PolypeptideSlice, RawCanonicalDomainLocus,
};

pub use search::{
    AlignerScratch, CentroidAlignment, CompositionBiasMode, DpPathStats, EValueThreshold,
    KarlinAltschulStats, LocalCigarAlignment, MultiQueryKmerScorer, MurphyGroup, PrefilterOutcome,
    PrefilterScore, QueryKmerScorer, SYNCMER_BYPASS_QUERY_LEN, ScoringMode, SeqAlignmentOptions,
    SyncmerBucketId, align_pssm_to_centroid_with_score_floor,
    align_pssm_to_scratch_target_with_score_floor, align_query_to_centroid,
    align_query_to_centroid_with_options, align_query_to_centroid_with_seq_options,
    align_query_to_centroid_with_threshold, align_query_to_scratch_target_with_score_floor,
    compute_karlin_altschul_stats, compute_local_composition_bias,
    extract_open_syncmers_packed_5bit, extract_open_syncmers_residues, homolog_centroid_len_bounds,
    min_raw_score_for_e_value, with_tls_aligner_scratch,
};
