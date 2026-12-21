//! Unified Bit-Parallel PROSITE & ELM (`SLiM`) Motif Compiler and SIMD Teddy Scanner (`pvault_core::prosite`).

use crate::biophysics::{
    AaComposition, KYTE_DOOLITTLE_TENTHS, MAX_TERMINAL_WINDOW_LEN, MIN_TERMINAL_WINDOW_LEN,
    Q74_ASP, Q74_C_TERM_MIN, Q74_N_TERM_MIN, RESIDUE_MASS_TENTHS_CEIL, RESIDUE_MASS_TENTHS_FLOOR,
    TerminalMetricKind, TerminusKind, quantize_hydropathy_i8, quantize_net_charge_ph74_i8,
    quantize_pi_q_with_total, quantize_u8_sign_preserving, residue_charge_ph74,
};
use crate::packed::{packed_5bit_byte_len, unpack_3di_at, unpack_residue_at};
use crate::search::kmer_prefilter::{MurphyGroup, Structural3DiGroup};
use crate::search::syncmer::{
    SyncmerBucketId, extract_strict_open_syncmers_3di_groups,
    extract_strict_open_syncmers_murphy_groups,
};
use crate::simd::{
    MASK_60BIT_12LANES, SmallClassCodes, TeddyAnchorMasks, decode_8_residues_swar,
    decode_8_state3di_swar, find_teddy_pair_candidates, find_teddy_pair_in_residues,
    packed_8x_5bit_all_below_26, packed_8x_5bit_has_lane_eq, packed_8x_5bit_has_pair_eq,
    packed_8x_5bit_lane_eq_mask, packed_8x_5bit_pair_eq_mask, packed_12x_5bit_has_lane_eq,
    packed_12x_5bit_has_pair_eq, packed_12x_5bit_lane_eq_mask, packed_12x_5bit_pair_eq_mask,
    unpack_5bit_to_u8, unpack_packed_window_fixed64,
};
use crate::types::{MemberPos0, ModelAtomIdx0, Residue, State3Di};
use core::num::NonZeroU16;

pub mod ast;
pub mod catalog;
pub mod catalog_data;
pub mod evaluator;
pub mod metal_motifs;
pub mod parser;
pub mod shift_or;

pub use self::ast::*;
pub use self::catalog::{
    CuratedLiabilityMotifHit, CuratedLiabilityMotifId, CuratedMotifEntry,
    EUKARYOTIC_TRAFFICKING_SLIM_HANDLES, ExcisedFunctionalMotifHit, ExcisedFunctionalMotifId,
    LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS, MAX_SPANS_PER_MATCHED_MOTIF, MatchedCatalogMotifDto,
    MotifCatalogPageDto, MotifCatalogSource, MotifCategory, MotifTaxonScope, NamedMotifDto,
    PrositeCatalogEntry, ResolvedNamedMotif, filter_lookup_motifs_for_taxon,
    is_eukaryotic_trafficking_slim, is_high_frequency_catalog_motif,
    is_lookup_suppressed_degenerate_motif, mark_catalytic_and_cofactor_conserved_residues,
    resolve_named_motif, scan_curated_construct_liability_motifs,
    scan_excised_terminal_functional_motifs, scan_sequence_motifs, scan_sequence_motifs_in,
    search_motif_catalog, suggest_named_motifs,
};
pub use self::catalog_data::{CURATED_MOTIFS, PROSITE_BY_ID_INDEX, PROSITE_MOTIFS};
pub use self::evaluator::*;
pub use self::metal_motifs::{
    DenseCysThiolateCageWindow, MetalClusterStoichiometry, StructuralMetalMotifSpan,
    detect_dense_cys_thiolate_cages, extract_curated_structural_metal_clusters,
    has_canonical_fe_s_ligation_motif,
};
use self::parser::{
    MotifAlphabetMode, branch_terminal_lower_bounds, compute_branch_composition_bounds,
    compute_branch_electrostatic_bounds, detect_motif_dialect, expand_motif_alternations,
    parse_3di_branch_tokens, parse_sequence_branch_tokens,
};
use self::shift_or::{MultiBranchShiftOr, ShiftOrAutomaton};

#[cfg(test)]
mod proptest_oracle;
