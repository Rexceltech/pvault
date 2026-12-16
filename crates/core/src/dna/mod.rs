//! Zero-Corpus `< 4 KiB` `.rodata` DNA Sequence I/O, Synonymous Codon Optimization,
//! `SantaLucia` (1998) PCR Primer Design & Gene-Synthesis Export Engine (`pvault_core::dna`).
//!
//! Enforces `INV-DNA-CODON-OPT-1`, `INV-DNA-COMPLEXITY-2`, and `INV-DNA-SCI-FIDELITY-4`.

pub mod codon_tables;
pub mod export;
pub mod optimizer;
pub mod orf;
pub mod primers;
pub mod transl_tables;

pub use codon_tables::{
    CAI_WEIGHTS_Q10000, COCOPUTS_FREQ_Q10, COCOPUTS_WEIGHTS_Q10000, CaiReferenceBasis,
    DnaCodonHost, HEG_WEIGHTS_Q10000, RARE_CODON_WEIGHT_Q10000, TOP_CODON_BY_HOST_AA,
    compute_cai_dna_str, compute_cai_from_codons,
};
pub use export::{
    DnaExportRecord, GenBankFeatureAnnotation, escape_csv_cell_safe, format_dna_fasta,
    format_dna_genbank, format_dna_order_csv,
};
pub use optimizer::{
    DEFAULT_AVOID_ENZYMES, DIRECT_REPEAT_GLOBAL_MIN_LEN, DIRECT_REPEAT_LOCAL_WINDOW_BP,
    DIRECT_REPEAT_MIN_LEN, DnaEditReason, DnaEditSpanDto, DnaOptimizationResultDto,
    DnaOptimizeConfig, DnaOptimizeInput, DnaQcMetricsDto, EXTRA_KNOWN_ENZYMES,
    FIVE_PRIME_REGION_BP, HOMOPOLYMER_HAZARD_LEN, LOCAL_GC_WINDOW_BP, MAX_DNA_OPTIMIZE_AA,
    RestrictionSiteSpec, collect_unresolved_qc_hazard_codon_spans, default_restriction_sites,
    evaluate_dna_qc, optimize_coding_dna, resolve_avoid_enzymes,
};
pub use orf::{
    CleanedNucleotideInput, DnaBpSpan1, DnaOrfCoverageSummary, DnaReadingFrame,
    DnaTranslationMetadataDto, ForwardMissingAtgEvidence, PrematureStopTruncation,
    ProkaryoticAltStartCodon, ReverseStrandOrfNote, SkippedProkaryoticAltStart, StrictCdsError,
    TranslatedDnaOrf, clean_nucleotide_bases, reverse_complement_bytes,
    translate_fail_closed_longest_orf, translate_frame1, translate_longest_orf,
    translate_strict_frame1_cds,
};
pub use primers::{
    CloningPrimerDto, DEFAULT_NA_MOLAR, DEFAULT_PCR_MG_MOLAR, DEFAULT_PRIMER_CONC_MOLAR,
    DuplexAnnealingMode, MAX_CUSTOM_OVERHANG_LEN, MAX_PRIMER_LEN, MAX_PRIMER_TM_DIFF_C,
    MIN_PRIMER_LEN, PcrBufferConditions, PrimerDirection, PrimerOverhangPreset,
    SANTALUCIA_NN_DH_Q10, SANTALUCIA_NN_DS_Q10, TARGET_PRIMER_TM_C, design_cloning_primers,
    owczarzy_2008_tm_c, primer_has_low_complexity_or_tandem_repeat, santalucia_1998_tm_c,
    validate_custom_overhang,
};
use transl_tables::{
    AA_SYNONYM_COUNT, AA_SYNONYMOUS_CODONS, BASE_DEC_LUT, BASE_ENC_LUT, CODON_STR_TABLE,
    TRANSL_TABLE_1, TRANSL_TABLE_11,
};
pub use transl_tables::{
    DnaInputMode, DnaTranslTable, codon_str, is_iupac_nucleotide_byte, translate_triplet,
};

// Compile-time `< 4 KiB` total `.rodata` LUT ceiling (`INV-DNA-CODON-OPT-1`).
const DNA_RODATA_LUT_TOTAL_BYTES: usize = core::mem::size_of_val(&BASE_ENC_LUT)
    + core::mem::size_of_val(&BASE_DEC_LUT)
    + core::mem::size_of_val(&TRANSL_TABLE_1)
    + core::mem::size_of_val(&TRANSL_TABLE_11)
    + core::mem::size_of_val(&CODON_STR_TABLE)
    + core::mem::size_of_val(&AA_SYNONYMOUS_CODONS)
    + core::mem::size_of_val(&AA_SYNONYM_COUNT)
    + core::mem::size_of_val(&COCOPUTS_FREQ_Q10)
    + core::mem::size_of_val(&COCOPUTS_WEIGHTS_Q10000)
    + core::mem::size_of_val(&HEG_WEIGHTS_Q10000)
    + core::mem::size_of_val(&CAI_WEIGHTS_Q10000)
    + core::mem::size_of_val(&TOP_CODON_BY_HOST_AA)
    + core::mem::size_of_val(&SANTALUCIA_NN_DH_Q10)
    + core::mem::size_of_val(&SANTALUCIA_NN_DS_Q10);

const _: () = assert!(DNA_RODATA_LUT_TOTAL_BYTES < 4_096);

#[cfg(test)]
mod tests;
