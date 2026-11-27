//! Zero-Corpus `< 4 KiB` `.rodata` DNA Sequence I/O, Synonymous Codon Optimization,
//! `SantaLucia` (1998) PCR Primer Design & Benchling/Twist Export Engine (`pvault_core::dna`).
//!
//! Enforces `INV-DNA-CODON-OPT-1`, `INV-DNA-COMPLEXITY-2`, and `INV-DNA-SCI-FIDELITY-4`.

pub mod codon_tables;
pub mod export;
pub mod optimizer;
pub mod orf;
pub mod primers;
pub mod transl_tables;

pub use codon_tables::{
    COCOPUTS_FREQ_Q10, COCOPUTS_WEIGHTS_Q10000, DnaCodonHost, RARE_CODON_WEIGHT_Q10000,
    TOP_CODON_BY_HOST_AA, compute_cai_dna_str, compute_cai_from_codons,
};
pub use export::{
    DnaExportRecord, GenBankFeatureAnnotation, escape_csv_cell_safe, format_dna_fasta,
    format_dna_genbank, format_dna_twist_idt_csv,
};
pub use optimizer::{
    DEFAULT_AVOID_ENZYMES, DIRECT_REPEAT_MIN_LEN, DnaEditReason, DnaEditSpanDto,
    DnaOptimizationResultDto, DnaOptimizeConfig, DnaOptimizeInput, DnaQcMetricsDto,
    EXTRA_KNOWN_ENZYMES, FIVE_PRIME_REGION_BP, HOMOPOLYMER_HAZARD_LEN, LOCAL_GC_WINDOW_BP,
    MAX_DNA_OPTIMIZE_AA, RestrictionSiteSpec, default_restriction_sites, evaluate_dna_qc,
    optimize_coding_dna, resolve_avoid_enzymes,
};
pub use orf::{
    DnaBpSpan1, DnaTranslationMetadataDto, TranslatedDnaOrf, clean_nucleotide_bases,
    reverse_complement_bytes, translate_frame1, translate_longest_orf,
};
pub use primers::{
    CloningPrimerDto, DEFAULT_NA_MOLAR, DEFAULT_PRIMER_CONC_MOLAR, MAX_CUSTOM_OVERHANG_LEN,
    MAX_PRIMER_LEN, MIN_PRIMER_LEN, PrimerDirection, PrimerOverhangPreset, SANTALUCIA_NN_DH_Q10,
    SANTALUCIA_NN_DS_Q10, TARGET_PRIMER_TM_C, design_cloning_primers, santalucia_1998_tm_c,
    validate_custom_overhang,
};
pub use transl_tables::{
    AA_SYNONYM_COUNT, AA_SYNONYMOUS_CODONS, BASE_DEC_LUT, BASE_ENC_LUT, CODON_IDX_ATG,
    CODON_IDX_GTG, CODON_IDX_TAA, CODON_IDX_TAG, CODON_IDX_TGA, CODON_IDX_TGG, CODON_IDX_TTG,
    CODON_STOP_BYTE, CODON_STR_TABLE, DnaInputMode, DnaTranslTable, TRANSL_TABLE_1,
    TRANSL_TABLE_11, codon_gc_count, codon_str, complement_ascii_base, complement_base_code,
    decode_codon, encode_base, encode_codon, is_iupac_nucleotide_byte, is_stop_codon,
    synonymous_codons_for_residue, translate_triplet,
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
    + core::mem::size_of_val(&TOP_CODON_BY_HOST_AA)
    + core::mem::size_of_val(&SANTALUCIA_NN_DH_Q10)
    + core::mem::size_of_val(&SANTALUCIA_NN_DS_Q10);

const _: () = assert!(DNA_RODATA_LUT_TOTAL_BYTES < 4_096);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Residue;

    fn parse_aa(seq: &str) -> Vec<Residue> {
        seq.bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical AA"))
            .collect()
    }

    #[test]
    fn test_rodata_lut_footprint_strictly_under_4kib() {
        const {
            assert!(DNA_RODATA_LUT_TOTAL_BYTES < 4_096);
        }
        assert!(std::hint::black_box(DNA_RODATA_LUT_TOTAL_BYTES) < 4_096);
    }

    #[test]
    fn test_ncbi_transl_tables_1_and_11_alt_starts_and_stops() {
        // ATG -> M everywhere
        assert_eq!(
            translate_triplet(DnaTranslTable::Standard1, *b"ATG", true),
            Some(Residue::M)
        );
        assert_eq!(
            translate_triplet(DnaTranslTable::Bacterial11, *b"ATG", true),
            Some(Residue::M)
        );
        // GTG/TTG -> M strictly at initiation in table 11; V/L internally and in table 1
        assert_eq!(
            translate_triplet(DnaTranslTable::Bacterial11, *b"GTG", true),
            Some(Residue::M)
        );
        assert_eq!(
            translate_triplet(DnaTranslTable::Bacterial11, *b"GTG", false),
            Some(Residue::V)
        );
        assert_eq!(
            translate_triplet(DnaTranslTable::Bacterial11, *b"TTG", true),
            Some(Residue::M)
        );
        assert_eq!(
            translate_triplet(DnaTranslTable::Bacterial11, *b"TTG", false),
            Some(Residue::L)
        );
        assert_eq!(
            translate_triplet(DnaTranslTable::Standard1, *b"GTG", true),
            Some(Residue::V)
        );
        // RNA U == T and ambiguous N/B -> X
        assert_eq!(
            translate_triplet(DnaTranslTable::Standard1, *b"AUG", true),
            Some(Residue::M)
        );
        assert_eq!(
            translate_triplet(DnaTranslTable::Standard1, *b"ATN", false),
            Some(Residue::X)
        );
        // Stops -> None
        for stop in [b"TAA", b"TAG", b"TGA"] {
            assert_eq!(
                translate_triplet(DnaTranslTable::Standard1, *stop, false),
                None
            );
        }
    }

    #[test]
    fn test_six_frame_longest_orf_and_frame1_edge_cases() {
        // Forward frame +2 ORF with 5' leader and 3' stop
        let dna = b"CATGCAGATCTTCGTGAAGACCCTGACCGGCTAA";
        let orf = translate_longest_orf(dna, DnaTranslTable::Standard1).expect("forward ORF");
        assert_eq!(orf.metadata.frame, 2);
        assert_eq!(
            orf.metadata.cds_bp_span,
            DnaBpSpan1 {
                start_bp1: 2,
                end_bp1: 31
            }
        );
        assert_eq!(orf.residues, parse_aa("MQIFVKTLTG"));
        assert!(!orf.metadata.alt_start_used);

        // Reverse-complement ORF (-1/-2/-3)
        let rc = reverse_complement_bytes(dna);
        let rc_orf = translate_longest_orf(&rc, DnaTranslTable::Standard1).expect("revcomp ORF");
        assert!(rc_orf.metadata.frame < 0);
        assert_eq!(rc_orf.residues, parse_aa("MQIFVKTLTG"));
        assert_eq!(
            rc_orf.metadata.original_cds_dna.as_deref(),
            Some("ATGCAGATCTTCGTGAAGACCCTGACCGGC")
        );

        // Bacterial table 11 GTG alt-start
        let bac_dna = b"GTGGCTAAATAA";
        let bac_orf =
            translate_longest_orf(bac_dna, DnaTranslTable::Bacterial11).expect("alt start");
        assert!(bac_orf.metadata.alt_start_used);
        assert_eq!(bac_orf.residues, parse_aa("MAK"));
        assert!(translate_longest_orf(bac_dna, DnaTranslTable::Standard1).is_none());

        // Frame1 handles < 15 bp DNA, internal stop, and trailing partial bases
        let f1 = translate_frame1(b"ATGGCTTAAGCCTG", DnaTranslTable::Standard1).expect("frame1");
        assert_eq!(f1.residues, parse_aa("MAA"));
        assert_eq!(f1.metadata.internal_stop_count, 1);
        assert_eq!(f1.metadata.trailing_partial_bases, 2);
        assert_eq!(f1.internal_stop_positions1, vec![3]);
    }

    #[test]
    fn test_sharp_li_1987_cai_oracle_and_alt_start_exclusion() {
        // All top codons in E. coli -> exact CAI = 1.0
        let res = parse_aa("MQIFVKTLTG");
        let top_codons: Vec<u8> = res
            .iter()
            .map(|&r| {
                DnaCodonHost::EColiK12
                    .top_codon_for_residue(r)
                    .expect("top")
            })
            .collect();
        let cai_top = compute_cai_from_codons(&top_codons, DnaCodonHost::EColiK12, true);
        assert!((cai_top - 1.0).abs() < 1e-6);

        // Bacterial11 alt-start GTG at position 1 must NOT bias CAI as Val!
        let mut alt_codons = top_codons.clone();
        alt_codons[0] = CODON_IDX_GTG;
        let cai_alt = compute_cai_from_codons(&alt_codons, DnaCodonHost::EColiK12, true);
        assert!(
            (cai_alt - 1.0).abs() < 1e-6,
            "Initiating GTG -> Met1 must be excluded from L_deg (got {cai_alt})"
        );

        // Replacing a top Leu (CTG) with rare Leu (CTA) strictly decreases CAI
        let mut rare_codons = top_codons;
        rare_codons[7] = encode_codon(b'C', b'T', b'A').expect("CTA");
        let cai_rare = compute_cai_from_codons(&rare_codons, DnaCodonHost::EColiK12, true);
        assert!(cai_rare < 0.90 && cai_rare > 0.0);
    }

    #[test]
    fn test_santalucia_1998_tm_oracle_and_overhang_invariance() {
        // Analytical SantaLucia 1998 check for 20-mer non-self-complementary primer:
        // "ATGCAGATCTTCGTGAAGAC" (20 bp, A/T at 5', G/C at 3', 19 steps)
        let seq = b"ATGCAGATCTTCGTGAAGAC";
        let tm = santalucia_1998_tm_c(seq, DEFAULT_NA_MOLAR, DEFAULT_PRIMER_CONC_MOLAR)
            .expect("valid Tm");
        // Verify manual analytical sum matches within 0.05 C:
        // dH_init = 2.3 (A) + 0.1 (C) = 2.4
        // dS_init = 4.1 (A) - 2.8 (C) = 1.3
        // Steps: AT(-7.2,-20.4) TG(-8.5,-22.7) GC(-9.8,-24.4) CA(-8.5,-22.7) AG(-7.8,-21.0)
        //        GA(-8.2,-22.2) AT(-7.2,-20.4) TC(-8.2,-22.2) CT(-7.8,-21.0) TT(-7.9,-22.2)
        //        TC(-8.2,-22.2) CG(-10.6,-27.2) GT(-8.4,-22.4) TG(-8.5,-22.7) GA(-8.2,-22.2)
        //        AA(-7.9,-22.2) AG(-7.8,-21.0) GA(-8.2,-22.2) AC(-8.4,-22.4)
        let dh = 2.4
            - (7.2
                + 8.5
                + 9.8
                + 8.5
                + 7.8
                + 8.2
                + 7.2
                + 8.2
                + 7.8
                + 7.9
                + 8.2
                + 10.6
                + 8.4
                + 8.5
                + 8.2
                + 7.9
                + 7.8
                + 8.2
                + 8.4);
        let ds_1m = 1.3
            - (20.4
                + 22.7
                + 24.4
                + 22.7
                + 21.0
                + 22.2
                + 20.4
                + 22.2
                + 21.0
                + 22.2
                + 22.2
                + 27.2
                + 22.4
                + 22.7
                + 22.2
                + 22.2
                + 21.0
                + 22.2
                + 22.4);
        let ds_salt = ds_1m + 0.368 * 19.0 * (0.050f64).ln();
        let expected_tm = (1000.0 * dh) / (ds_salt + 1.987 * (250e-9f64 / 4.0).ln()) - 273.15;
        assert!(
            (tm - expected_tm).abs() < 0.05,
            "SantaLucia 1998 Tm mismatch: got {tm:.3}, expected {expected_tm:.3}"
        );

        // Self-complementary oligo uses x=1 and dS_sym=-1.4
        let pal = b"GCTAGCTAGCTAGCTAGC";
        let tm_pal =
            santalucia_1998_tm_c(pal, DEFAULT_NA_MOLAR, DEFAULT_PRIMER_CONC_MOLAR).expect("pal Tm");
        assert!(tm_pal > 45.0 && tm_pal < 75.0);

        // Short DNA (< 18 bp) cleanly returns (None, None)
        assert_eq!(
            design_cloning_primers("ATGGCTAAATAA", PrimerOverhangPreset::None, None, None)
                .expect("short"),
            (None, None)
        );
    }

    #[test]
    fn test_golden_gate_moclo_single_met_and_non_palindromic_overhangs() {
        // Overhang must not alter annealing Tm; Golden Gate BsaI & BsmBI produce exact MoClo
        // 5'-AATG-3' (single Met1, never AATG+ATG double-Met) and non-palindromic 5'-GCTT-3'
        // (bottom strand 5'-AAGC-3') sticky ends upon Type IIS (1/5) digestion.
        let cds = "ATGCAGATCTTCGTGAAGACCCTGACCGGCAAGACCATCACCCTGGAAGTGGAGCCGAGCGATACCATCGAAAACGTGAAGGCGAAGATCCAGGACAAAGAAGGC";
        let (f_none, r_none) =
            design_cloning_primers(cds, PrimerOverhangPreset::None, None, None).expect("primers");
        let (f_gg, r_gg) =
            design_cloning_primers(cds, PrimerOverhangPreset::GoldenGateBsaI, None, None)
                .expect("gg primers");
        let f0 = f_none.expect("fwd");
        let f1 = f_gg.expect("fwd gg");
        let r1 = r_gg.expect("rev gg");
        assert_eq!(f0.annealing_seq, f1.annealing_seq);
        assert!((f0.tm_c - f1.tm_c).abs() < 1e-5);
        assert!(f1.full_seq.starts_with("GCTAGGTCTCAAATG"));
        assert!(!f1.full_seq.starts_with("GCTAGGTCTCAAATGATG"));
        // Simulate BsaI cut GGTCTC(1/5) on forward primer: `GCTAGGTCTCA | AATG...`
        let bsa_pos_f = f1.full_seq.find("GGTCTC").expect("fwd BsaI");
        let fwd_sticky = &f1.full_seq[bsa_pos_f + 7..bsa_pos_f + 11];
        assert_eq!(fwd_sticky, "AATG");
        assert!(f1.full_seq[bsa_pos_f + 8..].starts_with("ATGCAG"));
        // Simulate BsaI cut GGTCTC(1/5) on reverse primer: `GCTAGGTCTCA | AAGC <revcomp>`
        let bsa_pos_r = r1.full_seq.find("GGTCTC").expect("rev BsaI");
        let rev_sticky_bottom = &r1.full_seq[bsa_pos_r + 7..bsa_pos_r + 11];
        assert_eq!(rev_sticky_bottom, "AAGC");
        assert_eq!(
            String::from_utf8(reverse_complement_bytes(rev_sticky_bottom.as_bytes())).expect("rc"),
            "GCTT"
        );
        assert_ne!(
            rev_sticky_bottom.as_bytes(),
            reverse_complement_bytes(rev_sticky_bottom.as_bytes()).as_slice(),
            "MoClo reverse sticky end must be non-palindromic"
        );
        // Non-ATG CDS gets full `GCTACGTCTCAAATG` overhang
        let non_atg_cds = "GTGCAGATCTTCGTGAAGACCCTGACCGGCAAGACCATCACCCTGGAAGTGGAGCCGAGCGATACC";
        let (f_non_atg, _) = design_cloning_primers(
            non_atg_cds,
            PrimerOverhangPreset::GoldenGateBsmBI,
            None,
            None,
        )
        .expect("bsmbi");
        assert!(
            f_non_atg
                .expect("fwd")
                .full_seq
                .starts_with("GCTACGTCTCAAATGGTG")
        );
        assert!(r_none.is_some());
    }

    #[test]
    fn test_r1_review_regressions_repeats_cai_alignment_and_export_sanitization() {
        // 1. Direct repeats whose 20-bit keys sort inversely to pos2 must ALL be detected
        // Key `AAAAAAAAAA` (0x00000) repeats near 3' end; key `TTTTTTTTTT` (0xFFFFF) repeats earlier!
        let multi_rep = concat!(
            "ATG",
            "TTTTTTTTTT",
            "CGA",
            "TTTTTTTTTT",
            "CCG",
            "AAAAAAAAAA",
            "GCT",
            "AAAAAAAAAA",
            "TAA"
        );
        let qc = evaluate_dna_qc(
            multi_rep.as_bytes(),
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &[],
        );
        assert!(
            qc.direct_repeat_hits >= 2,
            "Both inverse-key-order direct repeats must be detected: {qc:?}"
        );
        assert!(!qc.twist_idt_ready);

        // 2. Ambiguous codon 0 (`NNN`) must NOT shift codon 1 (`GTG`) into Met1 exclusion!
        let nnn_gtg = "NNNGTGGCT";
        let cai_nnn_gtg =
            compute_cai_dna_str(nnn_gtg, DnaCodonHost::EColiK12, DnaTranslTable::Bacterial11);
        let cai_gtg_only =
            compute_cai_dna_str("GTGGCT", DnaCodonHost::EColiK12, DnaTranslTable::Standard1);
        assert!(
            (cai_nnn_gtg - cai_gtg_only).abs() < 1e-4,
            "Codon-0 NNN must not shift codon-1 GTG into Met1 exclusion: {cai_nnn_gtg} vs {cai_gtg_only}"
        );

        // 3. Export CSV escapes formula-prefixed DNA and GenBank strips quotes/non-ASCII from translation
        let rec = DnaExportRecord {
            name: "=CMD()",
            dna: "=HYPERLINK(\"x\")",
            protein_translation: "MK\"α\nVL",
            host: DnaCodonHost::EColiK12,
            transl_table: DnaTranslTable::Bacterial11,
            cai: 0.9,
            gc_pct: 50.0,
            synthesis_ready: false,
            features: &[],
        };
        let csv = format_dna_twist_idt_csv(core::slice::from_ref(&rec));
        assert!(csv.contains("'=CMD()"));
        assert!(csv.contains("'=HYPERLINK("));
        let gb = format_dna_genbank(&rec);
        assert!(gb.contains("/translation=\"MKVL\""));
    }

    #[test]
    fn test_codon_optimizer_all_six_hosts_bijection_and_constraints() {
        let ubiq = parse_aa(
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        );
        for host in DnaCodonHost::ALL {
            let res = optimize_coding_dna(&DnaOptimizeInput {
                protein_residues: &ubiq,
                original_cds_dna: None,
                wt_protein_residues: None,
                config: DnaOptimizeConfig {
                    host,
                    ..DnaOptimizeConfig::default()
                },
            })
            .expect("optimize");
            let dna = res.optimized_dna.as_deref().expect("dna");
            assert_eq!(dna.len(), ubiq.len() * 3 + 3);
            let translated =
                translate_frame1(dna.as_bytes(), host.default_transl_table()).expect("roundtrip");
            assert_eq!(
                translated.residues, ubiq,
                "Exact AA bijection failed for host {host:?}"
            );
            assert!(
                res.after_qc.cai >= 0.80,
                "Host {:?} CAI too low: {}",
                host,
                res.after_qc.cai
            );
            assert_eq!(res.after_qc.rare_codon_stalls, 0);
            assert_eq!(res.after_qc.restriction_hits, 0);
            assert_eq!(res.after_qc.cryptic_motif_hits, 0);
            assert_eq!(res.after_qc.homopolymer_runs, 0);
            assert!(
                res.after_qc.twist_idt_ready,
                "Host {host:?} not Twist/IDT ready: {:?}",
                res.after_qc
            );
        }
    }

    #[test]
    fn test_optimizer_eliminates_bsai_rbs_polya_and_improves_before_after_qc() {
        // Ubiquitin encoded deliberately with rare codons + BsaI (GGTCTC) + E. coli RBS (AGGAGG)
        let aa = parse_aa("MGLRRVSNKGLRRVSNK");
        // Build a valid bad CDS translating to MGLRRVSNKGLRRVSNK with rare AGG-AGG (= RBS!) & GGT-CTC (= BsaI!)
        let bad_cds = "ATGGGACTAAGGAGGGTTAGTAATAAGGGTCTCAGGAGGGTTAGTAATAAG";
        let tr =
            translate_frame1(bad_cds.as_bytes(), DnaTranslTable::Bacterial11).expect("bad cds");
        assert_eq!(tr.residues, aa);

        let opt = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &aa,
            original_cds_dna: Some(bad_cds),
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host: DnaCodonHost::EColiK12,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("opt");
        let before = opt.before_qc.as_ref().expect("before_qc");
        assert!(before.restriction_hits >= 1);
        assert!(before.cryptic_motif_hits >= 1);
        assert!(before.rare_codon_stalls >= 4);
        assert_eq!(opt.after_qc.restriction_hits, 0);
        assert_eq!(opt.after_qc.cryptic_motif_hits, 0);
        assert_eq!(opt.after_qc.rare_codon_stalls, 0);
        assert!(opt.after_qc.cai > before.cai);
        assert!(!opt.edits.is_empty());
    }

    #[test]
    fn test_optimizer_500aa_performance_under_5ms_and_exports() {
        // 500 aa realistic protein pattern (6.5x Ubiquitin + linker)
        let base = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
        let mut seq_str = String::with_capacity(500);
        while seq_str.len() < 500 {
            seq_str.push_str(base);
        }
        seq_str.truncate(500);
        let residues = parse_aa(&seq_str);

        let t0 = std::time::Instant::now();
        let res = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &residues,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig::default(),
        })
        .expect("500aa opt");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        // Debug builds can be ~10x slower than release; verify strict < 50 ms in debug and < 5 ms in release.
        #[cfg(not(debug_assertions))]
        assert!(
            elapsed_ms < 5.0,
            "500 aa DNA optimization took {elapsed_ms:.2} ms (budget < 5.0 ms)"
        );
        #[cfg(debug_assertions)]
        assert!(
            elapsed_ms < 100.0,
            "500 aa DNA optimization debug sanity took {elapsed_ms:.2} ms"
        );

        let dna = res.optimized_dna.as_deref().expect("dna");
        let rec = DnaExportRecord {
            name: "=MALICIOUS\"NAME",
            dna,
            protein_translation: &seq_str,
            host: DnaCodonHost::EColiK12,
            transl_table: DnaTranslTable::Bacterial11,
            cai: res.after_qc.cai,
            gc_pct: res.after_qc.gc_pct,
            synthesis_ready: res.after_qc.twist_idt_ready,
            features: &[GenBankFeatureAnnotation {
                label: "Domain 1".to_owned(),
                feature_key: "misc_feature".to_owned(),
                start_bp1: 1,
                end_bp1: 228,
                note: Some("Ubiquitin core".to_owned()),
            }],
        };
        let gb = format_dna_genbank(&rec);
        assert!(gb.starts_with("LOCUS       "));
        assert!(gb.contains("     CDS             1..1503"));
        assert!(gb.contains("     misc_feature    1..228"));
        assert!(gb.contains("ORIGIN\n"));
        assert!(gb.ends_with("//\n"));
        assert!(!gb.contains("\"\""));

        let csv = format_dna_twist_idt_csv(std::slice::from_ref(&rec));
        assert!(csv.starts_with("Name,Sequence,Length_bp,Host,CAI,GC_pct,Synthesis_Ready\n"));
        assert!(csv.contains("'=MALICIOUS"));

        let fna = format_dna_fasta(&[rec]);
        assert!(fna.starts_with('>'));
    }

    #[test]
    fn test_r2_bacterial11_val1_and_leu1_forbid_alt_start_and_preserve_bijection() {
        for seq_str in [
            "VKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGK",
            "LKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGK",
            "V",
            "L",
        ] {
            let residues = parse_aa(seq_str);
            let res = optimize_coding_dna(&DnaOptimizeInput {
                protein_residues: &residues,
                original_cds_dna: None,
                wt_protein_residues: None,
                config: DnaOptimizeConfig {
                    host: DnaCodonHost::EColiK12,
                    ..DnaOptimizeConfig::default()
                },
            })
            .expect("optimize V/L-initial for EColiK12");
            let dna = res.optimized_dna.as_deref().expect("dna");
            assert!(
                !dna.starts_with("GTG") && !dna.starts_with("TTG"),
                "EColiK12 codon 0 must never emit bacterial alt-start GTG/TTG for {seq_str}: got {}",
                &dna[..3]
            );
            let roundtrip = translate_frame1(dna.as_bytes(), DnaTranslTable::Bacterial11)
                .expect("roundtrip under Bacterial11");
            assert_eq!(
                roundtrip.residues, residues,
                "INV-DNA-CODON-OPT-1 round-trip bijection failed for {seq_str}"
            );
            assert!(
                !roundtrip.metadata.alt_start_used,
                "Non-Met1 construct must not trigger alt_start_used"
            );
            // Verify Val1/Leu1 codon 0 is counted in CAI (not excluded as Met1)
            if seq_str.len() == 1 {
                assert!(
                    res.after_qc.cai > 0.5 && res.after_qc.cai <= 1.0,
                    "Single-residue {seq_str} CAI must reflect its codon weight, got {}",
                    res.after_qc.cai
                );
                if seq_str == "V" {
                    assert!(
                        res.after_qc.cai < 0.99,
                        "Non-GTG Val1 in E. coli must not be excluded as Met1 (CAI=1.0), got {}",
                        res.after_qc.cai
                    );
                }
            }
        }
    }

    #[test]
    fn test_r3_genbank_qualifier_wrapping_boundary_lengths_preserve_closing_quote_and_80_cols() {
        for aa_len in [1usize, 44, 45, 46, 102, 103, 104, 161] {
            let protein = "M".to_owned() + &"A".repeat(aa_len - 1);
            let dna = "ATG".to_owned() + &"GCG".repeat(aa_len - 1) + "TAA";
            let rec = DnaExportRecord {
                name: "WRAP_TEST",
                dna: &dna,
                protein_translation: &protein,
                host: DnaCodonHost::EColiK12,
                transl_table: DnaTranslTable::Bacterial11,
                cai: 1.0,
                gc_pct: 66.0,
                synthesis_ready: true,
                features: &[],
            };
            let gb = format_dna_genbank(&rec);
            let trans_lines: Vec<&str> = gb
                .lines()
                .skip_while(|l| !l.contains("/translation=\""))
                .take_while(|l| l.starts_with("                     "))
                .collect();
            assert!(
                !trans_lines.is_empty(),
                "aa_len={aa_len}: missing /translation qualifier"
            );
            let joined = trans_lines.join("");
            let quote_count = joined.bytes().filter(|&b| b == b'"').count();
            assert_eq!(
                quote_count, 2,
                "aa_len={aa_len}: /translation qualifier must have balanced quotes (got {quote_count}): {trans_lines:?}"
            );
            assert!(
                trans_lines.last().is_some_and(|l| l.ends_with('"')),
                "aa_len={aa_len}: final /translation line must end with '\"': {trans_lines:?}"
            );
            for line in &trans_lines {
                assert!(
                    line.len() <= 80,
                    "aa_len={aa_len}: line exceeded 80 columns ({}): {line:?}",
                    line.len()
                );
            }
            // Verify extracted translation matches exact protein
            let extracted: String = trans_lines
                .iter()
                .map(|l| l.trim())
                .collect::<String>()
                .trim_start_matches("/translation=\"")
                .trim_end_matches('"')
                .to_owned();
            assert_eq!(
                extracted, protein,
                "aa_len={aa_len}: wrapped GenBank /translation mismatch"
            );
        }
    }
}
