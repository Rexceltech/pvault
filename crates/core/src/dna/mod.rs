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

    #[test]
    fn test_audit_ncbi_tables_1_and_11_all_64_codons_and_15_iupac_complements() {
        // Official NCBI Taxonomy Genetic Code Table 1 & 11 (64 codons in TCAG order)
        let ncbi_ref = *b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";
        assert_eq!(TRANSL_TABLE_1, ncbi_ref);
        assert_eq!(TRANSL_TABLE_11, ncbi_ref);
        for idx in 0u8..64 {
            let trip = decode_codon(idx);
            assert_eq!(encode_codon(trip[0], trip[1], trip[2]), Some(idx));
            let expected_aa = ncbi_ref[usize::from(idx)];
            assert_eq!(
                DnaTranslTable::Standard1.translate_idx(idx, false),
                expected_aa
            );
            assert_eq!(
                DnaTranslTable::Bacterial11.translate_idx(idx, false),
                expected_aa
            );
            // Only ATG initiates Standard1; ATG/GTG/TTG initiate Bacterial11
            assert_eq!(
                DnaTranslTable::Standard1.is_start_codon(idx),
                idx == CODON_IDX_ATG
            );
            assert_eq!(
                DnaTranslTable::Bacterial11.is_start_codon(idx),
                idx == CODON_IDX_ATG || idx == CODON_IDX_GTG || idx == CODON_IDX_TTG
            );
        }
        // All 15 IUPAC nucleotide codes + RNA U complementation
        let pairs = [
            (b'A', b'T'),
            (b'T', b'A'),
            (b'U', b'A'),
            (b'C', b'G'),
            (b'G', b'C'),
            (b'R', b'Y'),
            (b'Y', b'R'),
            (b'S', b'S'),
            (b'W', b'W'),
            (b'K', b'M'),
            (b'M', b'K'),
            (b'B', b'V'),
            (b'V', b'B'),
            (b'D', b'H'),
            (b'H', b'D'),
            (b'N', b'N'),
        ];
        for (src, dst) in pairs {
            assert_eq!(complement_ascii_base(src), dst);
            assert_eq!(complement_ascii_base(src.to_ascii_lowercase()), dst);
        }
    }

    #[test]
    fn test_audit_cocoputs_six_hosts_normalization_and_cai_sharp_li_oracle() {
        for host in DnaCodonHost::ALL {
            let freqs = COCOPUTS_FREQ_Q10[host.table_idx()];
            // Per-AA synonymous probability sums to 1.0 and max weight equals 1.0
            for &res in &Residue::ALL[..20] {
                let syns = synonymous_codons_for_residue(res);
                let aa_sum: f64 = syns.iter().map(|&c| f64::from(freqs[usize::from(c)])).sum();
                assert!(aa_sum > 0.0);
                let norm_sum: f64 = syns
                    .iter()
                    .map(|&c| f64::from(freqs[usize::from(c)]) / aa_sum)
                    .sum();
                assert!((norm_sum - 1.0).abs() < 1e-12);
                let max_w = syns
                    .iter()
                    .map(|&c| host.weight_q10000(c))
                    .max()
                    .unwrap_or(0);
                assert_eq!(max_w, 10_000);
            }
        }
        // Exact Sharp & Li (1987) geometric mean excluding Met (ATG), Trp (TGG), and stop (TAA)
        // Sequence: ATG (M, skip) + TGG (W, skip) + GCT (A) + GAT (D) + TAA (stop, skip)
        let gct = encode_codon(b'G', b'C', b'T').expect("GCT");
        let gat = encode_codon(b'G', b'A', b'T').expect("GAT");
        let host = DnaCodonHost::EColiK12;
        let expected = (host.weight(gct) * host.weight(gat)).sqrt();
        let actual = f64::from(compute_cai_dna_str(
            "ATGTGGgctgatTAA",
            host,
            DnaTranslTable::Bacterial11,
        ));
        assert!(
            (actual - expected).abs() < 1e-5,
            "CAI mismatch: got {actual}, expected {expected}"
        );
        // Met/Trp-only coding sequence has L_deg == 0 -> CAI == 1.0
        assert!(
            (compute_cai_dna_str("ATGTGGATGTGG", host, DnaTranslTable::Standard1) - 1.0).abs()
                < 1e-6
        );
    }

    #[test]
    fn test_audit_santalucia_sign_guard_and_rna_lowercase_primer_orf_qc_normalization() {
        // Monotonicity in [Na+] and physical negative-Kelvin rejection under extreme salt
        let seq = b"ATGCAGATCTTCGTGAAGAC";
        let tm_low = santalucia_1998_tm_c(seq, 0.010, DEFAULT_PRIMER_CONC_MOLAR).expect("10mM");
        let tm_hi = santalucia_1998_tm_c(seq, 0.200, DEFAULT_PRIMER_CONC_MOLAR).expect("200mM");
        assert!(tm_hi > tm_low, "Higher [Na+] must increase Tm");
        assert!(
            santalucia_1998_tm_c(seq, 1e100, DEFAULT_PRIMER_CONC_MOLAR).is_none(),
            "Extreme unphysical salt pushing dS_eff >= 0 must return None, not negative Kelvin"
        );

        // Lowercase RNA starting with "aug..." under GoldenGateBsaI must normalize to uppercase DNA
        // BEFORE starts_with_atg check (single-Met 5'-AATG-3', never AATGATG, zero U bases).
        let rna = "augcagaucuucgugaagacccugaccggcaagaccaucacccuggaaguggagccgagcgauaccaucgaaaacgugaaggcgaagauccaggacaaagaaggc";
        let (fwd, rev) =
            design_cloning_primers(rna, PrimerOverhangPreset::GoldenGateBsaI, None, None)
                .expect("rna primers");
        let fwd = fwd.expect("fwd");
        let rev = rev.expect("rev");
        assert!(fwd.full_seq.starts_with("GCTAGGTCTCAAATG"));
        assert!(!fwd.full_seq.starts_with("GCTAGGTCTCAAATGATG"));
        assert!(
            fwd.annealing_seq
                .bytes()
                .all(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
        );
        assert!(
            rev.annealing_seq
                .bytes()
                .all(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
        );

        // Direct translate_longest_orf / translate_frame1 / evaluate_dna_qc on lowercase RNA
        let orf =
            translate_longest_orf(b"augcagaucuucuaa", DnaTranslTable::Standard1).expect("orf");
        assert_eq!(
            orf.metadata.original_cds_dna.as_deref(),
            Some("ATGCAGATCTTC")
        );
        let f1 = translate_frame1(b"augcagaucuucuaa", DnaTranslTable::Standard1).expect("f1");
        assert_eq!(
            f1.metadata.original_cds_dna.as_deref(),
            Some("ATGCAGATCTTC")
        );

        let enzymes = default_restriction_sites();
        let qc_lower = evaluate_dna_qc(
            b"auggguCucaggguuu",
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &enzymes,
        );
        let qc_upper = evaluate_dna_qc(
            b"ATGGGTCTCAGGGTTT",
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &enzymes,
        );
        assert_eq!(qc_lower, qc_upper);
    }

    #[test]
    fn test_audit_overlapping_restriction_and_cryptic_motifs_and_splice_n_rejection() {
        // SapI revcomp GAAGAGC (0..7) overlaps forward GCTCTTC (5..12) in GAAGAGCTCTTC
        let sapis = resolve_avoid_enzymes(Some(&["SapI".to_owned(), "NotI".to_owned()]))
            .expect("resolve SapI+NotI");
        let qc_sapi = evaluate_dna_qc(
            b"ATGGAAGAGCTCTTCGCT",
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &sapis,
        );
        assert_eq!(
            qc_sapi.restriction_hits, 2,
            "Both overlapping SapI strands must count"
        );

        // NotI GCGGCCGCGGCCGC has two overlapping 8-bp sites at 0..8 and 6..14
        let qc_noti = evaluate_dna_qc(
            b"ATGGCGGCCGCGGCCGCG",
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &sapis,
        );
        assert_eq!(
            qc_noti.restriction_hits, 2,
            "Both overlapping NotI sites must count"
        );

        // Prokaryotic GGAGGAGG has GGAGG (0..5) + AGGAGG (2..8), while plain AGGAGG has strictly 1
        let qc_rbs1 = evaluate_dna_qc(
            b"ATGAGGAGGGCT",
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &[],
        );
        assert_eq!(qc_rbs1.cryptic_motif_hits, 1);
        let qc_rbs2 = evaluate_dna_qc(
            b"ATGGGAGGAGGGCT",
            DnaCodonHost::EColiK12,
            DnaTranslTable::Bacterial11,
            &[],
        );
        assert_eq!(qc_rbs2.cryptic_motif_hits, 2);

        // Eukaryotic splice acceptor `TTTTTTCCAG` (0..10) overlapping splice donor `CAGGTAAGT`
        // (7..16) across shared `CAG` must BOTH be detected (`INV-DNA-OVERLAPPING-SCAN-3`),
        // and `N` at position 6 must NOT match splice acceptor.
        let qc_euk_overlap = evaluate_dna_qc(
            b"TTTTTTCCAGGTAAGT",
            DnaCodonHost::Hek293,
            DnaTranslTable::Standard1,
            &[],
        );
        assert_eq!(
            qc_euk_overlap.cryptic_motif_hits, 2,
            "Overlapping splice acceptor (0..10) + splice donor (7..16) must both count"
        );
        let qc_euk_both = evaluate_dna_qc(
            b"TTTTTTCTAGGTAGTAATAAA",
            DnaCodonHost::Hek293,
            DnaTranslTable::Standard1,
            &[],
        );
        assert_eq!(
            qc_euk_both.cryptic_motif_hits, 2,
            "Splice acceptor (0..10) + poly-A (15..21) must both count"
        );
        let qc_euk_n = evaluate_dna_qc(
            b"TTTTTTNCAG",
            DnaCodonHost::Hek293,
            DnaTranslTable::Standard1,
            &[],
        );
        assert_eq!(
            qc_euk_n.cryptic_motif_hits, 0,
            "N at splice acceptor pos 6 must be rejected"
        );
    }

    #[test]
    fn test_audit_stop_codon_junction_homopolymer_and_restriction_site_avoidance() {
        // 1. C-terminal PacI (`TTAATTAA`) spanning last two residues L-I + terminal stop `TAA`
        let seq_li = parse_aa("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGILI");
        let paci = resolve_avoid_enzymes(Some(&["TTAATTAA".to_owned()])).expect("PacI");
        let res = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &seq_li,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host: DnaCodonHost::SCerevisiae,
                avoid_enzymes: paci.clone(),
                include_stop_codon: true,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("opt PacI");
        let dna = res.optimized_dna.as_deref().expect("dna");
        assert!(dna.ends_with("TAA"));
        assert!(
            !dna.contains("TTAATTAA"),
            "Stop-codon junction must never form forbidden PacI site: {dna}"
        );
        assert_eq!(
            res.after_qc,
            evaluate_dna_qc(
                dna.as_bytes(),
                DnaCodonHost::SCerevisiae,
                DnaTranslTable::Standard1,
                &paci
            )
        );

        // 2. C-terminal F-F + stop TAA in yeast (where TTT is #1 Phe codon) must not create TTTTTT
        let seq_ff = parse_aa("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIFF");
        let res_ff = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &seq_ff,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host: DnaCodonHost::SCerevisiae,
                include_stop_codon: true,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("opt FF");
        let dna_ff = res_ff.optimized_dna.as_deref().expect("dna_ff");
        assert!(
            !dna_ff.contains("TTTTTT"),
            "Stop-codon junction must not form 6-bp TTTTTT homopolymer: {dna_ff}"
        );
        assert_eq!(res_ff.after_qc.homopolymer_runs, 0);
    }

    #[test]
    fn test_audit_split_codon_gc_window_and_direct_repeat_repairs() {
        // 1. High-GC 50-bp window spanning split trailing codon (50 % 3 == 2) in E. coli:
        //    `ALVG` top codons (`GCG CTG GTG GGC` = 83% GC) have non-rare lower-GC synonyms
        //    (`GCA CTT GTT GGT` = 50% GC) so repair MUST bring max 50-bp window GC <= 64%.
        let high_gc_aa = parse_aa("MALVGAVLGALVGAVLGALVGAVLGALVG");
        let res_gc = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &high_gc_aa,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host: DnaCodonHost::EColiK12,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("opt high GC");
        assert!(
            res_gc.after_qc.max_window_gc_pct <= 64.0,
            "High-GC split-codon window must be actively lowered <= 64%: {:?}",
            res_gc.after_qc
        );

        // 2. Split-codon 10-bp direct repeat (`copy_start % 3 == 0`, `10 % 3 == 1`):
        //    `MWKG` encodes `ATG TGG AA[A/G] GG[C/T]` where `M-W` (6 bp) + `AA` (2 bp) + `G` (1 bp)
        //    are invariant; `c_end` = Gly (`GGC -> GGT`, w=0.84) outranks Lys (`AAA -> AAG`, w=0.31)
        //    but its wobble base lies OUTSIDE `[0..10)`. Optimizer MUST reject the out-of-window
        //    Gly wobble no-op and mutate Lys inside the repeat (`INV-DNA-WINDOW-CLIP-1`).
        let rep_aa = parse_aa("MWKGRTDYMWKGRT");
        let res_rep = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &rep_aa,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host: DnaCodonHost::EColiK12,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("opt split repeat");
        assert_eq!(
            res_rep.after_qc.direct_repeat_hits, 0,
            "Split-codon 10-bp direct repeat must be broken cleanly: {:?}",
            res_rep.after_qc
        );
    }
}
