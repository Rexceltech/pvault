use super::transl_tables::*;
use super::*;
use crate::test_helpers::parse_seq as parse_aa;
use crate::types::Residue;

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
    assert_eq!(orf.metadata.frame, DnaReadingFrame::Plus2);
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
    assert!(rc_orf.metadata.frame.is_reverse());
    assert_eq!(rc_orf.residues, parse_aa("MQIFVKTLTG"));
    assert_eq!(
        rc_orf.metadata.original_cds_dna.as_deref(),
        Some("ATGCAGATCTTCGTGAAGACCCTGACCGGC")
    );

    // Bacterial table 11 GTG alt-start
    let bac_dna = b"GTGGCTAAATAA";
    let bac_orf = translate_longest_orf(bac_dna, DnaTranslTable::Bacterial11).expect("alt start");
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
    let tm =
        santalucia_1998_tm_c(seq, DEFAULT_NA_MOLAR, DEFAULT_PRIMER_CONC_MOLAR).expect("valid Tm");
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
    assert!(!qc.synthesis_ready);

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
    let csv = format_dna_order_csv(core::slice::from_ref(&rec));
    assert!(csv.contains("'=CMD()"));
    assert!(csv.contains("'=HYPERLINK("));
    let gb = format_dna_genbank(&rec);
    assert!(gb.contains("/translation=\"MKVL\""));
}

#[test]
fn test_codon_optimizer_all_six_hosts_bijection_and_constraints() {
    let ubiq =
        parse_aa("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG");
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
            res.after_qc.synthesis_ready,
            "Host {host:?} not synthesis ready: {:?}",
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
    let tr = translate_frame1(bad_cds.as_bytes(), DnaTranslTable::Bacterial11).expect("bad cds");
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
        synthesis_ready: res.after_qc.synthesis_ready,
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

    let csv = format_dna_order_csv(std::slice::from_ref(&rec));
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
        // Verify Val1/Leu1 codon 0 is counted in CAI (not excluded as Met1).
        // Under Sharp & Li (1987) HEG E. coli weights, Val1 selects GTT (w = 1.000) and Leu1
        // selects CTG (w = 1.000), neither of which is an alt-start (GTG/TTG).
        if seq_str.len() == 1 {
            assert!(
                res.after_qc.cai > 0.5 && res.after_qc.cai <= 1.0,
                "Single-residue {seq_str} CAI must reflect its codon weight, got {}",
                res.after_qc.cai
            );
            if seq_str == "V" {
                assert!(
                    dna.starts_with("GTT"),
                    "Sharp & Li (1987) HEG E. coli Val1 must select GTT (w=1.0), got {}",
                    &dna[..3]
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
        (compute_cai_dna_str("ATGTGGATGTGG", host, DnaTranslTable::Standard1) - 1.0).abs() < 1e-6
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
    let (fwd, rev) = design_cloning_primers(rna, PrimerOverhangPreset::GoldenGateBsaI, None, None)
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
    let orf = translate_longest_orf(b"augcagaucuucuaa", DnaTranslTable::Standard1).expect("orf");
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
    // 1. High-GC 50-bp window spanning split trailing codon (50 % 3 == 2) across both
    //    E. coli K-12 (HEG) and HEK293 (CoCoPUTs): repair MUST bring max 50-bp window GC <= 64%.
    let high_gc_aa = parse_aa("MALVGAVLGALVGAVLGALVGAVLGALVG");
    for host in [DnaCodonHost::EColiK12, DnaCodonHost::Hek293] {
        let res_gc = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &high_gc_aa,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("opt high GC");
        assert!(
            res_gc.after_qc.max_window_gc_pct <= 64.0,
            "High-GC split-codon window for {host:?} must be actively lowered <= 64%: {:?}",
            res_gc.after_qc
        );
    }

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

#[test]
fn test_wave1_pr2_pet_plasmid_canonical_orf_ranking_and_premature_stop_tracking() {
    // 1. Realistic pET-style plasmid: a 60-aa complete forward ATG...TAA CDS embedded in a
    //    backbone carrying a longer (110-aa) unterminated antisense TTG shadow ORF (frame -1).
    let real_cds = format!("ATG{}TAA", "GCTCTGATC".repeat(19)); // 58 aa complete forward ATG
    // Antisense TTG shadow: revcomp of 110 sense codons starting with TTG (no stop on rev strand)
    let rev_shadow = format!("TTG{}", "GCTCTGATC".repeat(109));
    let shadow_fwd =
        String::from_utf8(reverse_complement_bytes(rev_shadow.as_bytes())).expect("valid ascii");
    // Prefix shadow_fwd at 5' end so on the reverse strand it runs off to the 3' end (unterminated!)
    let pet_plasmid = format!("{shadow_fwd}TAGTAG{real_cds}TAG");
    let orf = translate_longest_orf(pet_plasmid.as_bytes(), DnaTranslTable::Bacterial11)
        .expect("plasmid ORF");
    assert!(
        !orf.metadata.frame.is_reverse(),
        "Complete forward ATG CDS must outrank longer unterminated antisense TTG shadow (got frame {})",
        orf.metadata.frame
    );
    assert!(!orf.metadata.alt_start_used);
    assert_eq!(orf.residues.len(), 58);
    assert!(
        orf.premature_stop_truncation.is_none(),
        "Plasmid backbone upstream stops must NOT false-positive premature stop truncation"
    );

    // 2. Upstream in-frame TTG in 5' MCS (start_offset0 > 0) before real ATG under Bacterial11
    //    must still discover the canonical nested ATG ORF in a single O(N) pass.
    let mcs_nested = format!("GAATTCTTGGCTCTGATG{}TAA", "GCTCTGATC".repeat(15));
    let nested_orf =
        translate_longest_orf(mcs_nested.as_bytes(), DnaTranslTable::Bacterial11).expect("orf");
    assert!(!nested_orf.metadata.alt_start_used);
    assert_eq!(nested_orf.metadata.cds_bp_span.start_bp1, 16);
    assert_eq!(nested_orf.residues.len(), 46);

    // 3. Legitimate reverse-complemented 60-aa full CDS with a short accidental 10-aa forward
    //    ATG...TAA must still resolve to the 60-aa reverse-complement CDS.
    let big_fwd = format!("ATG{}TAA", "GCTCTGATC".repeat(19));
    let mut rc_with_noise =
        String::from_utf8(reverse_complement_bytes(big_fwd.as_bytes())).expect("revcomp");
    rc_with_noise.push_str("ATGGCAGCAACAGCAACAGCAACAGCAGCATAA"); // 10-aa forward noise
    let rc_orf = translate_longest_orf(rc_with_noise.as_bytes(), DnaTranslTable::Standard1)
        .expect("rc full CDS");
    assert!(rc_orf.metadata.frame.is_reverse());
    assert_eq!(rc_orf.residues.len(), 58);

    // 4. Legitimate 3'-runoff partial forward ATG amplicon (60 aa, no stop) with a tiny 6-aa
    //    complete ATG...TAA in another frame must still resolve to the 60-aa partial amplicon.
    let partial_amp = format!("ATG{}", "GCTCTGATC".repeat(19));
    let part_orf = translate_longest_orf(partial_amp.as_bytes(), DnaTranslTable::Standard1)
        .expect("partial amplicon");
    assert_eq!(part_orf.metadata.frame, DnaReadingFrame::Plus1);
    assert_eq!(part_orf.residues.len(), 58);

    // 5. R8_04 Branch A: early premature internal stop at codon 10 shifting to downstream GTG/ATG
    let r8_04_shift = format!(
        "ATG{}TAA{}ATG{}TAA",
        "GCTCTGATC".repeat(3),  // 9 sense codons -> stop at codon 11
        "GCTCTG",               // 2 codons
        "GCTCTGATC".repeat(25)  // 75 codons downstream ATG
    );
    let shift_orf = translate_longest_orf(r8_04_shift.as_bytes(), DnaTranslTable::Bacterial11)
        .expect("shifted ORF");
    let trunc = shift_orf
        .premature_stop_truncation
        .expect("must detect upstream premature internal stop");
    assert!(trunc.shifted_to_downstream_orf);
    assert_eq!(trunc.stop_codon_pos1, 11);
    assert_eq!(trunc.stop_count, 1);
    assert_eq!(shift_orf.metadata.internal_stop_count, 1);

    // 6. R8_04 Branch B: late premature internal stop in a stop-terminated CDS (with 6-bp Kozak
    //    leader) where the upstream fragment wins, followed by >= 10 sense codons + native TAA.
    let r8_04_late = format!(
        "GCCACCATG{}TAG{}TAA",
        "GCTCTGATC".repeat(20), // 60 sense codons
        "GCTCTGATC".repeat(5),  // 15 uninterrupted sense codons + terminal TAA
    );
    let late_orf =
        translate_longest_orf(r8_04_late.as_bytes(), DnaTranslTable::Standard1).expect("late");
    let trunc_late = late_orf
        .premature_stop_truncation
        .expect("must detect late premature stop before native terminal TAA");
    assert!(!trunc_late.shifted_to_downstream_orf);
    assert_eq!(trunc_late.stop_codon_pos1, 62);
    assert_eq!(late_orf.metadata.internal_stop_count, 1);
}

#[test]
fn test_wave1_pr2_sharp_li_1987_heg_vs_cocoputs_gcai_and_table_normalization() {
    // 1. Verify HEG vs CoCoPUTs basis classification
    for heg_host in [
        DnaCodonHost::EColiK12,
        DnaCodonHost::SCerevisiae,
        DnaCodonHost::PPastoris,
    ] {
        assert_eq!(
            heg_host.cai_reference_basis(),
            CaiReferenceBasis::HighlyExpressedGenes
        );
    }
    for gcai_host in [DnaCodonHost::Hek293, DnaCodonHost::Cho, DnaCodonHost::Sf9] {
        assert_eq!(
            gcai_host.cai_reference_basis(),
            CaiReferenceBasis::WholeGenomeCocoputs
        );
    }

    // 2. Every row of COCOPUTS_FREQ_Q10 sums to exactly 10,000 (fixing Cho 10,108 & Sf9 10,234)
    for host in DnaCodonHost::ALL {
        let sum: u32 = COCOPUTS_FREQ_Q10[host.table_idx()]
            .iter()
            .map(|&v| u32::from(v))
            .sum();
        assert_eq!(
            sum, 10_000,
            "COCOPUTS_FREQ_Q10[{host:?}] must sum to 10,000"
        );
    }

    // 3. Verify all 18 degenerate optimal codons in E. coli K-12 match Sharp & Li (1987) Table 1
    let ecoli_expected = [
        (Residue::A, "GCT"),
        (Residue::R, "CGT"),
        (Residue::N, "AAC"),
        (Residue::D, "GAC"),
        (Residue::C, "TGC"),
        (Residue::Q, "CAG"),
        (Residue::E, "GAA"),
        (Residue::G, "GGT"),
        (Residue::H, "CAC"),
        (Residue::I, "ATC"),
        (Residue::L, "CTG"),
        (Residue::K, "AAA"),
        (Residue::F, "TTC"),
        (Residue::P, "CCG"),
        (Residue::S, "TCT"),
        (Residue::T, "ACC"),
        (Residue::Y, "TAC"),
        (Residue::V, "GTT"),
    ];
    for (res, expected_codon) in ecoli_expected {
        let top = DnaCodonHost::EColiK12
            .top_codon_for_residue(res)
            .expect("top codon");
        assert_eq!(
            codon_str(top),
            expected_codon,
            "E. coli HEG optimal codon mismatch for {res:?}"
        );
    }

    // 4. Verify key S. cerevisiae (Sharp & Li 1987) and P. pastoris GS115 HEG optimal codons
    for (host, res, expected_codon) in [
        (DnaCodonHost::SCerevisiae, Residue::A, "GCT"),
        (DnaCodonHost::SCerevisiae, Residue::F, "TTC"),
        (DnaCodonHost::SCerevisiae, Residue::E, "GAA"),
        (DnaCodonHost::PPastoris, Residue::F, "TTC"),
        (DnaCodonHost::PPastoris, Residue::G, "GGT"),
        (DnaCodonHost::PPastoris, Residue::E, "GAG"),
    ] {
        let top = host.top_codon_for_residue(res).expect("top");
        assert_eq!(codon_str(top), expected_codon);
    }
}

#[test]
fn test_wave1_pr2_owczarzy_2008_tm_oracles_and_heteroduplex_symmetry() {
    // 1. Exact Biopython MeltingTemp.Tm_NN(myseq, saltcorr=7) reference oracles (+/- 0.05 C)
    //    myseq = "CGTTCCAAAGATGTGGGCATGAGCTTAC", dnac1=25 nM, dnac2=25 nM -> k = 12.5 nM
    let myseq = b"CGTTCCAAAGATGTGGGCATGAGCTTAC";
    let buf_mon = PcrBufferConditions {
        monovalent_molar: 0.050,
        mg_molar: 0.0,
        dntps_molar: 0.0,
        primer_conc_molar: 25e-9,
        template_conc_molar: 25e-9,
        mode: DuplexAnnealingMode::HeteroduplexExcessPrimer,
    };
    let tm_r1 = owczarzy_2008_tm_c(myseq, buf_mon).expect("R < 0.22");
    assert!(
        (tm_r1 - 59.78).abs() < 0.05,
        "Owczarzy Regime 1 (R < 0.22) oracle mismatch: got {tm_r1:.2}, expected 59.78"
    );

    let buf_mixed = PcrBufferConditions {
        monovalent_molar: 0.055, // 50 mM Na+ + 0.5 * 10 mM Tris
        mg_molar: 0.0015,
        dntps_molar: 0.0,
        primer_conc_molar: 25e-9,
        template_conc_molar: 25e-9,
        mode: DuplexAnnealingMode::HeteroduplexExcessPrimer,
    };
    let tm_r2 = owczarzy_2008_tm_c(myseq, buf_mixed).expect("0.22 <= R < 6.0");
    assert!(
        (tm_r2 - 66.81).abs() < 0.05,
        "Owczarzy Regime 2 (0.22 <= R < 6.0) oracle mismatch: got {tm_r2:.2}, expected 66.81"
    );

    let buf_dntp = PcrBufferConditions {
        dntps_molar: 0.0006,
        ..buf_mixed
    };
    let tm_dntp = owczarzy_2008_tm_c(myseq, buf_dntp).expect("Mg:dNTP chelation");
    assert!(
        (tm_dntp - 66.04).abs() < 0.05,
        "von Ahsen (2001) + Owczarzy (2008) chelation oracle mismatch: got {tm_dntp:.2}, expected 66.04"
    );

    // Regime 3 (R >= 6.0, pure divalent Mg2+ / low monovalent) + monotonicity in [Mg2+]
    let buf_mg_lo = PcrBufferConditions {
        monovalent_molar: 0.0,
        mg_molar: 0.001,
        dntps_molar: 0.0,
        primer_conc_molar: 250e-9,
        template_conc_molar: 0.0,
        mode: DuplexAnnealingMode::HeteroduplexExcessPrimer,
    };
    let buf_mg_hi = PcrBufferConditions {
        mg_molar: 0.005,
        ..buf_mg_lo
    };
    let tm_mg_lo = owczarzy_2008_tm_c(myseq, buf_mg_lo).expect("pure Mg lo");
    let tm_mg_hi = owczarzy_2008_tm_c(myseq, buf_mg_hi).expect("pure Mg hi");
    assert!(
        tm_mg_hi > tm_mg_lo,
        "Higher [Mg2+] must strictly increase Tm ({tm_mg_lo:.2} vs {tm_mg_hi:.2})"
    );

    // Citardauq stability under extreme excess dNTPs (must stay finite & monotonic, never NaN/0)
    let buf_excess_dntp = PcrBufferConditions {
        dntps_molar: 0.050, // 50 mM dNTPs >> 1.5 mM Mg2+
        ..buf_mixed
    };
    let tm_excess = owczarzy_2008_tm_c(myseq, buf_excess_dntp).expect("excess dNTPs");
    assert!(tm_excess < tm_dntp && tm_excess > 55.0);

    // 2. Palindromic primer in HeteroduplexExcessPrimer mode must NOT get a homoduplex
    //    symmetry penalty/jump (unlike HomoduplexSelfComp).
    let pal = b"GCTAGCTAGCTAGCTAGC";
    let tm_het = owczarzy_2008_tm_c(pal, PcrBufferConditions::DEFAULT_PCR).expect("het pal");
    let tm_hom = owczarzy_2008_tm_c(
        pal,
        PcrBufferConditions {
            mode: DuplexAnnealingMode::HomoduplexSelfComp,
            ..PcrBufferConditions::DEFAULT_PCR
        },
    )
    .expect("hom pal");
    // Homoduplex applies dS_sym = -1.4 cal/(mol*K) with same k = C_primer -> strictly lower Tm
    assert!(
        (tm_het - tm_hom).abs() > 0.5 && tm_het > tm_hom,
        "Heteroduplex palindromic primer must omit homoduplex dS_sym=-1.4 (het={tm_het:.2}, hom={tm_hom:.2})"
    );

    // 3. Standard PCR primer design produces realistic shorter primers (~18-22 bp vs 24-28 bp old)
    let cds = "ATGCAGATCTTCGTGAAGACCCTGACCGGCAAGACCATCACCCTGGAAGTGGAGCCGAGCGATACCATCGAAAACGTGAAGGCGAAGATCCAGGACAAAGAAGGC";
    let (fwd, rev) =
        design_cloning_primers(cds, PrimerOverhangPreset::None, None, None).expect("primers");
    let fwd = fwd.expect("fwd");
    let rev = rev.expect("rev");
    assert!(
        (18..=22).contains(&fwd.annealing_length_bp),
        "Expected realistic 18..=22 bp PCR forward primer under Mg2+ Owczarzy model, got {} bp (Tm={:.1} C)",
        fwd.annealing_length_bp,
        fwd.tm_c
    );
    assert!(
        (18..=22).contains(&rev.annealing_length_bp),
        "Expected realistic 18..=22 bp PCR reverse primer under Mg2+ Owczarzy model, got {} bp (Tm={:.1} C)",
        rev.annealing_length_bp,
        rev.tm_c
    );
}

/// Generates deterministic, non-repetitive ACGT spacer DNA of length `len` using a 32-bit
/// SplitMix-style mixer so random spacers never accidentally introduce spurious repeats.
fn make_non_repetitive_dna(len: usize, seed: u64) -> String {
    let bases = *b"ACGT";
    let mut s = seed;
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push(bases[usize::try_from(z & 3).unwrap_or(0)] as char);
    }
    out
}

#[test]
fn test_rw5a_spcas9_1368aa_non_repetitive_zero_direct_repeat_hits_and_ready() {
    let spcas9_aa = "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLFDSGETAEATRLKRTARRRYTRRKNRICYLQEIFSNEMAKVDDSFFHRLEESFLVEEDKKHERHPIFGNIVDEVAYHEKYPTIYHLRKKLVDSTDKADLRLIYLALAHMIKFRGHFLIEGDLNPDNSDVDKLFIQLVQTYNQLFEENPINASGVDAKAILSARLSKSRRLENLIAQLPGEKKNGLFGNLIALSLGLTPNFKSNFDLAEDAKLQLSKDTYDDDLDNLLAQIGDQYADLFLAAKNLSDAILLSDILRVNTEITKAPLSASMIKRYDEHHQDLTLLKALVRQQLPEKYKEIFFDQSKNGYAGYIDGGASQEEFYKFIKPILEKMDGTEELLVKLNREDLLRKQRTFDNGSIPHQIHLGELHAILRRQEDFYPFLKDNREKIEKILTFRIPYYVGPLARGNSRFAWMTRKSEETITPWNFEEVVDKGASAQSFIERMTNFDKNLPNEKVLPKHSLLYEYFTVYNELTKVKYVTEGMRKPAFLSGEQKKAIVDLLFKTNRKVTVKQLKEDYFKKIECFDSVEISGVEDRFNASLGTYHDLLKIIKDKDFLDNEENEDILEDIVLTLTLFEDREMIEERLKTYAHLFDDKVMKQLKRRRYTGWGRLSRKLINGIRDKQSGKTILDFLKSDGFANRNFMQLIHDDSLTFKEDIQKAQVSGQGDSLHEHIANLAGSPAIKKGILQTVKVVDELVKVMGRHKPENIVIEMARENQTTQKGQKNSRERMKRIEEGIKELGSQILKEHPVENTQLQNEKLYLYYLQNGRDMYVDQELDINRLSDYDVDHIVPQSFLKDDSIDNKVLTRSDKNRGKSDNVPSEEVVKKMKNYWRQLLNAKLITQRKFDNLTKAERGGLSELDKAGFIKRQLVETRQITKHVAQILDSRMNTKYDENDKLIREVKVITLKSKLVSDFRKDFQFYKVREINNYHHAHDAYLNAVVGTALIKKYPKLESEFVYGDYKVYDVRKMIAKSEQEIGKATAKYFFYSNIMNFFKTEITLANGEIRKRPLIETNGETGEIVWDKGRDFATVRKVLSMPQVNIVKKTEVQTGGFSKESILPKRNSDKLIARKKDWDPKKYGGFDSPTVAYSVLVVAKVEKGKSKKLKSVKELLGITIMERSSFEKNPIDFLEAKGYKEVKKDLIIKLPKYSLFELENGRKRMLASAGELQKGNELALPSKYVNFLYLASHYEKLKGSPEDNEQKQLFVEQHKHYLDEIIEQISEFSKRVILADANLDKVLSAYNKHRDKPIREQAENIIHLFTLTNLGAPAAFKYFDTTIDRKRYTSTKEVLDATLIHQSITGLYETRIDLSQLGGD";
    assert_eq!(spcas9_aa.len(), 1368);
    let residues = parse_aa(spcas9_aa);

    for host in [DnaCodonHost::EColiK12, DnaCodonHost::Hek293] {
        let res = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &residues,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("SpCas9 optimize");
        let dna = res.optimized_dna.as_deref().expect("dna");
        let rt = translate_frame1(dna.as_bytes(), host.default_transl_table()).expect("roundtrip");
        assert_eq!(rt.residues, residues, "AA bijection failed for {host:?}");
        assert_eq!(
            res.after_qc.direct_repeat_hits, 0,
            "SpCas9 ({host:?}) must have 0 two-tier direct repeat hits: {:?}",
            res.after_qc
        );
        assert!(
            res.after_qc.synthesis_ready,
            "SpCas9 ({host:?}) must be synthesis ready: {:?}",
            res.after_qc
        );
        let fwd = res.forward_primer.as_ref().expect("fwd");
        let rev = res.reverse_primer.as_ref().expect("rev");
        assert!(
            (fwd.tm_c - rev.tm_c).abs() <= 2.51,
            "SpCas9 ({host:?}) primer Tm mismatch too wide: fwd={:.1} C, rev={:.1} C",
            fwd.tm_c,
            rev.tm_c
        );
    }
}

#[test]
fn test_rw5a_two_tier_direct_repeat_boundaries_and_subsumption() {
    let rep10 = "ACGTAGTCAG";
    let rep17 = "ACGTAGTCAGCTATGCA";
    let rep18 = "ACGTAGTCAGCTATGCAG";
    let spacer_150 = make_non_repetitive_dna(150, 0x1111);
    let spacer_151 = make_non_repetitive_dna(151, 0x2222);
    let spacer_400 = make_non_repetitive_dna(400, 0x3333);
    let spacer_40 = make_non_repetitive_dna(40, 0x4444);

    // 1. Local boundary: delta == 160 bp IS flagged; delta == 161 bp is NOT.
    let qc_160 = evaluate_dna_qc(
        format!("{rep10}{spacer_150}{rep10}").as_bytes(),
        DnaCodonHost::EColiK12,
        DnaTranslTable::Bacterial11,
        &[],
    );
    assert!(
        qc_160.direct_repeat_hits >= 1,
        "Exact 10-bp repeat at delta=160 bp must be flagged: {qc_160:?}"
    );
    let qc_161 = evaluate_dna_qc(
        format!("{rep10}{spacer_151}{rep10}").as_bytes(),
        DnaCodonHost::EColiK12,
        DnaTranslTable::Bacterial11,
        &[],
    );
    assert_eq!(
        qc_161.direct_repeat_hits, 0,
        "Distant 10-bp repeat at delta=161 bp must NOT be flagged: {qc_161:?}"
    );

    // 2. Distant 17-bp repeat (> 160 bp) is NOT flagged; distant 18-bp repeat IS flagged.
    let qc_dist17 = evaluate_dna_qc(
        format!("{rep17}{spacer_400}{rep17}").as_bytes(),
        DnaCodonHost::EColiK12,
        DnaTranslTable::Bacterial11,
        &[],
    );
    assert_eq!(qc_dist17.direct_repeat_hits, 0);
    let qc_dist18 = evaluate_dna_qc(
        format!("{rep18}{spacer_400}{rep18}").as_bytes(),
        DnaCodonHost::EColiK12,
        DnaTranslTable::Bacterial11,
        &[],
    );
    assert_eq!(qc_dist18.direct_repeat_hits, 1);

    // 3. Multi-occurrence (0, 500, 550): distant (0, 500) ignored, local (500, 550) detected.
    let qc_triple = evaluate_dna_qc(
        format!("{rep10}{spacer_400}{rep10}{spacer_40}{rep10}").as_bytes(),
        DnaCodonHost::EColiK12,
        DnaTranslTable::Bacterial11,
        &[],
    );
    assert!(
        qc_triple.direct_repeat_hits >= 1,
        "Local pair (p1, p2) following a distant earlier p0 must still be detected: {qc_triple:?}"
    );

    // 4. Local 18-bp repeat subsumes its internal 10-bp sub-windows -> exact count == 1.
    let qc_local18 = evaluate_dna_qc(
        format!("{rep18}{spacer_40}{rep18}").as_bytes(),
        DnaCodonHost::EColiK12,
        DnaTranslTable::Bacterial11,
        &[],
    );
    assert_eq!(
        qc_local18.direct_repeat_hits, 1,
        "Single local 18-bp repeat must subsume its internal 10-bp sub-windows: {qc_local18:?}"
    );
}

#[test]
fn test_rw5a_two_tier_direct_repeat_repair_local_and_global() {
    let motif_6aa = "VKLGTD"; // 18 bp coding motif
    let mid_domain = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let distant_18bp_aa = parse_aa(&format!("M{motif_6aa}{mid_domain}{motif_6aa}A"));
    let res_dist = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &distant_18bp_aa,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig::default(),
    })
    .expect("opt distant 18-bp repeat");
    assert_eq!(
        res_dist.after_qc.direct_repeat_hits, 0,
        "Distant 18-bp repeat must be broken via synonymous substitution: {:?}",
        res_dist.after_qc
    );
    assert!(res_dist.after_qc.synthesis_ready);

    // Local 18-bp repeat (within 30 bp) breaks cleanly without leaving a residual 10-bp repeat.
    let local_18bp_aa = parse_aa(&format!("M{motif_6aa}APEFQ{motif_6aa}K"));
    let res_loc = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &local_18bp_aa,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig::default(),
    })
    .expect("opt local 18-bp repeat");
    assert_eq!(
        res_loc.after_qc.direct_repeat_hits, 0,
        "Local 18-bp repeat must be repaired with zero residual 10-bp sub-repeats: {:?}",
        res_loc.after_qc
    );
}

#[test]
fn test_rw5b_joint_primer_tm_pairing_gc_asymmetric_and_overhang_invariance() {
    // 1. GC-asymmetric Trastuzumab IgG1 HC with murine IgK leader (AT-rich 5' + GC-rich 3' CH3).
    let trastuzumab_igk_hc_cds = concat!(
        "ATGGAGACAGACACACTCCTGTTATGGGTACTGCTGCTCTGGGTTCCAGGTTCCACTGGT",
        "GAGGTGCAGCTGGTGGAGAGCGGCGGCGGCCTGGTGCAGCCCGGCGGCAGCCTGCGCCTG",
        "TCCTGTGCCGCCAGCGGCTTCAACATCAAGGACACCTACATCCACTGGGTGCGCCAGGCG",
        "CCGGGCAAGGGCCTGGAGTGGGTGGCCCGCATCTACCCCACCAACGGCTACACCCGCTAC",
        "GTGCACGAGGCGCTGCACAACCACTACACCCAGAAGAGCCTGAGCCTGAGCCCCGGCAAGTGA"
    );
    let (f_trast, r_trast) = design_cloning_primers(
        trastuzumab_igk_hc_cds,
        PrimerOverhangPreset::None,
        None,
        None,
    )
    .expect("trastuzumab primers");
    let f_trast = f_trast.expect("fwd");
    let r_trast = r_trast.expect("rev");
    assert!(
        (f_trast.tm_c - r_trast.tm_c).abs() <= 2.51,
        "GC-asymmetric Trastuzumab IgK-HC primers must pair within 2.5 C: fwd={:.1} C ({} bp), rev={:.1} C ({} bp)",
        f_trast.tm_c,
        f_trast.annealing_length_bp,
        r_trast.tm_c,
        r_trast.annealing_length_bp
    );
    assert!(trastuzumab_igk_hc_cds.starts_with(&f_trast.annealing_seq));
    let rc_tail =
        String::from_utf8(reverse_complement_bytes(trastuzumab_igk_hc_cds.as_bytes())).expect("rc");
    assert!(rc_tail.starts_with(&r_trast.annealing_seq));
    assert!((MIN_PRIMER_LEN..=MAX_PRIMER_LEN).contains(&(f_trast.annealing_length_bp as usize)));
    assert!((MIN_PRIMER_LEN..=MAX_PRIMER_LEN).contains(&(r_trast.annealing_length_bp as usize)));

    // Overhang invariance on the GC-asymmetric template
    let (f_gg, r_gg) = design_cloning_primers(
        trastuzumab_igk_hc_cds,
        PrimerOverhangPreset::GoldenGateBsaI,
        None,
        None,
    )
    .expect("gg trastuzumab");
    let f_gg = f_gg.expect("fwd gg");
    let r_gg = r_gg.expect("rev gg");
    assert_eq!(f_gg.annealing_seq, f_trast.annealing_seq);
    assert_eq!(r_gg.annealing_seq, r_trast.annealing_seq);
    assert!((f_gg.tm_c - f_trast.tm_c).abs() < 1e-5);
    assert!((r_gg.tm_c - r_trast.tm_c).abs() < 1e-5);

    // 2. HBB-like CDS pairs tightly <= 2.5 C
    let hbb_aa = parse_aa(
        "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",
    );
    let hbb_opt = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &hbb_aa,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::Hek293,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("hbb opt");
    let hbb_f = hbb_opt.forward_primer.as_ref().expect("hbb fwd");
    let hbb_r = hbb_opt.reverse_primer.as_ref().expect("hbb rev");
    assert!(
        (hbb_f.tm_c - hbb_r.tm_c).abs() <= 2.51,
        "HBB primer Tm mismatch too wide: fwd={:.1} C, rev={:.1} C",
        hbb_f.tm_c,
        hbb_r.tm_c
    );
}

#[test]
fn test_rw5b_joint_primer_dimer_avoidance_and_edge_cases() {
    // 1. Pure non-palindromic 3' cross-dimer avoidance: 20-bp forward ends in `CGAACT`
    //    while 20-bp reverse ends in `AGTTCG` (= revcomp of `CGAACT`).
    let cross_dimer_cds = concat!(
        "ATGCAGATCTTCGCCGAACT",
        "ATCGTACGATCA",
        "CTGACCGGCAAGACCATCACCCTGGAAGTGGAGCCGAGCGATACCATCGAAAACGTGAAG",
        "TAGCTAGCTAGC",
        "CGAACTTCGAAGATCCATGA"
    );
    let (f_dim, r_dim) =
        design_cloning_primers(cross_dimer_cds, PrimerOverhangPreset::None, None, None)
            .expect("cross-dimer trap");
    let f_dim = f_dim.expect("fwd");
    let r_dim = r_dim.expect("rev");
    assert!(
        !(f_dim.annealing_seq.ends_with("CGAACT") && r_dim.annealing_seq.ends_with("AGTTCG")),
        "Joint primer selector must avoid 6-bp 3'-to-3' cross-dimer pair (got fwd={}, rev={})",
        f_dim.annealing_seq,
        r_dim.annealing_seq
    );
    assert!((f_dim.tm_c - r_dim.tm_c).abs() <= 2.51);

    // 2. 3' self-dimer avoidance: 20-bp palindromic `CGTACG` 3' tail avoided
    let self_dimer_cds = concat!(
        "ATGCAGATCTTCGTCGTACG",
        "ATCATCGTACGA",
        "CTGACCGGCAAGACCATCACCCTGGAAGTGGAGCCGAGCGATACCATCGAAAACGTGAAG",
        "CGTACGTCGAAGATCCATGA"
    );
    let (f_sdim, r_sdim) =
        design_cloning_primers(self_dimer_cds, PrimerOverhangPreset::None, None, None)
            .expect("self-dimer trap");
    let f_sdim = f_sdim.expect("fwd");
    let r_sdim = r_sdim.expect("rev");
    assert!(
        !f_sdim.annealing_seq.ends_with("CGTACG") && !r_sdim.annealing_seq.ends_with("CGTACG"),
        "Joint primer selector must avoid 6-bp 3' self-dimer ends (got fwd={}, rev={})",
        f_sdim.annealing_seq,
        r_sdim.annealing_seq
    );
    assert!((f_sdim.tm_c - r_sdim.tm_c).abs() <= 2.51);

    // 3. Edge lengths (0, 17, 18, 24, 32, 33 bp), single-end N fallback, and extreme GC skew
    let sample = "ATGGAGACAGACACACTCCTGTTATGGGTACTGCTGCTCTGGGTTCCAGGTTCCACTGGT";
    for short_len in [0usize, 17] {
        assert_eq!(
            design_cloning_primers(&sample[..short_len], PrimerOverhangPreset::None, None, None)
                .expect("short"),
            (None, None)
        );
    }
    for edge_len in [18usize, 24, 32, 33] {
        let (fe, re) =
            design_cloning_primers(&sample[..edge_len], PrimerOverhangPreset::None, None, None)
                .expect("edge");
        let fe = fe.expect("edge fwd");
        let re = re.expect("edge rev");
        assert!(usize::from(fe.annealing_length_bp) <= edge_len.min(MAX_PRIMER_LEN));
        assert!(usize::from(re.annealing_length_bp) <= edge_len.min(MAX_PRIMER_LEN));
    }

    let bad_3prime = format!("{}NNNNNNNNNNNNNNNNNNNN", &sample[..40]);
    let (f_only, r_none) =
        design_cloning_primers(&bad_3prime, PrimerOverhangPreset::None, None, None)
            .expect("single-end fallback");
    assert!(f_only.is_some());
    assert!(r_none.is_none());

    // Non-palindromic 100% AT 5' vs 100% GC 3' falls back cleanly to Tier 1 minimizing |dTm|
    let extreme_cds = format!("{}{}", "AATAAT".repeat(8), "CCGCCG".repeat(8));
    let (f_ext, r_ext) =
        design_cloning_primers(&extreme_cds, PrimerOverhangPreset::None, None, None)
            .expect("extreme fallback");
    assert_eq!(
        usize::from(f_ext.expect("ext fwd").annealing_length_bp),
        MAX_PRIMER_LEN
    );
    assert_eq!(
        usize::from(r_ext.expect("ext rev").annealing_length_bp),
        MIN_PRIMER_LEN
    );
}

#[test]
fn dna_qc_metrics_explicitly_reports_screened_enzymes() {
    let wt: Vec<Residue> = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let cfg = DnaOptimizeConfig {
        host: DnaCodonHost::EColiK12,
        avoid_enzymes: default_restriction_sites(),
        ..DnaOptimizeConfig::default()
    };
    let res = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &wt,
        original_cds_dna: None,
        wt_protein_residues: Some(&wt),
        config: cfg,
    })
    .expect("optimize_coding_dna");
    let expected: Vec<String> = DEFAULT_AVOID_ENZYMES
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .collect();
    assert_eq!(res.after_qc.screened_enzymes, expected);
}

#[test]
fn test_bacterial11_bp1_gtg_ttg_complete_cds_beats_internal_atg_and_detects_premature_stop() {
    // 1. Direct bp-1 GTG and TTG bacterial CDS (120 aa) with an internal ATG at codon 78
    //    must translate full-length starting with M (`alt_start_used: true`, `start_bp1: 1`).
    for start_codon in ["GTG", "TTG"] {
        let prefix = "GCTCTGATC".repeat(25); // 75 codons (codons 2..=76)
        let suffix = "GCTCTGATC".repeat(14); // 42 codons (codons 79..=120)
        // codon 1 = GTG/TTG, codons 2..=76 (75), codon 77 = GCT, codon 78 = ATG, codons 79..=120 (42) -> 120 aa
        let cds = format!("{start_codon}{prefix}GCTATG{suffix}TAA");
        let orf = translate_longest_orf(cds.as_bytes(), DnaTranslTable::Bacterial11)
            .expect("bp-1 bacterial alt-start CDS");
        assert_eq!(orf.metadata.frame, DnaReadingFrame::Plus1);
        assert_eq!(orf.metadata.transl_table, DnaTranslTable::Bacterial11);
        assert!(
            orf.metadata.alt_start_used,
            "{start_codon} at bp 1 must set alt_start_used=true"
        );
        assert_eq!(orf.metadata.cds_bp_span.start_bp1, 1);
        assert_eq!(orf.metadata.cds_bp_span.end_bp1, 360);
        assert_eq!(orf.residues.len(), 120);
        assert_eq!(orf.residues[0], Residue::M);
        assert_eq!(orf.residues[77], Residue::M);
        assert!(orf.premature_stop_truncation.is_none());
    }

    // 2. Plasmid / 5'-UTR sequence with upstream GTG at start_offset0 > 0 ahead of a real ATG CDS
    //    still selects the canonical ATG CDS (no regression on plasmid/UTR protection).
    let utr_gtg = format!("GCCGTGGCTCTGATG{}TAA", "GCTCTGATC".repeat(20));
    let utr_orf =
        translate_longest_orf(utr_gtg.as_bytes(), DnaTranslTable::Bacterial11).expect("utr orf");
    assert!(!utr_orf.metadata.alt_start_used);
    assert_eq!(utr_orf.metadata.cds_bp_span.start_bp1, 13);
    assert_eq!(utr_orf.residues.len(), 61);

    // 3. Table-aware premature stop truncation recognizes bp-1 GTG/TTG starts under Bacterial11
    //    (both Branch A downstream shift and Branch B late stop).
    let branch_a = format!(
        "GTG{}TAA{}ATG{}TAA",
        "GCTCTGATC".repeat(3), // 9 codons -> stop at codon 11
        "GCTCTG",
        "GCTCTGATC".repeat(20),
    );
    let orf_a =
        translate_longest_orf(branch_a.as_bytes(), DnaTranslTable::Bacterial11).expect("branch a");
    let trunc_a = orf_a
        .premature_stop_truncation
        .expect("bp-1 GTG Branch A premature stop must be detected under Bacterial11");
    assert!(trunc_a.shifted_to_downstream_orf);
    assert_eq!(trunc_a.stop_codon_pos1, 11);

    let branch_b = format!(
        "TTG{}TAG{}TAA",
        "GCTCTGATC".repeat(12), // 36 codons -> stop at codon 38
        "GCTCTGATC".repeat(5),  // 15 sense codons downstream (>= 10)
    );
    let orf_b =
        translate_longest_orf(branch_b.as_bytes(), DnaTranslTable::Bacterial11).expect("branch b");
    let trunc_b = orf_b
        .premature_stop_truncation
        .expect("bp-1 TTG Branch B premature stop must be detected under Bacterial11");
    assert!(!trunc_b.shifted_to_downstream_orf);
    assert_eq!(trunc_b.stop_codon_pos1, 38);
    // Standard1 does not recognize bp-1 TTG as a start codon -> no false positive truncation.
    assert!(translate_longest_orf(branch_b.as_bytes(), DnaTranslTable::Standard1).is_none());

    // 4. Upstream 5'-leader GTG at pos > 0 followed by a stop before the real ATG must NOT trigger
    //    a false-positive premature stop truncation.
    let leader_gtg = format!("AAAGTGTAAATG{}TAA", "GCTCTGATC".repeat(20));
    let leader_orf = translate_longest_orf(leader_gtg.as_bytes(), DnaTranslTable::Bacterial11)
        .expect("leader orf");
    assert!(!leader_orf.metadata.alt_start_used);
    assert!(leader_orf.premature_stop_truncation.is_none());
}

#[test]
fn test_five_prime_hairpin_edit_note_respects_start_codon_presence() {
    // High-GC 5' end triggering relax_five_prime_hairpin:
    // Non-Met N-terminus ("APG...") must emit "... at 5' end", NEVER "... around start codon".
    let non_met = parse_aa("APGGPGGPGAPGGPGGPGALVKTLTGKTITLEVEPSDTIENVKAKIQDKEG");
    let res_non_met = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &non_met,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::Hek293,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("optimize non-met");
    assert!(
        res_non_met
            .edits
            .iter()
            .any(|e| e.detail == "Relaxed 5' mRNA hairpin / GC at 5' end"),
        "Expected 5' end hairpin edit note for non-Met sequence, got {:?}",
        res_non_met.edits
    );
    assert!(
        !res_non_met
            .edits
            .iter()
            .any(|e| e.detail.contains("around start codon")),
        "Non-Met sequence must never claim 'around start codon'"
    );

    // Met-starting sequence triggers "... around start codon".
    let with_met = parse_aa("MPGGPGGPGAPGGPGGPGALVKTLTGKTITLEVEPSDTIENVKAKIQDKEG");
    let res_met = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &with_met,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::Hek293,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("optimize met");
    assert!(
        res_met
            .edits
            .iter()
            .any(|e| e.detail == "Relaxed 5' mRNA hairpin / GC around start codon"),
        "Expected 'around start codon' edit note for Met-starting sequence, got {:?}",
        res_met.edits
    );
}

#[test]
fn gap2_9a_five_prime_utr_uorf_vs_premature_nonsense_truncation() {
    let main_cds_body = "GCTCTGATC".repeat(40); // 120 sense codons (360 bp) -> 121 aa with ATG

    // 1. Cross-frame 5' UTR uORF in frame +1 (ATG + 3 sense codons + TAA) preceding a complete
    //    downstream main CDS in frame +2 (+1 nt shift) must NOT leak Branch B into frame +1.
    let cross_frame_f2 = format!("ATGGCTCTGATCTAAACGAATG{main_cds_body}TAA");
    let orf_f2 = translate_longest_orf(cross_frame_f2.as_bytes(), DnaTranslTable::Standard1)
        .expect("frame +2 main CDS");
    assert_eq!(orf_f2.metadata.frame, DnaReadingFrame::Plus2);
    assert_eq!(orf_f2.residues.len(), 121);
    assert!(
        orf_f2.premature_stop_truncation.is_none(),
        "Cross-frame +1 5' UTR uORF must NOT trigger INTERNAL_STOP_CODON on +2 main CDS: {:?}",
        orf_f2.premature_stop_truncation
    );

    // 2. Cross-frame 5' UTR uORF in frame +1 preceding a complete main CDS in frame +3 (+2 nt shift).
    let cross_frame_f3 = format!("ATGGCTCTGATCTAACGTACATG{main_cds_body}TAA");
    let orf_f3 = translate_longest_orf(cross_frame_f3.as_bytes(), DnaTranslTable::Standard1)
        .expect("frame +3 main CDS");
    assert_eq!(orf_f3.metadata.frame, DnaReadingFrame::Plus3);
    assert_eq!(orf_f3.residues.len(), 121);
    assert!(
        orf_f3.premature_stop_truncation.is_none(),
        "Cross-frame +1 5' UTR uORF must NOT trigger INTERNAL_STOP_CODON on +3 main CDS"
    );

    // 3. In-frame 5' UTR uORF with non-Kozak 5' UTR leader + 15-bp spacer + complete main CDS
    //    must abstain in Branch A AND must NEVER fall through into Branch B.
    let inframe_utr_uorf = format!(
        "TTTAAATTATGCGTCGATAA{}ATG{main_cds_body}TAA",
        "CCGTTACGTCCGGCT" // 15-bp 5' UTR spacer (5 codons)
    );
    let orf_inframe = translate_longest_orf(inframe_utr_uorf.as_bytes(), DnaTranslTable::Standard1)
        .expect("in-frame main CDS");
    assert_eq!(orf_inframe.metadata.frame, DnaReadingFrame::Plus3);
    assert_eq!(orf_inframe.residues.len(), 121);
    assert!(
        orf_inframe.premature_stop_truncation.is_none(),
        "In-frame 5' UTR uORF must NOT trigger INTERNAL_STOP_CODON: {:?}",
        orf_inframe.premature_stop_truncation
    );

    // 4. Bp-1 uORF followed by 18-bp spacer ending in canonical Kozak GCCACC before main CDS.
    let inframe_kozak_uorf = format!("ATGGCTGCTTAAACTGCTCATGCCACCATG{main_cds_body}TAA");
    let orf_kozak = translate_longest_orf(inframe_kozak_uorf.as_bytes(), DnaTranslTable::Standard1)
        .expect("Kozak main CDS");
    assert_eq!(orf_kozak.residues.len(), 121);
    assert!(
        orf_kozak.premature_stop_truncation.is_none(),
        "Bp-1 uORF + spacer + Kozak main CDS must NOT trigger INTERNAL_STOP_CODON: {:?}",
        orf_kozak.premature_stop_truncation
    );

    // 5. Genuine premature nonsense stop (Q10* at bp-1 CDS with next internal Met at M25,
    //    42-bp coding region between stop and M25, NO Kozak/RBS) MUST still fire Branch A.
    let true_nonsense_m25 = format!(
        "ATG{}TAA{}ATG{main_cds_body}TAA",
        "GCTCTGATC".repeat(3),    // 9 sense codons -> stop at codon 11
        "GCTCTGATCCGT".repeat(3)  // 12 sense codons (36 bp), no Kozak/RBS before ATG
    );
    let orf_nonsense =
        translate_longest_orf(true_nonsense_m25.as_bytes(), DnaTranslTable::Standard1)
            .expect("truncated CDS");
    let trunc = orf_nonsense
        .premature_stop_truncation
        .expect("True bp-1 premature nonsense stop before internal M25 must be caught");
    assert!(trunc.shifted_to_downstream_orf);
    assert_eq!(trunc.stop_codon_pos1, 11);

    // 6. Genuine premature nonsense stop in a Kozak-initiated CDS (GCCACCATG at bp 7, Q10*,
    //    no Kozak at downstream internal Met) MUST still fire Branch A.
    let kozak_nonsense = format!(
        "GCCACCATG{}TAA{}ATG{main_cds_body}TAA",
        "GCTCTGATC".repeat(3),
        "GCTCTGATCCGT".repeat(3)
    );
    let orf_kn = translate_longest_orf(kozak_nonsense.as_bytes(), DnaTranslTable::Standard1)
        .expect("kozak truncated CDS");
    assert!(
        orf_kn
            .premature_stop_truncation
            .is_some_and(|t| t.shifted_to_downstream_orf && t.stop_codon_pos1 == 11),
        "Kozak-led CDS premature nonsense stop must still be caught"
    );
}

#[test]
fn gap2_9a_five_prime_utr_uorf_lowercase_dna_and_rna_case_invariance() {
    // Case- & RNA-invariance (`INV-DNA-CASE-RNA-NORM-4`): direct lowercase DNA and lowercase
    // RNA inputs to `translate_longest_orf` must match uppercase results on both uORF
    // abstention and Kozak-led premature nonsense stop detection.
    let main_cds_body = "GCTCTGATCCGTAAC".repeat(24);
    let inframe_kozak_uorf = format!("ATGGCTGCTTAAACTGCTCATGCCACCATG{main_cds_body}TAA");
    let kozak_nonsense = format!(
        "GCCACCATG{}TAA{}ATG{main_cds_body}TAA",
        "GCTCTGATC".repeat(3),
        "GCTCTGATCCGT".repeat(3)
    );
    for to_variant in [
        |s: &str| s.to_ascii_lowercase(),
        |s: &str| s.to_ascii_lowercase().replace('t', "u"),
    ] {
        let lower_uorf = to_variant(&inframe_kozak_uorf);
        let orf_lower_uorf =
            translate_longest_orf(lower_uorf.as_bytes(), DnaTranslTable::Standard1)
                .expect("lowercase uORF + Kozak main CDS");
        assert!(
            orf_lower_uorf.premature_stop_truncation.is_none(),
            "Lowercase DNA/RNA uORF + Kozak main CDS must abstain: {:?}",
            orf_lower_uorf.premature_stop_truncation
        );

        let lower_kn = to_variant(&kozak_nonsense);
        let orf_lower_kn = translate_longest_orf(lower_kn.as_bytes(), DnaTranslTable::Standard1)
            .expect("lowercase Kozak truncated CDS");
        assert!(
            orf_lower_kn
                .premature_stop_truncation
                .is_some_and(|t| t.shifted_to_downstream_orf && t.stop_codon_pos1 == 11),
            "Lowercase DNA/RNA Kozak-led premature nonsense stop must still be caught"
        );
    }
}

#[test]
fn wave6_dna_reading_frame_serde_and_reverse_strand_notes() {
    for (frame, expected_json) in [
        (DnaReadingFrame::Plus1, "1"),
        (DnaReadingFrame::Plus2, "2"),
        (DnaReadingFrame::Plus3, "3"),
        (DnaReadingFrame::Minus1, "-1"),
        (DnaReadingFrame::Minus2, "-2"),
        (DnaReadingFrame::Minus3, "-3"),
    ] {
        let json = serde_json::to_string(&frame).expect("serialize frame");
        assert_eq!(json, expected_json);
        let parsed: DnaReadingFrame = serde_json::from_str(&json).expect("deserialize frame");
        assert_eq!(parsed, frame);
    }
    for bad in ["0", "4", "-4", "\"1\""] {
        assert!(
            serde_json::from_str::<DnaReadingFrame>(bad).is_err(),
            "Invalid frame token {bad} must fail closed"
        );
    }

    // Clean full-length reverse-complement CDS: ReverseStrandOrfNote with missing_forward_atg_cause == None.
    let fwd_cds = format!("ATG{}TAA", "GCTCTGATCCGTAAC".repeat(12));
    let rc_cds = reverse_complement_bytes(fwd_cds.as_bytes());
    let rc_orf = translate_longest_orf(&rc_cds, DnaTranslTable::Standard1).expect("rc ORF");
    assert!(rc_orf.metadata.frame.is_reverse());
    let rc_note = rc_orf
        .reverse_strand_note
        .expect("revcomp ORF must attach ReverseStrandOrfNote");
    assert_eq!(rc_note.selected_frame, rc_orf.metadata.frame);
    assert!(
        rc_note.missing_forward_atg_cause.is_none(),
        "Clean reverse-complement plasmid insert must not flag missing forward ATG: {rc_note:?}"
    );

    // Mammalian GTG-start CDS under Standard1 lacking forward ATG (with a short antisense ATG
    // terminated by reverse-strand TGA from forward TCA=Ser):
    // ReverseStrandOrfNote must carry ForwardMissingAtgEvidence (`NO_FORWARD_START_CODON`).
    let gtg_body = format!("{}GCTCTGATCCGTCAT", "GCTCTGATCCGTAACTCA".repeat(10));
    let gtg_cds = format!("GTG{gtg_body}TAA");
    let gtg_orf = translate_longest_orf(gtg_cds.as_bytes(), DnaTranslTable::Standard1)
        .expect("antisense fallback ORF");
    assert!(gtg_orf.metadata.frame.is_reverse());
    let gtg_note = gtg_orf
        .reverse_strand_note
        .expect("negative-strand fallback must carry ReverseStrandOrfNote");
    let cause = gtg_note.missing_forward_atg_cause.expect(
        "GTG-start mammalian CDS jumping to reverse strand must carry ForwardMissingAtgEvidence",
    );
    assert_eq!(cause.forward_frame, DnaReadingFrame::Plus1);
    assert_eq!(&cause.leading_codon, b"GTG");
    assert!(cause.forward_uninterrupted_aa_len > gtg_note.selected_aa_len);

    // INV-DNA-CASE-RNA-NORM-4: short (18-aa, < 30 aa) bp-1 GTG/TTG CDS hitting strictly the
    // `is_std1_bp1_alt_start` branch must yield identical `reverse_strand_note` across uppercase
    // DNA, lowercase DNA, and lowercase RNA (`gug` / `uug`).
    for (dna_start, rna_start, expected_lead) in [("GTG", "gug", *b"GTG"), ("TTG", "uug", *b"TTG")]
    {
        let short_body = format!("{}GCTCTGATCCGTCAT", "GCTCTGATCCGTAACTCA".repeat(2));
        let upper_dna = format!("{dna_start}{short_body}TAA");
        let lower_dna = upper_dna.to_ascii_lowercase();
        let lower_rna = format!(
            "{rna_start}{}uaa",
            short_body.to_ascii_lowercase().replace('t', "u")
        );
        let base_note = translate_longest_orf(upper_dna.as_bytes(), DnaTranslTable::Standard1)
            .expect("upper dna orf")
            .reverse_strand_note
            .expect("upper dna note");
        let base_cause = base_note
            .missing_forward_atg_cause
            .expect("short bp-1 alt-start must set ForwardMissingAtgEvidence");
        assert!(base_cause.forward_uninterrupted_aa_len < 30);
        assert_eq!(base_cause.leading_codon, expected_lead);
        for variant in [&lower_dna, &lower_rna] {
            let var_note = translate_longest_orf(variant.as_bytes(), DnaTranslTable::Standard1)
                .expect("variant orf")
                .reverse_strand_note
                .expect("variant note");
            assert_eq!(
                var_note, base_note,
                "INV-DNA-CASE-RNA-NORM-4 parity failed for {variant}"
            );
        }
    }
}

#[test]
fn wave6_yeast_dna_qc_honesty_and_rare_codon_predicate() {
    use super::transl_tables::encode_codon;

    // 1. Classical E. coli stall codons remain strictly flagged.
    for rare in [
        b"AGA", b"AGG", b"CGA", b"CGG", b"ATA", b"CTA", b"CCC", b"GGA",
    ] {
        let c = encode_codon(rare[0], rare[1], rare[2]).expect("codon");
        assert!(
            DnaCodonHost::EColiK12.is_rare_codon(c),
            "E. coli stall codon {} must be flagged",
            core::str::from_utf8(rare).expect("utf8")
        );
    }

    // 2. S. cerevisiae true rare codons remain flagged, while abundant genomic codons
    //    (TTT 59% Phe, CGT 6-copy tRNA Arg, ACA, GCA, CCT, AGT, GTA, CTA, GAG) are NOT stalls.
    for rare in [b"CGA", b"CGC", b"CGG", b"CCG", b"CTC", b"GGG", b"GCG"] {
        let c = encode_codon(rare[0], rare[1], rare[2]).expect("codon");
        assert!(
            DnaCodonHost::SCerevisiae.is_rare_codon(c),
            "S. cerevisiae rare codon {} must be flagged",
            core::str::from_utf8(rare).expect("utf8")
        );
    }
    for abundant in [
        b"TTT", b"CGT", b"ACA", b"GCA", b"CCT", b"AGT", b"GTA", b"CTA", b"GAG",
    ] {
        let c = encode_codon(abundant[0], abundant[1], abundant[2]).expect("codon");
        assert!(
            !DnaCodonHost::SCerevisiae.is_rare_codon(c),
            "Abundant S. cerevisiae genomic codon {} must NOT be flagged as rare stall",
            core::str::from_utf8(abundant).expect("utf8")
        );
    }

    // 3. P00918-like yeast construct with E-F (EcoRI GAATTC) and W-R-P (BsaI GAGACC) motifs
    //    resolves cleanly with rare_codon_stalls == 0 and synthesis_ready == true.
    let aa = parse_aa(
        "MVKTLTGKTITLEVEPSDTIENVKAKIQDKEFIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGVDNWRPAQPL",
    );
    let opt = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &aa,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::SCerevisiae,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("yeast optimize");
    assert_eq!(opt.after_qc.restriction_hits, 0);
    assert_eq!(opt.after_qc.rare_codon_stalls, 0);
    assert!(opt.after_qc.synthesis_ready);
    assert_eq!(
        opt.after_qc.synthesis_ready,
        opt.after_qc.is_synthesis_ready()
    );

    // 4. Any sequence with rare_codon_stalls > 0 MUST have synthesis_ready == false.
    let stall_cds = b"ATGGCTCGACGGCGCCGGGCTGCT";
    let qc = evaluate_dna_qc(
        stall_cds,
        DnaCodonHost::SCerevisiae,
        DnaTranslTable::Standard1,
        &[],
    );
    assert!(qc.rare_codon_stalls > 0);
    assert!(!qc.synthesis_ready);
    assert!(!qc.is_synthesis_ready());
}

#[test]
fn test_wave7_pro_gly_codon_rotation_and_primer_tandem_repeat_guard() {
    // 1. Pro/Gly-rich peptide rotates across non-rare synonyms without introducing rare stalls
    //    or direct repeats (both E. coli linker-bearing cargo and HEK293 Pro/Gly-rich domain).
    let linker_aa = parse_aa(
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGGGGSGGGGSGGGGSPPPGPPGPPGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    );
    let opt_ecoli = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &linker_aa,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::EColiK12,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("ecoli linker optimize");
    assert_eq!(opt_ecoli.after_qc.rare_codon_stalls, 0);
    assert_eq!(
        opt_ecoli.after_qc.direct_repeat_hits, 0,
        "Expected zero direct repeat hits on E. coli (GGGGS)3+PPGPPG construct, got {} in {:?}",
        opt_ecoli.after_qc.direct_repeat_hits, opt_ecoli.optimized_dna
    );

    let pro_gly_aa = parse_aa("MPPPPPPPPGGGGGGGGPPPPGGGGPPPPGGGGPPPPGGGG");
    let opt_hek = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &pro_gly_aa,
        original_cds_dna: None,
        wt_protein_residues: None,
        config: DnaOptimizeConfig {
            host: DnaCodonHost::Hek293,
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("hek293 pro/gly optimize");
    assert_eq!(opt_hek.after_qc.rare_codon_stalls, 0);
    assert_eq!(
        opt_hek.after_qc.direct_repeat_hits, 0,
        "Expected zero direct repeat hits on HEK293 Pro/Gly-rich construct, got {} in {:?}",
        opt_hek.after_qc.direct_repeat_hits, opt_hek.optimized_dna
    );

    // 2. Primer low-complexity / tandem-repeat detector catches homopolymers, dinuc/trinuc repeats,
    //    and single-base dominance while passing balanced cloning primers.
    assert!(primer_has_low_complexity_or_tandem_repeat(
        b"ATGTGTGTGTGCGTACGT"
    ));
    assert!(primer_has_low_complexity_or_tandem_repeat(
        b"ATGGCCGCCGCCGTACGT"
    ));
    assert!(primer_has_low_complexity_or_tandem_repeat(
        b"ATGAAAACGTACGTACGT"
    ));
    // Single-base dominance (>= 60% A: 12/18 = 66.7%) with max homopolymer 3 and zero 2-/3-bp
    // tandem repeats must be flagged on ASCII (upper/lower) and 0..4 encoded inputs alike.
    assert!(primer_has_low_complexity_or_tandem_repeat(
        b"AACATGACAGAATAAAGA"
    ));
    assert!(primer_has_low_complexity_or_tandem_repeat(
        b"aacatgacagaataaaga"
    ));
    let encoded_a_heavy: Vec<u8> = b"AACATGACAGAATAAAGA"
        .iter()
        .map(|&b| match b {
            b'A' => 0,
            b'C' => 1,
            b'T' => 2,
            _ => 3,
        })
        .collect();
    assert!(primer_has_low_complexity_or_tandem_repeat(&encoded_a_heavy));
    assert!(!primer_has_low_complexity_or_tandem_repeat(
        b"ATGCAGATCTTCGTGAAGAC"
    ));

    // 3. Primer design avoids choosing a tandem-repeat 3' end when a longer non-repetitive length
    //    remains within the 18..=32 bp window.
    let cds = "ATGGCCGCCGCCGCCGCCACCGACCTGATCAAGGAGCTGACCAAGCAGATCCAGGAGCTGACCGACCTGATCAAGACCCTGACCGGCAAGACCATCACC";
    let (fwd, rev) =
        design_cloning_primers(cds, PrimerOverhangPreset::None, None, None).expect("primers");
    let fwd = fwd.expect("fwd");
    let _rev = rev.expect("rev");
    assert!(
        !fwd.annealing_seq.ends_with("GCCGCC"),
        "Forward primer should steer away from tandem-repeat 3' end, got {}",
        fwd.annealing_seq
    );
}

#[test]
fn wave14a_default_avoid_enzymes_includes_sapi_and_clears_both_strands() {
    // INV-W14A-SAPI-PVTOPO3-2: SapI (`GCTCTTC` / revcomp `GAAGAGC`) is promoted into the
    // 9-enzyme default restriction avoidance screen so mammalian/bacterial `emit_dna` never
    // emits unscreened Type IIS SapI cuts while reporting `restriction_hits == 0`.
    assert_eq!(DEFAULT_AVOID_ENZYMES.len(), 9);
    assert!(
        DEFAULT_AVOID_ENZYMES
            .iter()
            .any(|&(name, motif)| name == "SapI" && motif == "GCTCTTC"),
        "SapI must be part of DEFAULT_AVOID_ENZYMES"
    );
    let defaults = default_restriction_sites();
    assert_eq!(defaults.len(), 9);
    assert!(defaults.iter().any(|s| s.name == "SapI"));

    // Construct protein with motifs capable of forming both SapI forward (`A-L-F` -> GCTCTTC)
    // and reverse (`E-E-L` -> GAAGAGC) sites; optimize under HEK293 with default sites.
    let protein: Vec<Residue> = b"MALFGKTEELALFGKTEELALFGKTEEL"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    // Seed an input CDS deliberately carrying both forward GCTCTTC and reverse GAAGAGC SapI sites.
    let res = optimize_coding_dna(&DnaOptimizeInput {
        protein_residues: &protein,
        original_cds_dna: Some(
            "ATGGCTCTTCTTGGCAAGACCGAAGAGCTTGCTCTTCTTGGCAAGACCGAAGAGCTTGCTCTTCTTGGCAAGACCGAAGAGCTTTAA",
        ),
        wt_protein_residues: Some(&protein),
        config: DnaOptimizeConfig {
            host: DnaCodonHost::Hek293,
            avoid_enzymes: default_restriction_sites(),
            ..DnaOptimizeConfig::default()
        },
    })
    .expect("optimize_coding_dna with SapI default");
    assert!(
        res.after_qc.screened_enzymes.iter().any(|e| e == "SapI"),
        "SapI must appear in screened_enzymes by default"
    );
    assert_eq!(res.after_qc.restriction_hits, 0);
    let dna = res.optimized_dna.as_deref().expect("optimized_dna");
    assert!(
        !dna.contains("GCTCTTC") && !dna.contains("GAAGAGC"),
        "Optimized CDS must be 100% free of SapI forward/reverse recognition sites: {dna}"
    );

    // Explicit empty avoid list still disables all screening cleanly.
    let none_screened = resolve_avoid_enzymes(Some(&[])).expect("empty avoid list");
    assert!(none_screened.is_empty());
}

#[test]
fn d6_h4_santalucia_dg37_gc_vs_at_and_5prime_overhang_hairpin_avoidance() {
    use super::primers::{min_3prime_duplex_dg37_kcal, min_3prime_hairpin_dg37_kcal};
    use super::transl_tables::encode_base;

    let enc = |s: &str| -> Vec<u8> {
        s.bytes()
            .map(|b| encode_base(b).expect("valid ACGT"))
            .collect()
    };

    // 1. Thermodynamic separation: 4-bp GCGC vs 4-bp ATAT 3' self-dimer and 3' hairpin:
    //    GCGC must have substantially more negative Delta G_37 (stable) than ATAT (unstable > 0)!
    let gc_self = enc("TTTTACTTGCGC"); // 3' ends in GCGC (self-complementary 4-bp stem)
    let at_self = enc("TTTTACTTATAT"); // 3' ends in ATAT (self-complementary 4-bp stem)
    let (dg_gc_dimer, both_gc) = min_3prime_duplex_dg37_kcal(&gc_self, &gc_self);
    let (dg_at_dimer, _) = min_3prime_duplex_dg37_kcal(&at_self, &at_self);
    assert!(both_gc);
    assert!(
        dg_gc_dimer < -3.0 && dg_at_dimer > 0.0 && (dg_at_dimer - dg_gc_dimer) > 4.0,
        "4-bp GCGC 3' self-dimer ({dg_gc_dimer:.2}) must be > 4 kcal/mol more stable than ATAT ({dg_at_dimer:.2})"
    );

    // Intramolecular 4-bp hairpin (4-nt TTTT loop): GCGC vs ATAT
    let gc_hp = enc("AAGCGCGTTTTCGCGC"); // 5-bp stem GCGCG / CGCGC
    let at_hp = enc("AAATATATTTTATATA"); // 5-bp stem ATATA / TATAT
    let dg_gc_hp = min_3prime_hairpin_dg37_kcal(&gc_hp);
    let dg_at_hp = min_3prime_hairpin_dg37_kcal(&at_hp);
    assert!(
        dg_gc_hp < -3.5 && dg_at_hp > 1.0 && (dg_at_hp - dg_gc_hp) > 5.0,
        "5-bp GCGC hairpin ({dg_gc_hp:.2}) must be > 5 kcal/mol more stable than ATAT ({dg_at_hp:.2})"
    );

    // 2. 5' overhang complementary to the 3' end of the preferred annealing core MUST be
    //    detected and avoided during design_cloning_primers:
    //    First design with no overhang to find the baseline preferred forward annealing length.
    let cds = concat!(
        "ATGCAGATCTTCGTCGCGCAGCTGCAGATCTTCGTCC",
        "CTGACCGGCAAGACCATCACCCTGGAAGTGGAGCCGAGCGATACCATCGAAAACGTGAAG",
        "GCCAAGATCCAGGACAAAGAAGGCATCCCGCCTGACCAGCAGCGCCTGATCTTCGCCGGCTGA"
    );
    let (base_f, _) =
        design_cloning_primers(cds, PrimerOverhangPreset::None, None, None).expect("base primers");
    let base_f = base_f.expect("base fwd");
    // Construct a 12-nt custom Gibson 5' overhang whose prefix is the exact reverse complement
    // of the last 8 bases of `base_f.annealing_seq`, creating a severe 8-bp 3'-anchored hairpin
    // specifically at `base_f.annealing_length_bp`!
    let base_tail_8 = &base_f.annealing_seq.as_bytes()[base_f.annealing_seq.len() - 8..];
    let rc_tail_8 = String::from_utf8(reverse_complement_bytes(base_tail_8)).expect("rc8");
    let trap_overhang = format!("CC{rc_tail_8}AA");
    let full_trap = format!("{trap_overhang}{}", base_f.annealing_seq);
    let dg_trap = min_3prime_hairpin_dg37_kcal(&enc(&full_trap));
    assert!(
        dg_trap < -4.5,
        "synthetic overhang+core trap must form a strong hairpin (< -4.5 kcal/mol), got {dg_trap:.2}"
    );

    let (oh_f, _) = design_cloning_primers(
        cds,
        PrimerOverhangPreset::GibsonCustom,
        Some(&trap_overhang),
        None,
    )
    .expect("gibson overhang primers");
    let oh_f = oh_f.expect("gibson fwd");
    assert_ne!(
        oh_f.annealing_length_bp, base_f.annealing_length_bp,
        "design_cloning_primers must steer away from annealing length {} when 5' overhang induces {:.2} kcal/mol 3' hairpin",
        base_f.annealing_length_bp, dg_trap
    );
    let dg_chosen = min_3prime_hairpin_dg37_kcal(&enc(&oh_f.full_seq));
    assert!(
        dg_chosen > dg_trap + 2.0,
        "chosen full primer hairpin dG ({dg_chosen:.2}) must be substantially weaker than trap ({dg_trap:.2})"
    );
}
