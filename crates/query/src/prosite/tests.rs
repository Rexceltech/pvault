use super::*;

use pvault_core::packed::{pack_3di_5bit, pack_residues_5bit};
use pvault_core::types::{PolypeptideSlice, Residue, State3Di};

fn parse_seq(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn full(s: &[Residue]) -> PolypeptideSlice<'_> {
    PolypeptideSlice::full_length(s)
}

#[test]
fn test_compile_and_match_packed_3di() {
    let pat = PrositePattern::compile_3di("A-[CE]-x(2,4)-{S}-Y").expect("valid 3Di pattern");
    let states = [
        State3Di::S2,
        State3Di::S2,
        State3Di::S0,  // A
        State3Di::S3,  // E (matches [CE])
        State3Di::S5,  // x1
        State3Di::S6,  // x2
        State3Di::S7,  // x3
        State3Di::S1,  // C (matches {S}, since S is S15)
        State3Di::S19, // Y
        State3Di::S0,
        State3Di::S0,
        State3Di::S0,
        State3Di::S0,
        State3Di::S0,
    ];
    let packed = pack_3di_5bit(&states);
    assert!(pat.is_match_3di(&states));
    assert!(pat.is_match_packed_3di(&packed, states.len()));

    let mut bad_states = states;
    bad_states[7] = State3Di::S15; // S
    let bad_packed = pack_3di_5bit(&bad_states);
    assert!(!pat.is_match_3di(&bad_states));
    assert!(!pat.is_match_packed_3di(&bad_packed, bad_states.len()));

    // Non-Foldseek letters (B, J, O, U, Z) must be rejected cleanly
    for invalid in ["B-A-C", "A-[JU]-C", "A-{O}-D", "A-Z-C", "U-A-C"] {
        assert!(
            PrositePattern::compile_3di(invalid).is_err(),
            "expected '{invalid}' to be rejected"
        );
    }
}

#[test]
fn test_wide_variable_gap_carry_propagation_and_swar_anchor_skip() {
    let pat = PrositePattern::compile("C-x(2,6)-H-x(3,5)-C").expect("valid pattern");
    let bounds = pat.composition_bounds();
    assert_eq!(bounds.min_len, 8);
    assert_eq!(bounds.min_cys, 2);
    assert_eq!(bounds.min_his, 1);

    for gap1 in 0..=8 {
        for gap2 in 0..=7 {
            let mut seq_str = String::from("AAAAAAAAAAAAAAAAAAAAAAAA");
            seq_str.push('C');
            for _ in 0..gap1 {
                seq_str.push('A');
            }
            seq_str.push('H');
            for _ in 0..gap2 {
                seq_str.push('A');
            }
            seq_str.push('C');
            seq_str.push_str("AAAAAAAAAA");

            let residues = parse_seq(&seq_str);
            let packed = pack_residues_5bit(&residues);
            let expected = (2..=6).contains(&gap1) && (3..=5).contains(&gap2);
            assert_eq!(
                pat.is_match(full(&residues)),
                expected,
                "is_match failed for gap1={gap1}, gap2={gap2}"
            );
            assert_eq!(
                pat.is_match_packed(&packed, u16::try_from(residues.len()).unwrap()),
                expected,
                "is_match_packed failed for gap1={gap1}, gap2={gap2}"
            );
            assert_eq!(
                pat.find_first(full(&residues)).is_some(),
                expected,
                "find_first failed for gap1={gap1}, gap2={gap2}"
            );
        }
    }
}

#[test]
fn test_elm_regex_and_prosite_dialect_equivalence() {
    let pairs = [
        ("[RK]-x-{P}-[ST]-P", "[RK].[^P][ST]P"),
        ("<M-G-x(3)-[ST]", "^MG.{3}[ST]"),
        ("[RK]-x-K-D-E-L>", "[RK].KDEL$"),
        ("C-x(2,4)-C-x(12)-H-x(3,5)-H", "C.{2,4}C.{12}H.{3,5}H"),
    ];
    let test_seqs = [
        "MGGAASTAAAAARKASPAAAAARKAKDEL",
        "AAAAARKPSPTAAAAACAAACAAAAAAAAAAAAHAAAHAAAA",
        "MGAAAST",
        "ARKAKDEL",
    ];

    for (prosite_str, elm_str) in pairs {
        let p_pat = PrositePattern::compile(prosite_str).expect("compile PROSITE");
        let e_pat = PrositePattern::compile(elm_str).expect("compile ELM");
        assert_eq!(p_pat.anchors(), e_pat.anchors());
        for seq_s in test_seqs {
            let seq = parse_seq(seq_s);
            let packed = pack_residues_5bit(&seq);
            let len = u16::try_from(seq.len()).unwrap();
            assert_eq!(p_pat.is_match(full(&seq)), e_pat.is_match(full(&seq)));
            assert_eq!(
                p_pat.is_match_packed(&packed, len),
                e_pat.is_match_packed(&packed, len)
            );
            assert_eq!(p_pat.find_first(full(&seq)), e_pat.find_first(full(&seq)));
            assert_eq!(
                p_pat.find_all_spans(full(&seq)),
                e_pat.find_all_spans(full(&seq))
            );
        }
    }
}

#[test]
fn test_elm_zero_min_quantifiers_and_alternation() {
    // Test leading optional `^M?G.{2}[ST]` and inline alternation `([RK].[ST]P|[DE].[ST]P)`
    let n_pat = PrositePattern::compile("^M?G.{2}[ST]").expect("compile ^M?G.{2}[ST]");
    for (s, expected, exp_end) in [
        ("MGAASAAAA", true, Some(4)),
        ("GAASTAAAA", true, Some(3)),
        ("AGAASAAAA", false, None),
    ] {
        let seq = parse_seq(s);
        let packed = pack_residues_5bit(&seq);
        assert_eq!(n_pat.is_match(full(&seq)), expected, "seq={s}");
        assert_eq!(
            n_pat.is_match_packed(&packed, u16::try_from(seq.len()).unwrap()),
            expected,
            "packed seq={s}"
        );
        assert_eq!(n_pat.find_first(full(&seq)), exp_end, "find_first seq={s}");
    }

    let alt_pat = PrositePattern::compile("([RK].[ST]P|[DE].[ST]P)").expect("compile alternation");
    for (s, expected) in [
        ("AAAKASPAAA", true),
        ("AAADTSPAAA", true),
        ("AAAAASPAAA", false),
    ] {
        let seq = parse_seq(s);
        let packed = pack_residues_5bit(&seq);
        assert_eq!(alt_pat.is_match(full(&seq)), expected);
        assert_eq!(
            alt_pat.is_match_packed(&packed, u16::try_from(seq.len()).unwrap()),
            expected
        );
    }

    // Up to MAX_MOTIF_BRANCHES (= 8) branches are accepted; > 8 branches or unbounded `*` / `+` are rejected.
    let five_way = PrositePattern::compile("(AA|CC|DD|EE|FF)").expect("5 branches <= 8");
    assert!(five_way.is_match(full(&parse_seq("XXFFXX"))));
    let eight_way =
        PrositePattern::compile("(AA|CC|DD|EE|FF|GG|HH|II)").expect("8 branches == MAX");
    assert!(eight_way.is_match(full(&parse_seq("XXIIXX"))));
    assert!(!eight_way.is_match(full(&parse_seq("XXKKXX"))));
    assert!(PrositePattern::compile("A.*B").is_err());
    assert!(PrositePattern::compile("A.+B").is_err());
    assert!(PrositePattern::compile("(AA|CC|DD|EE|FF|GG|HH|II|KK)").is_err());
}

#[test]
fn test_optimizer_two_sided_electrostatic_and_topology_motif_pruning() {
    use crate::dsl::{FilterExpr, optimize_filter_expr};

    // 1. Two-sided BothTermini count & aliphatic ceilings contradict lower bounds.
    let cys_contra = FilterExpr::parse("cys >= 1 AND motif = '^[DE](10)$'").expect("parse");
    assert_eq!(optimize_filter_expr(&cys_contra).expr, FilterExpr::Empty);

    let ai_contra =
        FilterExpr::parse("aliphatic_index >= 50 AND motif = '^[DE](10)$'").expect("parse");
    assert_eq!(optimize_filter_expr(&ai_contra).expr, FilterExpr::Empty);

    // 2. BothTermini electrostatic upper bounds contradict positive charge / high pI.
    let charge_contra = FilterExpr::parse("charge >= 2.0 AND motif = '^[DE](10)$'").expect("parse");
    assert_eq!(optimize_filter_expr(&charge_contra).expr, FilterExpr::Empty);

    let pi_contra = FilterExpr::parse("pi >= 7.0 AND motif = '^[DE](10)$'").expect("parse");
    assert_eq!(optimize_filter_expr(&pi_contra).expr, FilterExpr::Empty);

    // 3. BothTermini GRAVY upper bound contradicts high GRAVY.
    let gravy_contra = FilterExpr::parse("gravy >= 0.0 AND motif = '^[DE](10)$'").expect("parse");
    assert_eq!(optimize_filter_expr(&gravy_contra).expr, FilterExpr::Empty);

    // 4. Fixed-width hydrophobic TM/SP motif contradicts tm_helices = 0 AND has_signal_peptide = false.
    let topo_contra = FilterExpr::parse(
        "tm_helices = 0 AND has_signal_peptide = false AND motif = 'I(9)-[ILF]-I(9)'",
    )
    .expect("parse");
    assert_eq!(optimize_filter_expr(&topo_contra).expr, FilterExpr::Empty);

    // 5. Post-34 motif A(35)-I(19) is within SP_SCAN_WINDOW (48) so it is NOT statically empty
    // without has_signal_peptide = false, whereas adding has_signal_peptide = false contradicts tm_helices = 0.
    let post35_no_sp = FilterExpr::parse(
        "tm_helices = 0 AND has_signal_peptide = false AND motif = 'A(35)-I(19)'",
    )
    .expect("parse");
    assert_eq!(optimize_filter_expr(&post35_no_sp).expr, FilterExpr::Empty);

    // 6. SignalPeptideOrTm motif with len <= 34 forbids SP (min SP seq len = 35) and contradicts tm_helices = 0.
    let short_tm_contra =
        FilterExpr::parse("len <= 34 AND tm_helices = 0 AND motif = 'I(19)'").expect("parse");
    assert_eq!(
        optimize_filter_expr(&short_tm_contra).expr,
        FilterExpr::Empty
    );

    // 7. Negated impossible motif is pruned as tautological (leaving only the base filter).
    let neg_redundant =
        FilterExpr::parse("tm_helices = 0 AND has_signal_peptide = false AND motif != 'I(19)'")
            .expect("parse");
    let opt_neg = optimize_filter_expr(&neg_redundant);
    assert!(opt_neg.applied_rewrites > 0);
    assert!(
        !format!("{:?}", opt_neg.expr).contains("PrositeMotif"),
        "impossible negated motif should be eliminated: {:?}",
        opt_neg.expr
    );
}

#[test]
fn test_synthetic_motif_soa_selectivity_gate() {
    use crate::dsl::eval::fused::plan::{
        SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE, TopologyBoundContext,
        compile_biophys_and_motif_bounds_with_len,
    };
    use crate::dsl::{CompOp, NumericPredicate, PredicatePolarity};
    use pvault_core::biophysics::BiophysicsMetric;
    use pvault_core::column_stats::{ColumnCdf256, VaultColumnStats};
    use pvault_core::types::BiophysicsColumnId;

    // Build synthetic stats where 95% of sequences have CysCount >= 1 (950 permille > 850 gate)
    // and 50% of sequences have ProCount >= 2 (500 permille <= 850 gate).
    let mut stats = VaultColumnStats::empty();
    let mut cys_hist = [0u16; 256];
    cys_hist[0] = 50;
    cys_hist[2] = 950;
    stats.biophys_cdf[BiophysicsColumnId::CysCount.as_usize()] =
        ColumnCdf256::from_histogram(&cys_hist);
    let mut pro_hist = [0u16; 256];
    pro_hist[0] = 500;
    pro_hist[3] = 500;
    stats.biophys_cdf[BiophysicsColumnId::ProCount.as_usize()] =
        ColumnCdf256::from_histogram(&pro_hist);

    let pat = PrositePattern::compile("C-P-P").expect("compile C-P-P");
    let compiled = compile_biophys_and_motif_bounds_with_len(
        &[],
        &[(&pat, PredicatePolarity::Positive)],
        &[],
        None,
        TopologyBoundContext::default(),
        Some(&stats),
    );
    assert!(
        compiled
            .iter()
            .all(|cp| cp.metric() != BiophysicsMetric::CysCount),
        "950 permille > {SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE} synthetic CysCount must be gated out"
    );
    assert!(
        compiled
            .iter()
            .any(|cp| cp.metric() == BiophysicsMetric::ProCount),
        "500 permille <= {SYNTHETIC_MOTIF_SOA_MAX_SURVIVAL_PERMILLE} synthetic ProCount must be retained"
    );

    // Explicit user predicates are NEVER dropped by the synthetic motif gate, even at 950 permille.
    let user_cys = NumericPredicate::compare(CompOp::Ge, 1.0);
    let compiled_with_user = compile_biophys_and_motif_bounds_with_len(
        &[(BiophysicsMetric::CysCount, &user_cys)],
        &[(&pat, PredicatePolarity::Positive)],
        &[],
        None,
        TopologyBoundContext::default(),
        Some(&stats),
    );
    assert!(
        compiled_with_user
            .iter()
            .any(|cp| cp.metric() == BiophysicsMetric::CysCount),
        "explicit user CysCount predicate must always be retained"
    );
}

#[test]
fn test_non_canonical_residue_exclusion_and_swar12_single_anchor() {
    // Regression test for P0-1: `C-{X}-H` / `C[^X]H` must NOT treat `{X}` / `[^X]` as a full wildcard
    let pat_no_x = PrositePattern::compile("C-{X}-H").expect("compile C-{X}-H");
    let seq_x = parse_seq("AACXHAA");
    let packed_x = pack_residues_5bit(&seq_x);
    assert!(!pat_no_x.is_match(full(&seq_x)));
    assert!(!pat_no_x.is_match_packed(&packed_x, u16::try_from(seq_x.len()).unwrap()));
    assert!(pat_no_x.find_all_spans(full(&seq_x)).is_empty());

    let seq_ok = parse_seq("AACAHAA");
    let packed_ok = pack_residues_5bit(&seq_ok);
    assert!(pat_no_x.is_match(full(&seq_ok)));
    assert!(pat_no_x.is_match_packed(&packed_ok, u16::try_from(seq_ok.len()).unwrap()));
    assert_eq!(pat_no_x.find_all_spans(full(&seq_ok)).len(), 1);

    // Verify 12-lane SWAR single-anchor (`delta == 0`, e.g. `C-x(2,4)-C`, `[RK]-x(2,3)-[DE]-x(2,3)-Y`)
    // and `delta <= 4` dual-anchor (`N-{P}-[ST]-{P}`) across all alignment offsets `0..64`
    for pat_str in [
        "C-x(2,4)-C",
        "[RK]-x(2,3)-[DE]-x(2,3)-Y",
        "N-{P}-[ST]-{P}",
        "C-x(2)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H",
    ] {
        let pat = PrositePattern::compile(pat_str).expect("compile motif");
        for pre in 0..40 {
            for suf in 0..30 {
                let mut s = "A".repeat(pre);
                s.push_str("CAACKAAEDAAYAAANASTACAAACAALAAAAAAAAHAAAAH");
                s.push_str(&"G".repeat(suf));
                let seq = parse_seq(&s);
                let packed = pack_residues_5bit(&seq);
                let len = u16::try_from(seq.len()).unwrap();
                assert_eq!(
                    pat.is_match_packed(&packed, len),
                    pat.is_match(full(&seq)),
                    "mismatch for {pat_str} at pre={pre}, suf={suf}"
                );
            }
        }
    }
}

#[test]
fn test_rm79_packed_char_class_swar_window_and_extended_bounds() {
    // 1. Verify bit-shifted 8-residue SWAR `unpack_packed_window` across all bit alignments `0..8` and lengths `0..=64`
    let seq = parse_seq(
        "ACDEFGHIKLMNPQRSTVWYBZXACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
    );
    let packed = pack_residues_5bit(&seq);
    for win_start in 0..=16 {
        for win_len in 0..=64 {
            if win_start + win_len > seq.len() {
                continue;
            }
            let mut buf = [Residue::A; 64];
            assert!(unpack_packed_window(&packed, win_start, win_len, &mut buf));
            assert_eq!(
                &buf[..win_len],
                &seq[win_start..win_start + win_len],
                "window mismatch at win_start={win_start}, win_len={win_len}"
            );
        }
    }

    // 2. Verify packed small character-class anchors (`1..=4` codes) and BothTermini across all alignment offsets
    for pat_str in [
        "[LIVM]-x(2)-[DE]-x(3)-[RK]",
        "[AVIL]-x(4)-[FYW]",
        "[LIVMFW](4)-[AVIL](3)-[LIVMFW](5)-[AVIL](3)-[LIVMFW](4)",
        "<M-x(2,5)-[RK]>",
    ] {
        let pat = PrositePattern::compile(pat_str).expect("compile motif");
        for pre in 0..32 {
            for suf in 0..24 {
                for hit in [true, false] {
                    let mut s = "A".repeat(pre);
                    if hit {
                        s.push_str("LAADAAAKAAAVAAAAYLLLLAAALLLLLAAALLLL");
                    } else {
                        s.push_str("GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG");
                    }
                    s.push_str(&"G".repeat(suf));
                    let seq_r = parse_seq(&s);
                    let pk = pack_residues_5bit(&seq_r);
                    let len = u16::try_from(seq_r.len()).unwrap();
                    assert_eq!(
                        pat.is_match_packed(&pk, len),
                        pat.is_match(full(&seq_r)),
                        "mismatch for {pat_str} at pre={pre}, suf={suf}, hit={hit}"
                    );
                }
            }
        }
    }

    // 3. Verify extended `MotifCompositionBounds` (`max_len`, `min_charged_dekr`, `min_aliphatic`, `min_distinct_canon_classes`, `min_max_hydro_19_tenths`)
    let char_pat = PrositePattern::compile("[LIVM]-x(2)-[DE]-x(3)-[RK]").unwrap();
    let cb = char_pat.composition_bounds();
    assert_eq!(cb.min_len, 8);
    assert_eq!(cb.max_len, None);
    assert_eq!(cb.min_acidic, 1);
    assert_eq!(cb.min_basic, 1);
    assert_eq!(cb.min_charged_dekr, 2);
    assert_eq!(cb.min_distinct_canon_classes, 2);

    let both_pat = PrositePattern::compile("<M-x(2,5)-[RK]>").unwrap();
    assert_eq!(both_pat.composition_bounds().min_len, 4);
    assert_eq!(both_pat.composition_bounds().max_len, Some(7));

    let hydro_pat =
        PrositePattern::compile("[LIVMF](4)-[AVIL](3)-[LIVMF](5)-[AVIL](3)-[LIVMF](4)").unwrap();
    let hb = hydro_pat.composition_bounds();
    assert_eq!(hb.min_aliphatic, 6);
    assert_eq!(hb.min_max_hydro_19_tenths, 13 * 19 + 6 * 18);
}

#[test]
fn test_is_match_packed_subwindow_parity_across_all_alignments() {
    let full_seq =
        parse_seq("ACDEFGHIKLMNPQRSTVWYCACAACACGHACDEFKDELMAAAARSTVWYCACAACACGHALIVMAADAAAKKDEL");
    let packed = pack_residues_5bit(&full_seq);
    for pat_str in [
        "C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H",
        "[LIVM]-x(2)-[DE]-x(3)-[RK]",
        "[LIVMFW](2)-x(1,3)-[AVIL](2)",
        "<M-x(1,4)-[RK]",
        "K-D-E-L>",
        "<M-A-A-A-A-R>",
    ] {
        let pat = PrositePattern::compile(pat_str).expect("compile motif");
        for start in 0..full_seq.len() {
            for end in start..=full_seq.len() {
                let sub_slice = &full_seq[start..end];
                let start_u16 = u16::try_from(start).unwrap();
                let len_u16 = u16::try_from(end - start).unwrap();
                assert_eq!(
                    pat.is_match_packed_subwindow(&packed, start_u16, len_u16),
                    pat.is_match(full(sub_slice)),
                    "subwindow mismatch for {pat_str} at [{start}..{end})"
                );
            }
        }
    }
}

#[test]
fn test_motif_span_niche_and_packed_equivalence_across_lengths() {
    assert_eq!(core::mem::size_of::<Option<MotifSpan>>(), 4);

    let pat = PrositePattern::compile("C-x(2,4)-C").unwrap();
    let seq = parse_seq("AACGGCAACAGGGCA");
    let spans = pat.find_all_spans(full(&seq));
    assert_eq!(spans.len(), 3);
    assert_eq!((spans[0].start_pos.get(), spans[0].end_pos.get()), (3, 6));
    assert_eq!((spans[1].start_pos.get(), spans[1].end_pos.get()), (6, 9));
    assert_eq!((spans[2].start_pos.get(), spans[2].end_pos.get()), (9, 14));

    let fixed_pat = PrositePattern::compile("[ACDEFG]-x(2)-[HIKLMN]-[PQRSTV]").unwrap();
    let var_pat = PrositePattern::compile("[ACDEFG]-x(1,3)-[HIKLMN]").unwrap();
    let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
    for len in 0..=40_usize {
        for _ in 0..64 {
            let centroid: Vec<Residue> = (0..len)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    Residue::ALL[usize::try_from(rng % 26).unwrap()]
                })
                .collect();
            let packed_c = pack_residues_5bit(&centroid);
            let c_len_u16 = u16::try_from(centroid.len()).unwrap();
            assert_eq!(
                fixed_pat.is_match_packed(&packed_c, c_len_u16),
                fixed_pat.is_match(full(&centroid))
            );
            assert_eq!(
                var_pat.is_match_packed(&packed_c, c_len_u16),
                var_pat.is_match(full(&centroid))
            );
        }
    }
}

#[test]
fn test_shift_or_four_consecutive_optional_tokens() {
    let pat = PrositePattern::compile("A-x(0,1)-x(0,1)-x(0,1)-x(0,1)-B").unwrap();
    for matching in ["AB", "ACDB", "AB", "AWB", "AWYB", "AWYFB", "GGGGABGGGG"] {
        let seq = parse_seq(matching);
        let packed = pack_residues_5bit(&seq);
        let len_u16 = u16::try_from(seq.len()).unwrap();
        assert!(
            pat.is_match(full(&seq)),
            "Expected A-x(0,1)-x(0,1)-x(0,1)-x(0,1)-B to match {matching}"
        );
        assert!(
            pat.is_match_packed(&packed, len_u16),
            "Expected packed Shift-Or to match {matching}"
        );
        assert!(
            pat.find_first(full(&seq)).is_some(),
            "Expected find_first to locate match in {matching}"
        );
        assert!(
            !pat.find_all_spans(full(&seq)).is_empty(),
            "Expected find_all_spans to locate match in {matching}"
        );
    }

    let too_far = parse_seq("ACDEFGB");
    let packed_far = pack_residues_5bit(&too_far);
    assert!(!pat.is_match(full(&too_far)));
    assert!(!pat.is_match_packed(&packed_far, u16::try_from(too_far.len()).unwrap()));
}

#[test]
fn test_named_motif_catalog_totality_and_resolution() {
    use super::catalog::{
        MotifCatalogSource, MotifCategory, resolve_named_motif, search_motif_catalog,
    };
    use super::catalog_data::{CURATED_MOTIFS, PROSITE_BY_ID_INDEX, PROSITE_MOTIFS};

    assert_eq!(CURATED_MOTIFS.len(), 89);
    assert_eq!(PROSITE_MOTIFS.len(), 1304);
    assert_eq!(PROSITE_BY_ID_INDEX.len(), PROSITE_MOTIFS.len());

    // 1. Every curated motif compiles and resolves via @<id>
    for entry in &CURATED_MOTIFS {
        let handle = format!("@{}", entry.id);
        let resolved = resolve_named_motif(&handle).expect("curated motif must resolve");
        assert_eq!(resolved.handle_id, entry.id);
        assert_eq!(resolved.source, MotifCatalogSource::Curated);
        if entry.category.is_3di() {
            let compiled = PrositePattern::compile_3di(&handle)
                .unwrap_or_else(|e| panic!("Curated 3Di motif @{}: {e}", entry.id));
            assert!(compiled.min_len() >= 1);
            assert!(PrositePattern::compile(&handle).is_err());
        } else {
            let compiled = PrositePattern::compile(&handle)
                .unwrap_or_else(|e| panic!("Curated 1D motif @{}: {e}", entry.id));
            assert!(compiled.min_len() >= 1);
            assert!(PrositePattern::compile_3di(&handle).is_err());
        }
    }

    // 2. Every official ExPASy PROSITE motif compiles and resolves by @PSxxxxx and @<ID>
    for (idx, entry) in PROSITE_MOTIFS.iter().enumerate() {
        if idx > 0 {
            assert!(
                PROSITE_MOTIFS[idx - 1].accession < entry.accession,
                "PROSITE_MOTIFS must be strictly sorted by accession"
            );
        }
        let by_acc = resolve_named_motif(&format!("@{}", entry.accession))
            .unwrap_or_else(|e| panic!("Failed to resolve @{}: {e}", entry.accession));
        assert_eq!(by_acc.pattern, entry.pattern);

        let by_id = resolve_named_motif(&format!("@{}", entry.id))
            .unwrap_or_else(|e| panic!("Failed to resolve @{}: {e}", entry.id));
        assert_eq!(by_id.pattern, entry.pattern);

        let compiled =
            PrositePattern::compile(&format!("@{}", entry.accession)).unwrap_or_else(|e| {
                panic!(
                    "PROSITE pattern {} ({}: '{}') failed to compile: {e}",
                    entry.accession, entry.id, entry.pattern
                )
            });
        assert!(compiled.min_len() >= 1);
        assert!(compiled.len() <= 64);
    }

    // 3. Unknown @motif yields helpful fuzzy suggestion
    let err = PrositePattern::compile("@walker_z")
        .unwrap_err()
        .to_string();
    assert!(err.contains("@walker_a"), "unexpected error: {err}");

    let page = search_motif_catalog(
        Some("zinc"),
        Some(MotifCategory::CofactorMetal),
        Some(MotifCatalogSource::Curated),
        0,
        20,
    );
    assert!(page.total_matches >= 3);
}

#[test]
fn test_terminal_packed_gates_and_teddy_selectivity_gate() {
    use pvault_core::packed::pack_residues_5bit;

    // 1. N-terminal & C-terminal packed 1-2 residue gates (INV-PROSITE-TERMINAL-PACKED-GATE)
    let nterm = PrositePattern::compile("<M-[GAVLIMFWP]-x(2)-[ST]-[LIVM]-x(3)-[RK]").unwrap();
    let cterm = PrositePattern::compile("[KRHQSAP]-[DENQT]-E-L>").unwrap();
    let cterm_opt = PrositePattern::compile("K-D-E-L(0,1)>").unwrap();

    for seq_str in [
        "MVAASTAAARK",
        "MVAASTAAARX",
        "AVAASTAAARK",
        "MKAASTAAARK",
        "ACDEFGHIKLMNPQRSTVWYKDEL",
        "ACDEFGHIKLMNPQRSTVWYKDAL",
        "ACDEFGHIKLMNPQRSTVWYKDEE",
        "ACDEFGHIKLMNPQRSTVWYKDE",
        "L",
        "EL",
        "M",
    ] {
        let seq: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let packed = pack_residues_5bit(&seq);
        let len = u16::try_from(seq.len()).unwrap();
        assert_eq!(
            nterm.is_match_packed(&packed, len),
            nterm.is_match(full(&seq)),
            "nterm mismatch on {seq_str}"
        );
        assert_eq!(
            cterm.is_match_packed(&packed, len),
            cterm.is_match(full(&seq)),
            "cterm mismatch on {seq_str}"
        );
        assert_eq!(
            cterm_opt.is_match_packed(&packed, len),
            cterm_opt.is_match(full(&seq)),
            "cterm_opt mismatch on {seq_str}"
        );
    }

    // 2. High-probability class Teddy anchor suppression (INV-PROSITE-TEDDY-SELECTIVITY-GATE)
    let tm =
        PrositePattern::compile("[LIVMFW](4)-[AVIL](3)-[LIVMFW](5)-[AVIL](3)-[LIVMFW](4)").unwrap();
    assert!(
        !tm.branches()[0].has_teddy_anchor(),
        "unselective class anchor [AVIL]-[AVIL] must be suppressed in favor of single-pass Shift-Or"
    );
    for seq_str in [
        "ACDEFGHIKLMNPQRSTVWYLLLLAAALLLLLVVIILLLLACDEFGHIKLMNPQRSTVWY",
        "LLLLAAALLLLLAAACCCLLLL",
        "AVILAVILAVILAVILAVILAVILAVILAVIL",
    ] {
        let seq: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
        let packed = pack_residues_5bit(&seq);
        let len = u16::try_from(seq.len()).unwrap();
        assert_eq!(
            tm.is_match_packed(&packed, len),
            tm.is_match(full(&seq)),
            "tm packed mismatch on {seq_str}"
        );
        assert_eq!(
            !tm.find_all_spans(full(&seq)).is_empty(),
            tm.is_match(full(&seq)),
            "tm spans mismatch on {seq_str}"
        );
    }
}
