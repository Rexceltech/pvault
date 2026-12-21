use super::*;

#[test]
fn inv2_pdom_truncation_monotonic_and_construct_overlap_precondition() {
    let bounds = Some((150u16, 162u16));

    // 1. Excised sibling domain (mapped == 0) MUST leave has_canonical_bounds == false and no truncation
    let (has_b0, tr0) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 0,
        canon_len: 160,
        exact: 0,
        conserved: 0,
        canonical_len_bounds: bounds,
        family_name: Some("PF00959"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(!has_b0 && tr0.is_none());

    // 2. Intact natural short WT member (canon_len = 140 < p10 = 150, mapped = 140, missing = 0) -> 0% FPR!
    let (has_b_wt, tr_wt) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 140,
        canon_len: 140,
        exact: 140,
        conserved: 140,
        canonical_len_bounds: bounds,
        family_name: Some("PF00959"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(has_b_wt && tr_wt.is_none());

    // 3. Monotonic chop on T4L-like domain (canon_len = 160, p10 = 150, p50 = 162):
    //    mapped = 115 (missing = 45 >= 15, mapped < 150) -> TruncatedPdom
    let (has_b_chop, tr_chop) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 115,
        canon_len: 160,
        exact: 115,
        conserved: 115,
        canonical_len_bounds: bounds,
        family_name: Some("PF00959"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(has_b_chop);
    let tr = tr_chop.expect("truncated");
    assert_eq!(
        (tr.mapped_aa, tr.family_p10_aa, tr.family_p50_aa),
        (115, 150, 162)
    );

    // 4. Deeper chop (mapped = 80) is strictly worse than shallower chop (mapped = 115)
    let (_, tr_deep) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 80,
        canon_len: 160,
        exact: 80,
        conserved: 80,
        canonical_len_bounds: bounds,
        family_name: Some("PF00959"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    let tr_deep = tr_deep.expect("deep truncated");
    assert!(tr_deep.is_worse_than(&tr));
    assert!(!tr.is_worse_than(&tr_deep));

    // 5. Windowed sub-slice veto (`WindowedSubSliceVeto`) NEVER emits truncation
    let (has_b_win, tr_win) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 80,
        canon_len: 160,
        exact: 80,
        conserved: 80,
        canonical_len_bounds: bounds,
        family_name: Some("PF00959"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::WindowedSubSliceVeto,
    });
    assert!(!has_b_win && tr_win.is_none());
}

#[test]
fn inv2_pdom_truncation_deflated_p10_and_viral_fusion_guard() {
    // TrEMBL-fragment-deflated p10 (CAH2-like p10=112, p50=235): half-domain chop (120/249)
    // and Nchop50 (209/249) at high identity MUST trigger, while low-identity twilight-zone
    // alignment (2SRC SH3 vs FGR_FSVGR Actin: exact=8/37 = 21%) MUST NOT trigger.
    let cah2_bounds = Some((112u16, 235u16));
    let (has_cah2_half, tr_cah2_half) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 120,
        canon_len: 249,
        exact: 120,
        conserved: 120,
        canonical_len_bounds: cah2_bounds,
        family_name: Some("PF00194"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(has_cah2_half && tr_cah2_half.is_some());

    let (_, tr_cah2_chop50) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 209,
        canon_len: 249,
        exact: 209,
        conserved: 209,
        canonical_len_bounds: cah2_bounds,
        family_name: Some("PF00194"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(tr_cah2_chop50.is_some());

    let (has_twilight, tr_twilight) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 37,
        canon_len: 141,
        exact: 8,
        conserved: 20,
        canonical_len_bounds: Some((132u16, 354u16)),
        family_name: Some("PF00022"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(!has_twilight && tr_twilight.is_none());

    // 7. Viral-fusion partial-domain overlap below 20% of canonical family p50
    //    (2SRC_A SH3-SH2 linker tail overlapping 37 aa of FGR_FSVGR's 141-aa Actin fragment
    //    where PF00022 p50 = 354 -> 37/354 = 10.5% < 20%) MUST NOT falsely flag truncation.
    let (has_fusion_tail, tr_fusion_tail) =
        evaluate_pdom_record_truncation(&PdomTruncationSample {
            mapped: 37,
            canon_len: 141,
            exact: 18,
            conserved: 25,
            canonical_len_bounds: Some((132u16, 354u16)),
            family_name: Some("PF00022"),
            donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
            truncation_policy: TruncationEvalPolicy::FullConstruct,
        });
    assert!(!has_fusion_tail && tr_fusion_tail.is_none());

    // 8. INV-W11-CLEAVED-PDB-GUARD-4: unreviewed fragment donor (e.g., UniParc UPI 167-aa GFP
    //    fragment vs PF01353 p50 = 211 aa) MUST detect truncation on a 158-aa near-exact construct,
    //    whereas a reviewed Swiss-Prot naturally short isoform (106/106) remains untouched.
    let (has_unrev, tr_unrev) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 158,
        canon_len: 167,
        exact: 158,
        conserved: 158,
        canonical_len_bounds: Some((78u16, 211u16)),
        family_name: Some("PF01353"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::UniParcUpi,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(
        has_unrev && tr_unrev.is_some(),
        "unreviewed fragment donor (167 < p50=211) must not mask severe GFP truncation"
    );
    let (has_rev_short, tr_rev_short) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: 106,
        canon_len: 106,
        exact: 106,
        conserved: 106,
        canonical_len_bounds: Some((78u16, 211u16)),
        family_name: Some("PF01353"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    assert!(
        has_rev_short && tr_rev_short.is_none(),
        "reviewed naturally short Swiss-Prot isoform (missing_vs_canon == 0) must remain exempt"
    );
}

fn mk_span(s: u16, e: u16, fam: &str, bounds: Option<(u16, u16)>) -> LabeledDomainSpan {
    LabeledDomainSpan {
        span: ConstructSpan1::from_raw_1based(s, e).expect("valid span"),
        family_name: Some(fam.to_owned()),
        canonical_len_bounds: bounds,
    }
}

fn mk_trunc(mapped: u16, canon: u16, p10: u16, p50: u16, fam: &str) -> PdomDomainTruncation {
    PdomDomainTruncation {
        mapped_aa: mapped,
        canon_len_aa: canon,
        missing_vs_canon_aa: canon.saturating_sub(mapped),
        family_p10_aa: p10,
        family_p50_aa: p50,
        near_exact: false,
        family_label: Some(fam.to_owned()),
    }
}

#[test]
fn inv1_pdom_ranker_hba_full_sibling_beats_partial_fragment_both_orders() {
    let partial = PdomProjectionResult {
        spans: vec![mk_span(27, 102, "PF00042", Some((105, 111)))],
        truncated_domain: Some(mk_trunc(76, 111, 105, 111, "PF00042")),
        truncated_locus: ConstructSpan1::from_raw_1based(27, 102),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: false,
        exact_id_bp: 9_800,
        min_parent_canon_len_bp: 6_846,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
    };
    let full = PdomProjectionResult {
        spans: vec![mk_span(27, 137, "PF00042", Some((105, 111)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_900,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    for pair in [
        [(partial.clone(), "A0A1234567"), (full.clone(), "P69905")],
        [(full.clone(), "P69905"), (partial.clone(), "A0A1234567")],
    ] {
        let mut r = PdomBatchRanker::default();
        for (cand, stem) in pair {
            r.push(cand, Some(stem));
        }
        let win = r.finish();
        assert_eq!(win.spans.len(), 1);
        assert_eq!(
            (
                win.spans[0].span.start_1based(),
                win.spans[0].span.end_1based()
            ),
            (27, 137)
        );
        assert!(
            win.truncated_domain.is_none(),
            "losing fragment must not pollute full winner"
        );
    }
}

#[test]
fn inv1_pdom_ranker_preserves_below_median_wt_and_trembl_high_id_wt() {
    // 1. Intact below-median T4L WT (P00720, 160 aa < p50 162, floor 129, 100% id) vs longer sibling
    let t4l_wt = PdomProjectionResult {
        spans: vec![mk_span(1, 160, "PF00959", Some((121, 162)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 10_000,
        min_parent_canon_len_bp: 9_876,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let longer_sib = PdomProjectionResult {
        spans: vec![mk_span(1, 160, "PF00959", Some((121, 162)))],
        truncated_domain: Some(mk_trunc(160, 178, 121, 162, "PF00959")),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 160),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 8_800,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let mut r1 = PdomBatchRanker::default();
    r1.push(longer_sib, Some("P00721"));
    r1.push(t4l_wt, Some("P00720"));
    assert!(r1.finish().truncated_domain.is_none());

    // 2. Intact 100%-id 10-char TrEMBL WT (160 < p50 175) vs divergent 86%-id longer 6-char Swiss-Prot
    let trembl_wt = PdomProjectionResult {
        spans: vec![mk_span(1, 160, "PF09999", Some((120, 175)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 10_000,
        min_parent_canon_len_bp: 9_142,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
    };
    let div_sp = PdomProjectionResult {
        spans: vec![mk_span(1, 160, "PF09999", Some((120, 175)))],
        truncated_domain: Some(mk_trunc(160, 185, 120, 175, "PF09999")),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 160),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 8_600,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let mut r2 = PdomBatchRanker::default();
    r2.push(div_sp, Some("P12345"));
    r2.push(trembl_wt, Some("A0A9999999"));
    assert!(
        r2.finish().truncated_domain.is_none(),
        "divergent 86%-id Swiss-Prot sibling must never override 100%-id TrEMBL WT"
    );
}

#[test]
fn inv1_pdom_ranker_strict_monotonicity_across_moderate_and_severe_70pct_chops() {
    // 1. Moderate chop (CAH2 Nchop50: mapped 210, p50 235): exact parent P00918 (100% id, trunc)
    //    vs lower-identity shorter 6-char sibling (92% id, canon_len 220, missing 10 < 15 -> no trunc).
    let exact_parent = PdomProjectionResult {
        spans: vec![mk_span(1, 210, "PF00194", Some((112, 235)))],
        truncated_domain: Some(mk_trunc(210, 257, 112, 235, "PF00194")),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 210),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 10_000,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let shorter_div_sp = PdomProjectionResult {
        spans: vec![mk_span(1, 210, "PF00194", Some((112, 235)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_200,
        min_parent_canon_len_bp: 9_361,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let mut r_mod = PdomBatchRanker::default();
    r_mod.push(shorter_div_sp, Some("P00919"));
    r_mod.push(exact_parent, Some("P00918"));
    assert!(r_mod.finish().truncated_domain.is_some());

    // 2. Severe <70% cliff (GFP_N70: mapped 157 < floor 168): 0-span P42212 vs >=80%*p50 TrEMBL ORF
    let gfp_zero_span = PdomProjectionResult {
        spans: Vec::new(),
        truncated_domain: Some(mk_trunc(157, 227, 78, 211, "PF01353")),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 157),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 10_000,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let gfp_orf_sib = PdomProjectionResult {
        spans: vec![mk_span(1, 157, "PF01353", Some((78, 211)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_800,
        min_parent_canon_len_bp: 8_009,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
    };
    let mut r_sev = PdomBatchRanker::default();
    r_sev.push(gfp_orf_sib, Some("A0A0000001"));
    r_sev.push(gfp_zero_span, Some("P42212"));
    assert!(r_sev.finish().truncated_domain.is_some());

    // 3. Case B.3 same-tier 0-span parent override when mapped >= floor (canon_len > (0.80/0.70)*p50)
    //    e.g. p50=200, floor=160, true parent canon_len=250 (mapped=170 < 70%*250=175 -> 0 spans, 100% id)
    //    vs same-tier shorter sibling canon_len=180 (mapped=170, missing=10<15, 96% id).
    let true_0span = PdomProjectionResult {
        spans: Vec::new(),
        truncated_domain: Some(mk_trunc(170, 250, 140, 200, "PF08888")),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 170),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 10_000,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let same_tier_sib = PdomProjectionResult {
        spans: vec![mk_span(1, 170, "PF08888", Some((140, 200)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_600,
        min_parent_canon_len_bp: 9_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let mut r_b3 = PdomBatchRanker::default();
    r_b3.push(same_tier_sib, Some("P88889"));
    r_b3.push(true_0span, Some("P88888"));
    assert!(
        r_b3.finish().truncated_domain.is_some(),
        "Case B.3 same-tier 0-span parent with higher exact_id_bp must preserve TruncatedPdom"
    );
}

#[test]
fn inv1_pdom_ranker_disjoint_multidomain_and_unbounded_case_c() {
    // Case B disjoint multi-domain locus preservation + Case C unbounded winner preservation
    let dom1_only = PdomProjectionResult {
        spans: vec![mk_span(1, 100, "PF00001", Some((80, 100)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_900,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let two_dom_chop = PdomProjectionResult {
        spans: vec![mk_span(1, 100, "PF00001", Some((80, 100)))],
        truncated_domain: Some(mk_trunc(50, 120, 90, 110, "PF00002")),
        truncated_locus: ConstructSpan1::from_raw_1based(110, 159),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_900,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let mut r_multi = PdomBatchRanker::default();
    r_multi.push(dom1_only, Some("P11111"));
    r_multi.push(two_dom_chop, Some("P11112"));
    let res_multi = r_multi.finish();
    assert!(
        res_multi.truncated_domain.is_some(),
        "1-domain winner must retain disjoint Domain 2 severe chop"
    );

    let unbounded_win = PdomProjectionResult {
        spans: vec![mk_span(1, 100, "PF07777", None)],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: false,
        parent_meets_full_length_floor: false,
        exact_id_bp: 10_000,
        min_parent_canon_len_bp: 0,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let bounded_0span = PdomProjectionResult {
        spans: Vec::new(),
        truncated_domain: Some(mk_trunc(100, 200, 150, 180, "PF07777")),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 100),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 10_000,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let mut r_unb = PdomBatchRanker::default();
    r_unb.push(unbounded_win, Some("P77777"));
    r_unb.push(bounded_0span, Some("P77778"));
    assert!(
        r_unb.finish().truncated_domain.is_some(),
        "Case C unbounded winner must preserve overlapping full-length TruncatedPdom"
    );
}

#[test]
fn inv1_pdom_ranker_strict_permutation_invariance_with_two_high_cov_swissprot() {
    let sp_a = PdomProjectionResult {
        spans: vec![mk_span(1, 125, "PF00042", Some((105, 111)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_900,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let sp_b = PdomProjectionResult {
        spans: vec![mk_span(1, 132, "PF00042", Some((105, 111)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 9_900,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::ReviewedSwissProt,
    };
    let mut r_ab = PdomBatchRanker::default();
    r_ab.push(sp_a.clone(), Some("P69905"));
    r_ab.push(sp_b.clone(), Some("P69906"));
    let mut r_ba = PdomBatchRanker::default();
    r_ba.push(sp_b, Some("P69906"));
    r_ba.push(sp_a, Some("P69905"));
    assert_eq!(r_ab.finish().spans[0].span, r_ba.finish().spans[0].span);
}

#[test]
fn inv1_pdom_ranker_exact_parent_pf01547_beats_wider_divergent_clan_homolog() {
    // M+MBP[26:] (P0AEX9): closer 63%-id homolog A0A5F0K7H3 (PF01547, 279 aa) must beat a
    // distant 36%-id clan-cousin homolog A0A0K2SJ43 (PF13416, 328 aa) in both insertion orders.
    let mbp_pf01547 = PdomProjectionResult {
        spans: vec![mk_span(13, 291, "PF01547", Some((240, 295)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 6_300,
        min_parent_canon_len_bp: 9_457,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
    };
    let distant_pf13416 = PdomProjectionResult {
        spans: vec![mk_span(23, 350, "PF13416", Some((260, 320)))],
        truncated_domain: None,
        truncated_locus: None,
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 3_600,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
    };
    for pair in [
        [
            (distant_pf13416.clone(), "A0A0K2SJ43"),
            (mbp_pf01547.clone(), "A0A5F0K7H3"),
        ],
        [
            (mbp_pf01547.clone(), "A0A5F0K7H3"),
            (distant_pf13416.clone(), "A0A0K2SJ43"),
        ],
    ] {
        let mut r = PdomBatchRanker::default();
        for (cand, stem) in pair {
            r.push(cand, Some(stem));
        }
        let win = r.finish();
        assert_eq!(win.spans.len(), 1);
        assert_eq!(win.spans[0].family_name.as_deref(), Some("PF01547"));
    }
}

#[test]
fn ig_pfam_multi_delimiter_tokenization_and_negative_controls() {
    for c1_lbl in [
        "C1-set (Immunoglobulin C1-set domain)",
        "PF07654, C1-set",
        "PF07654.22 (C1-set) [DOMAK]",
        "Immunoglobulin C1-set",
    ] {
        assert!(
            is_ig_c1_set_pfam_family_name(c1_lbl),
            "expected C1-set match: {c1_lbl}"
        );
        assert!(is_ig_pfam_family_name(c1_lbl));
        assert!(crate::chain_eval::is_ig_c1_set_domain_label(c1_lbl));
    }
    for v_lbl in [
        "V-set (Immunoglobulin domain)",
        "PF07686.20; V-set",
        "Immunoglobulin V-set",
    ] {
        assert!(
            is_ig_v_set_pfam_family_name(v_lbl),
            "expected V-set match: {v_lbl}"
        );
        assert!(is_ig_pfam_family_name(v_lbl));
        assert!(!is_ig_c1_set_pfam_family_name(v_lbl));
    }
    assert!(is_ig_pfam_family_name("PF00047.25 (ig)"));
    for neg in [
        "PF00106",
        "FabI",
        "adh_short",
        "PF00959 (Phage_lysozyme)",
        "MY_V-SET_FAKE",
        "AC1-SET",
    ] {
        assert!(!is_ig_pfam_family_name(neg), "false positive on {neg}");
        assert!(!is_ig_v_set_pfam_family_name(neg), "false V-set on {neg}");
        assert!(!is_ig_c1_set_pfam_family_name(neg), "false C1-set on {neg}");
    }
}

#[test]
fn pdom_batch_ranker_merge_two_and_case_b_c_truncation_parity() {
    let mk_trunc = |mapped: u16, p10: u16, p50: u16| PdomDomainTruncation {
        mapped_aa: mapped,
        canon_len_aa: p50,
        missing_vs_canon_aa: p50.saturating_sub(mapped),
        family_p10_aa: p10,
        family_p50_aa: p50,
        near_exact: false,
        family_label: Some("PF00069".to_owned()),
    };
    let cand_a = PdomProjectionResult {
        spans: Vec::new(),
        truncated_domain: Some(mk_trunc(80, 150, 200)),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 80),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 5_000,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
    };
    let cand_b = PdomProjectionResult {
        spans: Vec::new(),
        truncated_domain: Some(mk_trunc(40, 150, 200)),
        truncated_locus: ConstructSpan1::from_raw_1based(1, 40),
        has_canonical_bounds: true,
        parent_meets_full_length_floor: true,
        exact_id_bp: 8_000,
        min_parent_canon_len_bp: 10_000,
        uniprot_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
    };
    let merged = PdomBatchRanker::merge_two(cand_a, cand_b);
    assert!(merged.spans.is_empty());
    assert!(merged.has_canonical_bounds);
    // Case B: best identity candidate wins (exact_id_bp 8_000, mapped 40)
    assert_eq!(
        merged.truncated_domain.as_ref().map(|t| t.mapped_aa),
        Some(40)
    );
}

fn synthetic_diverse_residues(len: usize, seed: usize) -> Vec<Residue> {
    const AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut state = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(1);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Residue::from_ascii(AA[usize::try_from(state % 20).expect("< 20")])
                .expect("canonical aa")
        })
        .collect()
}

fn mk_resolved_dom(
    s1: u16,
    e1: u16,
    fam: Option<&str>,
    bounds: Option<(u16, u16)>,
) -> ResolvedDomainRecord {
    ResolvedDomainRecord {
        canon_span_1based: ConstructSpan1::from_raw_1based(s1, e1).expect("valid span"),
        source: DomainRecordSource::PrimaryVault,
        seq_id: None,
        family_name: fam.map(str::to_owned),
        canonical_len_bounds: bounds,
    }
}

#[test]
fn lane_f_split_same_family_pf00709_coalescing_parent_tier_and_permutation_invariance() {
    // Reproduces A0A1H8T0G2 (355 aa) with split overlapping PF00709 (5..=156 + 144..=302,
    // p10=311, p50=417) interleaved with an unrelated PF01234 (310..=350), plus a tandem
    // repeat PF00096 separated by > 15 aa that must NOT merge, and two unlabeled spans.
    let seq = synthetic_diverse_residues(355, 11);
    let rec_a = mk_resolved_dom(5, 156, Some("PF00709"), Some((311, 417)));
    let rec_b = mk_resolved_dom(144, 302, Some("PF00709"), Some((311, 417)));
    let rec_other = mk_resolved_dom(310, 350, Some("PF01234"), Some((35, 40)));

    let groups_fwd =
        coalesce_same_family_domain_records(&[rec_a.clone(), rec_other.clone(), rec_b.clone()]);
    let groups_rev = coalesce_same_family_domain_records(&[rec_b, rec_other, rec_a]);
    let res_fwd = project_canonical_domains_with_parent(
        &seq,
        &seq,
        &groups_fwd,
        pvault_core::types::ReferenceAccessionTier::TrEmbl,
        TruncationEvalPolicy::FullConstruct,
    );
    let res_rev = project_canonical_domains_with_parent(
        &seq,
        &seq,
        &groups_rev,
        pvault_core::types::ReferenceAccessionTier::TrEmbl,
        TruncationEvalPolicy::FullConstruct,
    );
    // Permutation invariance across interleaved input orderings.
    assert_eq!(res_fwd.spans.len(), res_rev.spans.len());
    assert_eq!(res_fwd.spans.len(), 2);
    assert_eq!(res_fwd.spans[0].family_name.as_deref(), Some("PF00709"));
    assert_eq!(res_fwd.spans[0].span.start_1based(), 5);
    assert_eq!(res_fwd.spans[0].span.end_1based(), 302);
    assert_eq!(res_fwd.spans[1].family_name.as_deref(), Some("PF01234"));

    // Coalesced PF00709 retains 298 aa (NOT clipped 146 aa) with missing_vs_canon_aa == 0!
    let tr = res_fwd
        .truncated_domain
        .as_ref()
        .expect("298 aa < floor 333 emits TruncatedPdom before AFDB guard");
    assert_eq!(tr.mapped_aa, 298);
    assert_eq!(tr.canon_len_aa, 298);
    assert_eq!(tr.missing_vs_canon_aa, 0);
    assert_eq!(tr.family_label.as_deref(), Some("PF00709"));
    assert_eq!(
        res_rev.truncated_domain.as_ref().map(|t| t.mapped_aa),
        Some(298)
    );

    // Tandem repeats of the SAME family separated by > 15 aa (gap = 20 aa) stay distinct,
    // and empty/whitespace family labels never coalesce.
    let tandem_1 = mk_resolved_dom(10, 60, Some("PF00096"), Some((40, 50)));
    let tandem_2 = mk_resolved_dom(81, 131, Some("PF00096"), Some((40, 50)));
    let empty_1 = mk_resolved_dom(150, 190, None, None);
    let empty_2 = mk_resolved_dom(185, 225, Some("  "), None);
    let merged_groups =
        coalesce_same_family_domain_records(&[tandem_2, empty_2, tandem_1, empty_1]);
    assert_eq!(
        merged_groups.len(),
        4,
        "tandem repeats (>15 aa gap) and empty-label records must never merge"
    );
}

#[test]
fn lane_f_tier5_brick_tail_coalescing_and_exact_union_length() {
    let seq = synthetic_diverse_residues(355, 29);

    // 1. Overlapping PF00709 bricks (5..=156 + 144..=302) -> exact union = 298 aa, missing = 0.
    let spans_ov = [
        ConstructSpan1::from_raw_1based(5, 156).expect("5..=156"),
        ConstructSpan1::from_raw_1based(144, 302).expect("144..=302"),
    ];
    let mut scratch = vec![BrickMatchQuality::Unmapped; seq.len()];
    accumulate_member_brick_match_quality(&seq[143..302], &seq, &mut scratch);
    accumulate_member_brick_match_quality(&seq[4..156], &seq, &mut scratch);
    let (mapped, exact, conserved, locus) = summarize_brick_match_scratch(&scratch, 0);
    let canon_len = canonical_interval_union_len(&spans_ov);
    assert_eq!(canon_len, 298);
    assert_eq!(mapped, 298);
    assert_eq!(exact, 298);
    assert_eq!(conserved, 298);
    assert_eq!(locus, ConstructSpan1::from_raw_1based(5, 302));
    let (_, tr_ov) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped,
        canon_len,
        exact,
        conserved,
        canonical_len_bounds: Some((311, 417)),
        family_name: Some("PF00709"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    let tr_ov = tr_ov.expect("298 < 333");
    assert_eq!(tr_ov.mapped_aa, 298);
    assert_eq!(tr_ov.canon_len_aa, 298);
    assert_eq!(tr_ov.missing_vs_canon_aa, 0);

    // 2. Adjacent <= 15 aa gap bricks (5..=150 + 160..=302, gap = 9 aa): Tier-5 effective
    //    canon_len is exact union length 146 + 143 = 289 aa, so intact WT has missing == 0!
    let spans_gap = [
        ConstructSpan1::from_raw_1based(5, 150).expect("5..=150"),
        ConstructSpan1::from_raw_1based(160, 302).expect("160..=302"),
    ];
    scratch.fill(BrickMatchQuality::Unmapped);
    accumulate_member_brick_match_quality(&seq[4..150], &seq, &mut scratch);
    accumulate_member_brick_match_quality(&seq[159..302], &seq, &mut scratch);
    let (mapped_g, exact_g, conserved_g, _) = summarize_brick_match_scratch(&scratch, 0);
    let canon_gap = canonical_interval_union_len(&spans_gap);
    assert_eq!(canon_gap, 289);
    assert_eq!(mapped_g, 289);
    let (_, tr_gap) = evaluate_pdom_record_truncation(&PdomTruncationSample {
        mapped: mapped_g,
        canon_len: canon_gap,
        exact: exact_g,
        conserved: conserved_g,
        canonical_len_bounds: Some((311, 417)),
        family_name: Some("PF00709"),
        donor_tier: pvault_core::types::ReferenceAccessionTier::TrEmbl,
        truncation_policy: TruncationEvalPolicy::FullConstruct,
    });
    let tr_gap = tr_gap.expect("289 < 333");
    assert_eq!(tr_gap.mapped_aa, 289);
    assert_eq!(tr_gap.canon_len_aa, 289);
    assert_eq!(tr_gap.missing_vs_canon_aa, 0);
}

#[test]
fn lane_f_exact_match_short_domain_pf36219_retained_over_two_domain_sibling() {
    // Reproduces A0A1H8SZZ9 (660 aa): PF36219 (3..=50, 48 aa vs p10=54, p50=56; missing=8 < 15)
    // + PF13482 (92..=243) + PF13238 (518..=656). Previously `all_meet_floor` demoted the 100%
    // exact match below a divergent 2-domain sibling lacking PF36219.
    let seq = synthetic_diverse_residues(660, 41);
    let mut sibling = seq.clone();
    for i in (0..sibling.len()).step_by(3) {
        sibling[i] = Residue::A;
    }

    let exact_recs = [
        mk_resolved_dom(3, 50, Some("PF36219"), Some((54, 56))),
        mk_resolved_dom(92, 243, Some("PF13482"), Some((140, 152))),
        mk_resolved_dom(518, 656, Some("PF13238"), Some((120, 140))),
    ];
    let sibling_recs = [exact_recs[1].clone(), exact_recs[2].clone()];

    let exact_groups = coalesce_same_family_domain_records(&exact_recs);
    let sibling_groups = coalesce_same_family_domain_records(&sibling_recs);

    let cand_exact = project_canonical_domains_with_parent(
        &seq,
        &seq,
        &exact_groups,
        pvault_core::types::ReferenceAccessionTier::TrEmbl,
        TruncationEvalPolicy::FullConstruct,
    );
    let cand_sibling = project_canonical_domains_with_parent(
        &seq,
        &sibling,
        &sibling_groups,
        pvault_core::types::ReferenceAccessionTier::TrEmbl,
        TruncationEvalPolicy::FullConstruct,
    );
    assert!(
        cand_exact.parent_meets_full_length_floor,
        "PF36219 (48 aa vs p10=54, p50=56; missing=8 < 15) must keep parent_meets_full_length_floor=true"
    );
    assert!(cand_exact.truncated_domain.is_none());

    let mut ranker = PdomBatchRanker::default();
    ranker.push(cand_sibling, Some("SIBLING_2DOM"));
    ranker.push(cand_exact, Some("A0A1H8SZZ9"));
    let winner = ranker.finish();
    assert_eq!(winner.spans.len(), 3, "exact 3-domain candidate must win");
    assert_eq!(winner.spans[0].family_name.as_deref(), Some("PF36219"));
}
