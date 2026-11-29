//! Wave 3 Shared Compile-Time ADT & Seam Foundation Unit Tests (`INV-W3-1` .. `INV-W3-6`).

use crate::chain_eval::{
    CladeAlignmentStats, CladeEvalOutcome, ComplexStoichiometryKind, CropAbstentionReason,
    CropDecision, CropReason, DeepCladeEvidence, DomainCompleteness, FitnessEvalOutcome,
    FitnessVerdict,
};
use crate::diagnostics::complex_buffer::{
    ComplexBufferOutcome, build_complex_colysis_ph_diagnostic_with_outcome,
    evaluate_complex_colysis_ph_diagnostics,
};
use crate::diagnostics::{AuditDiagnosticCode, dedup_post_crop_against_raw};
use crate::dto::{ChainSurfaceAuditDto, ConstructDiagnosticItemDto};
use crate::tests::fixtures::{cpos, cspan, make_minimal_chain_dto};
use pvault_core::biophysics::{
    ComplexSubunitTitrationInput, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    SolubleCoreCropDto, TopologySpanDto, TopologySpanKind, compute_soluble_core_crop,
};
use pvault_core::epistasis::ConstructFitnessSummary;
use pvault_core::types::{PolypeptideSlice, Residue};
use std::collections::HashSet;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn empty_crop_dto() -> SolubleCoreCropDto {
    compute_soluble_core_crop(PolypeptideSlice::full_length(&[]))
}

fn make_topology_span(kind: TopologySpanKind, start: u16, end: u16) -> TopologySpanDto {
    TopologySpanDto {
        kind,
        span: cspan(start, end),
        peak_score: 0.0,
        oligomer_state: None,
        heptad_stutters: None,
        provenance: None,
    }
}

#[test]
fn wave3_audit_diagnostic_code_exhaustive_bijection_and_presence_only_pass() {
    assert_eq!(core::mem::size_of::<AuditDiagnosticCode>(), 1);
    assert_eq!(core::mem::size_of::<Option<AuditDiagnosticCode>>(), 1);
    assert!(
        AuditDiagnosticCode::ALL.len() <= 255,
        "AuditDiagnosticCode must fit in u8 with Option niche"
    );
    assert_eq!(
        AuditDiagnosticCode::ALL.len(),
        AuditDiagnosticCode::WIRE_NAMES.len()
    );
    assert!(
        AuditDiagnosticCode::WIRE_NAMES
            .windows(2)
            .all(|w| w[0] < w[1]),
        "WIRE_NAMES must be strictly lexicographically sorted for binary_search"
    );

    let mut seen_strings = HashSet::new();
    let mut presence_only_codes = Vec::new();
    for (idx, &code) in AuditDiagnosticCode::ALL.iter().enumerate() {
        assert_eq!(
            code as usize, idx,
            "discriminant mismatch at {idx}: {code:?}"
        );
        let s = code.as_str();
        assert!(!s.is_empty(), "empty code string for {code:?}");
        assert!(
            s.bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
            "non-canonical code string '{s}' for {code:?}"
        );
        assert!(
            seen_strings.insert(s),
            "duplicate AuditDiagnosticCode wire string '{s}'"
        );
        assert_eq!(
            AuditDiagnosticCode::from_str_token(s),
            Some(code),
            "from_str_token roundtrip failed for '{s}'"
        );
        if code.is_presence_only_pass() {
            presence_only_codes.push(code);
        }
    }
    assert_eq!(
        AuditDiagnosticCode::from_str_token("UNKNOWN_CODE_XYZ"),
        None
    );
    assert_eq!(AuditDiagnosticCode::from_str_token(""), None);
    assert_eq!(
        presence_only_codes,
        vec![
            AuditDiagnosticCode::CleavableTagDetected,
            AuditDiagnosticCode::RetainedAffinityTagDetected,
            AuditDiagnosticCode::SignalPeptideDetected,
        ]
    );

    // Unknown wire code in dedup_post_crop_against_raw must fail safe (deduped like normal Pass).
    let chain = make_minimal_chain_dto(&parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"));
    let raw = vec![
        ConstructDiagnosticItemDto::for_chain(
            &chain,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::CleavageAndTermini,
            None,
            AuditDiagnosticCode::CleavableTagDetected,
            "tag".to_owned(),
        ),
        ConstructDiagnosticItemDto::for_chain(
            &chain,
            ConstructDiagnosticSeverity::Pass,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            None,
            AuditDiagnosticCode::BufferSolubilityPh74Pass,
            "buffer pass".to_owned(),
        ),
    ];
    let deduped = dedup_post_crop_against_raw(&raw, raw.clone());
    assert_eq!(deduped.diagnostics.len(), 1);
    assert_eq!(
        deduped.diagnostics[0].code,
        AuditDiagnosticCode::CleavableTagDetected
    );
    assert!(deduped.resolved_codes.is_empty());
}

#[test]
fn wave0_seam_adts_and_diagnostic_code_deltas() {
    assert_eq!(
        AuditDiagnosticCode::from_str_token("DUPLICATE_CHAIN_SEQUENCE"),
        None,
        "DUPLICATE_CHAIN_SEQUENCE must be retired"
    );
    for expected in [
        "DNA_SYNTHESIS_HAZARD_UNRESOLVED",
        "DUPLICATE_CHAIN_HEADER",
        "LOW_COMPLEXITY_HOMOPOLYMER",
        "ORGANELLE_TARGETING_SIGNAL_DETECTED",
        "PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN",
    ] {
        assert!(
            AuditDiagnosticCode::from_str_token(expected).is_some(),
            "new AuditDiagnosticCode '{expected}' must resolve cleanly"
        );
    }
    assert_eq!(core::mem::size_of::<crate::ClusterPin>(), 8);
    assert_eq!(core::mem::size_of::<Option<crate::ClusterPin>>(), 8);
    assert_eq!(core::mem::size_of::<crate::ExactAnchorClusterScope>(), 1);
    assert_eq!(
        core::mem::size_of::<Option<crate::ExactAnchorClusterScope>>(),
        1
    );
}

#[test]
fn wave3_complex_buffer_outcome_codes_and_early_exit() {
    assert_eq!(core::mem::size_of::<ComplexBufferOutcome>(), 1);
    assert_eq!(core::mem::size_of::<Option<ComplexBufferOutcome>>(), 1);
    assert_eq!(
        ComplexBufferOutcome::AllSafeAtPh74.code(),
        AuditDiagnosticCode::ComplexBufferPhPass
    );
    assert_eq!(
        ComplexBufferOutcome::JointSafeWindow.code(),
        AuditDiagnosticCode::ComplexBufferPhConflict
    );
    assert_eq!(
        ComplexBufferOutcome::NarrowWindow.code(),
        AuditDiagnosticCode::ComplexBufferPhNarrowWindow
    );
    assert_eq!(
        ComplexBufferOutcome::NoJointSafeWindow.code(),
        AuditDiagnosticCode::ComplexBufferPhConflict
    );

    let acidic = parse_res(&"D".repeat(40));
    let safe_subunits = [
        ComplexSubunitTitrationInput::from_mature_residues(1, &acidic, 0),
        ComplexSubunitTitrationInput::from_mature_residues(2, &acidic, 0),
    ];
    let (outcome_safe, diag_safe) = build_complex_colysis_ph_diagnostic_with_outcome(
        2,
        &safe_subunits,
        ComplexStoichiometryKind::Homomer,
    );
    assert_eq!(outcome_safe, ComplexBufferOutcome::AllSafeAtPh74);
    assert_eq!(diag_safe.code, AuditDiagnosticCode::ComplexBufferPhPass);

    let hba = parse_res(
        "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
    );
    let hbb = parse_res(
        "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",
    );
    let hb_subunits = [
        ComplexSubunitTitrationInput::from_mature_residues(1, &hba, 0),
        ComplexSubunitTitrationInput::from_mature_residues(2, &hbb, 0),
    ];
    let (outcome_hb, diag_hb) = build_complex_colysis_ph_diagnostic_with_outcome(
        2,
        &hb_subunits,
        ComplexStoichiometryKind::Heteromer,
    );
    assert_eq!(outcome_hb, ComplexBufferOutcome::NarrowWindow);
    assert_eq!(
        diag_hb.code,
        AuditDiagnosticCode::ComplexBufferPhNarrowWindow
    );

    let single_chain = [super::fixtures::summary_from_test_chain(
        &make_minimal_chain_dto(&acidic),
    )];
    let mut diags = Vec::new();
    let mut post_diags = Vec::new();
    evaluate_complex_colysis_ph_diagnostics(
        &single_chain,
        ComplexStoichiometryKind::Monomer,
        &mut diags,
        &mut post_diags,
    );
    assert!(diags.is_empty());
    assert!(post_diags.is_empty());
}

#[test]
fn wave3_crop_decision_and_reason_classification() {
    assert_eq!(core::mem::size_of::<CropReason>(), 1);
    assert_eq!(core::mem::size_of::<Option<CropReason>>(), 1);

    let mut malformed_crop = empty_crop_dto();
    malformed_crop.crop_applied = true;
    malformed_crop.recommended_span = None;
    assert_eq!(
        CropDecision::from_crop_dto(&malformed_crop, None),
        CropDecision::NotNeeded
    );

    let abst = CropDecision::abstained(CropAbstentionReason::new(
        "3D unmodeled",
        Some(cspan(1, 30)),
    ));
    assert_eq!(abst.abstention_reason(), Some("3D unmodeled"));
    assert_eq!(
        CropDecision::from_crop_dto(&malformed_crop, Some("3D unmodeled")),
        CropDecision::Abstained {
            reason: "3D unmodeled".to_owned(),
            span: None,
        }
    );

    let mut sp_crop = empty_crop_dto();
    sp_crop.crop_applied = true;
    sp_crop.recommended_span = Some(cspan(21, 200));
    sp_crop.signal_peptide_cleavage_pos = Some(cpos(20));
    assert_eq!(
        CropDecision::from_crop_dto(&sp_crop, None),
        CropDecision::Recommended {
            span: cspan(21, 200),
            reason: CropReason::SignalPeptideOnly,
            preserve_native_sp_in_variant: false,
            emit_variant: true,
        }
    );

    let mut tm_crop = empty_crop_dto();
    tm_crop.crop_applied = true;
    tm_crop.recommended_span = Some(cspan(1, 180));
    tm_crop.topology_spans = vec![make_topology_span(
        TopologySpanKind::TransmembraneHelix,
        185,
        205,
    )];
    assert_eq!(
        CropDecision::from_crop_dto(&tm_crop, None),
        CropDecision::Recommended {
            span: cspan(1, 180),
            reason: CropReason::TransmembraneAnchor,
            preserve_native_sp_in_variant: false,
            emit_variant: true,
        }
    );

    let mut idr_crop = empty_crop_dto();
    idr_crop.crop_applied = true;
    idr_crop.recommended_span = Some(cspan(40, 200));
    idr_crop.topology_spans = vec![make_topology_span(
        TopologySpanKind::LowComplexityIdr,
        1,
        35,
    )];
    assert_eq!(
        CropDecision::from_crop_dto(&idr_crop, None),
        CropDecision::Recommended {
            span: cspan(40, 200),
            reason: CropReason::DisorderedOverhang,
            preserve_native_sp_in_variant: false,
            emit_variant: true,
        }
    );

    let mut mixed_crop = empty_crop_dto();
    mixed_crop.crop_applied = true;
    mixed_crop.recommended_span = Some(cspan(25, 180));
    mixed_crop.signal_peptide_cleavage_pos = Some(cpos(20));
    mixed_crop.topology_spans = vec![make_topology_span(
        TopologySpanKind::TransmembraneHelix,
        185,
        205,
    )];
    assert_eq!(
        CropDecision::from_crop_dto(&mixed_crop, None),
        CropDecision::Recommended {
            span: cspan(25, 180),
            reason: CropReason::MixedOverhang,
            preserve_native_sp_in_variant: false,
            emit_variant: true,
        }
    );
}

#[test]
fn wave3_crop_reason_rejects_sp_only_and_tm_only_when_overhangs_coexist() {
    let assert_mixed = |crop: &SolubleCoreCropDto, start: u16, end: u16| {
        assert_eq!(
            CropDecision::from_crop_dto(crop, None),
            CropDecision::Recommended {
                span: cspan(start, end),
                reason: CropReason::MixedOverhang,
                preserve_native_sp_in_variant: false,
                emit_variant: true,
            }
        );
    };

    // 1. SP (1..=20) + unannotated 3D C-terminal overhang -> MixedOverhang (not SignalPeptideOnly)
    let mut sp_plus_c_tail = empty_crop_dto();
    sp_plus_c_tail.crop_applied = true;
    sp_plus_c_tail.recommended_span = Some(cspan(21, 180));
    sp_plus_c_tail.signal_peptide_cleavage_pos = Some(cpos(20));
    sp_plus_c_tail.trimmed_n_term_residues = 20;
    sp_plus_c_tail.trimmed_c_term_residues = 40;
    assert_mixed(&sp_plus_c_tail, 21, 180);

    // 2. SP (1..=20) + loop-cushioned mature N-terminal IDR (15..=50 overlapping rs=45) -> MixedOverhang
    let mut sp_plus_cushioned_idr = empty_crop_dto();
    sp_plus_cushioned_idr.crop_applied = true;
    sp_plus_cushioned_idr.recommended_span = Some(cspan(45, 200));
    sp_plus_cushioned_idr.signal_peptide_cleavage_pos = Some(cpos(20));
    sp_plus_cushioned_idr.trimmed_n_term_residues = 44;
    sp_plus_cushioned_idr.topology_spans = vec![make_topology_span(
        TopologySpanKind::LowComplexityIdr,
        15,
        50,
    )];
    assert_mixed(&sp_plus_cushioned_idr, 45, 200);

    // 3. C-term TM (185..=205) + loop-cushioned N-terminal IDR (1..=50 overlapping rs=45) -> MixedOverhang
    let mut tm_plus_cushioned_idr = empty_crop_dto();
    tm_plus_cushioned_idr.crop_applied = true;
    tm_plus_cushioned_idr.recommended_span = Some(cspan(45, 180));
    tm_plus_cushioned_idr.trimmed_n_term_residues = 44;
    tm_plus_cushioned_idr.trimmed_c_term_residues = 25;
    tm_plus_cushioned_idr.topology_spans = vec![
        make_topology_span(TopologySpanKind::LowComplexityIdr, 1, 50),
        make_topology_span(TopologySpanKind::TransmembraneHelix, 185, 205),
    ];
    assert_mixed(&tm_plus_cushioned_idr, 45, 180);

    // 4. SP (1..=20) + mature N-terminal unannotated 3D overhang (rs=35 > 21) -> MixedOverhang
    let mut sp_plus_unannotated_n = empty_crop_dto();
    sp_plus_unannotated_n.crop_applied = true;
    sp_plus_unannotated_n.recommended_span = Some(cspan(35, 200));
    sp_plus_unannotated_n.signal_peptide_cleavage_pos = Some(cpos(20));
    sp_plus_unannotated_n.trimmed_n_term_residues = 34;
    assert_mixed(&sp_plus_unannotated_n, 35, 200);

    // 5. C-term TM (185..=205) + unannotated N-terminal overhang (trimmed_n=34) -> MixedOverhang
    let mut tm_plus_unannotated_n = empty_crop_dto();
    tm_plus_unannotated_n.crop_applied = true;
    tm_plus_unannotated_n.recommended_span = Some(cspan(35, 180));
    tm_plus_unannotated_n.trimmed_n_term_residues = 34;
    tm_plus_unannotated_n.trimmed_c_term_residues = 25;
    tm_plus_unannotated_n.topology_spans = vec![make_topology_span(
        TopologySpanKind::TransmembraneHelix,
        185,
        205,
    )];
    assert_mixed(&tm_plus_unannotated_n, 35, 180);
}

#[test]
fn wave3_fitness_verdict_domain_completeness_and_deep_clade_evidence() {
    assert_eq!(core::mem::size_of::<FitnessVerdict>(), 1);
    assert_eq!(core::mem::size_of::<Option<FitnessVerdict>>(), 1);
    assert!(core::mem::size_of::<DomainCompleteness>() <= 8);
    assert!(core::mem::size_of::<DeepCladeEvidence>() <= 16);

    let nan_summary = ConstructFitnessSummary {
        delta_e_total: f32::NAN,
        ..ConstructFitnessSummary::default()
    };
    assert_eq!(
        FitnessVerdict::from_evaluated_summary(&nan_summary),
        FitnessVerdict::NeutralOrBeneficial
    );
    let scored = FitnessEvalOutcome::scored_from_summary(ConstructFitnessSummary::default());
    assert!(matches!(
        scored,
        FitnessEvalOutcome::Scored {
            verdict: FitnessVerdict::NeutralOrBeneficial,
            ..
        }
    ));
    assert!(scored.scored().is_some());
    assert_eq!(
        [
            FitnessVerdict::NeutralOrBeneficial,
            FitnessVerdict::DeleteriousInfo,
            FitnessVerdict::DeleteriousWarning,
        ]
        .len(),
        3
    );
    let dele_info = ConstructFitnessSummary {
        delta_e_total: -3.5,
        effect_class: None,
        ..ConstructFitnessSummary::default()
    };
    assert_eq!(
        FitnessVerdict::from_evaluated_summary(&dele_info),
        FitnessVerdict::DeleteriousInfo
    );
    let dele_warn = ConstructFitnessSummary {
        delta_e_total: -3.5,
        effect_class: Some(pvault_core::epistasis::MutationalEffectClass::Destabilizing),
        ..ConstructFitnessSummary::default()
    };
    assert_eq!(
        FitnessVerdict::from_evaluated_summary(&dele_warn),
        FitnessVerdict::DeleteriousWarning
    );

    assert_eq!(
        DomainCompleteness::default(),
        DomainCompleteness::NotApplicable
    );
    let trunc = DomainCompleteness::TruncatedFold {
        broken_native_contacts: 24,
        native_intra_contacts: 80,
        aligned_domain_cov_pct: 62,
    };
    assert_ne!(trunc, DomainCompleteness::Complete);

    assert!(DeepCladeEvidence::try_new(f32::NAN, 10).is_none());
    assert!(DeepCladeEvidence::try_new(f32::INFINITY, 10).is_none());
    assert!(DeepCladeEvidence::try_new(f32::NEG_INFINITY, 10).is_none());
    assert!(DeepCladeEvidence::try_new(-1.0, 10).is_none());
    assert!(DeepCladeEvidence::try_new(4.9999, 10).is_none());
    assert!(DeepCladeEvidence::try_new(5.0, 4).is_none());
    assert!(DeepCladeEvidence::try_new(5.0, 0).is_none());
    let exact = DeepCladeEvidence::try_new(5.0, 5).expect("exact floor (5.0, 5) must pass");
    assert!((exact.neff() - 5.0).abs() < f32::EPSILON);
    assert_eq!(exact.sampled_rows(), 5);

    let deep_clade = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 100,
            aligned_pct_id: 95.0,
            cluster_homologs: 20,
            aligned_homologs: 12,
            aligned_neff: 8.5,
        },
        Vec::new(),
    );
    let ev = deep_clade
        .deep_clade_evidence()
        .expect("deep evaluated clade must yield DeepCladeEvidence");
    assert_eq!(ev.sampled_rows(), 12);
    assert!(CladeEvalOutcome::NoCluster.deep_clade_evidence().is_none());
    assert_eq!(ChainSurfaceAuditDto::default().template_coverage_pct, None);
}
