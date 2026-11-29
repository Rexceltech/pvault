//! Wave 7 Lane 1A regression suite (`audit-lane1a-frames-variants`):
//! 1. Post-crop & uncropped Rule 5 + mature-frame colloidal crash gate (`variants.rs`, `DualSpanColloidalGuard`).
//! 2. Tag-masked cargo alignment & expressed-frame rebasing for windowed DMS (`lib.rs`, `chain_eval/mod.rs`).
//! 3. Vicinal catalytic `CxxC` (`|i - j| == 3`) cytosolic disulfide exemption (`chain_eval/outcomes.rs`, `diagnostics/surface_and_evolution.rs`).
//! 4. Outer-membrane $\beta$-barrel PROSS abstention across single-template, orphan, and composite 3D paths.
//! 5. Retirement of raw unanchored ortholog centroid-delta $\Delta E$ while preserving anchored, exact-member, and sabotage detection.

use super::super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, CladeEvalOutcome,
    ComplexStoichiometryKind, CropDecision, DomainCompleteness, FitnessEvalOutcome,
    LinkerEvalOutcome, PrecomputedChainSpine, RescueTrackOutcome, ResolvedSignalPeptide,
    SurfaceCysEval,
};
use super::super::coherence::check_report_coherence;
use super::super::crop_3d::resolve_intent_crop_decision;
use super::super::diagnostics::{
    AuditDiagnosticCode, AuditedSlice, OneDDiagnosticsContext, OrthologComplexContext,
    emit_slice_diagnostics,
};
use super::super::dto::{ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditReportDto};
use super::super::rescue::{
    ColloidalChargeGuard, ProssRescueAbstention, RescueEval3dContext, SerpRescueAbstention,
    StandaloneRescueInput, evaluate_standalone_3d_rescue_without_cluster_with_abstention,
};
use super::super::variants::{VariantSynthesisContext, synthesize_variant_panel_with_context};
use super::super::{ConstructAuditQuery, VaultAuditExt};
use super::fixtures::make_minimal_chain_dto;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto, ProssRescueMutationDto, SerpPatchDto};
use pvault_core::biophysics::{
    AaComposition, BufferZoneVerdict, CleavageEvalOptions, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, DisorderSpanProvenance,
    IsoelectricBufferAuditDto, MembraneNTermTopology, TopologySpanDto, TopologySpanKind,
    classify_buffer_zone_ph74, compute_soluble_core_crop, evaluate_isoelectric_buffer_audit,
};
use pvault_core::epistasis::{DmsWindowTarget, MutationalEffectClass};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, ClusterId, ConstructPos1, ConstructSpan1, FrameMaskRef,
    PolypeptideSlice, Residue, SequenceTermini, StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::{
    CladeConservationProfile, ClusterSelector, ColumnConservationStats, FoldabilityTier,
    VaultReader, VaultSearchExt,
};
use pvault_query::service::{ConstructRescueReportDto, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn cpos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("valid 1-based pos")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid 1-based span")
}

fn topo_span(kind: TopologySpanKind, start: u16, end: u16, score: f32) -> TopologySpanDto {
    TopologySpanDto {
        kind,
        span: cspan(start, end),
        peak_score: score,
        provenance: Some(DisorderSpanProvenance::Fallback1d),
        oligomer_state: None,
        heptad_stutters: None,
    }
}

fn build_chain_diags_for_test(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    vault_name: Option<&str>,
    biology: ChainBiologyClass,
    pross_outcome: &RescueTrackOutcome<ProssRescueMutationDto, ProssRescueAbstention>,
    serp_outcome: &RescueTrackOutcome<SerpPatchDto, SerpRescueAbstention>,
    surface_cys_eval: &SurfaceCysEval,
) -> Vec<crate::ConstructDiagnosticItemDto> {
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_name,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology,
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::default(),
        quaternary_interface_mask: FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome,
        serp_outcome,
        surface_cys_eval,
        domain_completeness: DomainCompleteness::Complete,
        linker_eval: &LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        one_d_ctx: OneDDiagnosticsContext::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
    })
}

fn open_sto_service(
    tmp: &tempfile::TempDir,
    name: &str,
    sto: &str,
) -> VaultService<LocalMmapStorage> {
    let pv_path = tmp.path().join(name);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    writer.finish(&pv_path).expect("finish pvault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("open mmap"))
            .expect("open reader"),
    );
    VaultService::new(reader)
}

fn build_deep_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
    rows: usize,
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n#=GF AC PF97100.1\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVILMFY";
    let base = centroid_seq.as_bytes();
    for row in 1..=rows {
        let mut s = base.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if protected_cols0.contains(&col) {
                continue;
            }
            if (col + row * 7) % 5 == 0 {
                let cand = alts[(col * 3 + row * 5) % alts.len()];
                if cand != *slot {
                    *slot = cand;
                }
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "{fam_id}_HOM_{row:03} {s_str}");
    }
    sto.push_str("//\n");
    sto
}

fn make_pross_mut(pos_1based: u16, wt_aa: char, target_aa: char) -> ProssRescueMutationDto {
    ProssRescueMutationDto {
        position_1based: cpos(pos_1based),
        wt_aa,
        target_aa,
        wt_sap_8a: 0.72,
        predicted_delta_sap_8a: -0.45,
        pssm_log2_odds: Some(2.5),
        homolog_freq_pct: Some(68),
        shannon_entropy_bits: Some(1.8),
        mpnn_ddg_log_odds: None,
    }
}

fn make_unconserved_cys_clade(
    seq: &[Residue],
) -> (CladeConservationProfile, Vec<Option<CentroidCol0>>) {
    let columns = seq
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let mut counts = [0u32; Residue::COUNT];
            counts[Residue::S.as_usize()] = 12;
            counts[Residue::A.as_usize()] = 8;
            counts[Residue::T.as_usize()] = 6;
            counts[r.as_usize()] = counts[r.as_usize()].max(2);
            ColumnConservationStats::from_counts(
                CentroidCol0::try_from_usize(i).expect("col0"),
                &counts,
                28,
                Residue::S,
            )
        })
        .collect();
    let profile = CladeConservationProfile {
        cluster_id: ClusterId::ZERO,
        matched_seq_count: 28,
        total_cluster_seqs: 28,
        neff: 25.0,
        neff_per_sqrt_len: 5.0,
        foldability_tier: FoldabilityTier::ModerateConfidence,
        centroid_residues: seq.to_vec(),
        columns,
    };
    let aligned = (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    (profile, aligned)
}

fn build_egfr_like_fixture() -> (Vec<Residue>, pvault_core::biophysics::SolubleCoreCropDto) {
    let sp_24 = "MRPSGTAGAALLALLAALCPASRA"; // 2 R (+2)
    let mature_80 = concat!(
        "AAAIAAAVAA", // 25..=34: I at 28, V at 32
        "AAAMAAALAA", // 35..=44: M at 38, L at 42
        "EEEEEKKKKK", // 45..=54: 5E, 5K
        "EEEEAAAFAA", // 55..=64: 4E, F at 62
        "GGSSVVLLAA", // 65..=74
        "GGSSVVLLAA", // 75..=84
        "GGSSVVLLAA", // 85..=94
        "GGSSVVLLAA", // 95..=104
    );
    let tm_and_tail = "IIVLLVLLVLLVLLVLLVLLIIEEEEEEEEEEEEEEEEEEEE"; // 105..=146
    let full_seq = parse_res(&format!("{sp_24}{mature_80}{tm_and_tail}"));
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&full_seq));
    crop.crop_applied = true;
    crop.signal_peptide_cleavage_pos = Some(cpos(24));
    crop.recommended_span = Some(cspan(25, 104));
    crop.trimmed_n_term_residues = 24;
    crop.trimmed_c_term_residues = u16::try_from(tm_and_tail.len()).expect("len");
    crop.topology_spans = vec![
        topo_span(TopologySpanKind::SignalPeptide, 1, 24, 1.0),
        topo_span(TopologySpanKind::TransmembraneHelix, 105, 126, 2.0),
    ];
    (full_seq, crop)
}

#[test]
fn lane1a_1_egfr_post_crop_colloidal_gate_and_coherence_rule5() {
    let (full_seq, crop) = build_egfr_like_fixture();
    let wt_crop_buf = evaluate_isoelectric_buffer_audit(&full_seq[..104]);
    assert_eq!(wt_crop_buf.buffer_zone_verdict(), BufferZoneVerdict::Safe);
    assert_eq!(full_seq[27], Residue::I);
    assert_eq!(full_seq[31], Residue::V);
    assert_eq!(full_seq[37], Residue::M);
    assert_eq!(full_seq[41], Residue::L);
    assert_eq!(full_seq[61], Residue::F);

    let crop_decision =
        resolve_intent_crop_decision(&crop, ConstructCompartmentIntent::Secreted, None, None);
    let rescue = ConstructRescueReportDto {
        pross_rescue_mutations: vec![
            make_pross_mut(28, 'I', 'R'),
            make_pross_mut(32, 'V', 'K'),
            make_pross_mut(38, 'M', 'R'),
            make_pross_mut(42, 'L', 'K'),
            make_pross_mut(62, 'F', 'Y'),
        ],
        serp_patches: Vec::new(),
        pross_rescue_source: None,
        rescue_note: None,
    };
    let panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "EGFR_SIM",
        raw_residues: &full_seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Secreted,
        soluble_core_crop: &crop,
        crop_decision: &crop_decision,
        surface_audit: None,
        construct_rescue: Some(&rescue),
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: Some(BufferZoneVerdict::Safe),
        cleaved_mature_span: Some(cspan(25, 146)),
    });

    assert!(panel.iter().any(|v| v.variant_id == "wt_cropped_core"));
    for v in panel.iter().filter(|v| v.variant_id != "wt_cropped_core") {
        assert_ne!(
            classify_buffer_zone_ph74(v.isoelectric_point, v.net_charge_ph74),
            BufferZoneVerdict::IsoelectricCrash,
            "Mutagenic variant '{}' induced IsoelectricCrash: {v:?}",
            v.variant_id
        );
    }
    let pross = panel
        .iter()
        .find(|v| v.variant_id == "pross_conservative")
        .expect("Safe neutral mutation F62Y must survive colloidal guard");
    assert!(
        pross
            .mutations_applied
            .iter()
            .any(|m| m.expressed_pos == cpos(62) && m.alt == Residue::Y)
    );

    let mut chain = make_minimal_chain_dto(&full_seq);
    if let Some(cp) = chain.cleavage_profile.as_mut() {
        cp.mature_n_degron = None;
        cp.n_degron_summary = None;
    }
    chain.recommended_variants = panel;
    let report = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    };
    assert!(check_report_coherence(&report).is_empty());
}

#[test]
fn lane1a_2a_uncropped_authoritative_baseline_prevents_rule5_split_brain() {
    // 7 Arg (+7.0) + 5 His (+0.19) + N-term (+0.80) balanced by 7 Glu (-7.0: 1 in TEV + 6 in mature) + C-term (-1.00):
    // precursor (1..=80) has Z(7.40) ~ -0.01 / pI ~ 7.38 (IsoelectricCrash), while
    // cleaved mature cargo (21..=80) has 6 Glu -> Z(7.40) ~ -6.2 / pI ~ 3.8 (Safe).
    let crash_precursor = parse_res(&format!(
        "MRRRRRRRHHHHHENLYFQG{}",
        "EEEEEEAAAAAAVVVVVLLLLLIIIIIGGGGGSSSSSTTTTTAAAAAGGGGSSSSAAAAA"
    ));
    assert_eq!(
        evaluate_isoelectric_buffer_audit(&crash_precursor).buffer_zone_verdict(),
        BufferZoneVerdict::IsoelectricCrash
    );
    assert_eq!(
        evaluate_isoelectric_buffer_audit(&crash_precursor[20..]).buffer_zone_verdict(),
        BufferZoneVerdict::Safe
    );

    let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&crash_precursor));
    let mut_pos = u16::try_from(crash_precursor.len() - 5).expect("pos");
    let wt_ch = crash_precursor[usize::from(mut_pos - 1)].to_char();
    let alt_ch = if wt_ch == 'Y' { 'S' } else { 'Y' };
    let rescue = ConstructRescueReportDto {
        pross_rescue_mutations: vec![make_pross_mut(mut_pos, wt_ch, alt_ch)],
        serp_patches: vec![SerpPatchDto {
            span: cspan(25, 27),
            motif: "EEE".to_owned(),
            suggested_substitutions: vec!["E25A".to_owned()],
            mean_hse_up: 2.0,
            mean_sap_8a: 0.2,
            mean_shannon_entropy_bits: 1.5,
            trevino_solubility_guarded: false,
        }],
        pross_rescue_source: None,
        rescue_note: None,
    };
    let panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "TAGGED_CRASH_BASE",
        raw_residues: &crash_precursor,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: &crop,
        crop_decision: &CropDecision::NotNeeded,
        surface_audit: None,
        construct_rescue: Some(&rescue),
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: FrameMaskRef::empty(),
        cofactor_pocket_mask: FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: Some(BufferZoneVerdict::Safe),
        cleaved_mature_span: Some(cspan(
            21,
            u16::try_from(crash_precursor.len()).expect("len"),
        )),
    });
    let mut chain = make_minimal_chain_dto(&crash_precursor);
    chain.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 4.5,
        net_charge_ph74: -6.0,
        ..IsoelectricBufferAuditDto::default()
    });
    chain.recommended_variants = panel;
    let rep = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    };
    assert!(check_report_coherence(&rep).is_empty());
}

#[test]
fn lane1a_2b_low_charge_strict_guard_and_cys_scrub_crash_hard_drop() {
    let low_charge_seq = parse_res("HHHDGGGGGAAAAAVVVVVLLLLLIIIIIGGGGGSSSSSTTTTT");
    let lc_comp = AaComposition::from_residues(&low_charge_seq);
    let lc_pi = (lc_comp.isoelectric_point() * 100.0).round() / 100.0;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "small peptide charge fits f32"
    )]
    let lc_z = ((lc_comp.net_charge_at_ph_f64(7.40) as f32) * 100.0).round() / 100.0;
    assert_eq!(
        classify_buffer_zone_ph74(lc_pi, lc_z),
        BufferZoneVerdict::LowNetChargeOnly
    );
    let mut guard = ColloidalChargeGuard::new(&low_charge_seq, 0).expect("guard");
    assert!(!guard.try_accept_substitutions(&[(Residue::A, Residue::H)]));
    assert!(guard.try_accept_substitutions(&[(Residue::A, Residue::E)]));

    let cys_borderline =
        parse_res("CCCCHHHHKDDGGGGAAAAAVVVVVLLLLLIIIIIGGGGGSSSSSTTTTTAAAAAGGGGSSSS");
    let cb_buf = evaluate_isoelectric_buffer_audit(&cys_borderline);
    if cb_buf.buffer_zone_verdict() != BufferZoneVerdict::IsoelectricCrash {
        let mut after_2_ser = cys_borderline.clone();
        after_2_ser[0] = Residue::S;
        after_2_ser[1] = Residue::S;
        if evaluate_isoelectric_buffer_audit(&after_2_ser).buffer_zone_verdict()
            == BufferZoneVerdict::IsoelectricCrash
        {
            let surf = ChainSurfaceAuditDto {
                exposed_free_cysteines: vec![
                    ExposedFreeCysDto {
                        residue_1based: cpos(1),
                        hse_up: 2,
                        coord_8a: 4,
                    },
                    ExposedFreeCysDto {
                        residue_1based: cpos(2),
                        hse_up: 2,
                        coord_8a: 4,
                    },
                ],
                exposed_free_cysteines_total_count: 2,
                ..ChainSurfaceAuditDto::default()
            };
            let (clade, aligned) = make_unconserved_cys_clade(&cys_borderline);
            let cb_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&cys_borderline));
            let panel_cb = synthesize_variant_panel_with_context(&VariantSynthesisContext {
                header: "CYS_BORDERLINE",
                raw_residues: &cys_borderline,
                raw_termini: SequenceTermini::BOTH_INTACT,
                intent: ConstructCompartmentIntent::Cytosolic,
                soluble_core_crop: &cb_crop,
                crop_decision: &CropDecision::NotNeeded,
                surface_audit: Some(&surf),
                construct_rescue: None,
                clade_profile: Some(&clade),
                aligned_query_cols: Some(&aligned),
                quaternary_interface_mask: FrameMaskRef::empty(),
                cofactor_pocket_mask: FrameMaskRef::empty(),
                include_mutagenic_rescue: true,
                raw_non_titratable_cys_masked: 0,
                cropped_non_titratable_cys_masked: 0,
                authoritative_baseline_verdict: Some(cb_buf.buffer_zone_verdict()),
                cleaved_mature_span: None,
            });
            assert!(!panel_cb.iter().any(|v| v.variant_id == "cys_scrubbed"));
        }
    }
}

const TRXA_SEQ: &str = "MSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA";

#[test]
fn lane1a_3a_tag_only_and_ctag_dms_emit_window_unaligned_and_oob_errors() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto =
        build_deep_stockholm_cluster("TRXA_FAM", "P0AA25", TRXA_SEQ, &[31, 32, 33, 34, 35], 28);
    let svc = open_sto_service(&tmp, "trxa_dms_a.pvault", &sto);
    let tagged_n = format!(">His6_TEV_TrxA\nMGSSHHHHHHSSGENLYFQG{TRXA_SEQ}\n");

    let mut q_tag = ConstructAuditQuery::new(&tagged_n);
    q_tag.dms_span = Some(cspan(1, 20));
    let rep_tag = svc.audit_construct(&q_tag).expect("tag-only DMS audit");
    let dms_tag = rep_tag.dms_window.as_ref().expect("dms_window present");
    assert_eq!(
        dms_tag.target,
        DmsWindowTarget::Construct { span: cspan(1, 20) }
    );
    assert_eq!(dms_tag.window_cols, 0);
    assert_eq!(dms_tag.evaluated_single_mutants, 0);
    assert_eq!(dms_tag.evaluated_double_mutants, 0);
    assert_eq!(dms_tag.centroid_span, None);
    assert_eq!(
        dms_tag.locked_columns_hex.as_deref(),
        Some("0x0000000000000000")
    );
    assert!(dms_tag.top_single_mutants.is_empty());
    assert!(rep_tag.all_diagnostics().iter().any(|d| {
        d.code == AuditDiagnosticCode::DmsWindowUnaligned
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));
    assert!(check_report_coherence(&rep_tag).is_empty());

    let tagged_c = format!(">TrxA_TEV_His6\n{TRXA_SEQ}ENLYFQGHHHHHH\n");
    let mut q_ctag = ConstructAuditQuery::new(&tagged_c);
    q_ctag.dms_span = Some(cspan(110, 122));
    let rep_ctag = svc.audit_construct(&q_ctag).expect("C-tag DMS audit");
    assert_eq!(rep_ctag.dms_window.as_ref().expect("c-tag").window_cols, 0);
    assert!(
        rep_ctag
            .all_diagnostics()
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::DmsWindowUnaligned)
    );
    assert!(check_report_coherence(&rep_ctag).is_empty());

    let mut q_oob = ConstructAuditQuery::new(&tagged_n);
    q_oob.dms_span = Some(cspan(120, 135));
    let err = svc
        .audit_construct(&q_oob)
        .expect_err("out-of-bounds dms_span must error")
        .to_string();
    assert!(err.contains("Invalid scan_mutagenesis_span"));
}

#[test]
fn lane1a_3b_overlapping_tag_and_cargo_dms_rebases_coords_and_lock_mask() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto =
        build_deep_stockholm_cluster("TRXA_FAM", "P0AA25", TRXA_SEQ, &[31, 32, 33, 34, 35], 28);
    let svc = open_sto_service(&tmp, "trxa_dms_b.pvault", &sto);
    let tagged_n = format!(">His6_TEV_TrxA\nMGSSHHHHHHSSGENLYFQG{TRXA_SEQ}\n");

    let mut q_overlap = ConstructAuditQuery::new(&tagged_n);
    q_overlap.dms_span = Some(cspan(10, 35));
    let rep_overlap = svc
        .audit_construct(&q_overlap)
        .expect("overlapping DMS audit");
    let dms_ov = rep_overlap.dms_window.as_ref().expect("dms_window");
    assert_eq!(
        dms_ov.target,
        DmsWindowTarget::Construct {
            span: cspan(10, 35)
        }
    );
    assert_eq!(dms_ov.window_cols, 15);
    assert!(!dms_ov.top_single_mutants.is_empty());
    for m in &dms_ov.top_single_mutants {
        let p = m.construct_pos.expect("construct_pos").get();
        assert!((21..=35).contains(&p));
        assert_eq!(m.centroid_col.expect("centroid_col").get(), p - 20);
        assert_eq!(m.mutation_code, format!("{}{p}{}", m.wt_aa, m.mut_aa));
    }
    assert!(check_report_coherence(&rep_overlap).is_empty());

    let mut q_lock = ConstructAuditQuery::new(&tagged_n);
    q_lock.dms_span = Some(cspan(15, 56));
    let rep_lock = svc.audit_construct(&q_lock).expect("lock mask DMS audit");
    let dms_lock = rep_lock.dms_window.as_ref().expect("lock dms_window");
    let mask = u64::from_str_radix(
        dms_lock
            .locked_columns_hex
            .as_deref()
            .expect("locked_columns_hex")
            .trim_start_matches("0x"),
        16,
    )
    .expect("hex mask");
    assert_eq!(mask & ((1u64 << 6) - 1), 0);
    assert_ne!(mask & (1u64 << (52 - 15)), 0);
}

#[test]
fn lane1a_4a_catalytic_cxxc_exempted_from_cytosolic_disulfide_warning() {
    let seq = parse_res(&"A".repeat(160));
    let cxxc_pair = DisulfideCysPairDto {
        res_i_1based: cpos(33),
        res_j_1based: cpos(36),
        ca_distance_a: 5.40,
        cb_distance_a: 3.85,
    };
    let surf_cxxc_only = ChainSurfaceAuditDto {
        disulfide_pairs: vec![cxxc_pair],
        disulfide_pairs_total_count: 1,
        ..ChainSurfaceAuditDto::default()
    };
    let eval_cxxc = SurfaceCysEval::from_surface_audit(
        Some(&surf_cxxc_only),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    match &eval_cxxc {
        SurfaceCysEval::Audited {
            disulfide_pairs_total_count,
            structural_disulfide_pairs_count,
            catalytic_cxxc_pairs_count,
            disulfide_in_cytosolic_actionable,
            ..
        } => {
            assert_eq!(*disulfide_pairs_total_count, 1);
            assert_eq!(*structural_disulfide_pairs_count, 0);
            assert_eq!(*catalytic_cxxc_pairs_count, 1);
            assert!(!*disulfide_in_cytosolic_actionable);
        }
        SurfaceCysEval::Skipped => panic!("expected Audited"),
    }
    let mut ch_trx = make_minimal_chain_dto(&seq);
    ch_trx.surface_audit = Some(surf_cxxc_only);
    let diags_trx = build_chain_diags_for_test(
        &ch_trx,
        ConstructCompartmentIntent::Cytosolic,
        Some("sprot2503"),
        ChainBiologyClass::default(),
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
        &eval_cxxc,
    );
    assert!(
        !diags_trx
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::DisulfideInCytosolic)
    );
    let pass_diag = diags_trx
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::Surface3dAndCysPass)
        .expect("must emit SURFACE_3D_AND_CYS_PASS");
    assert_eq!(pass_diag.severity, ConstructDiagnosticSeverity::Pass);
    assert!(pass_diag.message.contains("CxxC") && pass_diag.message.contains("Cys33-Cys36"));
}

#[test]
fn lane1a_4b_mixed_structural_and_overflow_disulfides_still_warn_in_cytosolic() {
    let seq = parse_res(&"A".repeat(160));
    let cxxc_pair = DisulfideCysPairDto {
        res_i_1based: cpos(33),
        res_j_1based: cpos(36),
        ca_distance_a: 5.40,
        cb_distance_a: 3.85,
    };
    let structural_pair = DisulfideCysPairDto {
        res_i_1based: cpos(58),
        res_j_1based: cpos(147),
        ca_distance_a: 5.60,
        cb_distance_a: 3.92,
    };
    let surf_mixed = ChainSurfaceAuditDto {
        disulfide_pairs: vec![cxxc_pair, structural_pair],
        disulfide_pairs_total_count: 2,
        ..ChainSurfaceAuditDto::default()
    };
    let eval_mixed = SurfaceCysEval::from_surface_audit(
        Some(&surf_mixed),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let mut ch_mixed = make_minimal_chain_dto(&seq);
    ch_mixed.surface_audit = Some(surf_mixed);
    let diags_mixed = build_chain_diags_for_test(
        &ch_mixed,
        ConstructCompartmentIntent::Cytosolic,
        Some("sprot2503"),
        ChainBiologyClass::default(),
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
        &eval_mixed,
    );
    let warn_diag = diags_mixed
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::DisulfideInCytosolic)
        .expect("Structural bridge Cys58-Cys147 must still emit DISULFIDE_IN_CYTOSOLIC");
    assert_eq!(warn_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        warn_diag.message.contains("1 structural disulfide bridge")
            && warn_diag.message.contains("Cys58-Cys147")
            && !warn_diag.message.contains("Cys33-Cys36")
    );

    let surf_overflow = ChainSurfaceAuditDto {
        disulfide_pairs: vec![cxxc_pair; 16],
        disulfide_pairs_total_count: 18,
        ..ChainSurfaceAuditDto::default()
    };
    match SurfaceCysEval::from_surface_audit(
        Some(&surf_overflow),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    ) {
        SurfaceCysEval::Audited {
            structural_disulfide_pairs_count,
            catalytic_cxxc_pairs_count,
            disulfide_in_cytosolic_actionable,
            ..
        } => {
            assert_eq!(catalytic_cxxc_pairs_count, 16);
            assert_eq!(structural_disulfide_pairs_count, 2);
            assert!(disulfide_in_cytosolic_actionable);
        }
        SurfaceCysEval::Skipped => panic!("expected Audited"),
    }
}

fn build_synthetic_omp_3d(
    seq: &[Residue],
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let deg = PI / 180.0;
    let atoms = synthesize_ideal_backbone(seq, &vec![(-135.0 * deg, 135.0 * deg, PI); seq.len()]);
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("valid frame");
    frame0.quality_q = vec![90u8; seq.len()];
    pvault_query::service::discovery::PrecomputedCluster3d {
        rep_residues: seq.to_vec(),
        resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(StructureSource::AlphaFold3),
            license: None,
            chain_residues: seq.to_vec(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")),
            full_chain_len: u16::try_from(seq.len()).ok(),
            termini: SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(90),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("P0A910".to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0: atoms,
    }
}

fn build_minimal_hoisted(seq: &[Residue]) -> pvault_core::epistasis::HoistedClusterEpistasisTable {
    pvault_core::epistasis::HoistedClusterEpistasisTable::from_input(
        pvault_core::epistasis::HoistedEpistasisBuildInput {
            centroid_residues: seq.to_vec(),
            sampled_rows: 28,
            effective_neff: 25.0,
            col_residue_masks: Vec::new(),
            dms_delta_e: vec![[0.0; 20]; seq.len()],
            ultraconserved_flags: vec![false; seq.len()],
            dominant_residues: seq.to_vec(),
            epistasis_report: pvault_core::epistasis::ColumnEpistasisReport {
                cluster_id: ClusterId::ZERO,
                evaluated_seqs: 28,
                active_columns: 0,
                coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            },
            apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
        },
    )
}

fn assert_omp_pross_skipped_and_coherent(
    seq: &[Residue],
    rep_clustered: pvault_query::service::ConstructRescueReportDto,
) {
    let mut ch = make_minimal_chain_dto(seq);
    ch.construct_rescue = Some(rep_clustered);
    let mut diags = build_chain_diags_for_test(
        &ch,
        ConstructCompartmentIntent::Cytosolic,
        Some("uniref30_2601"),
        ChainBiologyClass {
            topology: ChainTopologyClass::OuterMembraneBetaBarrel,
            signal_peptide: ResolvedSignalPeptide::None,
            ig_class: crate::chain_eval::IgBiologyClass::None,
        },
        &RescueTrackOutcome::Skipped(ProssRescueAbstention::OuterMembraneBetaBarrel),
        &RescueTrackOutcome::NoneNeeded,
        &SurfaceCysEval::Skipped,
    );
    assert!(diags.iter().any(|d| {
        d.code == AuditDiagnosticCode::ProssRescueSkipped
            && d.severity == ConstructDiagnosticSeverity::Skipped
            && d.message.contains("β-barrel")
    }));
    assert!(!diags.iter().any(|d| matches!(
        d.code,
        AuditDiagnosticCode::ProssSerpRescueNoneNeeded | AuditDiagnosticCode::ProssRescueNoneNeeded
    )));
    diags.push(crate::ConstructDiagnosticItemDto::for_chain(
        &ch,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        AuditDiagnosticCode::OmpBetaBarrelInCytosolic,
        "OMP detected".to_owned(),
    ));
    let (issues, checks) = crate::fasta_input::partition_raw_diagnostics(diags);
    let mut report = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        chains: vec![ch],
        issues,
        checks,
        ..ConstructAuditReportDto::default()
    };
    crate::fasta_input::finalize_normalized_report(
        &mut report,
        crate::AuditDetailLevel::Standard,
        false,
    );
    assert!(check_report_coherence(&report).is_empty());
}

#[test]
fn lane1a_5a_omp_beta_barrel_pross_abstention_and_coherence_rule3() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let p3d = build_synthetic_omp_3d(&seq);
    let (clade, _) = make_unconserved_cys_clade(&seq);
    let hoisted = build_minimal_hoisted(&seq);
    let surf_ctx = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d),
        PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );

    let (rep_clustered, pross_abs, _) =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_construct_rescue_report_with_3d_and_abstention(
            PolypeptideSlice::full_length(&seq),
            &clade,
            &hoisted,
            &RescueEval3dContext {
                precomputed_3d: Some(&p3d),
                cached_active_hse: surf_ctx.cached_active_hse.as_deref(),
                projection: surf_ctx.projection.as_ref(),
                quaternary_interface_mask: None,
                cofactor_pocket_mask: None,
                construct_topology_exclude_mask: Some(surf_ctx.construct_topo_mask.as_ref()),
                atom_topology_exclude_mask: Some(surf_ctx.atom_topo_mask.as_ref()),
                metal_coordinated_construct_positions: None,
                intent: ConstructCompartmentIntent::Cytosolic,
                fold_authority: None,
                raw_non_titratable_cys_masked: 0,
                antibody_ig_v: false,
                topology_class: ChainTopologyClass::OuterMembraneBetaBarrel,
                active_vault_name: None,
                mpnn_models: None,
            },
            (8, 4),
        );
    assert!(rep_clustered.pross_rescue_mutations.is_empty());
    assert_eq!(
        pross_abs,
        Some(ProssRescueAbstention::OuterMembraneBetaBarrel)
    );

    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    let (rep_orphan, orphan_pross_abs, _) =
        evaluate_standalone_3d_rescue_without_cluster_with_abstention(
            &StandaloneRescueInput {
                construct_residues: &seq,
                intent: ConstructCompartmentIntent::Cytosolic,
                fold_authority: None,
                antibody_ig_v: false,
                topology_class: ChainTopologyClass::OuterMembraneBetaBarrel,
                precomputed_3d: Some(&p3d),
                surf_ctx: &surf_ctx,
                quaternary_interface_mask: &[],
                cofactor_pocket_mask: &[],
                mpnn_models: None,
            },
            &mut mpnn_cache,
        );
    assert!(rep_orphan.pross_rescue_mutations.is_empty());
    assert_eq!(
        orphan_pross_abs,
        Some(ProssRescueAbstention::OuterMembraneBetaBarrel)
    );
    assert_omp_pross_skipped_and_coherent(&seq, rep_clustered);
}

fn build_omp_composite_test_svc(
    tmp: &tempfile::TempDir,
    dom_a: &str,
    dom_b: &str,
) -> VaultService<LocalMmapStorage> {
    let sto = format!(
        "{}{}",
        build_deep_stockholm_cluster("OMP_A", "P0A910_A", dom_a, &[], 28),
        build_deep_stockholm_cluster("OMP_B", "P0A910_B", dom_b, &[], 28),
    );
    let svc_base = open_sto_service(tmp, "omp_comp.pvault", &sto);
    let p3d_path = tmp.path().join("omp_comp.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for (acc, s) in [("1OMP_A", dom_a), ("1OMP_B", dom_b)] {
        let res = parse_res(s);
        let deg = PI / 180.0;
        let atoms =
            synthesize_ideal_backbone(&res, &vec![(-135.0 * deg, 135.0 * deg, PI); res.len()]);
        let mut frame = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("frame");
        frame.quality_q = vec![90u8; res.len()];
        p3d_writer
            .add_chain(P3dChainInput {
                accession: acc.to_owned(),
                secondary_accession: Some(acc.to_owned()),
                description: format!("OMP {acc}"),
                tax_id: TaxId::new(83333),
                residues: res.clone(),
                span: CanonicalSpan0::from_raw(0, u16::try_from(res.len()).expect("len"))
                    .expect("span"),
                resolution: None,
                source: StructureSource::AlphaFold3,
                col0_quality_q: 90,
                col1_worst_quality_q: 90,
                states_3di: extract_3di_sequence(&atoms),
                state0_frame: frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .expect("add p3d");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap p3d"))
            .expect("open p3d"),
    );
    svc_base.with_structure_vault(p3d)
}

#[test]
fn lane1a_5b_composite_multidomain_omp_abstains_early_without_pross_scoring() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let dom_b = "PGLVAPSQSLSITCTVSGFSLTDYGVHWVRQPPGKGLEWLGVIWAGGSTNYNSALMSRLS";
    let full = format!("{dom_a}GGGGSGGGGS{dom_b}");
    let full_res = parse_res(&full);
    let svc = build_omp_composite_test_svc(&tmp, dom_a, dom_b);

    let hits = svc.reader().search_homologous_clusters(&full_res, 8, None);
    let cover: Vec<&_> = hits.iter().take(2).collect();
    let mut q = ConstructAuditQuery::new(&full);
    q.include_rescue = true;
    let spine = PrecomputedChainSpine::empty_short_circuit(full_res.len());
    let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&full_res));
    let topos = crate::chain_eval::compute_domain_cover_topologies(&cover, full_res.len());
    let segments: Vec<crate::chain_eval::DomainCoverSegment<'_>> = cover
        .iter()
        .zip(topos)
        .enumerate()
        .map(
            |(idx, (&hit, (topology, residue_map)))| crate::chain_eval::DomainCoverSegment {
                hit,
                topology,
                residue_map,
                is_primary: idx == 0,
                label: format!("dom_{idx}"),
            },
        )
        .collect();
    let audit_svc = crate::AuditSvc(&svc);
    let construct_slice = PolypeptideSlice::full_length(&full_res);
    let cargo_cleavage_profile =
        pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
            construct_slice,
            q.intent,
            CleavageEvalOptions::default(),
        );
    let stage2 = crate::chain_eval::ChainHomologyStage2::default();
    if let Some(admitted) = audit_svc.try_admit_composite_3d_domains(
        &full_res,
        &segments,
        &spine,
        &stage2,
        crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(false),
    ) {
        let resolved_3d_mask =
            crate::structural_model::ChainStructuralModel::compute_resolved_3d_mask(
                &admitted,
                full_res.len(),
            );
        let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
        let outcome = audit_svc.evaluate_chain_domains_surface_and_rescue(
            admitted,
            &crate::surface_and_rescue::UnifiedDomain3dEvalInput {
                construct_slice,
                intent: q.intent,
                include_rescue: q.include_rescue,
                vault_name: q.vault_name,
                rescue_caps: (8, 4),
                spine: &spine,
                cargo_cleavage_profile: &cargo_cleavage_profile,
                cleavage_opts: CleavageEvalOptions::default(),
                active_crop: &crop,
                has_signal_peptide: false,
                antibody_ig_v: false,
                topology_class: ChainTopologyClass::OuterMembraneBetaBarrel,
                labeled_domains: &[],
                resolved_3d_mask,
                single_track_fold_authority: None,
            },
            &mut mpnn_cache,
        );
        assert_eq!(
            outcome.pross_outcome,
            RescueTrackOutcome::Skipped(ProssRescueAbstention::OuterMembraneBetaBarrel),
            "Composite multidomain OMP must abstain with OuterMembraneBetaBarrel"
        );
    }
}

const ORTH_CENTROID: &str = concat!(
    "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQ", // 0..40
    "HFDFSFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLD", // 40..80 (40=H, 41=F, 42=D, 43=F)
    "NLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFG", // 80..120
    "KEFTPPVQAAYQKVVAGVAN",                     // 120..140
);

#[test]
fn lane1a_6a_unanchored_ortholog_delta_e_retired_while_anchored_and_exact_preserved() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = build_deep_stockholm_cluster(
        "ORTH_FAM",
        "UPI0000498077",
        ORTH_CENTROID,
        &[40, 41, 42, 43],
        120,
    );
    let svc = open_sto_service(&tmp, "orth_fitness_a.pvault", &sto);

    let mut orth_bytes = ORTH_CENTROID.as_bytes().to_vec();
    for &idx in &[2usize, 7, 12, 17, 22] {
        orth_bytes[idx] = if orth_bytes[idx] == b'A' { b'S' } else { b'A' };
    }
    let orth_fasta = format!(
        ">WT_ORTHOLOG\n{}\n",
        String::from_utf8(orth_bytes).expect("ascii")
    );
    let rep_unanchored = svc
        .audit_construct(&ConstructAuditQuery::new(&orth_fasta))
        .expect("unanchored ortholog audit");
    assert!(rep_unanchored.chains[0].construct_fitness.is_none());
    let skip_diag = rep_unanchored
        .all_diagnostics()
        .into_iter()
        .find(|d| {
            d.code == AuditDiagnosticCode::EpistasisFitnessSkipped
                && d.severity == ConstructDiagnosticSeverity::Skipped
        })
        .expect("Unanchored ortholog must emit EPISTASIS_FITNESS_SKIPPED");
    assert!(
        skip_diag.message.contains("unanchored") && skip_diag.message.contains("UPI0000498077")
    );
    if let Some(pass_diag) = rep_unanchored
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code == AuditDiagnosticCode::CladeConservationPass)
    {
        assert!(!pass_diag.message.contains("ΔE ="));
    }

    let mut q_anchored = ConstructAuditQuery::new(&orth_fasta);
    q_anchored.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_anchored = svc
        .audit_construct(&q_anchored)
        .expect("anchored ortholog audit");
    assert!(rep_anchored.chains[0].construct_fitness.is_some());

    let exact_fasta = format!(">EXACT_CENTROID\n{ORTH_CENTROID}\n");
    let rep_exact = svc
        .audit_construct(&ConstructAuditQuery::new(&exact_fasta))
        .expect("exact member audit");
    let fit_exact = rep_exact.chains[0]
        .construct_fitness
        .as_ref()
        .expect("Exact vault member retains ΔE = 0.0 summary");
    assert_eq!(fit_exact.mutated_positions, 0);
    assert!(fit_exact.delta_e_total.abs() < 1e-4);
    assert_eq!(
        fit_exact.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
}

#[test]
fn lane1a_6b_unanchored_sabotage_still_escalates_destabilizing_warning() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Build a deep diverse cluster (Neff >= 100) with cols 37 (W) and 40..44 (H,F,D,F) 100% conserved
    // so mutating W38->D and F42->D triggers `is_single_query_evolutionary_impossibility`.
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID ORTH_FAM\n#=GF AC PF97101.1\n");
    let _ = writeln!(sto, "UPI0000498077 {ORTH_CENTROID}");
    let alts = b"ACDEFGHIKLMNPQRSTVWY";
    let base = ORTH_CENTROID.as_bytes();
    for row in 1..=160usize {
        let mut s = base.to_vec();
        let mut seed = (row as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x9E37_79B9_7F4A_7C15;
        for (col, slot) in s.iter_mut().enumerate() {
            if col == 37 || (40..44).contains(&col) {
                continue;
            }
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if (seed >> 33) % 100 < 38 {
                *slot = alts[usize::try_from((seed >> 17) % 20).expect("mod20")];
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "ORTH_HOM_{row:03} {s_str}");
    }
    sto.push_str("//\n");
    let svc = open_sto_service(&tmp, "orth_fitness_b.pvault", &sto);

    let mut sab_bytes = ORTH_CENTROID.as_bytes().to_vec();
    assert_eq!(sab_bytes[37], b'W');
    sab_bytes[37] = b'D';
    sab_bytes[40..44].fill(b'P');
    let sab_fasta = format!(
        ">UNANCHORED_SABOTAGE\n{}\n",
        String::from_utf8(sab_bytes).expect("ascii")
    );
    let mut q_sab = ConstructAuditQuery::new(&sab_fasta);
    q_sab.include_epistasis = true;
    let rep_sab = svc
        .audit_construct(&q_sab)
        .expect("unanchored sabotage audit");
    assert_eq!(
        rep_sab.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::Destabilizing)
    );
    assert!(rep_sab.all_diagnostics().iter().any(|d| {
        d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));

    let abstained = FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
        aligned_pct_id: 94.1,
        reference: crate::chain_eval::ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: Some("UPI0028CB40EE".to_owned()),
        },
    };
    assert!(abstained.scored().is_none());
}

#[test]
fn lane1a_6c_his6_tev_scar_wt_preserves_exact_member_fitness_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID ORTH_FAM\n#=GF AC PF97102.1\n");
    let _ = writeln!(sto, "UPI0000498077 {ORTH_CENTROID}");
    let alts = b"ACDEFGHIKLMNPQRSTVWY";
    let base = ORTH_CENTROID.as_bytes();
    for row in 1..=30usize {
        let mut s = base.to_vec();
        let mut seed = (row as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x1357_9BDF;
        for slot in &mut s {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if (seed >> 33) % 100 < 25 {
                *slot = alts[usize::try_from((seed >> 17) % 20).expect("mod20")];
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "ORTH_HOM_{row:03} {s_str}");
    }
    sto.push_str("//\n");
    let svc = open_sto_service(&tmp, "orth_fitness_tev_scar.pvault", &sto);

    // `MGSSHHHHHHSSGENLYFQG` leaves a 1-aa `G` TEV cleavage scar in `mature_span` while
    // `target_core_span` isolates exact `ORTH_CENTROID`; both must yield ExactMember ΔE = 0.0.
    let bare_fasta = format!(">BARE_WT\n{ORTH_CENTROID}\n");
    let tev_fasta = format!(">HIS6_TEV_WT\nMGSSHHHHHHSSGENLYFQG{ORTH_CENTROID}\n");
    let rep_bare = svc
        .audit_construct(&ConstructAuditQuery::new(&bare_fasta))
        .expect("bare WT audit");
    let rep_tev = svc
        .audit_construct(&ConstructAuditQuery::new(&tev_fasta))
        .expect("His6-TEV WT audit");

    assert!(crate::coherence::check_report_coherence(&rep_bare).is_empty());
    assert!(crate::coherence::check_report_coherence(&rep_tev).is_empty());

    let fit_bare = rep_bare.chains[0]
        .construct_fitness
        .as_ref()
        .expect("bare WT retains exact-member ΔE = 0.0");
    let fit_tev = rep_tev.chains[0]
        .construct_fitness
        .as_ref()
        .expect("His6-TEV-WT with 1-aa G cleavage scar must retain exact-member ΔE = 0.0 parity");
    assert_eq!(fit_bare.mutated_positions, 0);
    assert_eq!(fit_tev.mutated_positions, 0);
    assert!((fit_bare.delta_e_total - fit_tev.delta_e_total).abs() < 1e-4);
    assert_eq!(
        fit_tev.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
}
