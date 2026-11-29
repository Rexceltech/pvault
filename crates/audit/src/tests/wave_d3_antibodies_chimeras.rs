//! Wave D3 First-Principles Tests: Inter-Chain 3D Disulfides, Multimer Co-Assembly Symmetry,
//! Multi-Domain Chimera Offset/Rescue Parity, Large Fusion Tags, and Exact-WT `C-tag` Guard
//! (`INV-D3-INTERCHAIN-DISULFIDE-1` .. `INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`).

use super::super::diagnostics::{AuditedSlice, OrthologComplexContext, emit_slice_diagnostics};
use super::super::linkers_orthologs::{LabeledDomainSpan, detect_deterministic_large_n_fusion_tag};
use super::super::multimer::classify_chain_conflict_compartment;
use super::super::projection::{
    AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use super::super::*;
use super::fixtures::*;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, MembraneNTermTopology,
    SignalPeptideOverride,
};
use pvault_core::types::{PolypeptideSlice, Residue};

#[test]
fn d3_1_interchain_disulfide_cytosolic_warning_compartment_and_homomer_memo_guard() {
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mut chain = make_minimal_chain_dto(&seq);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.25,
        folded_surface_residues_count: 60,
        disulfide_pairs: Vec::new(),
        disulfide_pairs_total_count: 0,
        interchain_disulfide_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    });

    // 1. Inter-chain-only disulfide under Cytosolic intent emits DISULFIDE_IN_CYTOSOLIC
    let surface_cys_eval = crate::chain_eval::SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Cytosolic,
        &chain.cofactors,
    );
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    let clade_outcome = crate::chain_eval::CladeEvalOutcome::NoCluster;
    let pross_off = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let serp_off = crate::chain_eval::RescueTrackOutcome::NotRequested;
    let diags = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_name: None,
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Heteromer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(&chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &clade_outcome,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross_off,
        serp_outcome: &serp_off,
        surface_cys_eval: &surface_cys_eval,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &linker_eval,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    });
    let ss_diag = diags
        .iter()
        .find(|d| d.code.as_str() == "DISULFIDE_IN_CYTOSOLIC")
        .expect("inter-chain disulfide under Cytosolic intent must emit DISULFIDE_IN_CYTOSOLIC");
    assert_eq!(ss_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        ss_diag.message.contains("inter-chain"),
        "expected inter-chain wording, got: {}",
        ss_diag.message
    );

    // 2. classify_chain_conflict_compartment classifies inter-chain disulfide chain as oxidizing
    let comp_with_ss = classify_chain_conflict_compartment(&chain);
    if let Some(ref mut surf) = chain.surface_audit {
        surf.interchain_disulfide_cysteines_count = 0;
    }
    let comp_without_ss = classify_chain_conflict_compartment(&chain);
    assert_ne!(
        comp_with_ss, comp_without_ss,
        "interchain_disulfide_cysteines_count > 0 must mark oxidizing compartment coherence"
    );
}

#[test]
fn d3_1_asymmetric_homomer_interchain_disulfide_mask_union_symmetry() {
    let seq_len = 64;
    let mut mask_a =
        pvault_core::types::FrameMask::<pvault_core::types::Construct>::falses(seq_len);
    let mut mask_b =
        pvault_core::types::FrameMask::<pvault_core::types::Construct>::falses(seq_len);
    mask_b.as_bool_mut_slice()[10] = true;
    assert_ne!(mask_a, mask_b);
    mask_a.union_assign(mask_b.as_ref());
    assert_eq!(
        mask_a, mask_b,
        "Unconditional class mask union must propagate asymmetric interchain_disulfide_mask across homomer copies"
    );
    assert!(mask_a.as_bool_slice()[10]);
}

#[test]
fn d3_4_domain2_offset_protection_and_composite_info_diagnostic() {
    // Domain 2 starts at construct_offset0 = 100 in a 140-aa chimera.
    // Full-construct masks set at index 105 (1-based 106), 110 (1-based 111), and 115 (1-based 116)
    // MUST protect Domain 2 atoms 5, 10, and 15 (NOT atoms 0..4 or silently drop out of range!).
    let win_seq = vec![Residue::K; 40];
    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..40)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 40")]
            place_atom_with_cb([(i as f32) * 18.0, 0.0, 0.0])
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&win_seq, atoms, None);
    let (clade, hoisted) =
        crate::surface_and_rescue::build_single_sequence_clade_and_hoisted(&win_seq);

    let mut full_iface = vec![false; 140];
    full_iface[105] = true; // local atom 5 -> full pos 106
    let mut full_pocket = vec![false; 140];
    full_pocket[110] = true; // local atom 10 -> full pos 111
    let mut full_topo = vec![false; 140];
    full_topo[115] = true; // local atom 15 -> full pos 116
    let metal_pos = [cpos(121)]; // local atom 20 -> full pos 121

    let dom_map = crate::structural_model::DomainResidueMap::contiguous(100, 100 + win_seq.len());
    let priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &win_seq,
        construct_residues: &win_seq,
        residue_map: Some(&dom_map),
        clade_profile: &clade,
        hoisted: &hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: Some(pvault_core::types::FrameMaskRef::new(&full_iface)),
        cofactor_pocket_mask: Some(pvault_core::types::FrameMaskRef::new(&full_pocket)),
        construct_topology_exclude_mask: Some(pvault_core::types::FrameMaskRef::new(&full_topo)),
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: Some(&metal_pos),
    });
    assert_eq!(priors[0].construct_pos, Some(cpos(101)));
    assert_eq!(priors[5].construct_pos, Some(cpos(106)));
    assert!(
        priors[5].is_protected_site,
        "interface mask at 105 must protect Domain 2 atom 5"
    );
    assert!(
        priors[10].is_protected_site,
        "pocket mask at 110 must protect Domain 2 atom 10"
    );
    assert!(
        priors[15].is_protected_site,
        "topology mask at 115 must protect Domain 2 atom 15"
    );
    assert!(
        priors[20].is_protected_site,
        "metal pos 121 must protect Domain 2 atom 20"
    );
    assert!(!priors[1].is_protected_site);
    assert!(!priors[25].is_protected_site);

    // Verify MULTIDOMAIN_COMPOSITE_3D_PROJECTION Info diagnostic emits when projected_domains.len() >= 2
    let mut chain = make_minimal_chain_dto(&win_seq);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.5,
        folded_surface_residues_count: 35,
        projected_domains: vec![
            ProjectedDomainTemplateDto {
                query_span: cspan(1, 20),
                template_accession: "2LZM_A".to_owned(),
                template_source: Some(pvault_core::types::StructureSource::WwPdb),
                identity_pct: 99,
                mapped_residues: 20,
            },
            ProjectedDomainTemplateDto {
                query_span: cspan(21, 40),
                template_accession: "1EMA_A".to_owned(),
                template_source: Some(pvault_core::types::StructureSource::WwPdb),
                identity_pct: 98,
                mapped_residues: 20,
            },
        ],
        ..ChainSurfaceAuditDto::default()
    });
    let diags = build_test_chain_diagnostics(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "MULTIDOMAIN_COMPOSITE_3D_PROJECTION"
                && d.severity == ConstructDiagnosticSeverity::Info
                && d.message.contains("2LZM_A")
                && d.message.contains("1EMA_A")),
        "Composite 2-domain projection must emit MULTIDOMAIN_COMPOSITE_3D_PROJECTION Info: {diags:?}"
    );
}

#[test]
fn d3_5_deterministic_large_n_fusion_tag_detection_and_zero_native_fp() {
    let cargo =
        "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVY";

    // 1. Positive: His6-SUMO-T4L (PF11976 + QTGG + >=30 aa cargo)
    let sumo_prefix = "MGSSHHHHHHSSGLVPRGSHMSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";
    let sumo_full: Vec<Residue> = format!("{sumo_prefix}{cargo}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let sumo_pdom = [
        LabeledDomainSpan {
            span: [21, 118],
            family_name: Some("PF11976 (Rad60-SLD)".to_owned()),
        },
        LabeledDomainSpan {
            span: [120, 200],
            family_name: Some("PF00959 (Phage_lysozyme)".to_owned()),
        },
    ];
    let sumo_hit = detect_deterministic_large_n_fusion_tag(
        PolypeptideSlice::full_length(&sumo_full),
        SignalPeptideOverride::Predicted,
        &sumo_pdom,
        &[],
    )
    .expect("His6-SUMO-T4L must be detected");
    assert_eq!(
        sumo_hit.kind,
        pvault_core::biophysics::TerminalTagKind::Sumo
    );
    assert_eq!(sumo_hit.scissile_cut, sumo_prefix.len());

    // 2. Positive: MBP-TEV-cargo (PF01547 + ENLYFQG + >=30 aa cargo)
    let mbp_prefix = format!("{}GGGGSENLYFQG", "A".repeat(360));
    let mbp_full: Vec<Residue> = format!("{mbp_prefix}{cargo}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mbp_pdom = [
        LabeledDomainSpan {
            span: [1, 360],
            family_name: Some("PF01547 (SBP_bac_1)".to_owned()),
        },
        LabeledDomainSpan {
            span: [375, 455],
            family_name: Some("PF01353 (GFP)".to_owned()),
        },
    ];
    let mbp_hit = detect_deterministic_large_n_fusion_tag(
        PolypeptideSlice::full_length(&mbp_full),
        SignalPeptideOverride::Predicted,
        &mbp_pdom,
        &[],
    )
    .expect("MBP-TEV-cargo must be detected");
    assert_eq!(mbp_hit.kind, pvault_core::biophysics::TerminalTagKind::Mbp);
    assert_eq!(mbp_hit.protease_label, "TEV (ENLYFQ↓X)");
    assert_eq!(mbp_hit.scissile_cut, 371);

    // 3. Positive: GST-3C-cargo (compound PF02798 + PF00043 + LEVLFQGP + >=30 aa cargo)
    let gst_prefix = format!("{}GGGGSLEVLFQGP", "A".repeat(215));
    let gst_full: Vec<Residue> = format!("{gst_prefix}{cargo}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let gst_pdom = [
        LabeledDomainSpan {
            span: [1, 80],
            family_name: Some("PF02798 (GST_N)".to_owned()),
        },
        LabeledDomainSpan {
            span: [88, 215],
            family_name: Some("PF00043 (GST_C)".to_owned()),
        },
        LabeledDomainSpan {
            span: [230, 310],
            family_name: Some("PF01353 (GFP)".to_owned()),
        },
    ];
    let gst_hit = detect_deterministic_large_n_fusion_tag(
        PolypeptideSlice::full_length(&gst_full),
        SignalPeptideOverride::Predicted,
        &gst_pdom,
        &[],
    )
    .expect("GST-3C-cargo must be detected");
    assert_eq!(gst_hit.kind, pvault_core::biophysics::TerminalTagKind::Gst);
    assert_eq!(gst_hit.protease_label, "HRV-3C (LEVLFQ↓GP)");
}

#[test]
fn d3_5_deterministic_large_n_fusion_tag_zero_native_fp() {
    let cargo =
        "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVY";
    let sumo_prefix = "MGSSHHHHHHSSGLVPRGSHMSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";
    let sumo_pdom = [LabeledDomainSpan {
        span: [21, 118],
        family_name: Some("PF11976 (Rad60-SLD)".to_owned()),
    }];
    let mbp_pdom = [LabeledDomainSpan {
        span: [1, 360],
        family_name: Some("PF01547 (SBP_bac_1)".to_owned()),
    }];

    // (a) Native single-domain MalE (MBP) without downstream protease
    let native_mbp: Vec<Residue> = "A"
        .repeat(380)
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert!(
        detect_deterministic_large_n_fusion_tag(
            PolypeptideSlice::full_length(&native_mbp),
            SignalPeptideOverride::Predicted,
            &mbp_pdom,
            &[],
        )
        .is_none(),
        "Native MalE without downstream protease must NOT be flagged as fusion tag"
    );
    //    (b) Native SUMO1 ending in QTGG with <30 aa C-terminal propeptide
    let native_sumo1: Vec<Residue> = format!("{sumo_prefix}HSVY")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert!(
        detect_deterministic_large_n_fusion_tag(
            PolypeptideSlice::full_length(&native_sumo1),
            SignalPeptideOverride::Predicted,
            &sumo_pdom,
            &[],
        )
        .is_none(),
        "Native SUMO1 with <30 aa C-terminal tail must NOT be flagged as fusion tag"
    );
    //    (c) Polyubiquitin (PF00240 ending in LRLRGG) MUST be rejected as ubiquitin, not SUMO
    let ub_prefix = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
    let polyub: Vec<Residue> = format!("{ub_prefix}{cargo}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let ub_pdom = [LabeledDomainSpan {
        span: [1, 76],
        family_name: Some("PF00240 (ubiquitin)".to_owned()),
    }];
    assert!(
        detect_deterministic_large_n_fusion_tag(
            PolypeptideSlice::full_length(&polyub),
            SignalPeptideOverride::Predicted,
            &ub_pdom,
            &[],
        )
        .is_none(),
        "Polyubiquitin ending in LRLRGG must NOT be misclassified as SUMO fusion tag"
    );
}

#[test]
fn d3_6_exact_probe_variants_distinguish_verbatim_cterm_and_nterm_frames() {
    type Svc<'a> = crate::AuditSvc<'a, pvault_storage::backend::LocalMmapStorage>;

    let wt: Vec<Residue> = b"MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let wt_variants = Svc::build_exact_probe_variants(&wt, false);
    assert_eq!(wt_variants[0].0, ExactMemberMatchFrame::FullLengthVerbatim);

    let mut his_c = wt.clone();
    his_c.extend(b"HHHHHH".iter().filter_map(|&b| Residue::from_ascii(b)));
    let c_variants = Svc::build_exact_probe_variants(&his_c, false);
    assert!(
        c_variants
            .iter()
            .any(|(f, seq)| *f == ExactMemberMatchFrame::CTermCassetteStripped && *seq == wt),
        "C-term His6 stripping must emit CTermCassetteStripped frame"
    );

    let mut tev_n: Vec<Residue> = b"MGSSHHHHHHSSGENLYFQG"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    tev_n.extend_from_slice(&wt);
    let n_variants = Svc::build_exact_probe_variants(&tev_n, false);
    assert!(
        n_variants
            .iter()
            .any(|(f, _)| *f == ExactMemberMatchFrame::NTermCassetteShifted),
        "N-term His-TEV cleavage must emit NTermCassetteShifted frame"
    );
}
