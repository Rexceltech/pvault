//! Comprehensive Wave D2 First-Principles Biophysical & Evolutionary Regression Tests
//! (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1` .. `INV-D2-OUTER-MEMBRANE-BETA-BARREL-10`).

use super::super::chain_eval::holo_propagate::{
    accept_propagated_holo_candidate, validate_holo_chain_cofactors,
};
use super::super::chain_eval::{
    ChainAuditExecutionMode, CladeEvalOutcome, ContextualMotifContext, FitnessEvalOutcome,
    LinkerEvalOutcome, RescueTrackOutcome, SurfaceCysEval, partition_chain_motifs,
};
use super::super::crop_3d::{GlobularFoldAuthority, classify_3d_fold_authority};
use super::super::diagnostics::{
    ChainDiagnosticsInput, OrthologComplexContext, build_single_chain_diagnostics,
};
use super::super::surface_and_rescue::{
    ProssRescueAbstention, SerpRescueAbstention, filter_pross_proposals_colloidal_safe,
};
use super::super::*;
use super::fixtures::*;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_3d::{DisulfideCysPairDto, ProssRescueMutationDto};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, MembraneNTermTopology,
    SignalPeptideOverride, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop_with_anchors_sp_and_intent, is_within_tm_clearance_1based,
};
use pvault_core::types::{
    CofactorClass, CofactorCode, PolypeptideSlice, Residue, StructureSource,
    lookup_pfam_obligate_cofactor,
};
use pvault_query::prosite::{MatchedCatalogMotifDto, MotifCatalogSource, MotifCategory};

#[test]
fn d2_1_soft_d10_zn_thiolate_cage_exempts_oxidizing_shuffle_on_disulfide_in_cytosolic() {
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mut chain = make_minimal_chain_dto(&seq);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.3,
        folded_surface_residues_count: 40,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: cpos(10),
            res_j_1based: cpos(30),
            cb_distance_a: 3.9,
            ca_distance_a: 5.4,
        }],
        disulfide_pairs_total_count: 1,
        exposed_free_cysteines: Vec::new(),
        exposed_free_cysteines_total_count: 0,
        buried_free_cysteines_count: 0,
        metal_coordinated_cysteines_count: 4,
        metal_coordinated_residues: vec![cpos(40), cpos(43), cpos(55), cpos(58)],
        protected_interface_residues_count: 0,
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
        !diags
            .iter()
            .any(|d| d.code.as_str() == "DISULFIDE_IN_CYTOSOLIC"),
        "Soft d10 Zn-thiolate cage must suppress oxidizing SHuffle/Origami DISULFIDE_IN_CYTOSOLIC warning: {diags:?}"
    );
    // Negative control: without metal-coordinated thiolates, DISULFIDE_IN_CYTOSOLIC DOES emit
    if let Some(ref mut surf) = chain.surface_audit {
        surf.metal_coordinated_cysteines_count = 0;
        surf.metal_coordinated_residues.clear();
    }
    let diags_plain = build_test_chain_diagnostics(
        &chain,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(
        diags_plain
            .iter()
            .any(|d| d.code.as_str() == "DISULFIDE_IN_CYTOSOLIC"),
        "Non-metal disulfide under Cytosolic intent must emit DISULFIDE_IN_CYTOSOLIC: {diags_plain:?}"
    );
}

#[test]
fn d2_2_and_d2_3_pfam_pdom_cofactor_and_3d_refuted_prosite_exclusivity() {
    let seq: Vec<Residue> = b"MKTAYIAKCAACHKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let poly = PolypeptideSlice::full_length(&seq);
    let heme_c_motif = MatchedCatalogMotifDto {
        id: "heme_c_cxxch".to_owned(),
        handle: "@heme_c_cxxch".to_owned(),
        name: "Cytochrome c Heme-Binding Site (CxxCH)".to_owned(),
        pattern: "C-x(2)-C-H".to_owned(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source: MotifCatalogSource::Curated,
        description: "Cytochrome c covalent heme-binding signature".to_owned(),
        is_3di: false,
        secondary_id: Some("PS00190".to_owned()),
        spans: vec![cspan(9, 13)],
        high_frequency: false,
    };
    let p450_motif = MatchedCatalogMotifDto {
        id: "PS00086".to_owned(),
        handle: "@PS00086".to_owned(),
        name: "Cytochrome P450 cysteine heme-iron ligand signature".to_owned(),
        pattern: "[FW]-[SGNH]-x-[GD]-{F}-[RKHPT]-{P}-C-[LIVMFAP]-[GAD]".to_owned(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source: MotifCatalogSource::Prosite,
        description: "Cytochrome P450 cysteine heme-iron ligand signature".to_owned(),
        is_3di: false,
        secondary_id: Some("PS00086".to_owned()),
        spans: vec![cspan(20, 29)],
        high_frequency: false,
    };
    let rsam = lookup_pfam_obligate_cofactor("PF04055").expect("PF04055");

    // 1. Disulfide on Cys9 refutes heme_c_cxxch (`PS00190`), while Pfam PF04055 emits Radical SAM
    let disulf = [cpos(9), cpos(12)];
    let mut ctx = ContextualMotifContext {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &[],
        atoms0: None,
        gap_runs: &[],
        projection: None,
        states_3di: None,
        refuted_3d_metal_spans: &[],
        verified_3d_hx3h_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &disulf,
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[rsam],
        has_cytochrome_c_pdom: true,
    };
    let out = partition_chain_motifs(std::slice::from_ref(&heme_c_motif), &ctx);
    assert!(
        !out.cofactors.iter().any(|c| c.label.contains("Heme")),
        "3D disulfide on CxxCH must refute heme_c_cxxch: {:?}",
        out.cofactors
    );
    assert!(
        out.cofactors
            .iter()
            .any(|c| c.label.contains("4Fe-4S") && c.provenance == CofactorProvenance::Motif1d),
        "Pfam PF04055 must emit 4Fe-4S cluster cofactor: {:?}",
        out.cofactors
    );

    // 2. Full-coverage apo experimental PDB refutes 1D PROSITE cofactor (`PS00086`)
    ctx.disulfide_bonded_residues = &[];
    ctx.pdom_cofactors = &[];
    ctx.has_full_cov_exp_pdb = true;
    let out_apo_exp = partition_chain_motifs(&[heme_c_motif, p450_motif], &ctx);
    assert!(
        out_apo_exp.cofactors.is_empty(),
        "Full-coverage apo experimental PDB with zero matching BioLiP2 ligands must refute 1D PROSITE cofactors: {:?}",
        out_apo_exp.cofactors
    );
}

#[test]
fn d2_4_holo_propagate_rejects_covalent_glycans_and_glycan_rescued_ca() {
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i < 40 fits exactly in f32")]
            let x = (i as f32) * 3.8;
            BackboneResidueAtoms {
                n: [x - 0.5, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 0.5, 0.0, 0.0],
                o: [x + 0.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let mut holo_ctx = build_synthetic_precomputed_3d(&seq, atoms, None);
    holo_ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    holo_ctx.resolved_3d.primary_accession = Some("1ABC_A".to_owned());
    holo_ctx.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"MAN"),
        CofactorCode::from_ascii_const(b"BMA"),
        CofactorCode::from_ascii_const(b"FUC"),
        CofactorCode::from_ascii_const(b"GLA"),
        CofactorCode::from_ascii_const(b"CA"),
    ];
    // 1 Asp (idx 36) + 2 non-acidic contacts next to covalent glycans -> must NOT rescue CA
    holo_ctx.resolved_3d.cofactor_contact_positions = vec![1, 2, 36];
    let res = validate_holo_chain_cofactors(&holo_ctx, &seq, true);
    assert!(
        res.verified_cofactors.is_empty(),
        "Covalent glycans (MAN/BMA/FUC/GLA) and under-coordinated CA must be rejected: {:?}",
        res.verified_cofactors
    );
}

#[test]
fn d2_5_and_d2_6_serp_non_globular_abstention_and_pross_colloidal_charge_filter() {
    // 1. PROSS colloidal filter blocks basic-protein L->E (pushes pI into 7.4 +- 0.5) and keeps L->K
    let raw_30: Vec<Residue> = b"KTAYIAKQRQLSFVCSHFSRQLEERLGLIE"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mk_mut = |pos: u16, wt: char, tgt: char, dsap: f32| ProssRescueMutationDto {
        position_1based: cpos(pos),
        wt_aa: wt,
        target_aa: tgt,
        wt_sap_8a: 1.5,
        predicted_delta_sap_8a: dsap,
        pssm_log2_odds: Some(1.8),
        homolog_freq_pct: Some(55),
        shannon_entropy_bits: Some(1.6),
        mpnn_ddg_log_odds: None,
    };
    let bad_only = vec![mk_mut(11, 'L', 'E', -0.9)];
    let kept_bad = filter_pross_proposals_colloidal_safe(&raw_30, 0, &bad_only, 4);
    assert!(
        kept_bad.is_empty(),
        "INV-D2-PROSS-COLLOIDAL-6: L11E pushing basic peptide into pH 7.4 dead-zone must be blocked: {kept_bad:?}"
    );
    let mixed = vec![mk_mut(11, 'L', 'E', -0.9), mk_mut(11, 'L', 'K', -0.7)];
    let kept_mixed = filter_pross_proposals_colloidal_safe(&raw_30, 0, &mixed, 4);
    assert_eq!(kept_mixed.len(), 1);
    assert_eq!(kept_mixed[0].target_aa, 'K');

    // 2. NonGlobularExtended SERp abstention & ColloidalChargeBlocked PROSS abstention emit clean Skipped diags
    let mut chain = make_minimal_chain_dto(&raw_30);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.4,
        folded_surface_residues_count: 25,
        ..ChainSurfaceAuditDto::default()
    });
    let clade_outcome = CladeEvalOutcome::Evaluated {
        cluster_homologs: 50,
        aligned_homologs: 50,
        aligned_neff: 30.0,
        aligned_pct_id: 95.0,
        violations: Vec::new(),
        aligned_span: None,
        unaudited_segments: Vec::new(),
    };
    let pross_outcome = RescueTrackOutcome::Skipped(ProssRescueAbstention::ColloidalChargeBlocked);
    let serp_outcome = RescueTrackOutcome::Skipped(SerpRescueAbstention::NonGlobularFold);
    let surface_cys_eval = SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Cytosolic,
        &chain.cofactors,
    );
    let linker_eval = LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    let diags = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &chain,
        vault_name: None,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(&chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &clade_outcome,
        fitness_outcome: &FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross_outcome,
        serp_outcome: &serp_outcome,
        surface_cys_eval: &surface_cys_eval,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &linker_eval,
        crop_decision: &crate::CropDecision::NotNeeded,
        raw_has_native_leading_sp: false,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        is_cropped_slice: false,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    });
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "SERP_RESCUE_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped),
        "Non-globular SERp abstention must emit SERP_RESCUE_SKIPPED: {diags:?}"
    );
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == "PROSS_RESCUE_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped
                && d.message.contains("isoelectric precipitation")),
        "Colloidal-blocked PROSS must emit coherent PROSS_RESCUE_SKIPPED: {diags:?}"
    );
}

#[test]
fn d2_8_membrane_nglyc_lumenal_side_and_nilsson_12aa_clearance() {
    // 1. Nilsson & von Heijne (1993) + Popov et al. (1997) asymmetric TM clearance boundary:
    //    >= 14 aa upstream (N-terminal flank of TM) and >= 12 aa downstream (C-terminal flank of TM).
    let tm_spans = [TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(100, 120),
        peak_score: 2.4,
        heptad_stutters: None,
        oligomer_state: None,
        provenance: None,
    }];
    assert!(is_within_tm_clearance_1based(87, &tm_spans)); // 13 aa before TM start -> blocked (< 14)
    assert!(!is_within_tm_clearance_1based(86, &tm_spans)); // 14 aa before TM start -> allowed
    assert!(is_within_tm_clearance_1based(131, &tm_spans)); // 11 aa after TM end -> blocked (< 12)
    assert!(!is_within_tm_clearance_1based(132, &tm_spans)); // 12 aa after TM end -> allowed

    // 2. Membrane N-glyc active on lumenal sequon >= 12 aa from TM, suppressed on cytosolic & < 12 aa
    let mut seq = vec![Residue::A; 200];
    seq[39] = Residue::N;
    seq[40] = Residue::A;
    seq[41] = Residue::T;
    seq[91] = Residue::N;
    seq[92] = Residue::A;
    seq[93] = Residue::S;
    seq[159] = Residue::N;
    seq[160] = Residue::A;
    seq[161] = Residue::T;
    let ctx_mem = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&seq),
        intent: ConstructCompartmentIntent::Membrane,
        has_signal_peptide: true,
        sp_cleavage_pos: Some(cpos(20)),
        tm_helices: 1,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &tm_spans,
        atoms0: None,
        gap_runs: &[],
        projection: None,
        states_3di: None,
        refuted_3d_metal_spans: &[],
        verified_3d_hx3h_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
    };
    let part = partition_chain_motifs(&[], &ctx_mem);
    let spans: Vec<ConstructSpan1> = part.nglyc_sites.iter().map(|s| s.span).collect();
    assert_eq!(
        spans,
        vec![cspan(40, 43)],
        "Only lumenal >=12-aa-cleared sequon 40..=43 must survive Membrane filtering: {:?}",
        part.nglyc_sites
    );
}

#[test]
fn d2_9_and_d2_10_type1_crop_orientation_and_omp_beta_barrel_wording() {
    // 1. Type-I (SP + 1 TM) intent-oriented crop: Secreted -> ectodomain; Cytosolic -> intracellular
    let mut type1 = Vec::new();
    type1.extend(
        b"MKLLVLLLLLLVLLLLLLGAAA"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b)),
    );
    type1.extend((0..100).map(|i| {
        [
            Residue::I,
            Residue::L,
            Residue::V,
            Residue::F,
            Residue::Y,
            Residue::A,
            Residue::E,
            Residue::K,
            Residue::G,
            Residue::S,
        ][i % 10]
    }));
    type1.extend(
        b"LILVFLIVLAILVFLIVLAILVF"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b)),
    );
    type1.extend((0..60).map(|i| {
        [
            Residue::I,
            Residue::L,
            Residue::V,
            Residue::F,
            Residue::Y,
            Residue::A,
            Residue::D,
            Residue::K,
            Residue::G,
            Residue::T,
        ][i % 10]
    }));
    let poly_t1 = PolypeptideSlice::full_length(&type1);
    let sp_ov = SignalPeptideOverride::curated_flag(true);
    let crop_sec = compute_soluble_core_crop_with_anchors_sp_and_intent(
        poly_t1,
        &[],
        sp_ov,
        ConstructCompartmentIntent::Secreted,
    );
    let crop_cyto = compute_soluble_core_crop_with_anchors_sp_and_intent(
        poly_t1,
        &[],
        sp_ov,
        ConstructCompartmentIntent::Cytosolic,
    );
    let sp_sec = crop_sec.recommended_span.expect("secreted span");
    let sp_cyto = crop_cyto.recommended_span.expect("cytosolic span");
    assert!(
        sp_sec.end_1based() < 125,
        "Secreted Type-I crop must select pre-TM1 ectodomain: {sp_sec:?}"
    );
    assert!(
        sp_cyto.start_1based() > 140,
        "Cytosolic Type-I crop must select post-TM1 intracellular core: {sp_cyto:?}"
    );

    // 4. Outer-membrane beta-barrel backup ortholog wording (INV-D2-OUTER-MEMBRANE-BETA-BARREL-10)
    let mut chain = make_minimal_chain_dto(&type1);
    chain.tm_helices = 0;
    chain.compartment_hints = vec!["outer_membrane".to_owned()];
    chain.backup_orthologs = vec![OrthologBackupDto {
        seq_id: 1,
        accession: "OMPA_TEST".to_owned(),
        taxon_label: "Escherichia coli".to_owned(),
        seq_len: 200,
        pct_id_to_centroid: 92,
        pct_id_to_query: Some(90),
        tm_helices: 0,
        gravy: -0.2,
        cys_count: 2,
        aliphatic_index: 78.0,
        sequence: Some("A".repeat(200)),
    }];
    let diags = build_test_chain_diagnostics(
        &chain,
        ConstructCompartmentIntent::Membrane,
        false,
        &[],
        &[],
    );
    let ortho_diag = diags
        .iter()
        .find(|d| d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE")
        .expect("SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE must emit");
    assert!(
        ortho_diag.message.contains("beta-barrel") || ortho_diag.message.contains("β-barrel"),
        "Outer-membrane beta-barrel backup ortholog must use OMP wording instead of alpha-helical TM wording: {}",
        ortho_diag.message
    );
}

#[test]
fn d2_r1_soft_thiolate_cage_rejects_cdp_and_accepts_copper_and_fe2() {
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let make_chain = |label: &str, cofactor_class: CofactorClass| {
        let mut chain = make_minimal_chain_dto(&seq);
        chain.cofactors = vec![CofactorAnnotationDto {
            label: label.to_owned(),
            cofactor_class,
            provenance: CofactorProvenance::PdbHolo,
            verified_3d: true,

            chain_ids: Vec::new(),
            binding_span: None,
            bayesian_posterior: None,
        }];
        chain.surface_audit = Some(ChainSurfaceAuditDto {
            max_sap_8a: 0.3,
            folded_surface_residues_count: 40,
            disulfide_pairs: vec![DisulfideCysPairDto {
                res_i_1based: cpos(10),
                res_j_1based: cpos(30),
                cb_distance_a: 3.9,
                ca_distance_a: 5.4,
            }],
            disulfide_pairs_total_count: 1,
            exposed_free_cysteines: Vec::new(),
            exposed_free_cysteines_total_count: 0,
            buried_free_cysteines_count: 0,
            metal_coordinated_cysteines_count: 2,
            metal_coordinated_residues: vec![cpos(40), cpos(43)],
            protected_interface_residues_count: 0,
            ..ChainSurfaceAuditDto::default()
        });
        chain
    };
    // 1. Non-metal nucleotide/organic ligands ("CDP", "CUR") MUST NOT suppress DISULFIDE_IN_CYTOSOLIC
    for (label, class) in [
        ("CDP", CofactorClass::SmallMoleculeLigandOrInhibitor),
        ("CUR", CofactorClass::FoldingEssentialLigand),
    ] {
        let chain = make_chain(label, class);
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
                .any(|d| d.code.as_str() == "DISULFIDE_IN_CYTOSOLIC"),
            "Non-metal cofactor {label} must NOT suppress DISULFIDE_IN_CYTOSOLIC: {diags:?}"
        );
    }
    // 2. Soft metal/mononuclear Fe prosthetic cofactors ("copper", "FE2", "ZN") DO exempt SHuffle
    for label in ["Copper (Cu2+)", "FE2", "ZN"] {
        let chain = make_chain(label, CofactorClass::ProstheticMetalOrRedox);
        let diags = build_test_chain_diagnostics(
            &chain,
            ConstructCompartmentIntent::Cytosolic,
            false,
            &[],
            &[],
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.code.as_str() == "DISULFIDE_IN_CYTOSOLIC"),
            "Soft thiolate/Fe cofactor {label} with >=2 metal Cys must exempt DISULFIDE_IN_CYTOSOLIC: {diags:?}"
        );
    }
}

#[test]
fn d2_r1_holo_propagate_cross_pdb_metal_replication_strict_per_code_and_non_empty_pdb4() {
    // 40-aa chain with compact cluster of Cys/His/Asp/Glu donors at indices 10, 12, 14, 16
    let mut seq = vec![Residue::A; 40];
    seq[10] = Residue::C;
    seq[12] = Residue::H;
    seq[14] = Residue::D;
    seq[16] = Residue::E;
    let make_ctx = |acc: Option<&str>, codes: &[CofactorCode]| {
        let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
            .map(|i| {
                // Place donor indices 10, 12, 14, 16 in a tight 3.5 A sphere around (0, 0, 0)
                let ca = match i {
                    10 => [1.5, 0.0, 0.0],
                    12 => [-1.5, 0.0, 0.0],
                    14 => [0.0, 1.5, 0.0],
                    16 => [0.0, -1.5, 0.0],
                    _ => {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "i < 40 fits exactly in f32"
                        )]
                        let x = 20.0 + (i as f32) * 3.8;
                        [x, 0.0, 0.0]
                    }
                };
                BackboneResidueAtoms {
                    n: [ca[0] - 0.5, ca[1], ca[2]],
                    ca,
                    c: [ca[0] + 0.5, ca[1], ca[2]],
                    o: [ca[0] + 0.5, ca[1] + 1.0, ca[2]],
                    cb: [ca[0], ca[1] + 0.8, ca[2]],
                }
            })
            .collect();
        let mut ctx = build_synthetic_precomputed_3d(&seq, atoms, None);
        ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
        ctx.resolved_3d.primary_accession = acc.map(str::to_owned);
        ctx.resolved_3d.bound_cofactors = codes.to_vec();
        ctx.resolved_3d.cofactor_contact_positions = vec![10, 12, 14, 16];
        ctx
    };

    let ca = CofactorCode::from_ascii_const(b"CA");
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let mut seen = Vec::new();

    // 1. Missing primary_accession must NOT poison seen_metal_pdb4s
    let ctx_none = make_ctx(None, &[zn]);
    assert!(accept_propagated_holo_candidate(&ctx_none, &seq, true, &mut seen).is_none());
    assert!(seen.is_empty(), "None PDB4 must never record a sentinel");

    // 2. First valid PDB4 (1AAA with CA) records CA only -> not yet replicated
    let ctx_1aaa_ca = make_ctx(Some("1AAA_A"), &[ca]);
    assert!(accept_propagated_holo_candidate(&ctx_1aaa_ca, &seq, true, &mut seen).is_none());

    // 3. Different metal (2BBB with ZN) MUST NOT replicate against 1AAA's CA
    let ctx_2bbb_zn = make_ctx(Some("2BBB_A"), &[zn]);
    assert!(
        accept_propagated_holo_candidate(&ctx_2bbb_zn, &seq, true, &mut seen).is_none(),
        "CA in 1AAA and ZN in 2BBB must NOT falsely replicate"
    );

    // 4. Same PDB4 chain B (2BBB_B with ZN) MUST NOT self-replicate
    let ctx_2bbb_b_zn = make_ctx(Some("2BBB_B"), &[zn]);
    assert!(
        accept_propagated_holo_candidate(&ctx_2bbb_b_zn, &seq, true, &mut seen).is_none(),
        "Two chains of the same PDB 2BBB must NOT satisfy cross-PDB replication"
    );

    // 5. Distinct PDB4 (3CCC_A with ZN + MG) replicates strictly ZN (not un-replicated MG)
    let mg = CofactorCode::from_ascii_const(b"MG");
    let ctx_3ccc = make_ctx(Some("3CCC_A"), &[zn, mg]);
    let accepted = accept_propagated_holo_candidate(&ctx_3ccc, &seq, true, &mut seen)
        .expect("ZN replicated across 2BBB and 3CCC must be accepted");
    assert_eq!(
        accepted.verified_cofactors,
        vec![zn],
        "Only cross-PDB replicated metal code ZN must be retained"
    );
}

#[test]
fn d2_r1_classify_3d_fold_authority_detects_unannotated_extended_helix() {
    // 90-aa extended straight helix (zero long-range |i-j| >= 12 contacts, Unannotated quality like NMR 1XQ8)
    let seq = vec![Residue::A; 90];
    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i < 90 fits exactly in f32")]
            let x = (i as f32) * 3.8;
            BackboneResidueAtoms {
                n: [x - 0.5, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 0.5, 0.0, 0.0],
                o: [x + 0.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let ctx = build_synthetic_precomputed_3d(&seq, atoms, None);
    assert_eq!(
        classify_3d_fold_authority(&ctx),
        GlobularFoldAuthority::NonGlobularExtended,
        "Unannotated extended NMR-like helix must classify NonGlobularExtended for Web Cluster Workbench SERp parity"
    );
}

#[test]
fn d2_r2_propagated_mixed_cofactor_preserves_subcore_isolation() {
    // Mixed-cofactor template (ZN + NAD) sharing one 10.5 A contact cluster:
    // - Tight Zn Cys4 subcore at indices 5, 7, 9, 11 (within 4.0 A of each other)
    // - Intermediate NAD-pocket Gly bridge at index 15 (~7.0 A from Zn subcore)
    // - Distant NAD-pocket Cys at index 20 (~13.0 A from Zn subcore, ~6.0 A from bridge 15)
    // All 6 contacts link into ONE 10.5 A single-linkage cluster, so INV-3D-HOLO-COFACTOR-METAL-MASK-5
    // must isolate the Zn subcore (indices 5,7,9,11) and exclude the distant NAD-pocket Cys (index 20)!
    let mut seq_mix = vec![Residue::A; 45];
    for &i in &[5usize, 7, 9, 11, 20] {
        seq_mix[i] = Residue::C;
    }
    seq_mix[15] = Residue::G;
    let atoms_mix: Vec<BackboneResidueAtoms> = (0..seq_mix.len())
        .map(|i| {
            let ca = match i {
                5 => [1.5, 0.0, 0.0],
                7 => [-1.5, 0.0, 0.0],
                9 => [0.0, 1.5, 0.0],
                11 => [0.0, -1.5, 0.0],
                15 => [7.5, 0.0, 0.0],
                20 => [13.5, 0.0, 0.0],
                _ => {
                    #[expect(clippy::cast_precision_loss, reason = "i < 45 fits exactly in f32")]
                    let x = 50.0 + (i as f32) * 3.8;
                    [x, 0.0, 0.0]
                }
            };
            BackboneResidueAtoms {
                n: [ca[0] - 0.5, ca[1], ca[2]],
                ca,
                c: [ca[0] + 0.5, ca[1], ca[2]],
                o: [ca[0] + 0.5, ca[1] + 1.0, ca[2]],
                cb: [ca[0], ca[1] + 0.6, ca[2]],
            }
        })
        .collect();
    let mut mix_ctx = build_synthetic_precomputed_3d(&seq_mix, atoms_mix, None);
    mix_ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    mix_ctx.resolved_3d.primary_accession = Some("1MIX_A".to_owned());
    mix_ctx.resolved_3d.bound_cofactors = vec![
        CofactorCode::from_ascii_const(b"ZN"),
        CofactorCode::from_ascii_const(b"NAD"),
    ];
    mix_ctx.resolved_3d.cofactor_contact_positions = vec![5, 7, 9, 11, 15, 20];
    let mix_res = validate_holo_chain_cofactors(&mix_ctx, &seq_mix, true);
    assert!(
        mix_res
            .verified_cofactors
            .contains(&CofactorCode::from_ascii_const(b"ZN")),
        "Mixed ZN+NAD template must retain ZN: {:?}",
        mix_res.verified_cofactors
    );
    assert!(
        [5usize, 7, 9, 11]
            .iter()
            .all(|idx| mix_res.propagated_metal_cys_construct_indices.contains(idx)),
        "Tight Zn subcore cysteines [5,7,9,11] must be flagged metal-coordinated: {:?}",
        mix_res.propagated_metal_cys_construct_indices
    );
    assert!(
        !mix_res
            .propagated_metal_cys_construct_indices
            .contains(&20usize),
        "Distant NAD-pocket Cys20 (> 6.80 A from Zn subcore) must be excluded by mixed-cofactor subcore isolation: {:?}",
        mix_res.propagated_metal_cys_construct_indices
    );
}

#[test]
fn d2_r2_replicated_metal_subset_recomputes_pocket_mask_and_metal_cys() {
    // Cross-PDB metal subset replication ([CA] in 1AAA + [CA, ZN] disjoint clusters in 2BBB):
    // Recomputing against replicated [CA] must keep CA pocket mask true, drop ZN pocket mask
    // to false, and emit zero propagated_metal_cys_construct_indices!
    let mut seq_sub = vec![Residue::A; 45];
    seq_sub[10] = Residue::D;
    seq_sub[12] = Residue::E;
    seq_sub[14] = Residue::D;
    seq_sub[25] = Residue::C;
    seq_sub[27] = Residue::C;
    seq_sub[29] = Residue::H;
    seq_sub[31] = Residue::H;
    let make_disjoint_ctx = |acc: &str, codes: &[CofactorCode], contacts: &[u16]| {
        let atoms: Vec<BackboneResidueAtoms> = (0..seq_sub.len())
            .map(|i| {
                let ca = match i {
                    10 => [1.5, 0.0, 0.0],
                    12 => [-1.5, 0.0, 0.0],
                    14 => [0.0, 1.5, 0.0],
                    // Folded surrounding pocket shell around CA site (|i - j| > 1, within 10 A)
                    // so INV-CMM-1 pocket burial (mean Cα neighbors >= 5.0) is satisfied.
                    0 => [4.0, 3.0, 0.0],
                    1 => [-4.0, 3.0, 0.0],
                    2 => [4.0, -3.0, 0.0],
                    3 => [-4.0, -3.0, 0.0],
                    4 => [0.0, 0.0, 4.5],
                    5 => [0.0, 0.0, -4.5],
                    25 => [41.5, 0.0, 0.0],
                    27 => [38.5, 0.0, 0.0],
                    29 => [40.0, 1.5, 0.0],
                    31 => [40.0, -1.5, 0.0],
                    _ => {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "i < 45 fits exactly in f32"
                        )]
                        let x = 100.0 + (i as f32) * 3.8;
                        [x, 0.0, 0.0]
                    }
                };
                BackboneResidueAtoms {
                    n: [ca[0] - 0.5, ca[1], ca[2]],
                    ca,
                    c: [ca[0] + 0.5, ca[1], ca[2]],
                    o: [ca[0] + 0.5, ca[1] + 1.0, ca[2]],
                    cb: [ca[0], ca[1] + 0.6, ca[2]],
                }
            })
            .collect();
        let mut ctx = build_synthetic_precomputed_3d(&seq_sub, atoms, None);
        ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
        ctx.resolved_3d.primary_accession = Some(acc.to_owned());
        ctx.resolved_3d.bound_cofactors = codes.to_vec();
        ctx.resolved_3d.cofactor_contact_positions = contacts.to_vec();
        ctx
    };
    let ca = CofactorCode::from_ascii_const(b"CA");
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let mut seen = Vec::new();
    let ctx1 = make_disjoint_ctx("1AAA_A", &[ca], &[10, 12, 14]);
    assert!(accept_propagated_holo_candidate(&ctx1, &seq_sub, true, &mut seen).is_none());
    let ctx2 = make_disjoint_ctx("2BBB_A", &[ca, zn], &[10, 12, 14, 25, 27, 29, 31]);
    let accepted = accept_propagated_holo_candidate(&ctx2, &seq_sub, true, &mut seen)
        .expect("CA replicated across 1AAA and 2BBB must be accepted");
    assert_eq!(accepted.verified_cofactors, vec![ca]);
    assert!(
        accepted.propagated_metal_cys_construct_indices.is_empty(),
        "Rejected unreplicated ZN cysteines must NOT leak into propagated_metal_cys_construct_indices: {:?}",
        accepted.propagated_metal_cys_construct_indices
    );
    assert!(
        [10usize, 12, 14]
            .iter()
            .all(|&idx| accepted.cofactor_pocket_mask[idx]),
        "Replicated CA pocket residues must remain true in cofactor_pocket_mask"
    );
    assert!(
        [25usize, 27, 29, 31]
            .iter()
            .all(|&idx| !accepted.cofactor_pocket_mask[idx]),
        "Rejected unreplicated ZN pocket residues must be false in cofactor_pocket_mask"
    );
}

#[test]
fn d2_r3_replicated_nucleotide_supported_mg_survives_metal_subset_recompute() {
    // Kinase/ATPase sibling PDBs: 1AAA carries [ATP, MG] (1 Asp donor + 2 non-acidic ATP pocket
    // residues); 2BBB carries [ATP, MG, ZN] with a disjoint unreplicated single-crystal ZN soak.
    // Recomputing against replicated [MG] must preserve non-emitted ATP cation support in Pass 1
    // so MG stays validated, ATP+MG pocket remains true, and rejected ZN pocket/Cys are cleared!
    let mut seq = vec![Residue::A; 45];
    seq[10] = Residue::D;
    seq[12] = Residue::G;
    seq[14] = Residue::K;
    seq[25] = Residue::C;
    seq[27] = Residue::C;
    seq[29] = Residue::H;
    seq[31] = Residue::H;
    let make_ctx = |acc: &str, codes: &[CofactorCode], contacts: &[u16]| {
        let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
            .map(|i| {
                let ca = match i {
                    10 => [1.5, 0.0, 0.0],
                    12 => [-1.5, 0.0, 0.0],
                    14 => [0.0, 1.5, 0.0],
                    // Folded surrounding pocket shell around CA site (|i - j| > 1, within 10 A)
                    // so INV-CMM-1 pocket burial (mean Cα neighbors >= 5.0) is satisfied.
                    0 => [4.0, 3.0, 0.0],
                    1 => [-4.0, 3.0, 0.0],
                    2 => [4.0, -3.0, 0.0],
                    3 => [-4.0, -3.0, 0.0],
                    4 => [0.0, 0.0, 4.5],
                    5 => [0.0, 0.0, -4.5],
                    25 => [41.5, 0.0, 0.0],
                    27 => [38.5, 0.0, 0.0],
                    29 => [40.0, 1.5, 0.0],
                    31 => [40.0, -1.5, 0.0],
                    _ => {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "i < 45 fits exactly in f32"
                        )]
                        let x = 100.0 + (i as f32) * 3.8;
                        [x, 0.0, 0.0]
                    }
                };
                BackboneResidueAtoms {
                    n: [ca[0] - 0.5, ca[1], ca[2]],
                    ca,
                    c: [ca[0] + 0.5, ca[1], ca[2]],
                    o: [ca[0] + 0.5, ca[1] + 1.0, ca[2]],
                    cb: [ca[0], ca[1] + 0.6, ca[2]],
                }
            })
            .collect();
        let mut ctx = build_synthetic_precomputed_3d(&seq, atoms, None);
        ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
        ctx.resolved_3d.primary_accession = Some(acc.to_owned());
        ctx.resolved_3d.bound_cofactors = codes.to_vec();
        ctx.resolved_3d.cofactor_contact_positions = contacts.to_vec();
        ctx
    };
    let atp = CofactorCode::from_ascii_const(b"ATP");
    let mg = CofactorCode::from_ascii_const(b"MG");
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let mut seen = Vec::new();
    let ctx1 = make_ctx("1AAA_A", &[atp, mg], &[10, 12, 14]);
    assert!(accept_propagated_holo_candidate(&ctx1, &seq, true, &mut seen).is_none());
    let ctx2 = make_ctx("2BBB_A", &[atp, mg, zn], &[10, 12, 14, 25, 27, 29, 31]);
    let accepted = accept_propagated_holo_candidate(&ctx2, &seq, true, &mut seen)
        .expect("ATP-supported MG replicated across 1AAA and 2BBB must survive subset recompute");
    assert_eq!(accepted.verified_cofactors, vec![mg]);
    assert!(accepted.propagated_metal_cys_construct_indices.is_empty());
    assert!(
        [10usize, 12, 14]
            .iter()
            .all(|&idx| accepted.cofactor_pocket_mask[idx]),
        "ATP+MG pocket residues must remain true in cofactor_pocket_mask"
    );
    assert!(
        [25usize, 27, 29, 31]
            .iter()
            .all(|&idx| !accepted.cofactor_pocket_mask[idx]),
        "Rejected unreplicated ZN pocket residues must be false in cofactor_pocket_mask"
    );
}
