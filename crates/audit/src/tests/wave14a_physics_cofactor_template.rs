//! Wave 14A Physics, Cofactor Hygiene, Experimental-Only Tier-1 Disulfide Boundary & Template
//! Ranking SSOT Unit & Property Tests (`INV-W14A-GLYCAN-SSOT-1`..`INV-W14A-DISULFIDE-RES-RANK-5`).

use crate::chain_eval::excised_active_site::{ExcisedActiveSiteEntry, ExcisedActiveSiteKind};
use crate::chain_eval::holo_propagate::{SiblingApoCorroboration, VerifiedHoloCofactor};
use crate::chain_eval::motifs::{ContextualMotifContext, partition_chain_motifs};
use crate::chain_eval::outcomes::{DisulfideStateResolveInput, ResolvedDisulfideState};
use crate::chain_eval::spine::templates::{compute_template_rank_key, exact_target_cov_pct};
use crate::chain_eval::{
    IgBiologyClass, SpCleavedCysAdjustment, strip_excised_cofactors_for_chain,
};
use crate::cys_partition::{
    Cysteine3dPartition, Cysteine3dPartitionInput, DisulfidePhysicsAuthority,
    ExperimentalMatureDisulfideCounts, OwnedDisulfidePhysicsAuthority, RedoxCxxcScope,
};
use crate::diagnostics::multimer::{
    ChainCofactorAuditState, ChainCofactorEvidenceInput, emit_complex_cofactor_diagnostics,
};
use crate::diagnostics::{
    AuditObservationCode, AuditSkippedCode, DiagnosticSink,
    surface_and_evolution::apply_sp_cys_adjustment_to_odd_obs,
};
use crate::dto::{
    AuditObservationDto, CofactorAnnotationDto, CofactorProvenance, FeSLigationSupport,
};
use crate::partition_check_emissions;
use crate::projection::AtomConstructProjection;
use crate::structural_model::{
    ChainStructuralModel, Domain3dModality, ExpAtomicTier, ExpPdbCoverageAuthority,
    PocketOccupancyAuthority, TemplateHoloOverlapOutcome,
};
use crate::tests::fixtures::{cspan, default_surface_audit};
use proptest::prelude::*;
use pvault_3d::{DisulfideCysPairDto, MAX_REPORTED_CYS_AUDIT_ENTRIES};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, DecisionCostProfile, EffectiveExpressionHost,
    MembraneNTermTopology, NTermSpVsTm1Posterior, PVTOPO01_DISPLAY_LABEL, PVTOPO01_EVIDENCE_SOURCE,
    project_sp_cys_retained_diagnostic_evidence,
};
use pvault_core::types::{
    CanonicalSpan0, CofactorClass, CofactorCode, Construct, ConstructPos1, FrameMask, P3dChainId,
    PolypeptideSlice, Residue, SequenceTermini, StructureSource, lookup_pfam_obligate_cofactor,
};
use pvault_query::service::discovery::{P3dChainSliceFrame, PrecomputedCluster3d};
use pvault_storage::p3d::{EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D};

fn pos1(v: u16) -> ConstructPos1 {
    ConstructPos1::new(v).expect("valid 1-based pos")
}

#[test]
fn wave14a_pvtopo01_v3_evidence_source_ssot_across_core_and_audit() {
    assert_eq!(PVTOPO01_EVIDENCE_SOURCE, "pvtopo01_v3");
    assert_eq!(PVTOPO01_DISPLAY_LABEL, "PVTOPO01 v3");

    let post = NTermSpVsTm1Posterior::from_pvtopo01_v3(
        0.95,
        0.02,
        Some(20),
        DecisionCostProfile::default(),
    );
    assert!(post.is_pvtopo01_v3());
    let wire_ev = project_sp_cys_retained_diagnostic_evidence(&post, 0.30, 18);
    assert!(
        !wire_ev.evidence_terms.is_empty(),
        "PVTOPO01 v3 evidence must emit structured evidence_terms"
    );
    assert_eq!(wire_ev.evidence_terms[0].source, PVTOPO01_EVIDENCE_SOURCE);
    assert!(
        wire_ev.evidence_terms[0]
            .detail
            .contains(PVTOPO01_DISPLAY_LABEL),
        "evidence detail must cite PVTOPO01 v3: {}",
        wire_ev.evidence_terms[0].detail
    );

    // Verify `apply_sp_cys_adjustment_to_odd_obs` recognizes `PVTOPO01_EVIDENCE_SOURCE` cleanly.
    let obs = AuditObservationDto::for_chain(
        1,
        Vec::new(),
        AuditObservationCode::OddCysteineCountSecreted,
        "Odd cysteine count (3)".to_owned(),
    );
    let adjusted = apply_sp_cys_adjustment_to_odd_obs(
        obs,
        &SpCleavedCysAdjustment::SoftenedAmbiguousSpBand {
            evidence: Some(wire_ev),
        },
    )
    .expect("softened ambiguous SP band emits observation");
    assert!(
        adjusted
            .evidence_terms
            .iter()
            .all(|t| t.source != "pvtopo01_v2" && !t.detail.contains("PVTOPO01 v2")),
        "SP-cleaved Cys observation must carry zero legacy pvtopo01_v2 / PVTOPO01 v2 strings"
    );
    assert!(
        adjusted.message.contains(PVTOPO01_DISPLAY_LABEL),
        "SP-cleaved Cys adjustment message must cite PVTOPO01 v3: {}",
        adjusted.message
    );
}

#[test]
fn wave14a_pfam_eb_refuted_by_high_res_ion_resolving_pdb_and_preserves_inv3_and_apo() {
    assert_eq!(core::mem::size_of::<ExpPdbCoverageAuthority>(), 1);
    assert_eq!(core::mem::size_of::<Option<ExpPdbCoverageAuthority>>(), 1);

    // 1. 4-variant ExpPdbCoverageAuthority classification:
    let high_res_holo_modality = Domain3dModality::ExperimentalAtomic {
        tier: ExpAtomicTier::ApoNegativeCapable(PocketOccupancyAuthority::HoloBiologicalOccupied),
        heteromeric: true,
    };
    let high_res_apo_modality = Domain3dModality::ExperimentalAtomic {
        tier: ExpAtomicTier::ApoNegativeCapable(PocketOccupancyAuthority::ApoUnoccupied),
        heteromeric: false,
    };
    let high_res_inhib_modality = Domain3dModality::ExperimentalAtomic {
        tier: ExpAtomicTier::ApoNegativeCapable(PocketOccupancyAuthority::InhibitorOccupied),
        heteromeric: false,
    };
    let low_res_cryo_modality = Domain3dModality::ExperimentalLowRes {
        above_sidechain_cutoff: true,
        heteromeric: false,
    };
    let nmr_modality = Domain3dModality::ExperimentalNmr { heteromeric: false };

    let tfrc_auth = ChainStructuralModel::compute_single_template_exp_pdb_authority(
        high_res_holo_modality,
        SiblingApoCorroboration::None,
        600,
        760,
    );
    assert_eq!(tfrc_auth, ExpPdbCoverageAuthority::LowResOrUnannotated);
    assert!(tfrc_auth.has_full_cov_exp_pdb());
    assert!(!tfrc_auth.has_high_res_apo_authority());

    let apo_auth = ChainStructuralModel::compute_single_template_exp_pdb_authority(
        high_res_apo_modality,
        SiblingApoCorroboration::None,
        200,
        200,
    );
    assert_eq!(apo_auth, ExpPdbCoverageAuthority::HighResApoAuthority);
    assert!(apo_auth.has_full_cov_exp_pdb());
    assert!(apo_auth.has_high_res_apo_authority());

    for (label, modality) in [
        ("inhibitor_uncensored", high_res_inhib_modality),
        ("low_res_cryo", low_res_cryo_modality),
        ("nmr", nmr_modality),
    ] {
        let auth = ChainStructuralModel::compute_single_template_exp_pdb_authority(
            modality,
            SiblingApoCorroboration::None,
            200,
            200,
        );
        assert_eq!(
            auth,
            ExpPdbCoverageAuthority::LowResOrUnannotated,
            "{label} must classify as LowResOrUnannotated"
        );
        assert!(
            !auth.has_high_res_apo_authority(),
            "{label} must NOT assert high-res apo authority under INV-3"
        );
    }
}

fn make_pfam_eb_test_ctx<'a>(
    seq: &'a [Residue],
    exp_pdb_authority: ExpPdbCoverageAuthority,
    exp_pdb_cofactor_census: crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary,
    verified_3d_cofactors: &'a [CofactorCode],
    pdom_cofactors: &'a [&'static pvault_core::types::PfamObligateCofactor],
) -> ContextualMotifContext<'a> {
    ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(seq),
        intent: ConstructCompartmentIntent::Secreted,
        effective_host: EffectiveExpressionHost::Unspecified,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::default(),
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &[],
        atoms0: None,
        gap_runs: &[],
        projection: None,
        refuted_3d_metal_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        exp_pdb_authority,
        exp_pdb_cofactor_census,
        verified_3d_cofactors,
        pdom_sea_spans: &[],
        pdom_znf_spans: &[],
        pdom_cofactors,
        has_cytochrome_c_pdom: false,
        has_kinase_domain_pdom: false,
        ig_class: IgBiologyClass::None,
        domains: &[],
    }
}

#[test]
fn wave14a_pfam_eb_partition_refutes_tfrc_zn_and_preserves_inv3_and_fes() {
    use crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary;
    use pvault_core::types::CanonicalCofactorGroup;

    // Partition test for TFRC (`PF04389` M28 pseudoenzyme) with `CA` holo across replicated
    // `>= 3` high-res non-inhibitor PDBs with 0 `Zinc` observations:
    let seq = vec![Residue::A; 120];
    let pdom_zn = [lookup_pfam_obligate_cofactor("PF04389").expect("PF04389 in table")];
    let ca_holo = [CofactorCode::from_ascii_const(b"CA")];
    let replicated_zero_zn = ExpPdbCofactorCensusSummary {
        high_res_non_inhibitor_pdb_count: 5,
        observed_holo_group_mask: 1u32 << (CanonicalCofactorGroup::Calcium as u8),
    };

    for auth in [
        ExpPdbCoverageAuthority::LowResOrUnannotated,
        ExpPdbCoverageAuthority::HighResApoAuthority,
    ] {
        let out = partition_chain_motifs(
            &[],
            &make_pfam_eb_test_ctx(&seq, auth, replicated_zero_zn, &ca_holo, &pdom_zn),
        );
        assert!(
            !out.cofactors.iter().any(|c| c.label == "Zn2+"),
            "Bare PF04389 Zn2+ must be refuted under {auth:?} with >= 3 PDBs and 0 Zn"
        );
    }

    // Single-crystal apo metalloprotein (N < 3, e.g., YbeY 1XM5) and sibling-corroborated holo
    // enzymes (observed_holo_group_mask has group bit) must NOT be refuted:
    let single_pdb = ExpPdbCofactorCensusSummary {
        high_res_non_inhibitor_pdb_count: 2,
        observed_holo_group_mask: 0,
    };
    let single_out = partition_chain_motifs(
        &[],
        &make_pfam_eb_test_ctx(
            &seq,
            ExpPdbCoverageAuthority::HighResApoAuthority,
            single_pdb,
            &[],
            &pdom_zn,
        ),
    );
    assert!(
        single_out.cofactors.iter().any(|c| c.label == "Zn2+"),
        "N < 3 experimental PDBs must not refute obligate prosthetic Pfam-EB prior"
    );

    let sibling_holo_zn = ExpPdbCofactorCensusSummary {
        high_res_non_inhibitor_pdb_count: 8,
        observed_holo_group_mask: 1u32 << (CanonicalCofactorGroup::Zinc as u8),
    };
    let sib_out = partition_chain_motifs(
        &[],
        &make_pfam_eb_test_ctx(
            &seq,
            ExpPdbCoverageAuthority::HighResApoAuthority,
            sibling_holo_zn,
            &[],
            &pdom_zn,
        ),
    );
    assert!(
        sib_out.cofactors.iter().any(|c| c.label == "Zn2+"),
        "Sibling-observed holo group must protect obligate Pfam-EB prior"
    );

    // Ion-blind (> 3.00 A / NMR / all-inhibitor, 0 high-res non-inhibitor PDBs) and apo-mode
    // (ExpPdbCoverageAuthority::None) MUST preserve obligate Pfam-EB Zn2+ (INV-3 / apo oracle):
    for (auth, census) in [
        (
            ExpPdbCoverageAuthority::LowResOrUnannotated,
            ExpPdbCofactorCensusSummary::default(),
        ),
        (ExpPdbCoverageAuthority::None, replicated_zero_zn),
    ] {
        let out = partition_chain_motifs(
            &[],
            &make_pfam_eb_test_ctx(&seq, auth, census, &ca_holo, &pdom_zn),
        );
        assert!(
            out.cofactors.iter().any(|c| c.label == "Zn2+"),
            "Obligate Pfam-EB Zn2+ must be preserved under ({auth:?}, {census:?}) (INV-3 / apo oracle)"
        );
    }
}

#[test]
fn wave14a_pfam_eb_preserves_covalent_ptms_folding_ligands_and_fes_ligation_gate() {
    use crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary;
    use pvault_core::types::CanonicalCofactorGroup;

    let seq = vec![Residue::A; 120];
    let replicated_zero_zn = ExpPdbCofactorCensusSummary {
        high_res_non_inhibitor_pdb_count: 5,
        observed_holo_group_mask: 1u32 << (CanonicalCofactorGroup::Calcium as u8),
    };

    // Covalent polymer-PTM PLP (LLP in PDB) and millimolar FoldingEssentialLigand (Mg2+) must
    // survive replicated apo PDB authority:
    let pdom_plp = [lookup_pfam_obligate_cofactor("PF00266").expect("PF00266 in table")];
    let plp_out = partition_chain_motifs(
        &[],
        &make_pfam_eb_test_ctx(
            &seq,
            ExpPdbCoverageAuthority::HighResApoAuthority,
            replicated_zero_zn,
            &[],
            &pdom_plp,
        ),
    );
    assert!(
        plp_out
            .cofactors
            .iter()
            .any(|c| c.label == pdom_plp[0].label),
        "Covalent polymer-PTM PLP (LLP in mmCIF) must not be refuted by free-HETATM absence"
    );

    let pdom_mg = [lookup_pfam_obligate_cofactor("PF01715").expect("PF01715 in table")];
    let mg_out = partition_chain_motifs(
        &[],
        &make_pfam_eb_test_ctx(
            &seq,
            ExpPdbCoverageAuthority::HighResApoAuthority,
            replicated_zero_zn,
            &[],
            &pdom_mg,
        ),
    );
    assert!(
        mg_out.cofactors.iter().any(|c| c.label == pdom_mg[0].label),
        "Substrate-dependent millimolar FoldingEssentialLigand (Mg2+) must not be refuted"
    );

    // IronSulfur preserves INV-KI09-FES-LIGATION-GATE-1:
    let pdom_fes = [lookup_pfam_obligate_cofactor("PF00384").expect("PF00384 in table")];
    let tora_out = partition_chain_motifs(
        &[],
        &make_pfam_eb_test_ctx(
            &seq,
            ExpPdbCoverageAuthority::LowResOrUnannotated,
            ExpPdbCofactorCensusSummary::default(),
            &[],
            &pdom_fes,
        ),
    );
    assert!(
        !tora_out
            .cofactors
            .iter()
            .any(|c| c.label == pdom_fes[0].label),
        "Ligation-free TorA Fe-S prior must be refuted on full-coverage exp PDB"
    );

    let pat = b"ADEFGHIKLMNPQRSTVWY";
    let mut narg_seq: Vec<Residue> = (0..120)
        .map(|i| Residue::from_ascii(pat[i % pat.len()]).expect("aa"))
        .collect();
    narg_seq[20] = Residue::C;
    narg_seq[23] = Residue::C;
    narg_seq[26] = Residue::C;
    narg_seq[30] = Residue::C;
    narg_seq[31] = Residue::P;
    let narg_out = partition_chain_motifs(
        &[],
        &make_pfam_eb_test_ctx(
            &narg_seq,
            ExpPdbCoverageAuthority::HighResApoAuthority,
            replicated_zero_zn,
            &[],
            &pdom_fes,
        ),
    );
    assert!(
        narg_out
            .cofactors
            .iter()
            .any(|c| c.label == pdom_fes[0].label
                && c.fe_s_ligation_support == FeSLigationSupport::VerifiedOrMotifSupported),
        "Canonical Fe-S Cys ligation motif (aerobically stripped NarG/FdnG) must survive HighResApoAuthority"
    );
}

#[test]
fn wave14a_excised_metal_strips_cofactor_hints_per_chain_and_clears_pocket_mask() {
    let zn = CofactorCode::from_ascii_const(b"ZN");

    // 1. CA2-like chain with excised ZN (HoloMetalSite) AND surviving ZN annotation:
    let mut cofactors = vec![CofactorAnnotationDto {
        label: "ZN".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        chain_ids: vec![1],
        binding_span: Some(cspan(94, 96)),
        pdb_holo_occupancy: None,
        fe_s_ligation_support: FeSLigationSupport::VerifiedOrMotifSupported,
    }];
    let mut model = ChainStructuralModel {
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 115]),
        verified_3d_cofactors: vec![zn],
        verified_3d_cofactor_spans: vec![VerifiedHoloCofactor {
            code: zn,
            binding_span: Some(cspan(94, 96)),
            pdb_holo_occupancy: None,
        }],
        excised_active_sites: vec![ExcisedActiveSiteEntry {
            kind: ExcisedActiveSiteKind::HoloMetalSite,
            template_accession: "4QK3_A".to_owned(),
            site_label: "ZN".to_owned(),
            retained_donors: 2,
            total_donors: 3,
            spans: vec![cspan(94, 96)],
        }],
        ..ChainStructuralModel::default()
    };

    let cleared = strip_excised_cofactors_for_chain(&mut cofactors, &mut model);
    assert!(
        cleared,
        "Stripping the sole verified_3d cofactor must return cleared_cofactor_pocket_mask=true"
    );
    assert!(cofactors.is_empty());
    assert!(model.verified_3d_cofactors.is_empty());
    assert!(model.verified_3d_cofactor_spans.is_empty());
    assert!(
        model
            .cofactor_pocket_mask
            .as_bool_slice()
            .iter()
            .all(|&b| !b),
        "cofactor_pocket_mask must be zeroed when all verified_3d cofactors are stripped"
    );

    // Downstream ChainCofactorAuditState resolves cleanly to ExcisedActiveSiteConflict
    // (zero COFACTOR_SUPPLEMENTATION_HINT, zero COFACTOR_BUFFER_STABILITY_HINT, zero COFACTOR_CHECK_SKIPPED).
    let state = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
        has_annotations: !cofactors.is_empty(),
        has_excised_active_sites: !model.excised_active_sites.is_empty(),
        holo_overlap: TemplateHoloOverlapOutcome::None,
        exp_pdb_authority: ExpPdbCoverageAuthority::LowResOrUnannotated,
    });
    assert_eq!(state, ChainCofactorAuditState::ExcisedActiveSiteConflict);
    let mut sink = DiagnosticSink::default();
    emit_complex_cofactor_diagnostics(&cofactors, &[(1, state)], &mut sink);
    let (_conflicts, observations, skipped) = partition_check_emissions(sink.into_emissions());
    assert!(
        !observations.iter().any(|o| matches!(
            o.code,
            AuditObservationCode::CofactorSupplementationHint
                | AuditObservationCode::CofactorBufferStabilityHint
        )),
        "Excised ZN must never emit COFACTOR_SUPPLEMENTATION_HINT or COFACTOR_BUFFER_STABILITY_HINT"
    );
    assert!(
        !skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::CofactorCheckSkipped),
        "ExcisedActiveSiteConflict must suppress false COFACTOR_CHECK_SKIPPED"
    );
}

#[test]
fn wave14a_excised_metal_preserves_unrelated_intact_cofactor_and_ignores_catalytic_motif() {
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let hem = CofactorCode::from_ascii_const(b"HEM");

    // Non-interference: CatalyticMotif excision (e.g. serine triad) does NOT strip ZN,
    // and excising ZN on a dual-cofactor chain preserves intact HEM!
    let mut dual_cofactors = vec![
        CofactorAnnotationDto::new(
            "Zn2+",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::PdbHolo,
            true,
        ),
        CofactorAnnotationDto::new(
            "HEM",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::PdbHolo,
            true,
        ),
    ];
    let mut dual_model = ChainStructuralModel {
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 60]),
        verified_3d_cofactors: vec![zn, hem],
        verified_3d_cofactor_spans: vec![
            VerifiedHoloCofactor {
                code: zn,
                binding_span: Some(cspan(10, 15)),
                pdb_holo_occupancy: None,
            },
            VerifiedHoloCofactor {
                code: hem,
                binding_span: Some(cspan(30, 45)),
                pdb_holo_occupancy: None,
            },
        ],
        excised_active_sites: vec![
            ExcisedActiveSiteEntry {
                kind: ExcisedActiveSiteKind::CatalyticMotif,
                template_accession: "1ABC_A".to_owned(),
                site_label: "TRYPSIN_SER (PS00135)".to_owned(),
                retained_donors: 0,
                total_donors: 1,
                spans: vec![],
            },
            ExcisedActiveSiteEntry {
                kind: ExcisedActiveSiteKind::HoloMetalSite,
                template_accession: "1ABC_A".to_owned(),
                site_label: "ZN".to_owned(),
                retained_donors: 1,
                total_donors: 3,
                spans: vec![cspan(10, 15)],
            },
        ],
        ..ChainStructuralModel::default()
    };
    let cleared_dual = strip_excised_cofactors_for_chain(&mut dual_cofactors, &mut dual_model);
    assert!(
        !cleared_dual,
        "Surviving intact HEM verified_3d cofactor must keep cofactor_pocket_mask active"
    );
    assert_eq!(dual_cofactors.len(), 1);
    assert_eq!(dual_cofactors[0].label, "HEM");
    assert_eq!(dual_model.verified_3d_cofactors, vec![hem]);
}

#[test]
fn wave14a_afdb_disulfides_are_info_only_and_overflow_composite_never_double_subtracts() {
    // 1. CD40L-like mixed composite (aa 1..=115 AFDB predicted with Cys72-Cys84; aa 116..=261
    //    experimental PDB 1ALY_A with Cys178-Cys218).
    let mut seq = vec![Residue::A; 261];
    seq[71] = Residue::C; // pos 72 (AFDB)
    seq[83] = Residue::C; // pos 84 (AFDB)
    seq[177] = Residue::C; // pos 178 (PDB 1ALY_A)
    seq[217] = Residue::C; // pos 218 (PDB 1ALY_A)
    let modeled = vec![true; 261];
    let falses = vec![false; 261];
    let mut exp_mask = vec![false; 261];
    exp_mask[115..261].fill(true);

    let pairs = [
        DisulfideCysPairDto {
            res_i_1based: pos1(72),
            res_j_1based: pos1(84),
            ca_distance_a: 5.5,
            cb_distance_a: 3.9,
        },
        DisulfideCysPairDto {
            res_i_1based: pos1(178),
            res_j_1based: pos1(218),
            ca_distance_a: 5.2,
            cb_distance_a: 3.8,
        },
    ];
    let part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
        expressed_residues: &seq,
        mature_span: cspan(1, 261),
        modeled_mask: &modeled,
        abstained_low_res_mask: &falses,
        metal_coordinated_positions: &[],
        interchain_disulfide_mask: &falses,
        raw_disulfide_pairs: &pairs,
        ambiguous_cryoem_disulfide_pairs: &[],
        raw_exposed_free_cys: &[],
        redox_scope: &RedoxCxxcScope::default(),
        physics_authority: DisulfidePhysicsAuthority::PerPositionExperimentalMask(&exp_mask),
    });

    // Informational surface_audit retains BOTH pairs (exact 7-bucket conservation, zero false exposed Cys),
    // while Tier-1 exact physics counts ONLY the 1 experimental PDB disulfide (2 masked Cys)!
    assert_eq!(part.disulfide_pairs_total_count, 2);
    assert_eq!(part.exposed_free_cysteines_total_count, 0);
    assert_eq!(
        part.experimental_mature_disulfides,
        ExperimentalMatureDisulfideCounts {
            intrachain_pairs: 1,
            interchain_cys: 0,
        }
    );
    assert_eq!(
        part.disulfide_cys_masked_count(ConstructCompartmentIntent::Secreted),
        2
    );
    assert_eq!(
        part.disulfide_cys_masked_count(ConstructCompartmentIntent::Cytosolic),
        0
    );

    // 2. Pure AFDB (`PredictedInfoOnly`) yields strictly 0 Tier-1 disulfide bonds & 0 masked Cys!
    let mut surf_afdb = default_surface_audit();
    surf_afdb.template_source = Some(StructureSource::AfdbSwissProt);
    surf_afdb.disulfide_pairs = pairs.to_vec();
    surf_afdb.disulfide_pairs_total_count = 2;
    let model_afdb = ChainStructuralModel {
        surface_audit: Some(surf_afdb.clone()),
        ..ChainStructuralModel::default()
    };
    assert_eq!(
        model_afdb.resolve_disulfide_physics_authority(seq.len()),
        OwnedDisulfidePhysicsAuthority::PredictedInfoOnly
    );
    let ds_afdb = ResolvedDisulfideState::from_surface_and_span(&DisulfideStateResolveInput {
        intent: ConstructCompartmentIntent::Secreted,
        surface_audit: Some(&surf_afdb),
        active_mature_span: Some(cspan(1, 261)),
        expressed_cys_count: 4,
        active_cys_count: 4,
        physics_authority: DisulfidePhysicsAuthority::PredictedInfoOnly,
        experimental_mature_disulfides: None,
    });
    assert_eq!(ds_afdb.active_mature_disulfide_bonds, 0);
    assert_eq!(ds_afdb.active_interchain_disulfide_cys_count, 0);
    assert_eq!(ds_afdb.disulfide_cys_masked_count(), 0);
}

#[test]
fn wave14a_overflow_composite_disulfides_never_double_subtract_and_detect_tuple_shift() {
    // Overflow composite (`34 > MAX_REPORTED_CYS_AUDIT_ENTRIES == 32` experimental pairs +
    // 2 cleaved SP cysteines + 1 AFDB pair): verifies `ExperimentalMatureDisulfideCounts`
    // preserves all 34 experimental pairs without truncation OR cleaved-SP double-subtraction!
    assert_eq!(MAX_REPORTED_CYS_AUDIT_ENTRIES, 32);
    let total_len = 220usize;
    let mut ovf_seq = vec![Residue::A; total_len];
    ovf_seq[4] = Residue::C;
    ovf_seq[12] = Residue::C;
    ovf_seq[25] = Residue::C;
    ovf_seq[27] = Residue::C;
    let mut ovf_exp_mask = vec![false; total_len];
    ovf_exp_mask[40..total_len].fill(true);
    let mut ovf_pairs = vec![DisulfideCysPairDto {
        res_i_1based: pos1(26),
        res_j_1based: pos1(28),
        ca_distance_a: 5.4,
        cb_distance_a: 3.8,
    }];
    for k in 0..34u16 {
        let p_i = 41 + k * 5;
        let p_j = p_i + 2;
        ovf_seq[usize::from(p_i - 1)] = Residue::C;
        ovf_seq[usize::from(p_j - 1)] = Residue::C;
        ovf_pairs.push(DisulfideCysPairDto {
            res_i_1based: pos1(p_i),
            res_j_1based: pos1(p_j),
            ca_distance_a: 5.3,
            cb_distance_a: 3.8,
        });
    }
    let ovf_modeled = vec![true; total_len];
    let ovf_falses = vec![false; total_len];
    let ovf_part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
        expressed_residues: &ovf_seq,
        mature_span: cspan(21, 220),
        modeled_mask: &ovf_modeled,
        abstained_low_res_mask: &ovf_falses,
        metal_coordinated_positions: &[],
        interchain_disulfide_mask: &ovf_falses,
        raw_disulfide_pairs: &ovf_pairs,
        ambiguous_cryoem_disulfide_pairs: &[],
        raw_exposed_free_cys: &[],
        redox_scope: &RedoxCxxcScope::default(),
        physics_authority: DisulfidePhysicsAuthority::PerPositionExperimentalMask(&ovf_exp_mask),
    });
    assert_eq!(ovf_part.disulfide_pairs_total_count, 35);
    assert_eq!(
        ovf_part.disulfide_pairs.len(),
        MAX_REPORTED_CYS_AUDIT_ENTRIES
    );
    assert_eq!(
        ovf_part.experimental_mature_disulfides,
        ExperimentalMatureDisulfideCounts {
            intrachain_pairs: 34,
            interchain_cys: 0,
        },
        "Untruncated experimental count must preserve all 34 > 32 experimental mature pairs"
    );

    let mut ovf_surf = default_surface_audit();
    ovf_part.apply_to_surface_audit(&mut ovf_surf);
    let ds_ovf = ResolvedDisulfideState::from_surface_and_span(&DisulfideStateResolveInput {
        intent: ConstructCompartmentIntent::Secreted,
        surface_audit: Some(&ovf_surf),
        active_mature_span: Some(cspan(21, 220)),
        expressed_cys_count: 72,
        active_cys_count: 70,
        physics_authority: DisulfidePhysicsAuthority::PerPositionExperimentalMask(&ovf_exp_mask),
        experimental_mature_disulfides: Some(ovf_part.experimental_mature_disulfides),
    });
    assert_eq!(
        ds_ovf.active_mature_disulfide_bonds, 34,
        "Post-partition Stage 4B must preserve all 34 experimental bonds without cleaved-SP double-subtraction"
    );
    assert_eq!(ds_ovf.disulfide_cys_masked_count(), 68);

    // 4. Compensating Stage-4B tuple divergence check (`2 * Δintra + Δinter == 0`):
    let c_a = ExperimentalMatureDisulfideCounts {
        intrachain_pairs: 1,
        interchain_cys: 0,
    };
    let c_b = ExperimentalMatureDisulfideCounts {
        intrachain_pairs: 0,
        interchain_cys: 2,
    };
    assert_eq!(
        c_a.masked_cys_count(ConstructCompartmentIntent::Secreted),
        c_b.masked_cys_count(ConstructCompartmentIntent::Secreted)
    );
    assert_ne!(
        c_a.for_intent(ConstructCompartmentIntent::Secreted),
        c_b.for_intent(ConstructCompartmentIntent::Secreted),
        "for_intent tuple distinguishes compensating (1, 0) vs (0, 2) even at equal masked Cys"
    );
}

#[test]
fn wave14a_template_rank_key_ssot_uses_unsliced_atom_len_on_subrange_templates() {
    // Subrange-sliced experimental template: 100 atoms in `atoms0` sliced from a 250-aa full
    // fusion-host chain (`unsliced_atom_len() == 250`). `exact_target_cov_pct` must report
    // `100 * 100 / 250 = 40%` (`PartialOrFusionHost`), NOT `100%` (`StandaloneMatch`).
    let seq = vec![Residue::A; 100];
    let angles = vec![
        (
            -58.0_f32.to_radians(),
            -47.0_f32.to_radians(),
            std::f32::consts::PI,
        );
        seq.len()
    ];
    let atoms0 = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
    let mut state0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&seq, &atoms0, None).expect("frame");
    state0.quality_q = vec![20; seq.len()];
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(1).expect("cid"),
        },
        structure_source: Some(StructureSource::WwPdb),
        license: None,
        chain_residues: seq.clone(),
        ensemble: StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: Some(CanonicalSpan0::from_raw(0, 100).expect("span")),
        full_chain_len: Some(250),
        termini: SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(25.0),
        resolution_angstroms: Some(1.90),
        primary_accession: Some("4WTV_A".to_owned()),
        secondary_accession: None,
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    let sliced = PrecomputedCluster3d::new(seq.clone(), resolved_3d, atoms0).with_slice_frame(
        P3dChainSliceFrame::Subrange {
            start_0based: 50,
            unsliced_span_len: 250,
        },
    );
    assert_eq!(sliced.atoms0.len(), 100);
    assert_eq!(sliced.unsliced_atom_len(), 250);
    assert_eq!(exact_target_cov_pct(100, sliced.unsliced_atom_len()), 40);

    let proj = AtomConstructProjection::<Construct>::build(&sliced, &seq);
    let cov = proj.projected_identity_and_coverage(sliced.active_3d_residues(), &seq, 0);
    let key = compute_template_rank_key(&sliced, cov, None, None);
    assert_eq!(
        key.pre_species_authority_tier().target_completeness_tier,
        pvault_query::service::structure3d::TargetCompletenessTier::PartialOrFusionHost,
        "compute_template_rank_key must use unsliced_atom_len() so fusion-host subrange stays PartialOrFusionHost"
    );
}

proptest! {
    #[test]
    fn prop_wave14a_afdb_disulfide_boundary_and_7bucket_conservation(
        cys_positions in proptest::collection::btree_set(0usize..80, 0..24),
        exp_flags in proptest::collection::vec(any::<bool>(), 80),
        inter_flags in proptest::collection::vec(any::<bool>(), 80),
        is_secreted in any::<bool>(),
    ) {
        let mut seq = vec![Residue::A; 80];
        let cys_vec: Vec<usize> = cys_positions.into_iter().collect();
        for &q0 in &cys_vec {
            seq[q0] = Residue::C;
        }
        let mut pairs = Vec::new();
        for &[i0, j0] in cys_vec.as_chunks::<2>().0 {
            pairs.push(DisulfideCysPairDto {
                res_i_1based: pos1(u16::try_from(i0 + 1).expect("pos1 <= 80")),
                res_j_1based: pos1(u16::try_from(j0 + 1).expect("pos1 <= 80")),
                ca_distance_a: 5.3,
                cb_distance_a: 3.8,
            });
        }
        let modeled = vec![true; 80];
        let falses = vec![false; 80];
        let intent = if is_secreted {
            ConstructCompartmentIntent::Secreted
        } else {
            ConstructCompartmentIntent::Cytosolic
        };

        // 1. Mixed composite authority: Tier-1 experimental counts NEVER include any pair with
        //    a predicted endpoint (`!exp_flags[i] || !exp_flags[j]`), and 7-bucket sum is exact.
        let part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
            expressed_residues: &seq,
            mature_span: cspan(1, 80),
            modeled_mask: &modeled,
            abstained_low_res_mask: &falses,
            metal_coordinated_positions: &[],
            interchain_disulfide_mask: &inter_flags,
            raw_disulfide_pairs: &pairs,
            ambiguous_cryoem_disulfide_pairs: &[],
            raw_exposed_free_cys: &[],
            redox_scope: &RedoxCxxcScope::default(),
            physics_authority: DisulfidePhysicsAuthority::PerPositionExperimentalMask(&exp_flags),
        });
        let bucket_sum = 2 * part.disulfide_pairs_total_count
            + part.interchain_disulfide_cysteines_count
            + part.metal_coordinated_cysteines_count
            + part.exposed_free_cysteines_total_count
            + part.buried_free_cysteines_count
            + part.abstained_free_cysteines_count
            + part.unmodeled_mature_cys_count;
        prop_assert_eq!(bucket_sum, part.mature_cys_count);

        let expected_exp_pairs = u16::try_from(
            pairs
                .iter()
                .filter(|p| {
                    exp_flags[usize::from(p.res_i_1based.get() - 1)]
                        && exp_flags[usize::from(p.res_j_1based.get() - 1)]
                })
                .count(),
        )
        .expect("pair count <= 40");
        prop_assert_eq!(part.experimental_mature_disulfides.intrachain_pairs, expected_exp_pairs);
        if !is_secreted {
            prop_assert_eq!(part.disulfide_cys_masked_count(intent), 0);
        }

        // 2. Pure PredictedInfoOnly ALWAYS produces 0 experimental bonds and 0 masked Cys.
        let pred_part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
            expressed_residues: &seq,
            mature_span: cspan(1, 80),
            modeled_mask: &modeled,
            abstained_low_res_mask: &falses,
            metal_coordinated_positions: &[],
            interchain_disulfide_mask: &inter_flags,
            raw_disulfide_pairs: &pairs,
            ambiguous_cryoem_disulfide_pairs: &[],
            raw_exposed_free_cys: &[],
            redox_scope: &RedoxCxxcScope::default(),
            physics_authority: DisulfidePhysicsAuthority::PredictedInfoOnly,
        });
        prop_assert_eq!(pred_part.experimental_mature_disulfides.intrachain_pairs, 0);
        prop_assert_eq!(pred_part.experimental_mature_disulfides.interchain_cys, 0);
        prop_assert_eq!(pred_part.disulfide_cys_masked_count(intent), 0);
    }
}
