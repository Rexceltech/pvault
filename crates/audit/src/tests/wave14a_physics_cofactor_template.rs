//! Wave 14A Physics, Cofactor Hygiene, Experimental-Only Tier-1 Disulfide Boundary & Template
//! Ranking SSOT Unit & Property Tests (`INV-W14A-GLYCAN-SSOT-1`..`INV-W14A-DISULFIDE-RES-RANK-5`).

use crate::chain_eval::excised_active_site::{ExcisedActiveSiteEntry, ExcisedActiveSiteKind};
use crate::chain_eval::holo_propagate::{ObservedHoloLigand, SiblingApoCorroboration};
use crate::chain_eval::motifs::{ContextualMotifContext, partition_chain_motifs};
use crate::chain_eval::outcomes::ResolvedDisulfideState;
use crate::chain_eval::spine::templates::{compute_template_rank_key, exact_target_cov_pct};
use crate::chain_eval::{IgBiologyClass, strip_excised_cofactors_for_chain};
use crate::cys_partition::{Cysteine3dPartition, Cysteine3dPartitionInput, RedoxCxxcScope};
use crate::diagnostics::multimer::{
    ChainCofactorAuditState, ChainCofactorEvidenceInput, CofactorTemplateAuthority,
    emit_complex_cofactor_diagnostics,
};
use crate::diagnostics::{AuditObservationCode, AuditSkippedCode, DiagnosticSink};
use crate::dto::{CofactorAnnotationDto, CofactorProvenance, FeSLigationSupport};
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
    MembraneNTermTopology, NTermSpVsTm1Posterior, PVTOPO05_DISPLAY_LABEL, PVTOPO05_EVIDENCE_SOURCE,
    project_sp_vs_tm1_diagnostic_evidence,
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
fn wave14a_pvtopo05_evidence_source_ssot_across_core_and_audit() {
    assert_eq!(PVTOPO05_EVIDENCE_SOURCE, "pvtopo05");
    assert_eq!(PVTOPO05_DISPLAY_LABEL, "PVTOPO05");

    let post =
        NTermSpVsTm1Posterior::from_pvtopo05(0.95, 0.02, Some(20), DecisionCostProfile::default());
    assert!(post.is_pvtopo05());
    let wire_ev = project_sp_vs_tm1_diagnostic_evidence(&post, false);
    assert!(
        !wire_ev.evidence_terms.is_empty(),
        "PVTOPO05 evidence must emit structured evidence_terms"
    );
    assert_eq!(wire_ev.evidence_terms[0].source, PVTOPO05_EVIDENCE_SOURCE);
    assert!(
        wire_ev.evidence_terms[0]
            .detail
            .contains(PVTOPO05_DISPLAY_LABEL),
        "evidence detail must cite PVTOPO05: {}",
        wire_ev.evidence_terms[0].detail
    );
    assert!(
        wire_ev
            .evidence_terms
            .iter()
            .all(|t| t.source != "pvtopo01_v2"
                && !t.detail.contains("PVTOPO01 v2")
                && t.source != "pvtopo04"
                && !t.detail.contains("PVTOPO04")),
        "PVTOPO05 evidence must carry zero legacy pvtopo01_v2 / PVTOPO04 strings"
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
        pdom_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        pdom_sea_spans: &[],
        pdom_znf_spans: &[],
        pdom_fad_oxidoreductase_spans: &[],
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
        chain_ids: vec![1],
        binding_span: Some(cspan(94, 96)),
        ..CofactorAnnotationDto::new(
            "ZN",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::PdbHolo,
            true,
        )
    }];
    let mut model = ChainStructuralModel {
        cofactor_pocket_mask: FrameMask::from_vec(vec![true; 115]),
        verified_3d_cofactors: vec![zn],
        verified_3d_cofactor_spans: vec![ObservedHoloLigand {
            code: zn,
            tier: crate::CofactorEvidenceTier::ProstheticOrVettedMetal,
            in_primary_template: true,
            binding_span: Some(cspan(94, 96)),
            pdb_holo_occupancy: None,
            chemistry: pvault_core::types::RawLigandChemistryDesc::UNKNOWN,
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
        surface_state: crate::diagnostics::multimer::ObservedCofactorSurfaceState::from_cofactors(
            &cofactors,
        ),
        has_excised_active_sites: !model.excised_active_sites.is_empty(),
        has_ligand_contact_disruptions: false,
        holo_overlap: TemplateHoloOverlapOutcome::None,
        template_authority: CofactorTemplateAuthority::ExperimentalNonApoOrLowRes,
        pocket_occupancy: PocketOccupancyAuthority::ApoUnoccupied,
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
            ObservedHoloLigand {
                code: zn,
                tier: crate::CofactorEvidenceTier::ProstheticOrVettedMetal,
                in_primary_template: true,
                binding_span: Some(cspan(10, 15)),
                pdb_holo_occupancy: None,
                chemistry: pvault_core::types::RawLigandChemistryDesc::UNKNOWN,
            },
            ObservedHoloLigand {
                code: hem,
                tier: crate::CofactorEvidenceTier::ProstheticOrVettedMetal,
                in_primary_template: true,
                binding_span: Some(cspan(30, 45)),
                pdb_holo_occupancy: None,
                chemistry: pvault_core::types::RawLigandChemistryDesc::UNKNOWN,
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
fn wave15a_cys_partition_retains_factual_3d_geometry_and_decouples_tier1_physics() {
    // 1. CD40L-like mixed composite (aa 1..=115 AFDB predicted with Cys72-Cys84; aa 116..=261
    //    experimental PDB 1ALY_A with Cys178-Cys218): `surface_audit` retains both factual
    //    backbone Cβ–Cβ pairs with exact 7-bucket conservation (`INV-W9-CYS-DISJOINT-5`), while
    //    `ResolvedDisulfideState` holds strictly structural geometry (Tier-1 physics is reduced).
    let mut seq = vec![Residue::A; 261];
    seq[71] = Residue::C; // pos 72 (AFDB)
    seq[83] = Residue::C; // pos 84 (AFDB)
    seq[177] = Residue::C; // pos 178 (PDB 1ALY_A)
    seq[217] = Residue::C; // pos 218 (PDB 1ALY_A)
    let modeled = vec![true; 261];
    let falses = vec![false; 261];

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
        authoritative_ssbond_mask: &[],
        raw_exposed_free_cys: &[],
        redox_scope: &RedoxCxxcScope::default(),
    });

    assert_eq!(part.disulfide_pairs_total_count, 2);
    assert_eq!(part.exposed_free_cysteines_total_count, 0);

    let mut surf = default_surface_audit();
    surf.template_source = Some(StructureSource::AfdbSwissProt);
    part.apply_to_surface_audit(&mut surf);
    let ds = ResolvedDisulfideState::from_surface(Some(&surf));
    assert_eq!(ds.disulfide_pairs_total_count, 2);
    assert_eq!(part.disulfide_bonded_cys_1based.len(), 4);
}

#[test]
fn wave15a_overflow_composite_disulfides_preserve_untruncated_total_count() {
    // Overflow composite (`35 > MAX_REPORTED_CYS_AUDIT_ENTRIES == 32`): verifies
    // `disulfide_pairs_total_count` preserves all 35 pairs while the wire array caps at 32.
    assert_eq!(MAX_REPORTED_CYS_AUDIT_ENTRIES, 32);
    let total_len = 220usize;
    let mut ovf_seq = vec![Residue::A; total_len];
    ovf_seq[4] = Residue::C;
    ovf_seq[12] = Residue::C;
    ovf_seq[25] = Residue::C;
    ovf_seq[27] = Residue::C;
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
        authoritative_ssbond_mask: &[],
        raw_exposed_free_cys: &[],
        redox_scope: &RedoxCxxcScope::default(),
    });
    assert_eq!(ovf_part.disulfide_pairs_total_count, 35);
    assert_eq!(
        ovf_part.disulfide_pairs.len(),
        MAX_REPORTED_CYS_AUDIT_ENTRIES
    );

    let mut ovf_surf = default_surface_audit();
    ovf_part.apply_to_surface_audit(&mut ovf_surf);
    let ds_ovf = ResolvedDisulfideState::from_surface(Some(&ovf_surf));
    assert_eq!(ds_ovf.disulfide_pairs_total_count, 35);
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
        ligand_contacts: Vec::new(),
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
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
    fn prop_wave15a_cys_partition_7bucket_conservation_and_reduced_tier1_invariance(
        cys_positions in proptest::collection::btree_set(0usize..80, 0..24),
        inter_flags in proptest::collection::vec(any::<bool>(), 80),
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

        let part = Cysteine3dPartition::partition(&Cysteine3dPartitionInput {
            expressed_residues: &seq,
            mature_span: cspan(1, 80),
            modeled_mask: &modeled,
            abstained_low_res_mask: &falses,
            metal_coordinated_positions: &[],
            interchain_disulfide_mask: &inter_flags,
            raw_disulfide_pairs: &pairs,
            ambiguous_cryoem_disulfide_pairs: &[],
            authoritative_ssbond_mask: &[],
            raw_exposed_free_cys: &[],
            redox_scope: &RedoxCxxcScope::default(),
        });
        let bucket_sum = 2 * part.disulfide_pairs_total_count
            + part.interchain_disulfide_cysteines_count
            + part.metal_coordinated_cysteines_count
            + part.exposed_free_cysteines_total_count
            + part.buried_free_cysteines_count
            + part.abstained_free_cysteines_count
            + part.unmodeled_mature_cys_count;
        prop_assert_eq!(bucket_sum, part.mature_cys_count);

        // Strictly reduced Tier-1 physics (`INV-W15A-REDUCED-TIER1-PHYSICS-1`): exact mass,
        // Pace reduced A280, and Bjellqvist buffer audit depend strictly on sequence composition,
        // never on detected 3D disulfide pairs.
        let em = pvault_core::biophysics::compute_construct_exact_mass_profile(
            pvault_core::biophysics::ConstructExactMassInput {
                expressed_residues: &seq,
                mature_residues: Some(&seq),
                has_n_cleavage: false,
                map_outcome: Some(pvault_core::biophysics::MapExcisionOutcome::Retained),
                nt_pyroglutamate_risk: false,
            },
        )
        .expect("reduced exact mass");
        prop_assert!(em.expressed.monoisotopic_da > 0.0);
        let buf = pvault_core::biophysics::evaluate_isoelectric_buffer_audit(&seq)
            .expect("canonical 20-aa buffer_audit");
        prop_assert!(buf.active_pi.is_finite());
    }
}

fn run_kdel_loc10_slice_emissions(
    chain: &crate::ChainViabilityDto,
    kdel: Option<crate::diagnostics::CTermKdelMotif>,
) -> Vec<crate::diagnostics::CheckEmission> {
    use crate::chain_eval::{
        AuditSuiteRequest, ChainBiologyClass, CladeEvalOutcome, ComplexStoichiometryKind,
        DomainCompleteness, EvaluatedChainKind, FitnessEvalOutcome, MembraneZeroTmPolicy,
        OneDDiagnosticsContext, SurfaceCysEval, VaultDepthClass,
    };
    use crate::diagnostics::{
        AuditedSlice, PvTopoLeaderEvidence, TopoAuditSkipState, VepAuditSkipState,
        emit_slice_diagnostics,
    };

    let coord_map = crate::fasta_input::RawToExpressedCoordMap::identity(chain.seq_len);
    let clade = CladeEvalOutcome::default();
    let fitness = FitnessEvalOutcome::default();
    let surf = SurfaceCysEval::default();
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_depth: VaultDepthClass::CuratedReference,
        chain_kind: EvaluatedChainKind::FullProtein,
        policy: crate::AuditPolicyContext::new(ConstructCompartmentIntent::Secreted, None, false),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
        mature_charge_input: None,
        disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
        suite: AuditSuiteRequest::default(),
        biology: ChainBiologyClass::default(),
        one_d_ctx: OneDDiagnosticsContext::default(),
        tm_spans: &[],
        liability_motifs: &[],
        selenocysteine_positions: &[],
        pyrrolysine_positions: &[],
        coord_map: &coord_map,
        parent_domain_slice_span: None,
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        clade_outcome: &clade,
        fitness_outcome: &fitness,
        surface_cys_eval: &surf,
        excised_active_sites: &[],
        domain_completeness: DomainCompleteness::NotApplicable,
        severed_pfam_domain_label: None,
        membrane_zero_tm_policy: MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        has_resolved_3d_template: false,
        vep_skip: VepAuditSkipState::ActiveOrNotApplicable,
        topo_skip: TopoAuditSkipState::ActiveOrNotApplicable,
        pvtopo_leader_evidence: PvTopoLeaderEvidence::Unavailable,
        effective_vep_len: u16::try_from(chain.seq_len).expect("len"),
        vep_model_label: None,
        nmr_afdb_idp_summary: None,
        c_term_kdel_motif: kdel,
    })
    .into_emissions()
}

#[test]
fn w2b_kdel_ps00014_parity_and_localization_motif_discordance_observation() {
    use crate::diagnostics::CTermKdelMotif;
    use crate::dto::{
        MembraneAssociationKindDto, SubcellularCompartmentDto, SubcellularCompartmentScoreDto,
        SubcellularLocalizationDto,
    };
    use crate::tests::fixtures::make_minimal_chain_dto;

    let parse_seq = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("res"))
            .collect()
    };

    // 1. Exact 1:1 parity between O(1) CTermKdelMotif::detect_expressed and PROSITE catalog `kdel` (`PS00014`).
    for (seq_str, expect_hit) in [
        ("MKTAYIAKQRQISFVKSHFSRQKEEL", true),
        ("MKTAYIAKQRQISFVKSHFSRQKDEL", true),
        ("MKTAYIAKQRQISFVKSHFSRQHDEL", true),
        ("MKTAYIAKQRQISFVKSHFSRQRDEL", true),
        ("MKTAYIAKQRQISFVKSHFSRQKEELHHHHHH", false), // C-terminal tag masks '>' anchor!
        ("MKTAYIAKQRQISFVKSHFSRQKEEA", false),
        ("DEL", false), // < 4 aa
    ] {
        let res = parse_seq(seq_str);
        let fast_hit = CTermKdelMotif::detect_expressed(&res);
        let catalog_hits = pvault_core::prosite::scan_sequence_motifs(
            pvault_core::types::PolypeptideSlice::full_length(&res),
            None,
            false,
        );
        let cat_kdel = catalog_hits.iter().find(|m| m.id == "kdel");
        assert_eq!(
            fast_hit.is_some(),
            expect_hit,
            "unexpected PS00014 result for {seq_str}"
        );
        assert_eq!(
            fast_hit.map(|m| m.span),
            cat_kdel.and_then(|m| m.spans.first().copied()),
            "CTermKdelMotif must match PROSITE catalog PS00014 1:1 for {seq_str}"
        );
    }

    // 2. Discordant case: ERFAD-like C-terminal KEEL + PVTOPO05 LOC10 top == Extracellular
    //    emits LOCALIZATION_MOTIF_DISCORDANCE without modifying raw LOC10 probabilities.
    let erfad_seq = parse_seq("MKTAYIAKQRQISFVKSHFSRQKEEL");
    let kdel = CTermKdelMotif::detect_expressed(&erfad_seq).expect("KEEL");
    let mut chain = make_minimal_chain_dto(&erfad_seq);
    chain.subcellular_localization = Some(SubcellularLocalizationDto {
        top_compartments: vec![SubcellularCompartmentScoreDto {
            compartment: SubcellularCompartmentDto::Extracellular,
            probability: 0.812,
            motif_span: None,
        }],
        primary_membrane_association: MembraneAssociationKindDto::Soluble,
        primary_membrane_association_probability: 0.94,
        compartments: vec![
            SubcellularCompartmentScoreDto {
                compartment: SubcellularCompartmentDto::Extracellular,
                probability: 0.812,
                motif_span: None,
            },
            SubcellularCompartmentScoreDto {
                compartment: SubcellularCompartmentDto::Er,
                probability: 0.145,
                motif_span: None,
            },
        ],
        membrane_associations: Vec::new(),
    });
    let orig_loc = chain.subcellular_localization.clone();
    let discordant = run_kdel_loc10_slice_emissions(&chain, Some(kdel));
    let obs = discordant
        .iter()
        .filter_map(crate::diagnostics::CheckEmission::as_observation)
        .find(|o| o.code == AuditObservationCode::LocalizationMotifDiscordance)
        .expect("discordant @kdel + LOC10 extracellular must emit LOCALIZATION_MOTIF_DISCORDANCE");
    assert_eq!(obs.spans, vec![kdel.span]);
    assert!(
        obs.message.contains("KEEL")
            && obs.message.contains("0.812")
            && obs.message.contains("0.145")
    );
    assert_eq!(
        chain.subcellular_localization, orig_loc,
        "raw PVTOPO05 LOC10 probabilities must remain untouched"
    );

    // 3. Concordant negative control: same KEEL + LOC10 top == Er -> zero discordance observation.
    let mut concordant_chain = chain;
    if let Some(ref mut loc) = concordant_chain.subcellular_localization {
        loc.top_compartments = vec![SubcellularCompartmentScoreDto {
            compartment: SubcellularCompartmentDto::Er,
            probability: 0.88,
            motif_span: None,
        }];
    }
    let concordant = run_kdel_loc10_slice_emissions(&concordant_chain, Some(kdel));
    assert!(
        !concordant
            .iter()
            .filter_map(crate::diagnostics::CheckEmission::as_observation)
            .any(|o| o.code == AuditObservationCode::LocalizationMotifDiscordance),
        "concordant @kdel + LOC10 er must NOT emit LOCALIZATION_MOTIF_DISCORDANCE"
    );
}

#[test]
fn crit6_disulfide_cys_counting_no_double_count_catalytic_and_cleaved_sp() {
    use crate::chain_eval::outcomes::DisulfideRedoxAuthority;

    // 1. Mixed intra-chain (3 shown + 2 overflow = 5 total, 1 catalytic CxxC -> 4 structural
    //    intra pairs = 8 Cys) + 1 inter-chain Cys = 9 verified disulfide Cys (NOT 2 * 5 = 10!).
    let mut surf = default_surface_audit();
    surf.disulfide_pairs = vec![
        DisulfideCysPairDto {
            res_i_1based: pos1(30),
            res_j_1based: pos1(90),
            ca_distance_a: 5.4,
            cb_distance_a: 3.8,
        },
        DisulfideCysPairDto {
            res_i_1based: pos1(110),
            res_j_1based: pos1(170),
            ca_distance_a: 5.3,
            cb_distance_a: 3.8,
        },
        DisulfideCysPairDto {
            res_i_1based: pos1(40),
            res_j_1based: pos1(43),
            ca_distance_a: 5.2,
            cb_distance_a: 3.8,
        },
    ];
    surf.disulfide_pairs_total_count = 5;
    surf.catalytic_cxxc_pairs_count = 1;
    surf.interchain_disulfide_cysteines_count = 1;

    let ds = ResolvedDisulfideState::from_surface_in_mature_span(Some(&surf), Some(cspan(21, 220)));
    assert_eq!(ds.structural_intra_pairs_count, 4);
    assert_eq!(ds.oxidizing_3d_disulfides, Some(5)); // 4 intra pairs + 1 inter-chain Cys
    assert_eq!(ds.verified_structural_disulfide_cys_count(20), 9); // 2 * 4 + 1 = 9
    assert_eq!(ds.verified_structural_disulfide_cys_count(7), 7); // clamped to mature Cys
    assert_eq!(
        ds.disulfide_redox_authority(20),
        DisulfideRedoxAuthority::Verified3d {
            structural_disulfide_cys: 9
        }
    );

    // 2. Cleaved SP disulfide pair (Cys5-Cys15 outside mature_span 21..=220) is excluded!
    let mut sp_surf = default_surface_audit();
    sp_surf.disulfide_pairs = vec![
        DisulfideCysPairDto {
            res_i_1based: pos1(5),
            res_j_1based: pos1(15),
            ca_distance_a: 5.4,
            cb_distance_a: 3.8,
        },
        DisulfideCysPairDto {
            res_i_1based: pos1(45),
            res_j_1based: pos1(110),
            ca_distance_a: 5.4,
            cb_distance_a: 3.8,
        },
    ];
    sp_surf.disulfide_pairs_total_count = 2;
    let ds_sp =
        ResolvedDisulfideState::from_surface_in_mature_span(Some(&sp_surf), Some(cspan(21, 220)));
    assert_eq!(ds_sp.structural_intra_pairs_count, 1);
    assert_eq!(ds_sp.verified_structural_disulfide_cys_count(10), 2);

    // 3. No 3D surface -> No3dSurface and 0 verified Cys.
    let no3d = ResolvedDisulfideState::from_surface_in_mature_span(None, Some(cspan(1, 200)));
    assert_eq!(no3d.verified_structural_disulfide_cys_count(10), 0);
    assert_eq!(
        no3d.disulfide_redox_authority(10),
        DisulfideRedoxAuthority::No3dSurface
    );
}

fn eval_crit6_monomer_redox_slice(
    seq_str: &str,
    intent: ConstructCompartmentIntent,
    disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority,
) -> (
    crate::dto::ChainViabilityDto,
    Vec<crate::dto::AuditObservationDto>,
    crate::AuditCheckStatus,
) {
    use crate::audit_ledger::{
        ApoPredictedCofactorAuthority, AuditScope, EpistemicLedgerContext,
        finalize_epistemic_ledger,
    };
    use crate::chain_eval::outcomes::DisulfideRedoxAuthority;
    use crate::chain_eval::{
        AuditSuiteRequest, ChainBiologyClass, CladeEvalOutcome, ComplexStoichiometryKind,
        DomainCompleteness, EvaluatedChainKind, FitnessEvalOutcome, MembraneZeroTmPolicy,
        OneDDiagnosticsContext, SurfaceCysEval, VaultDepthClass,
    };
    use crate::diagnostics::{
        AuditedSlice, PvTopoLeaderEvidence, TopoAuditSkipState, VepAuditSkipState,
        emit_slice_diagnostics,
    };
    use crate::dto::ConstructAuditReportDto;
    use crate::tests::fixtures::make_minimal_chain_dto;
    use pvault_core::biophysics::{CovalentChainChargeInput, evaluate_isoelectric_buffer_audit};

    let res: Vec<Residue> = seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let mut chain = make_minimal_chain_dto(&res);
    chain.buffer_audit = evaluate_isoelectric_buffer_audit(&res);
    let mature_charge_input = CovalentChainChargeInput::from_mature_residues(&res);
    let coord_map = crate::fasta_input::RawToExpressedCoordMap::identity(chain.seq_len);
    let clade = CladeEvalOutcome::default();
    let fitness = FitnessEvalOutcome::default();
    let surf = SurfaceCysEval::default();
    let emissions = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_depth: VaultDepthClass::CuratedReference,
        chain_kind: EvaluatedChainKind::FullProtein,
        policy: crate::AuditPolicyContext::new(intent, None, false),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
        mature_charge_input,
        disulfide_redox,
        suite: AuditSuiteRequest::default(),
        biology: ChainBiologyClass::default(),
        one_d_ctx: OneDDiagnosticsContext::default(),
        tm_spans: &[],
        liability_motifs: &[],
        selenocysteine_positions: &[],
        pyrrolysine_positions: &[],
        coord_map: &coord_map,
        parent_domain_slice_span: None,
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        clade_outcome: &clade,
        fitness_outcome: &fitness,
        surface_cys_eval: &surf,
        excised_active_sites: &[],
        domain_completeness: DomainCompleteness::NotApplicable,
        severed_pfam_domain_label: None,
        membrane_zero_tm_policy: MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        has_resolved_3d_template: matches!(
            disulfide_redox,
            DisulfideRedoxAuthority::Verified3d { .. }
        ),
        vep_skip: VepAuditSkipState::ActiveOrNotApplicable,
        topo_skip: TopoAuditSkipState::ActiveOrNotApplicable,
        pvtopo_leader_evidence: PvTopoLeaderEvidence::Unavailable,
        effective_vep_len: u16::try_from(chain.seq_len).expect("len"),
        vep_model_label: None,
        nmr_afdb_idp_summary: None,
        c_term_kdel_motif: None,
    })
    .into_emissions();
    let obs: Vec<_> = emissions
        .iter()
        .filter_map(crate::diagnostics::CheckEmission::as_observation)
        .cloned()
        .collect();
    let mut rep = ConstructAuditReportDto {
        chains: vec![chain.clone()],
        observations: obs.clone(),
        ..ConstructAuditReportDto::default()
    };
    finalize_epistemic_ledger(
        &mut rep,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::SingleConstructFull,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    (chain, obs, rep.audit_checks.buffer_and_pi)
}

#[test]
fn crit6_trastuzumab_lc_lysozyme_bpti_and_both_in_band_redox_isoelectric() {
    use crate::chain_eval::outcomes::DisulfideRedoxAuthority;
    use crate::{AuditCheckStatus, AuditObservationCode};
    use pvault_core::biophysics::is_in_ph74_isoelectric_zone;

    const TRASTUZUMAB_LC: &str = "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC";
    const HUMAN_LYSOZYME: &str = "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV";
    const BPTI: &str = "RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA";
    const BOTH_IN_BAND: &str =
        "MCALHVGAALHVGAALHVGAALHVGAALHVGCALHVGAALHVGAALHVGAALHVGAALHVGEEEDDDKKKRRR";

    // 1a. Trastuzumab LC Secreted + 3D verified disulfides -> suppressed, ledger == NoModeledFlags, active_pi strictly reduced!
    let (lc_sec_chain, lc_sec_obs, lc_sec_status) = eval_crit6_monomer_redox_slice(
        TRASTUZUMAB_LC,
        ConstructCompartmentIntent::Secreted,
        DisulfideRedoxAuthority::Verified3d {
            structural_disulfide_cys: 4,
        },
    );
    let lc_red_pi = lc_sec_chain.buffer_audit.expect("buf").active_pi;
    assert!(
        is_in_ph74_isoelectric_zone(lc_red_pi),
        "INV-W15A: buffer_audit.active_pi must stay strictly reduced ({lc_red_pi})"
    );
    assert!(
        !lc_sec_obs
            .iter()
            .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74),
        "Secreted Trastuzumab LC with 2 verified 3D disulfides must suppress false ISOELECTRIC_CRASH_PH74"
    );
    assert_eq!(lc_sec_status, AuditCheckStatus::NoModeledFlags);

    // 1b. Cytosolic + same 3D template -> ISOELECTRIC_CRASH_PH74 IS emitted (reducing cytosol).
    let (_, lc_cyto_obs, lc_cyto_status) = eval_crit6_monomer_redox_slice(
        TRASTUZUMAB_LC,
        ConstructCompartmentIntent::Cytosolic,
        DisulfideRedoxAuthority::Verified3d {
            structural_disulfide_cys: 4,
        },
    );
    assert!(
        lc_cyto_obs
            .iter()
            .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74),
        "Cytosolic Trastuzumab LC must emit ISOELECTRIC_CRASH_PH74"
    );
    assert_eq!(lc_cyto_status, AuditCheckStatus::Observation);

    // 1c. Secreted + No3dSurface -> ISOELECTRIC_CRASH_PH74 IS emitted with reduced-vs-max-oxidized note.
    let (_, lc_no3d_obs, lc_no3d_status) = eval_crit6_monomer_redox_slice(
        TRASTUZUMAB_LC,
        ConstructCompartmentIntent::Secreted,
        DisulfideRedoxAuthority::No3dSurface,
    );
    let no3d_msg = &lc_no3d_obs
        .iter()
        .find(|o| o.code == AuditObservationCode::IsoelectricCrashPh74)
        .expect("No3dSurface Trastuzumab LC must keep emitting ISOELECTRIC_CRASH_PH74")
        .message;
    assert!(
        no3d_msg.contains("reduced sequence state; full disulfide oxidation shifts pI to ~")
            && no3d_msg.contains("outside the pH 7.40 +/-0.50 band"),
        "expected factual redox-uncertainty note, got: {no3d_msg}"
    );
    assert_eq!(lc_no3d_status, AuditCheckStatus::Observation);

    // 2. Both-in-band secreted construct (reduced & oxidized both inside [6.90, 7.90]).
    let (_, both_obs, both_status) = eval_crit6_monomer_redox_slice(
        BOTH_IN_BAND,
        ConstructCompartmentIntent::Secreted,
        DisulfideRedoxAuthority::Verified3d {
            structural_disulfide_cys: 2,
        },
    );
    let both_msg = &both_obs
        .iter()
        .find(|o| o.code == AuditObservationCode::IsoelectricCrashPh74)
        .expect("Both-in-band secreted construct must emit ISOELECTRIC_CRASH_PH74")
        .message;
    assert!(
        both_msg.contains("reduced pI") && both_msg.contains("disulfide-oxidized pI"),
        "expected both reduced and disulfide-oxidized pI in observation text, got: {both_msg}"
    );
    assert_eq!(both_status, AuditCheckStatus::Observation);

    // 3. Human Lysozyme (P61626, 8 Cys) & BPTI (P00974, 6 Cys): zero ISOELECTRIC_CRASH_PH74.
    for (name, seq, ss_cys) in [("Lysozyme", HUMAN_LYSOZYME, 8u16), ("BPTI", BPTI, 6u16)] {
        let (ch, obs, status) = eval_crit6_monomer_redox_slice(
            seq,
            ConstructCompartmentIntent::Secreted,
            DisulfideRedoxAuthority::Verified3d {
                structural_disulfide_cys: ss_cys,
            },
        );
        assert!(
            !obs.iter()
                .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74),
            "{name} must not emit ISOELECTRIC_CRASH_PH74"
        );
        assert_eq!(status, AuditCheckStatus::NoModeledFlags);
        assert!(ch.buffer_audit.expect("buf").active_pi > 8.5);
    }
}
