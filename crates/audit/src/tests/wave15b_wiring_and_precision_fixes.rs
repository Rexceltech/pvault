//! Wave 15B Construct Audit Wiring & Precision Fixes Unit and Property Tests
//! (`INV-W15B-ACTIVE-SITE-EXCISION-SSOT-1`..`INV-W15B-VEP-CITATION-SSOT-7`).

use super::super::*;
use super::fixtures::{
    TestBackboneGeometry, TestDiagFixtureSpec, TestP3dChainSpec, TestP3dChainSpecExt,
    assert_has_code, assert_no_code, cspan, default_surface_audit, make_minimal_chain_dto,
    make_pdb_hit, parse_res, shift_atoms, synthesize_compact_globular_backbone,
};
use crate::audit_ledger::{
    ApoPredictedCofactorAuthority, AuditCheckModality, AuditCheckStatus, AuditScope,
    EpistemicLedgerContext, conflict_ledger_modality, finalize_epistemic_ledger,
    observation_ledger_modality,
};
use crate::chain_eval::biology::{ChainBiologyClass, CompartmentHintFlags};
use crate::chain_eval::excised_active_site::{
    ExcisedActiveSiteKind, detect_excised_metal_or_catalytic_sites,
};
use crate::chain_eval::holo_propagate::SortedU16ContactsBuf;
use crate::chain_eval::outcomes::{
    CladeEvalOutcome, FitnessEvalOutcome, FitnessVerdict, ReferenceAnchor,
};
use crate::chain_eval::{
    InternalConservationDefect, InternalDefectKind, TradeoffConservationSignal,
    is_catalytic_or_prosite_active_site_motif,
};
use crate::diagnostics::surface_and_evolution::{
    append_fitness_outcome_diagnostic, append_stability_function_tradeoff_diagnostic,
    filter_long_non_tm_unmodeled_3d_spans, format_vep_model_label,
};
use crate::diagnostics::{DiagnosticSink, PvTopoLeaderEvidence, partition_check_emissions};
use crate::projection::AtomConstructProjection;
use crate::structural_model::{
    ChainStructuralModel, Domain3dModality, DomainResidueMap, DomainTopologySpan, ExpAtomicTier,
    ExpPdbCoverageAuthority, PocketOccupancyAuthority, ProjectedDomain3d,
};
use proptest::prelude::*;
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::biophysics::pvtopo::{PvTopoSortingSignal, TopoSortingKind};
use pvault_core::epistasis::{
    ConstructFitnessSummary, EffectClassStructuralGuards, FitnessSource, MutationalEffectClass,
};
use pvault_core::prosite::MotifCatalogSource;
use pvault_core::types::{
    CanonicalSpan0, ConstructPos1, P3dChainId, SequenceTermini, StructureSource,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::prosite::{MatchedCatalogMotifDto, MotifCategory};
use pvault_query::reader::ViolationSeverityTier;
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    EnsembleResolutionSource, LocalP3dMmapStorage, P3dStructuralSearchHitDto,
    ResolvedSequenceEnsemble3D, StoredEnsemble3D, StructureVaultReader, StructureVaultWriter,
};
use std::sync::Arc;

/// Canonical full-length TEM-1 beta-lactamase precursor (`P62593`, 286 aa; SP `1..=23`,
/// mature `24..=286`, `PS00146` `64..=79` = `FPMMSTFKVLLCGAVL`, catalytic `S68`/`K71`, `C75-C121`).
const TEM1_FULL_286: &str = concat!(
    "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAV",
    "LSRVDAGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDH",
    "VTRLDRWEPELNEAIPNDERDTTMPAAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSG",
    "AGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW"
);

/// Canonical mature TEM-1 (`24..=286`, 263 aa).
const TEM1_MATURE_263: &str = concat!(
    "HPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVDAGQEQLGRRIHYSQNDLV",
    "EYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTT",
    "MPAAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIV",
    "VIYTTGSQATMDERNRQIAEIGASLIKHW"
);

fn build_synthetic_folded_p3d(accession: &str, seq: &str) -> PrecomputedCluster3d {
    let residues = parse_res(seq);
    let atoms0 = super::surface_cys_cofactors::compact_bundle_atoms(&residues);
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    let frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None)
        .expect("anchored frame");
    let resolved = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(1).expect("cid"),
        },
        structure_source: Some(StructureSource::WwPdb),
        license: None,
        chain_residues: residues.clone(),
        ensemble: StoredEnsemble3D {
            state0: frame,
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: Some(CanonicalSpan0::from_raw(0, len_u16).expect("span")),
        full_chain_len: Some(len_u16),
        termini: SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(15.0),
        resolution_angstroms: Some(1.04),
        primary_accession: Some(accession.to_owned()),
        secondary_accession: None,
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    PrecomputedCluster3d::new(residues, resolved, atoms0)
}

/// Req 1 (`INV-W15B-ACTIVE-SITE-EXCISION-SSOT-1`):
/// - `TEM-1 75..286` (excising `1..74` including `PS00146` `S68..K71` while retaining `C75..L79`)
///   and `TEM-1 80..286` (0/16 mapped) both fire `EXCISED_METAL_OR_CATALYTIC_SITE` via the shared
///   `is_catalytic_or_prosite_active_site_motif` SSOT helper.
/// - Intact WT `TEM-1` (fast-path) and point mutant `TEM-1 S68A` (all 16 motif atoms mapped)
///   emit zero Source-B hits.
#[test]
fn wave15b_req1_tem1_ps00146_excision_ssot_and_wt_fpr() {
    let p3d = build_synthetic_folded_p3d("1M40_A", TEM1_MATURE_263);

    // 1. TEM-1 75..286 (starts at C75: excises F64..L74 including S68 & K71; C75..L79 retained).
    let tem1_75_286 = parse_res(&TEM1_FULL_286[74..]);
    let proj_75 = AtomConstructProjection::build(&p3d, &tem1_75_286);
    let hits_75 = detect_excised_metal_or_catalytic_sites::<LocalMmapStorage>(
        None,
        &p3d,
        &proj_75,
        &tem1_75_286,
        None,
    );
    let ps146_75 = hits_75
        .iter()
        .find(|h| {
            h.kind == ExcisedActiveSiteKind::CatalyticMotif && h.site_label.contains("PS00146")
        })
        .unwrap_or_else(|| {
            panic!("TEM-1 75..286 must detect excised PS00146 active site, got: {hits_75:?}")
        });
    assert!(
        ps146_75.retained_donors < ps146_75.total_donors && ps146_75.total_donors == 16,
        "partial excision must record exact retained/total: {ps146_75:?}"
    );

    // 2. TEM-1 80..286 (0/16 PS00146 atoms mapped).
    let tem1_80_286 = parse_res(&TEM1_FULL_286[79..]);
    let proj_80 = AtomConstructProjection::build(&p3d, &tem1_80_286);
    let hits_80 = detect_excised_metal_or_catalytic_sites::<LocalMmapStorage>(
        None,
        &p3d,
        &proj_80,
        &tem1_80_286,
        None,
    );
    let ps146_80 = hits_80
        .iter()
        .find(|h| {
            h.kind == ExcisedActiveSiteKind::CatalyticMotif && h.site_label.contains("PS00146")
        })
        .unwrap_or_else(|| {
            panic!("TEM-1 80..286 must detect excised PS00146 active site, got: {hits_80:?}")
        });
    assert_eq!(ps146_80.retained_donors, 0);
    assert_eq!(ps146_80.total_donors, 16);

    // 3. Intact WT TEM-1 emits ZERO Source-B hits (0.0000 WT FPR fast-path).
    let wt_res = parse_res(TEM1_MATURE_263);
    let proj_wt = AtomConstructProjection::build(&p3d, &wt_res);
    let hits_wt = detect_excised_metal_or_catalytic_sites::<LocalMmapStorage>(
        None, &p3d, &proj_wt, &wt_res, None,
    );
    assert!(
        hits_wt.is_empty(),
        "intact WT TEM-1 must have 0 hits: {hits_wt:?}"
    );

    // 4. Point mutant TEM-1 S68A (all 16 motif atoms still mapped) emits ZERO Source-B hits
    //    (Req 2 ACTIVE_SITE_DISRUPTION handles catalytic point substitutions).
    let mut s68a_bytes = TEM1_MATURE_263.as_bytes().to_vec();
    assert_eq!(s68a_bytes[44], b'S');
    s68a_bytes[44] = b'A';
    let s68a_res = parse_res(std::str::from_utf8(&s68a_bytes).expect("utf8"));
    let proj_s68a = AtomConstructProjection::build(&p3d, &s68a_res);
    let hits_s68a = detect_excised_metal_or_catalytic_sites::<LocalMmapStorage>(
        None, &p3d, &proj_s68a, &s68a_res, None,
    );
    assert!(
        hits_s68a.is_empty(),
        "point substitution S68A must not fire Source-B excision: {hits_s68a:?}"
    );

    // 5. SSOT helper rejects non-catalytic PrositeOfficial signatures.
    let non_cat = MatchedCatalogMotifDto {
        handle: "@ps00001".to_owned(),
        id: "PS00001".to_owned(),
        secondary_id: Some("ASN_GLYCOSYLATION".to_owned()),
        name: "N-glycosylation site".to_owned(),
        pattern: String::new(),
        category: MotifCategory::PrositeOfficial,
        category_label: "prosite_official".to_owned(),
        source: MotifCatalogSource::Prosite,
        description: String::new(),
        is_3di: false,
        high_frequency: false,
        spans: vec![cspan(10, 13)],
    };
    let prosite_active = MatchedCatalogMotifDto {
        handle: "@ps00146".to_owned(),
        id: "PS00146".to_owned(),
        secondary_id: Some("BETA_LACTAMASE_A".to_owned()),
        name: "Beta-lactamase class-A Active Site".to_owned(),
        pattern: String::new(),
        category: MotifCategory::PrositeOfficial,
        category_label: "prosite_official".to_owned(),
        source: MotifCatalogSource::Prosite,
        description: String::new(),
        is_3di: false,
        high_frequency: false,
        spans: vec![cspan(41, 56)],
    };
    assert!(!is_catalytic_or_prosite_active_site_motif(&non_cat));
    assert!(is_catalytic_or_prosite_active_site_motif(&prosite_active));
}

fn make_req2_scored_outcome(
    effect_class: MutationalEffectClass,
    verdict: FitnessVerdict,
    reference: ReferenceAnchor,
) -> FitnessEvalOutcome {
    FitnessEvalOutcome::Scored {
        summary: Box::new(ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: -4.70,
            delta_e_epistatic: 0.0,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            delta_e_total: -4.70,
            effect_class: Some(effect_class),
            reference_accession: Some("P62593".to_owned()),
            reference_pct_id: 99.6,
            struct3d_delta_e: Some(-2.10),
            evo_delta_e: Some(-4.70),
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
            top_stabilizing: Vec::new(),
            top_compensatory_pairs: Vec::new(),
        }),
        verdict,
        reference,
        aligned_cols_in_mature: 263,
        unblended_msa_indep: Some(-4.70),
        unblended_msa_total: Some(-4.70),
        stage2_guards: EffectClassStructuralGuards::default(),
        evo_fallback_skip: None,
    }
}

/// Req 2 (`INV-W15B-ACTIVE-SITE-CONFLICT-PARITY-2`):
/// Explicit-anchor `ActiveSiteDisruption` (deleterious verdict) emits `AuditConflictCode::ActiveSiteDisruption`
/// (`mutational_fitness = "conflict"`) without double-emitting `EvolutionaryFitnessDestabilizing`.
#[test]
fn wave15b_req2_active_site_disruption_conflict_parity() {
    let seq_res = parse_res(TEM1_MATURE_263);
    let chain = make_minimal_chain_dto(&seq_res);

    let explicit_active = make_req2_scored_outcome(
        MutationalEffectClass::ActiveSiteDisruption,
        FitnessVerdict::DeleteriousWarning,
        ReferenceAnchor::ExplicitParent {
            label: "P62593".to_owned(),
        },
    );
    let mut sink = DiagnosticSink::new();
    append_fitness_outcome_diagnostic(
        &chain,
        &explicit_active,
        crate::chain_eval::VaultDepthClass::DeepHomologOrMetagenomic,
        crate::chain_eval::AuditSuiteRequest::default(),
        Some("PVVEP08"),
        &mut sink,
    );
    let (conflicts, obs, skipped) = partition_check_emissions(sink.into_emissions());
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].code, AuditConflictCode::ActiveSiteDisruption);
    assert!(
        conflicts[0].message.contains("PVVEP08") && !conflicts[0].message.contains("PVVEP07"),
        "ACTIVE_SITE_DISRUPTION must cite active runtime VEP label: {}",
        conflicts[0].message
    );
    assert!(
        !obs.iter()
            .any(|o| o.code == AuditObservationCode::EvolutionaryFitnessDestabilizing),
        "must not double-emit EVOLUTIONARY_FITNESS_DESTABILIZING alongside ACTIVE_SITE_DISRUPTION"
    );
    assert!(skipped.is_empty());
    assert_eq!(
        conflict_ledger_modality(AuditConflictCode::ActiveSiteDisruption),
        AuditCheckModality::MutationalFitness
    );

    let mut report = ConstructAuditReportDto {
        chains: vec![chain],
        conflicts,
        observations: obs,
        skipped,
        ..ConstructAuditReportDto::default()
    };
    finalize_epistemic_ledger(
        &mut report,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::SingleConstructFull,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::default(),
        },
    );
    assert_eq!(report.detected_conflicts, 1);
    assert_eq!(
        report.audit_checks.mutational_fitness,
        AuditCheckStatus::Conflict
    );
    assert_ne!(
        report.audit_checks.cofactors_and_metals,
        AuditCheckStatus::Conflict,
        "apo non-metal enzyme ACTIVE_SITE_DISRUPTION must not pollute cofactors_and_metals"
    );
}

/// Req 2 negative controls: unanchored and neutral variants never emit `ACTIVE_SITE_DISRUPTION`.
#[test]
fn wave15b_req2_active_site_disruption_negative_controls() {
    let seq_res = parse_res(TEM1_MATURE_263);
    let chain = make_minimal_chain_dto(&seq_res);

    let unanchored_active = make_req2_scored_outcome(
        MutationalEffectClass::ActiveSiteDisruption,
        FitnessVerdict::DeleteriousWarning,
        ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: Some("P62593".to_owned()),
        },
    );
    let mut sink_un = DiagnosticSink::new();
    append_fitness_outcome_diagnostic(
        &chain,
        &unanchored_active,
        crate::chain_eval::VaultDepthClass::DeepHomologOrMetagenomic,
        crate::chain_eval::AuditSuiteRequest::default(),
        Some("PVVEP08"),
        &mut sink_un,
    );
    let (c_un, o_un, _) = partition_check_emissions(sink_un.into_emissions());
    assert!(c_un.is_empty());
    assert_eq!(o_un.len(), 1);
    assert_eq!(
        o_un[0].code,
        AuditObservationCode::EvolutionaryFitnessDestabilizing
    );

    let neutral = make_req2_scored_outcome(
        MutationalEffectClass::NearlyNeutral,
        FitnessVerdict::NeutralOrBeneficial,
        ReferenceAnchor::ExplicitParent {
            label: "P62593".to_owned(),
        },
    );
    let mut sink_neu = DiagnosticSink::new();
    append_fitness_outcome_diagnostic(
        &chain,
        &neutral,
        crate::chain_eval::VaultDepthClass::DeepHomologOrMetagenomic,
        crate::chain_eval::AuditSuiteRequest::default(),
        Some("PVVEP08"),
        &mut sink_neu,
    );
    let (c_neu, o_neu, _) = partition_check_emissions(sink_neu.into_emissions());
    assert!(c_neu.is_empty() && o_neu.is_empty());
}

/// Req 3 (`INV-W15B-ORGANELLE-TRANSIT-EPISTEMIC-SPLIT-3`):
/// Case A (`OTC` `PVTOPO01` `mTP`) emits cytosolic `ORGANELLE_TRANSIT_PEPTIDE_IN_CYTOSOLIC` +
/// `StripSignal` + `CLEAVAGE_CHECK_SKIPPED` (no `NON_SEC_SPI_LEADER_SKIPPED`) and keeps skips under
/// `Secreted`; Case B (`SOD2` curated overhang / `Unavailable`) emits ONLY skips with
/// non-contradictory prose, zero observation, and zero `StripSignal`; Case C ensures zero
/// observation codes end in `_CONFLICT` and maps `OrganelleLeaderCleavageWithheld` to `LeaderAndHost`.
#[test]
fn wave15b_req3_organelle_transit_epistemic_split() {
    assert!(
        AuditObservationCode::WIRE_NAMES
            .iter()
            .all(|name| !name.ends_with("_CONFLICT")),
        "no AuditObservationCode may carry a misleading *_CONFLICT suffix"
    );
    assert_eq!(
        conflict_ledger_modality(AuditConflictCode::OrganelleTransitPeptideInCytosolic),
        AuditCheckModality::LeaderAndHost
    );
    assert_eq!(
        observation_ledger_modality(AuditObservationCode::OrganelleLeaderCleavageWithheld),
        AuditCheckModality::LeaderAndHost
    );

    let seq222 = "M".to_owned() + &"ALEK".repeat(55) + "A";
    let mut sod2 = make_minimal_chain_dto(&parse_res(&seq222));
    sod2.unmodeled_3d_spans = vec![cspan(1, 24)];
    let mut surf = default_surface_audit();
    surf.template_source = Some(StructureSource::WwPdb);
    sod2.surface_audit = Some(surf);

    let mito_bio = ChainBiologyClass {
        compartment_flags: CompartmentHintFlags::from_hint_strings(&["mitochondrion".to_owned()]),
        ..ChainBiologyClass::default()
    };

    // Case A under Secreted keeps NON_SEC_SPI_LEADER_SKIPPED + CLEAVAGE_CHECK_SKIPPED (zero conflict).
    let otc_sec = TestDiagFixtureSpec::new(&sod2)
        .intent(ConstructCompartmentIntent::Secreted)
        .pvtopo_leader(PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
            signal: PvTopoSortingSignal {
                kind: TopoSortingKind::Mtp,
                cleavage_end0: 32,
            },
            posterior: 0.94,
        })
        .emit();
    assert_has_code(
        &otc_sec,
        AuditSkippedCode::NonSecSpiLeaderSkipped,
        "OTC Secreted",
    );
    assert_has_code(
        &otc_sec,
        AuditSkippedCode::CleavageCheckSkipped,
        "OTC Secreted",
    );
    assert_no_code(
        &otc_sec,
        AuditConflictCode::OrganelleTransitPeptideInCytosolic,
        "OTC Secreted must not fire cytosolic conflict",
    );

    // Case B (EvaluatedNoNonSecSpiLeader AND Unavailable) abstains cleanly with non-contradictory prose.
    for (label, ev) in [
        (
            "SOD2_EvaluatedNoLeader",
            PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader,
        ),
        ("SOD2_Unavailable", PvTopoLeaderEvidence::Unavailable),
    ] {
        let diags = TestDiagFixtureSpec::new(&sod2)
            .intent(ConstructCompartmentIntent::Cytosolic)
            .biology(mito_bio)
            .pvtopo_leader(ev)
            .emit();
        let skip = diags
            .iter()
            .find(|d| d.code == AuditSkippedCode::NonSecSpiLeaderSkipped)
            .unwrap_or_else(|| panic!("{label}: must emit NON_SEC_SPI_LEADER_SKIPPED"));
        assert!(
            skip.message
                .contains("may contain an unmodeled organelle transit peptide")
                && skip.message.contains("uncleaved input"),
            "{label}: non-contradictory abstention prose expected: {}",
            skip.message
        );
        assert_has_code(&diags, AuditSkippedCode::CleavageCheckSkipped, label);
        assert_no_code(
            &diags,
            AuditObservationCode::OrganelleLeaderCleavageWithheld,
            label,
        );
        assert_no_code(
            &diags,
            AuditConflictCode::OrganelleTransitPeptideInCytosolic,
            label,
        );
        assert!(
            diags
                .iter()
                .all(|d| d.action_kind != Some(DiagnosticActionKind::StripSignal)),
            "{label}: must emit zero StripSignal actions"
        );
    }
}

/// Req 4 (`INV-W15B-MATURE-APO-COVERAGE-AUTHORITY-4`):
/// `MFA_LYZ` (`214 aa`, 85-aa yeast `MFα` leader + 129-aa Lysozyme mapped 100% to `1.04 Å 2NWD_X`,
/// Kex2 cleavage `active_mature_span = 86..=214`) achieves `HighResApoAuthority`, matching
/// `lyz_mature` (`129/129`), while uncleaved `MFA_LYZ` (`129/214 = 60%`) and genuinely partial
/// mature cargo (`80/129 = 62%`) stay `ExpPdbCoverageAuthority::None`.
#[test]
fn wave15b_req4_mfa_lyz_post_kex2_apo_crystal_coverage_authority() {
    let mature_129 = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL";
    assert_eq!(mature_129.len(), 129);
    let mfa_85 =
        "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKR";
    assert_eq!(mfa_85.len(), 85);
    let full_214 = format!("{mfa_85}{mature_129}");
    assert_eq!(full_214.len(), 214);

    let p3d = Arc::new(build_synthetic_folded_p3d("2NWD_X", mature_129));
    let full_res = parse_res(&full_214);
    let modality = Domain3dModality::ExperimentalAtomic {
        tier: ExpAtomicTier::ApoNegativeCapable(PocketOccupancyAuthority::ApoUnoccupied),
        heteromeric: false,
    };
    let make_dom = |tpl: &Arc<PrecomputedCluster3d>| ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(cspan(1, 214)),
        residue_map: DomainResidueMap::contiguous(0, 214),
        template: Arc::clone(tpl),
        projection: AtomConstructProjection::build(tpl, &full_res),
        vetted_cofactor_contacts: SortedU16ContactsBuf::default(),
        vetted_metal_atom_contacts: SortedU16ContactsBuf::default(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        modality,
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
        exp_pdb_cofactor_census:
            crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
    };
    let dom = make_dom(&p3d);

    // Cleaved Kex2 active mature span 86..=214 -> 129/129 = 100% -> HighResApoAuthority.
    let auth_cleaved = ChainStructuralModel::compute_exp_pdb_authority(
        std::slice::from_ref(&dom),
        214,
        Some(cspan(86, 214)),
    );
    assert_eq!(auth_cleaved, ExpPdbCoverageAuthority::HighResApoAuthority);

    // Uncleaved precursor (active_mature_span = None) -> 129/214 = 60% < 70% -> None.
    let auth_uncleaved =
        ChainStructuralModel::compute_exp_pdb_authority(std::slice::from_ref(&dom), 214, None);
    assert_eq!(auth_uncleaved, ExpPdbCoverageAuthority::None);

    // Genuinely partial mature cargo (only 80/129 = 62% mapped) stays None.
    let partial_p3d = Arc::new(build_synthetic_folded_p3d("2NWD_PART", &mature_129[..80]));
    let partial_dom = make_dom(&partial_p3d);
    let auth_partial = ChainStructuralModel::compute_exp_pdb_authority(
        std::slice::from_ref(&partial_dom),
        214,
        Some(cspan(86, 214)),
    );
    assert_eq!(auth_partial, ExpPdbCoverageAuthority::None);
}

/// Req 5 (`INV-W15B-UNMODELED-3D-TM-EXCLUSION-5`):
/// Exact 1-based closed interval difference excludes TM helices from `LONG_UNMODELED_OR_DISORDERED_3D`
/// while preserving `>= 50 aa` soluble IDRs identically.
#[test]
fn wave15b_req5_tm_helices_excluded_from_long_unmodeled_3d_spans() {
    // 1. Multi-pass TM segment 1..=100 containing 3 TM helices leaves only < 50 aa loops -> empty.
    let multipass_tms = vec![cspan(10, 31), cspan(42, 63), cspan(74, 95)];
    let rem = filter_long_non_tm_unmodeled_3d_spans(&[cspan(1, 100)], &multipass_tms, 50);
    assert!(
        rem.is_empty(),
        "multi-pass TM unmodeled region must not be mislabeled as disordered: {rem:?}"
    );

    // 2. Interior TM helix splits 1..=120 into [1..=30] (30 aa, dropped) and [52..=120] (69 aa, kept).
    let split = filter_long_non_tm_unmodeled_3d_spans(&[cspan(1, 120)], &[cspan(31, 51)], 50);
    assert_eq!(split, vec![cspan(52, 120)]);

    // 3. Soluble IDR with 0 TM spans is preserved identically.
    let soluble = filter_long_non_tm_unmodeled_3d_spans(&[cspan(1, 93)], &[], 50);
    assert_eq!(soluble, vec![cspan(1, 93)]);

    // 4. u16::MAX boundary and overlapping/unsorted TM spans never panic or wrap.
    let edge = filter_long_non_tm_unmodeled_3d_spans(
        &[cspan(u16::MAX - 80, u16::MAX)],
        &[
            cspan(u16::MAX - 25, u16::MAX),
            cspan(u16::MAX - 30, u16::MAX - 20),
        ],
        50,
    );
    assert_eq!(edge, vec![cspan(u16::MAX - 80, u16::MAX - 31)]);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Property test for `INV-W15B-UNMODELED-3D-TM-EXCLUSION-5`:
    /// Every emitted remainder span has length >= 50, is contained in an input unmodeled span,
    /// and has strictly zero overlap with any `TransmembraneHelix` span.
    #[test]
    fn prop_wave15b_req5_filtered_unmodeled_spans_never_overlap_tm(
        u_start in 1u16..=300u16,
        u_len in 1u16..=200u16,
        tm1_s in 1u16..=400u16,
        tm1_len in 15u16..=30u16,
        tm2_s in 1u16..=400u16,
        tm2_len in 15u16..=30u16,
    ) {
        let u_end = u_start.saturating_add(u_len.saturating_sub(1));
        let t1_e = tm1_s.saturating_add(tm1_len.saturating_sub(1));
        let t2_e = tm2_s.saturating_add(tm2_len.saturating_sub(1));
        let unmodeled = vec![cspan(u_start, u_end)];
        let tms = vec![cspan(tm1_s, t1_e), cspan(tm2_s, t2_e)];
        let out = filter_long_non_tm_unmodeled_3d_spans(&unmodeled, &tms, 50);
        for rem in &out {
            prop_assert!(rem.len_u16() >= 50);
            prop_assert!(rem.start_1based() >= u_start && rem.end_1based() <= u_end);
            for tm in &tms {
                prop_assert!(!rem.overlaps(*tm));
            }
        }
    }
}

fn make_hit(
    chain_id: u32,
    accession: &str,
    entity_sec_acc: &str,
    pct_id_1d: u8,
    cov_query: u8,
    tm_score: f32,
) -> P3dStructuralSearchHitDto {
    let matches_1d = u16::from(pct_id_1d).saturating_mul(250) / 100;
    P3dStructuralSearchHitDto {
        secondary_accession: Some(entity_sec_acc.to_owned()),
        pct_id_1d,
        cov_query,
        cov_target: cov_query,
        matches_1d,
        mismatches_1d: 250u16.saturating_sub(matches_1d),
        tm_score: Some(tm_score),
        ..make_pdb_hit(chain_id, accession, 250)
    }
}

fn build_homodimer_test_p3d(
    dir: &std::path::Path,
    seq: &str,
) -> StructureVaultReader<LocalP3dMmapStorage> {
    let p3d_path = dir.join("req6_homomer.p3d");
    let res = parse_res(seq);
    let base_atoms = synthesize_compact_globular_backbone(&res);
    let mut pw = StructureVaultWriter::new();
    for (acc, offset) in [
        ("5OHH_A", [0.0, 0.0, 0.0]),
        ("5OHH_B", [0.0, 5.5, 0.0]),
        ("1SOD_A", [0.0, 0.0, 0.0]),
        ("1SOD_B", [0.0, 5.5, 0.0]),
    ] {
        let chain_inp = TestP3dChainSpec::new(acc, seq)
            .resolution(1.8)
            .quality(36)
            .geometry(TestBackboneGeometry::CustomAtoms(shift_atoms(
                &base_atoms,
                offset,
            )))
            .build();
        pw.add_chain(chain_inp).expect("add homodimer chain");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap"))
        .expect("open p3d")
}

/// Req 6 (`INV-W15B-PURE-HOMOMER-PARALOG-GUARD-6`, Levy et al. 2008):
/// Pure-homomer (`CA2:CA2`) queries reject `< 80%`-ID paralog homodimers (`60%`, `79%` -> `NovelComplex`
/// with 0 shared assemblies) while admitting `>= 80%`-ID homodimers and preserving `< 80%`-ID heteromers.
#[test]
fn wave15b_req6_pure_homomer_paralog_complex_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let p3d = build_homodimer_test_p3d(tmp.path(), TEM1_MATURE_263);
    let res_a = parse_res(TEM1_MATURE_263);

    let seq_a = ParsedFastaChain {
        chain_id: 1,
        header: "A".to_owned(),
        raw_header: "A".to_owned(),
        residues: res_a.clone(),
        termini: SequenceTermini::BOTH_INTACT,
    };
    let seq_b = ParsedFastaChain {
        chain_id: 2,
        header: "B".to_owned(),
        raw_header: "B".to_owned(),
        residues: res_a,
        termini: SequenceTermini::BOTH_INTACT,
    };
    let seq_diff = ParsedFastaChain {
        chain_id: 2,
        header: "C".to_owned(),
        raw_header: "C".to_owned(),
        residues: parse_res(
            "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
        ),
        termini: SequenceTermini::BOTH_INTACT,
    };

    // 1. Pure homomer at 60% and 79% ID -> NovelComplex (0 shared assemblies).
    for low_id in [60u8, 79u8] {
        let mut csr = ChainStructuralHitCsr::with_chain_capacity(2);
        csr.push_chain_hits(vec![
            make_hit(1, "5OHH_A", "P00918", low_id, 95, 0.88),
            make_hit(2, "5OHH_B", "P00918", low_id, 95, 0.88),
        ]);
        csr.push_chain_hits(vec![
            make_hit(1, "5OHH_A", "P00918", low_id, 95, 0.88),
            make_hit(2, "5OHH_B", "P00918", low_id, 95, 0.88),
        ]);
        let ev = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_with_chain_ids(
            &[seq_a.clone(), seq_b.clone()],
            &csr,
            Some(&p3d),
            None,
            None,
            2,
        );
        assert_eq!(
            ev.novelty_status,
            ConstructNoveltyStatus::NovelComplex,
            "pure-homomer at {low_id}% ID (< 80%) must return NovelComplex"
        );
        assert!(ev.shared_pdb_assemblies.is_empty());
        assert!(ev.resolved_assembly_chains.is_empty());
    }

    // 2. Pure homomer at 80% ID -> HomologComplexKnown (admitted at exact VERIFIED_COCOMPLEX_MIN_PCT_ID).
    let mut csr_80 = ChainStructuralHitCsr::with_chain_capacity(2);
    csr_80.push_chain_hits(vec![
        make_hit(3, "1SOD_A", "P00441", 80, 95, 0.92),
        make_hit(4, "1SOD_B", "P00441", 80, 95, 0.92),
    ]);
    csr_80.push_chain_hits(vec![
        make_hit(3, "1SOD_A", "P00441", 80, 95, 0.92),
        make_hit(4, "1SOD_B", "P00441", 80, 95, 0.92),
    ]);
    let ev_80 = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_with_chain_ids(
        &[seq_a.clone(), seq_b],
        &csr_80,
        Some(&p3d),
        None,
        None,
        2,
    );
    assert_eq!(
        ev_80.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(ev_80.shared_pdb_assemblies.len(), 1);

    // 3. Heteromer (classes.len() == 2) at 60% ID remains HomologComplexKnown.
    let mut csr_het = ChainStructuralHitCsr::with_chain_capacity(2);
    csr_het.push_chain_hits(vec![make_hit(1, "1N8Z_A", "P62593", 60, 95, 0.85)]);
    csr_het.push_chain_hits(vec![make_hit(2, "1N8Z_B", "P61626", 60, 95, 0.85)]);
    let ev_het = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_with_chain_ids(
        &[seq_a, seq_diff],
        &csr_het,
        None,
        None,
        None,
        2,
    );
    assert_eq!(
        ev_het.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );
    assert_eq!(ev_het.shared_pdb_assemblies.len(), 1);
}

/// Req 7 (`INV-W15B-VEP-CITATION-SSOT-7`):
/// Runtime VEP citation helper emits `"PVVEP08"` when loaded, `"PVVEP07"` only when v7 is loaded,
/// and model-agnostic `"PVVEP"` when `None`/empty.
#[test]
fn wave15b_req7_vep_citation_ssot_never_hardcodes_pvvep07() {
    assert_eq!(format_vep_model_label(Some("PVVEP08")), "PVVEP08");
    assert_eq!(format_vep_model_label(Some("PVVEP07")), "PVVEP07");
    assert_eq!(format_vep_model_label(None), "PVVEP");
    assert_eq!(format_vep_model_label(Some("   ")), "PVVEP");

    let chain = make_minimal_chain_dto(&parse_res(TEM1_MATURE_263));
    let fitness_ptm = FitnessEvalOutcome::Scored {
        summary: Box::new(ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            delta_e_total: 0.0,
            effect_class: Some(MutationalEffectClass::CovalentPtmGap),
            reference_accession: Some("P42212".to_owned()),
            reference_pct_id: 99.5,
            struct3d_delta_e: None,
            evo_delta_e: None,
            fitness_source: Some(FitnessSource::Pvvep3dOnly),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
            top_stabilizing: Vec::new(),
            top_compensatory_pairs: Vec::new(),
        }),
        verdict: FitnessVerdict::NeutralOrBeneficial,
        reference: ReferenceAnchor::ExplicitParent {
            label: "P42212".to_owned(),
        },
        aligned_cols_in_mature: 230,
        unblended_msa_indep: None,
        unblended_msa_total: None,
        stage2_guards: EffectClassStructuralGuards::default(),
        evo_fallback_skip: None,
    };
    let mut sink = DiagnosticSink::new();
    append_fitness_outcome_diagnostic(
        &chain,
        &fitness_ptm,
        crate::chain_eval::VaultDepthClass::DeepHomologOrMetagenomic,
        crate::chain_eval::AuditSuiteRequest::default(),
        Some("PVVEP08"),
        &mut sink,
    );
    let (_, _, skipped) = partition_check_emissions(sink.into_emissions());
    assert_eq!(skipped.len(), 1);
    assert!(
        skipped[0].reason.contains("PVVEP08") && !skipped[0].reason.contains("PVVEP07"),
        "CovalentPtmGap skip must cite active runtime VEP label: {}",
        skipped[0].reason
    );
}

#[test]
fn wave15b_req7_tradeoff_observation_uses_active_vep_label() {
    let chain = make_minimal_chain_dto(&parse_res(TEM1_MATURE_263));
    let fitness_tradeoff = FitnessEvalOutcome::Scored {
        summary: Box::new(ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: 0.0,
            delta_e_epistatic: 0.0,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            delta_e_total: -0.25,
            effect_class: Some(MutationalEffectClass::NearlyNeutral),
            reference_accession: Some("P62593".to_owned()),
            reference_pct_id: 99.6,
            struct3d_delta_e: Some(1.40),
            evo_delta_e: None,
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
            top_stabilizing: Vec::new(),
            top_compensatory_pairs: Vec::new(),
        }),
        verdict: FitnessVerdict::NeutralOrBeneficial,
        reference: ReferenceAnchor::ExplicitParent {
            label: "P62593".to_owned(),
        },
        aligned_cols_in_mature: 263,
        unblended_msa_indep: None,
        unblended_msa_total: None,
        stage2_guards: EffectClassStructuralGuards::default(),
        evo_fallback_skip: None,
    };
    let defect = InternalConservationDefect {
        centroid_col_1based: 68,
        shannon_entropy_bits: 0.05,
        in_cofactor_contact: true,
        defect_kind: InternalDefectKind::Substituted,
        query_pos_1based: ConstructPos1::new(68),
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_cluster_id: None,
    };
    let clade = CladeEvalOutcome::Audited {
        cluster_homologs: 120,
        neff: 50.0,
        aligned_pct_id: 99.6,
        aligned_span: Some(cspan(1, 263)),
        unaudited_segments: Vec::new(),
        tradeoff_signal: TradeoffConservationSignal::from_sorted_defects(&[defect]),
    };
    let mut sink_tr = DiagnosticSink::new();
    append_stability_function_tradeoff_diagnostic(
        &chain,
        &fitness_tradeoff,
        &clade,
        Some("PVVEP08"),
        &mut sink_tr,
    );
    let (_, obs_tr, _) = partition_check_emissions(sink_tr.into_emissions());
    assert_eq!(obs_tr.len(), 1);
    assert!(
        obs_tr[0].message.contains("PVVEP08 3D") && !obs_tr[0].message.contains("PVVEP07"),
        "STABILITY_FUNCTION_TRADEOFF must cite active runtime VEP label: {}",
        obs_tr[0].message
    );
}
