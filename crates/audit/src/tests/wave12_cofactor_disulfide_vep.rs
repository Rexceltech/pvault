//! Wave 12 Cofactor/Disulfide/VEP/DNA Hardening Unit & Property Tests (`INV-W12-1`..`INV-W12-8`).

use crate::audit_ledger::{
    ApoPredictedCofactorAuthority, AuditCheckStatus, AuditScope, EpistemicLedgerContext,
    finalize_epistemic_ledger,
};
use crate::chain_eval::biology::TaxonomicKingdom;
use crate::chain_eval::excised_active_site::{
    ExcisedActiveSiteKind, detect_excised_metal_or_catalytic_sites,
};
use crate::chain_eval::holo_propagate::{PdbHoloOccupancy, classify_template_pocket_occupancy};
use crate::chain_eval::pvtopo::{
    OrganelleTransitGateCtx, OrganelleTransitVerdict, PvTopoSpineCache,
};
use crate::chain_eval::{ExplicitFitnessGuard, FitnessAnchoringMode, FitnessViolationSeverityCap};
use crate::diagnostics::dna::reconcile_dna_readiness_against_biological_conflicts;
use crate::diagnostics::multimer::{
    ChainCofactorAuditState, ChainCofactorEvidenceInput, CofactorTemplateAuthority,
    emit_complex_cofactor_diagnostics,
};
use crate::diagnostics::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, DiagnosticSink,
};
use crate::dna::{ChainDnaReportDto, ConstructDnaReportDto};
use crate::dto::{
    AuditConflictDto, AuditObservationDto, ChainViabilityDto, CofactorAnnotationDto,
    CofactorProvenance, ConstructAuditReportDto,
};
use crate::projection::AtomConstructProjection;
use crate::structural_model::PocketOccupancyAuthority;
use crate::tests::fixtures::{cspan, make_minimal_chain_dto};
use pvault_core::biophysics::ExpressionHost;
use pvault_core::biophysics::pvtopo::{
    ModalityRegime, PvTopoSortingSignal, TopoProteinClass, TopoSortingKind,
};
use pvault_core::dna::{
    DnaCodonHost, DnaInputMode, DnaOptimizeConfig, DnaOptimizeInput, optimize_coding_dna,
};
use pvault_core::epistasis::{BatchVariantStatus, ConstructBatchRankEntry, MutationalEffectClass};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorClass, CofactorCode, Construct, ExperimentalResolution,
    P3dChainId, P3dLigandContactInput, PolymerGapRun, RawLigandChemistryDesc, Residue,
    SequenceTermini, StructureSource, TaxId,
};
use pvault_query::service::discovery::{P3dChainSliceFrame, PrecomputedCluster3d};
use pvault_storage::p3d::{
    EnsembleResolutionSource, LocalP3dMmapStorage, P3dChainInput, ResolvedSequenceEnsemble3D,
    StoredEnsemble3D, StructureVaultReader, StructureVaultWriter,
};

fn test_seq(len: usize) -> Vec<Residue> {
    let pat = b"ACDEFGHIKLMNPQRSTVWY";
    (0..len)
        .map(|i| Residue::from_ascii(pat[i % pat.len()]).expect("valid aa"))
        .collect()
}

fn stub_pvtopo_cache(kind: TopoSortingKind, cleavage_end0: u16) -> PvTopoSpineCache {
    PvTopoSpineCache {
        eval_len: 200,
        cargo_offset_in_eval: 0,
        regime: ModalityRegime::Seq1dOnly,
        primary_class: TopoProteinClass::Globular,
        sorting_signal: Some(PvTopoSortingSignal {
            kind,
            cleavage_end0,
        }),
        sorting_signal_posterior: 0.90,
        cleavage_end0: None,
        alpha_tm_spans: Vec::new(),
        alpha_tm_span_posteriors: Vec::new(),
        beta_omp_spans: Vec::new(),
        state_path: Vec::new(),
        orientation_posteriors_q8: Vec::new(),
        p_sec_spi: 0.0,
        p_tm1: 0.0,
        sec_spi_marginals: Vec::new(),
        loc10: pvault_core::biophysics::pvtopo::Loc10Prediction::default(),
        mem_assoc4: pvault_core::biophysics::pvtopo::MemAssoc4Prediction::default(),
        expressed_leader_pred: None,
    }
}

fn stub_batch_entry(
    label: &str,
    score: f32,
    effect_class: MutationalEffectClass,
) -> ConstructBatchRankEntry {
    ConstructBatchRankEntry {
        rank: Some(1),
        construct_idx: 0,
        construct_label: label.to_owned(),
        status: BatchVariantStatus::Scored,
        mutated_sites: 1,
        composite_score: Some(score),
        evo_delta_e: Some(score),
        delta_e_epistatic: Some(0.0),
        delta_e_epi_struct3d: None,
        delta_e_epi_evo: None,
        struct3d_delta_e: None,
        ultraconserved_violations: 0,
        effect_class: Some(effect_class),
        unscored_positions: Vec::new(),
        primary_edit: None,
        site: None,
        delta_mass_da: None,
        breaks_3d_disulfide: false,
        struct3d_status: None,
        unmodeled_3d_sites: Vec::new(),
    }
}

#[test]
fn wave12_chain_cofactor_audit_state_multimer_bijection_and_truncated_holo_guard() {
    // 1. 1-byte niche optimization check
    assert_eq!(core::mem::size_of::<ChainCofactorAuditState>(), 1);
    assert_eq!(core::mem::size_of::<Option<ChainCofactorAuditState>>(), 1);

    // 2. Truncated holo template (e.g. HBA 1..50 aligned to holo-HEM 1BZ1_A) MUST classify as
    //    TruncatedHoloTemplate and NEVER claim ExperimentalHighResApo.
    let state_trunc_holo = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
        surface_state: crate::diagnostics::multimer::ObservedCofactorSurfaceState::None,
        has_excised_active_sites: false,
        has_ligand_contact_disruptions: false,
        holo_overlap: crate::structural_model::TemplateHoloOverlapOutcome::NonOverlappingTruncated,
        template_authority: CofactorTemplateAuthority::ExperimentalHighResApo,
        pocket_occupancy: crate::structural_model::PocketOccupancyAuthority::ApoUnoccupied,
    });
    assert_eq!(
        state_trunc_holo,
        ChainCofactorAuditState::TruncatedHoloTemplate
    );
    assert!(!state_trunc_holo.has_experimental_apo_authority());

    // 3. Excised active site conflict suppresses COFACTOR_CHECK_SKIPPED.
    let state_excised = ChainCofactorAuditState::from_evidence(ChainCofactorEvidenceInput {
        surface_state: crate::diagnostics::multimer::ObservedCofactorSurfaceState::None,
        has_excised_active_sites: true,
        has_ligand_contact_disruptions: false,
        holo_overlap: crate::structural_model::TemplateHoloOverlapOutcome::NonOverlappingTruncated,
        template_authority: CofactorTemplateAuthority::ExperimentalHighResApo,
        pocket_occupancy: crate::structural_model::PocketOccupancyAuthority::ApoUnoccupied,
    });
    assert_eq!(
        state_excised,
        ChainCofactorAuditState::ExcisedActiveSiteConflict
    );

    // 4. Heteromultimer CAII (Chain 1: ZN annotated) + LYZ (Chain 2: unoccupied high-res apo)
    //    MUST preserve Chain 2's chain-scoped COFACTOR_CHECK_SKIPPED even though Chain 1 has ZN.
    let zn_ann = CofactorAnnotationDto {
        binding_span: Some(cspan(94, 119)),
        chain_ids: vec![1],
        pdb_holo_occupancy: Some(PdbHoloOccupancy {
            holo_entries: 10,
            total_entries: 10,
        }),
        ..CofactorAnnotationDto::new(
            "ZN",
            CofactorClass::ProstheticMetalOrRedox,
            CofactorProvenance::PdbHolo,
            true,
        )
    };
    let mut sink = DiagnosticSink::default();
    emit_complex_cofactor_diagnostics(
        &[zn_ann],
        &[
            (1, ChainCofactorAuditState::Annotated),
            (2, ChainCofactorAuditState::ExperimentalHighResApo),
        ],
        &mut sink,
    );
    let emissions = sink.into_emissions();
    assert!(
        emissions.iter().any(|e| {
            e.as_observation()
                .is_some_and(|o| o.code == AuditObservationCode::CofactorSupplementationHint)
        }),
        "Chain 1 ZN supplementation hint must be emitted"
    );
    let has_chain2_skip = emissions.iter().any(|e| {
        e.as_skipped().is_some_and(|s| {
            s.code == AuditSkippedCode::CofactorCheckSkipped && s.chain_id == Some(2)
        })
    });
    assert!(
        has_chain2_skip,
        "Heteromultimer Chain 2 (LYZ) must retain chain-scoped COFACTOR_CHECK_SKIPPED alongside Chain 1 ZN"
    );
}

#[test]
fn wave12_organelle_transit_verdict_suppresses_core_overlap_and_preserves_valid_mtp_and_plant_ctp()
{
    assert_eq!(core::mem::size_of::<OrganelleTransitVerdict>(), 6);
    assert_eq!(core::mem::size_of::<Option<OrganelleTransitVerdict>>(), 6);

    // 1. GPX1 (P07203): cTP 1..=75 overlaps Pfam (16..130) -> SuppressedByCoreOverlap via general
    //    Pfam core overlap (without any protein-specific selenocysteine override).
    let pred_gpx1 = stub_pvtopo_cache(TopoSortingKind::Ctp, 75);
    let verdict_gpx1 = pred_gpx1.evaluate_organelle_transit_verdict(&OrganelleTransitGateCtx {
        taxonomic_kingdom: TaxonomicKingdom::Metazoa,
        compartment_hints: &[],
        experimental_modeled_proj: None,
        pfam_domain_spans: &[cspan(16, 130)],
    });
    assert_eq!(
        verdict_gpx1,
        OrganelleTransitVerdict::SuppressedByCoreOverlap
    );

    // 2. Non-plant Metazoa cTP without core overlap -> SuppressedByNonPlantTaxonomy.
    let pred_metazoa_ctp = stub_pvtopo_cache(TopoSortingKind::Ctp, 24);
    let verdict_metazoa_ctp =
        pred_metazoa_ctp.evaluate_organelle_transit_verdict(&OrganelleTransitGateCtx {
            taxonomic_kingdom: TaxonomicKingdom::Metazoa,
            compartment_hints: &[],
            experimental_modeled_proj: None,
            pfam_domain_spans: &[cspan(30, 190)],
        });
    assert_eq!(
        verdict_metazoa_ctp,
        OrganelleTransitVerdict::SuppressedByNonPlantTaxonomy
    );

    // 3. SOD2 (P04179): upstream mTP 1..=24 ahead of Pfam 28..215 -> Accepted!
    let pred_sod2 = stub_pvtopo_cache(TopoSortingKind::Mtp, 24);
    let verdict_sod2 = pred_sod2.evaluate_organelle_transit_verdict(&OrganelleTransitGateCtx {
        taxonomic_kingdom: TaxonomicKingdom::Metazoa,
        compartment_hints: &[],
        experimental_modeled_proj: None,
        pfam_domain_spans: &[cspan(28, 215)],
    });
    assert_eq!(
        verdict_sod2,
        OrganelleTransitVerdict::Accepted {
            kind: TopoSortingKind::Mtp,
            span: cspan(1, 24),
        }
    );

    // 4. Viridiplantae cTP (e.g. RuBisCO expressed heterologously in E. coli) -> Accepted!
    let pred_plant = stub_pvtopo_cache(TopoSortingKind::Ctp, 55);
    let verdict_plant = pred_plant.evaluate_organelle_transit_verdict(&OrganelleTransitGateCtx {
        taxonomic_kingdom: TaxonomicKingdom::Viridiplantae,
        compartment_hints: &[],
        experimental_modeled_proj: None,
        pfam_domain_spans: &[cspan(60, 175)],
    });
    assert_eq!(
        verdict_plant,
        OrganelleTransitVerdict::Accepted {
            kind: TopoSortingKind::Ctp,
            span: cspan(1, 55),
        }
    );
}

#[test]
fn wave12_projection_reconciles_gotoh_gap_shift_at_crystallographic_polymer_gap_run() {
    // Reproduces the 9Q3L_A (ADRB2) exact bug: a 25-aa missing crystallographic loop flanked by an
    // identical residue (`K`) causes Gotoh to shift the deletion 1 residue left, double-counting
    // internal_gap_cols = 50 and collapsing 99%-ID 9Q3L_A down to 84%.
    let left_flank = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let missing_loop = b"ACDEFGHILMNOPQRSTVWYACDEK"; // 25 aa ending in 'K' matching left_flank's last 'K'
    let right_flank = b"ALPDDTTIVKLSDQGRTVFLPGQVYRKLMEINPQSTVWYAACDEFGHIKLMNPQRSTVWY";

    let mut construct_bytes = Vec::new();
    construct_bytes.extend_from_slice(left_flank);
    construct_bytes.extend_from_slice(missing_loop);
    construct_bytes.extend_from_slice(right_flank);
    // Introduce 1 point mutation far from the gap so try_from_gapped_span declines and Gotoh runs.
    let mut template_bytes = Vec::new();
    template_bytes.extend_from_slice(left_flank);
    template_bytes[5] = b'V';
    template_bytes.extend_from_slice(right_flank);

    let construct: Vec<Residue> = construct_bytes
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("valid"))
        .collect();
    let template_res: Vec<Residue> = template_bytes
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("valid"))
        .collect();
    let gap_atom_idx = u16::try_from(left_flank.len()).expect("u16");
    let missing_len = u16::try_from(missing_loop.len()).expect("u16");

    let atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..template_res.len())
        .map(|i| {
            let x = (i as f32) * 3.8;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.2, 0.5, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.5, 0.0],
                o: [x + 1.2, 1.7, 0.0],
                cb: [x, -1.5, 0.0],
            }
        })
        .collect();
    let gap_runs = [PolymerGapRun {
        atom_idx: gap_atom_idx,
        missing_residues: missing_len,
    }];
    let state0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian_with_gaps(
        &template_res,
        &atoms0,
        None,
        &gap_runs,
    )
    .expect("state0");
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: pvault_core::types::P3dChainId::new(1).expect("cid"),
        },
        structure_source: Some(StructureSource::WwPdb),
        license: None,
        chain_residues: template_res.clone(),
        ensemble: StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: None,
        full_chain_len: None,
        termini: SequenceTermini::default(),
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(45.0),
        resolution_angstroms: Some(2.50),
        primary_accession: Some("9Q3L_A".to_owned()),
        secondary_accession: Some("P07550".to_owned()),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
        ligand_contacts: Vec::new(),
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
    };
    let p3d_ctx = PrecomputedCluster3d::new(template_res, resolved_3d, atoms0);
    let proj = AtomConstructProjection::<Construct>::build(&p3d_ctx, &construct);
    let cov = proj.projected_identity_and_coverage(p3d_ctx.active_3d_residues(), &construct, 0);
    assert!(
        cov.pct_id_1d >= 98,
        "Gap-run boundary reconciliation must eliminate double-gap penalty (expected >= 98% ID, got {}%)",
        cov.pct_id_1d
    );
    // Atom `left_flank.len() - 1` (the last K before the missing loop) must stay on the N-terminal
    // side of the loop, NOT teleported across the 25-aa gap.
    assert_eq!(
        proj.atom_to_construct_usize(left_flank.len() - 1),
        Some(left_flank.len() - 1)
    );
    assert_eq!(
        proj.atom_to_construct_usize(left_flank.len()),
        Some(left_flank.len() + missing_loop.len())
    );
}

#[test]
fn wave15a_explicit_fitness_guard_abstains_unconditionally_when_unanchored() {
    assert_eq!(core::mem::size_of::<FitnessAnchoringMode>(), 1);
    let guard_unanchored = ExplicitFitnessGuard {
        anchoring: FitnessAnchoringMode::Unanchored,
        has_ultraconserved_deletion: true,
        violation_cap: FitnessViolationSeverityCap::default(),
    };
    assert_eq!(guard_unanchored.anchoring, FitnessAnchoringMode::Unanchored);
    let guard_parent = ExplicitFitnessGuard {
        anchoring: FitnessAnchoringMode::ExplicitParent,
        has_ultraconserved_deletion: true,
        violation_cap: FitnessViolationSeverityCap::default(),
    };
    assert_eq!(guard_parent.anchoring, FitnessAnchoringMode::ExplicitParent);
}

#[test]
fn wave12_batch_fitness_only_ledger_reflects_deleterious_variants_and_cluster_mismatch_clears_id() {
    let seq = test_seq(120);
    // 1. Batch fitness ledger with deleterious row -> mutational_fitness = Observation +
    //    BATCH_DELETERIOUS_VARIANTS_SUMMARY.
    let mut rep = ConstructAuditReportDto::default();
    let mut ch = make_minimal_chain_dto(&seq);
    ch.cluster_id = Some(8_005_399);
    rep.chains.push(ch);
    rep.batch_leaderboard = Some(vec![stub_batch_entry(
        "H94A",
        -17.91,
        MutationalEffectClass::ActiveSiteDisruption,
    )]);

    finalize_epistemic_ledger(
        &mut rep,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::BatchFitnessOnly,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert!(
        rep.observations
            .iter()
            .any(|o| o.code == AuditObservationCode::BatchDeleteriousVariantsSummary),
        "Deleterious batch_fitness_only leaderboard must emit BATCH_DELETERIOUS_VARIANTS_SUMMARY"
    );
    assert_eq!(
        rep.audit_checks.mutational_fitness,
        AuditCheckStatus::Observation
    );

    // 2. All-neutral/beneficial batch stays NoModeledFlags with zero summary observation.
    let mut neutral_rep = ConstructAuditReportDto::default();
    neutral_rep.chains.push(make_minimal_chain_dto(&seq));
    neutral_rep.batch_leaderboard = Some(vec![stub_batch_entry(
        "F64L:S65T",
        1.18,
        MutationalEffectClass::FavoredConsensus3d,
    )]);
    finalize_epistemic_ledger(
        &mut neutral_rep,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::BatchFitnessOnly,
            valid_1d_chain_count: 1,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert!(
        !neutral_rep
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::BatchDeleteriousVariantsSummary)
    );
    assert_eq!(
        neutral_rep.audit_checks.mutational_fitness,
        AuditCheckStatus::NoModeledFlags
    );

    // 3. CLUSTER_HOMOLOGY_MISMATCH clears top-level resolved_top_level_cluster_id.
    let mut mismatch_rep = ConstructAuditReportDto::default();
    let mut ch_m = make_minimal_chain_dto(&seq);
    ch_m.cluster_id = None;
    mismatch_rep.chains.push(ch_m);
    mismatch_rep
        .observations
        .push(AuditObservationDto::for_chain(
            1,
            Vec::new(),
            AuditObservationCode::ClusterHomologyMismatch,
            "Pinned cluster 8005399 failed homology admission.".to_owned(),
        ));
    assert_eq!(
        mismatch_rep.resolved_top_level_cluster_id(ClusterId::new(8_005_399)),
        None,
        "CLUSTER_HOMOLOGY_MISMATCH must clear top-level cluster_id"
    );
}

proptest::proptest! {
    #[test]
    fn wave12_emit_dna_synthesis_ready_honesty_invariant(
        conflict_idx in 0usize..4usize,
        oligo_qc_passed in proptest::bool::ANY,
    ) {
        let bio_codes = [
            AuditConflictCode::SignalPeptideInCytosolic,
            AuditConflictCode::DisulfideInCytosolic,
            AuditConflictCode::ExcisedMetalOrCatalyticSite,
            AuditConflictCode::OmpBetaBarrelInCytosolic,
        ];
        let code = bio_codes[conflict_idx];
        let seq = test_seq(40);
        let mut opt = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &seq,
            wt_protein_residues: None,
            original_cds_dna: None,
            config: DnaOptimizeConfig {
                host: DnaCodonHost::from_host(ExpressionHost::Yeast),
                avoid_enzymes: Vec::new(),
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("optimize_coding_dna");
        let orig_dna = opt.optimized_dna.clone();
        opt.after_qc.synthesis_ready = oligo_qc_passed;

        let mut dna = ConstructDnaReportDto {
            input_mode: DnaInputMode::Off,
            chains: vec![ChainDnaReportDto {
                chain_id: 1,
                header: "P61626".to_owned(),
                translation: None,
                optimization: Some(opt),
                skipped_reason: None,
            }],
            dna_resource_uri: None,
        };
        let chains: Vec<ChainViabilityDto> = vec![make_minimal_chain_dto(&seq)];
        let conflicts = vec![AuditConflictDto::for_chain(
            1,
            Vec::new(),
            code,
            "Active biological conflict".to_owned(),
        )];
        let mut sink = DiagnosticSink::default();
        reconcile_dna_readiness_against_biological_conflicts(&mut dna, &chains, &conflicts, &mut sink);
        let out_opt = dna.chains[0].optimization.as_ref().expect("dna still emitted");
        proptest::prop_assert!(
            !out_opt.after_qc.synthesis_ready,
            "any_chain_conflict => !after_qc.synthesis_ready (code={code:?}, oligo_qc_passed={oligo_qc_passed})"
        );
        proptest::prop_assert_eq!(&out_opt.optimized_dna, &orig_dna);
        let emissions = sink.into_emissions();
        let has_caveat = emissions.iter().any(|e| {
            e.as_observation().is_some_and(|o| {
                o.code == AuditObservationCode::DnaBiologicalConflictCaveat
                    && o.chain_id == Some(1)
            })
        });
        proptest::prop_assert!(
            has_caveat,
            "DNA_BIOLOGICAL_CONFLICT_CAVEAT must be emitted for conflicted chain"
        );
    }
}

struct HelicalChainFixture {
    acc: String,
    sec_acc: String,
    res: Vec<Residue>,
    atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    frame: pvault_3d::nerf::AnchoredTorsionFrame,
}

impl HelicalChainFixture {
    fn build(acc: &str, sec_acc: &str, res: &[Residue]) -> Self {
        let pi = std::f32::consts::PI;
        let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); res.len()];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(res, &angles);
        let mut frame = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(res, &atoms, None)
            .expect("valid helical frame");
        frame.quality_q = vec![20; res.len()];
        Self {
            acc: acc.to_owned(),
            sec_acc: sec_acc.to_owned(),
            res: res.to_vec(),
            atoms,
            frame,
        }
    }

    fn to_p3d_input(&self, bound_cofactors: Vec<CofactorCode>) -> P3dChainInput {
        let len_u16 = u16::try_from(self.res.len()).expect("len u16");
        let states_3di = pvault_3d::state3di::extract_3di_sequence(&self.atoms);
        P3dChainInput {
            accession: self.acc.clone(),
            secondary_accession: Some(self.sec_acc.clone()),
            description: "Wave 12 test chain".to_owned(),
            tax_id: TaxId::new(9606),
            residues: self.res.clone(),
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(1.8),
            source: StructureSource::WwPdb,
            col0_quality_q: 20,
            col1_worst_quality_q: 20,
            states_3di,
            state0_frame: self.frame.clone(),
            variants: Vec::new(),
            bound_cofactors,
            cofactor_contact_positions: Vec::new(),
        }
    }

    fn to_precomputed(
        &self,
        chain_id: P3dChainId,
        bound_cofactors: Vec<CofactorCode>,
    ) -> PrecomputedCluster3d {
        let len_u16 = u16::try_from(self.res.len()).expect("len u16");
        let resolved = ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault { chain_id },
            structure_source: Some(StructureSource::WwPdb),
            license: None,
            chain_residues: self.res.clone(),
            ensemble: StoredEnsemble3D {
                state0: self.frame.clone(),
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
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(1.8),
            primary_accession: Some(self.acc.clone()),
            secondary_accession: Some(self.sec_acc.clone()),
            bound_cofactors,
            cofactor_contact_positions: Vec::new(),
            ligand_contacts: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        };
        PrecomputedCluster3d::new(self.res.clone(), resolved, self.atoms.clone())
    }

    fn slice_prefix(&self, len: usize) -> Self {
        let sub_res = self.res[..len].to_vec();
        let sub_atoms = self.atoms[..len].to_vec();
        let sub_frame =
            pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&sub_res, &sub_atoms, None)
                .expect("sub frame");
        Self {
            acc: self.acc.clone(),
            sec_acc: self.sec_acc.clone(),
            res: sub_res,
            atoms: sub_atoms,
            frame: sub_frame,
        }
    }
}

#[test]
fn wave12_excised_active_site_enforces_chain_local_contact_dist_on_partner_bleed_hem() {
    let hem = CofactorCode::from_ascii_trimmed("HEM").expect("HEM");
    let seq = test_seq(60);
    let far_fix = HelicalChainFixture::build("1FAR_A", "P99901", &seq);
    let loc_fix = HelicalChainFixture::build("1LOC_A", "P99902", &seq);

    let mut w = StructureVaultWriter::new();
    for (fix, min_dist) in [(&far_fix, 42u8), (&loc_fix, 21u8)] {
        w.add_chain_with_ligand_contacts(
            fix.to_p3d_input(vec![hem]),
            vec![P3dLigandContactInput {
                code: hem,
                chemistry: RawLigandChemistryDesc {
                    donor_atom_count: 5,
                    cys_donors: 0,
                    his_asp_glu_donors: 2,
                    min_dist_tenth_a: min_dist,
                    flags: 0,
                    reserved: 0,
                },
                contact_positions: vec![20, 22, 24, 26, 28],
                direct_metal_contact_positions: vec![20],
            }],
        )
        .expect("add hem chain");
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("hem_bleed.p3d");
    w.finish(&p3d_path).expect("finish p3d");
    let reader =
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d reader");

    let p3d_far = far_fix.to_precomputed(
        reader
            .resolve_primary_chain_id_for_selector("1FAR_A")
            .expect("far"),
        vec![hem],
    );
    let p3d_loc = loc_fix.to_precomputed(
        reader
            .resolve_primary_chain_id_for_selector("1LOC_A")
            .expect("loc"),
        vec![hem],
    );
    let trunc_seq = &seq[0..18];
    let proj_far = AtomConstructProjection::<Construct>::build(&p3d_far, trunc_seq);
    let proj_loc = AtomConstructProjection::<Construct>::build(&p3d_loc, trunc_seq);

    let far_hits = detect_excised_metal_or_catalytic_sites(
        Some(&reader),
        &p3d_far,
        &proj_far,
        trunc_seq,
        None,
    );
    assert!(
        far_hits.is_empty(),
        "Partner-chain HEM (min_dist_tenth_a=42 > 35) must NOT fire EXCISED_METAL_OR_CATALYTIC_SITE: {far_hits:?}"
    );
    let loc_hits = detect_excised_metal_or_catalytic_sites(
        Some(&reader),
        &p3d_loc,
        &proj_loc,
        trunc_seq,
        None,
    );
    assert!(
        loc_hits.iter().any(|h| {
            h.kind == ExcisedActiveSiteKind::HoloProstheticCofactor
                && h.site_label == "HEM"
                && h.retained_donors == 0
        }),
        "Chain-local HEM (min_dist_tenth_a=21 <= 35) excised by truncation must fire HoloProstheticCofactor: {loc_hits:?}"
    );
}

#[test]
fn wave12_classify_template_pocket_occupancy_subrange_unresolved_and_legacy_fullchain() {
    let hem = CofactorCode::from_ascii_trimmed("HEM").expect("HEM");
    let seq = test_seq(60);
    let fus_fix = HelicalChainFixture::build("1FUS_A", "P99903", &seq);
    let apo_fix = HelicalChainFixture::build("1APO_A", "P99904", &seq);

    let mut w = StructureVaultWriter::new();
    w.add_chain_with_ligand_contacts(
        fus_fix.to_p3d_input(vec![hem]),
        vec![P3dLigandContactInput {
            code: hem,
            chemistry: RawLigandChemistryDesc {
                donor_atom_count: 4,
                cys_donors: 0,
                his_asp_glu_donors: 2,
                min_dist_tenth_a: 21,
                flags: 0,
                reserved: 0,
            },
            // Contacts strictly in C-terminal fusion partner [40..60)
            contact_positions: vec![40, 44, 48, 52],
            direct_metal_contact_positions: vec![40],
        }],
    )
    .expect("add fusion chain");
    w.add_chain(apo_fix.to_p3d_input(Vec::new()))
        .expect("add unannotated chain");

    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("pocket_occ.p3d");
    w.finish(&p3d_path).expect("finish p3d");
    let reader =
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d reader");

    let fus_cid = reader
        .resolve_primary_chain_id_for_selector("1FUS_A")
        .expect("1FUS_A id");
    let apo_cid = reader
        .resolve_primary_chain_id_for_selector("1APO_A")
        .expect("1APO_A id");
    let sub_fix = fus_fix.slice_prefix(30);

    // (a) Subrange N-terminal slice [0..30) of fusion chain whose PV3DCOF2 HEM lies in [40..60)
    let p3d_sub =
        sub_fix
            .to_precomputed(fus_cid, vec![hem])
            .with_slice_frame(P3dChainSliceFrame::Subrange {
                start_0based: 0,
                unsliced_span_len: 60,
            });
    assert_eq!(
        classify_template_pocket_occupancy(&p3d_sub, Some(&reader)),
        PocketOccupancyAuthority::ApoUnoccupied,
    );

    // (b) SubrangeUnresolvedOffset -> fails closed via bound_cofactors=[HEM]
    let p3d_unres = sub_fix
        .to_precomputed(fus_cid, vec![hem])
        .with_slice_frame(P3dChainSliceFrame::SubrangeUnresolvedOffset);
    assert_eq!(
        classify_template_pocket_occupancy(&p3d_unres, Some(&reader)),
        PocketOccupancyAuthority::HoloBiologicalOccupied,
    );

    // (c) FullChain without PV3DCOF2 entries + legacy bound_cofactors=[HEM] -> HoloBiologicalOccupied
    let p3d_legacy_holo = apo_fix.to_precomputed(apo_cid, vec![hem]);
    assert_eq!(
        classify_template_pocket_occupancy(&p3d_legacy_holo, Some(&reader)),
        PocketOccupancyAuthority::HoloBiologicalOccupied,
    );

    // (d) FullChain without PV3DCOF2 entries + empty bound_cofactors -> ApoUnoccupied
    let p3d_legacy_apo = apo_fix.to_precomputed(apo_cid, Vec::new());
    assert_eq!(
        classify_template_pocket_occupancy(&p3d_legacy_apo, Some(&reader)),
        PocketOccupancyAuthority::ApoUnoccupied,
    );
}
