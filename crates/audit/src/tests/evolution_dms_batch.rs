//! Domain 6: Clade Conservation (RW-12), DMS/Epistasis, Explicit Parent (RW-8), MPNN, PROSS/SERp Rescue, Orthologs & Batch Tests.

use super::super::chain_eval::PrecomputedChainSpine;
use super::super::rescue::build_single_sequence_clade_and_hoisted;
use super::super::surface_and_rescue::{AfdbDisorderTrack, PrecomputedChainSpineCore};
use super::super::*;
use super::fixtures::*;
use super::{TestDiagnosticItem, flatten_check_emissions};
use crate::chain_eval::frames::{CargoToExpressedFrame, ExpressedPolypeptide};
use crate::chain_eval::mpnn::{
    ChainMpnnCache, Mpnn3dOnlyEvalInput, try_evaluate_mpnn_3d_only_fitness_outcome,
};
use crate::chain_eval::outcomes::{CropDecision, FitnessVerdict};
use crate::chain_eval::{
    AlignedQueryBlock, CachedDomainTableEntry, ChainBiologyClass, ChainTopologyClass,
    CladeAlignmentStats, CladeEvalOutcome, DeepCladeEvidence, DomainCompleteness,
    DomainCoverSegment, DomainScopedFitnessGuards, DomainTableCacheRequest, FitnessAnchoringMode,
    FitnessEvalOutcome, FitnessScopeCandidate, FitnessUnanchoredGuard, FitnessViolationSeverityCap,
    InitiatorMet1Exemption, LinkerEvalOutcome, MultiDomainFitnessAccumulator,
    MultiDomainFitnessInput, ReferenceAnchor, RescueTrackOutcome, ResolvedSignalPeptide,
    SegmentPass2PolicyCtx, ShallowCladeReason, SurfaceCysEval, aligned_intervals_from_cols,
    build_buried_structured_core_centroid_states, build_multidomain_fitness_outcome,
    compute_mature_scored_span_and_count, detect_synthetic_initiator_m1_vs_ref,
    fused_sp_cys_cleavage_posterior, has_high_confidence_core_deletion, initial_potts_solve_policy,
    initial_primary_pool_pass2_policy, is_segment_non_globular_idr_or_sp_overhang,
    pre_reduce_multidomain_cluster_plans, resolve_fitness_scope, resolve_segment_pool_pass2_policy,
    strip_micro_islands_fixed_point,
};
use crate::chain_eval::{
    ComplexOptOutCollapseMask, DisulfideCytosolicActionPolicy, VaultDepthClass,
};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::crop_3d::{
    FourLayerCropInput, resolve_4layer_3d_soluble_core_crop, resolve_intent_crop_decision,
};
use crate::diagnostics::surface_and_evolution::{
    append_stability_function_tradeoff_diagnostic, format_pross_skip_message,
    format_top_violation_detail,
};
use crate::diagnostics::{
    CheckEmission, DiagnosticSink, emit_complex_opt_out_skipped_diagnostics,
    partition_check_emissions,
};
use crate::domak_3d::evaluate_construct_template_completeness;
use crate::dto::{
    AuditIssueSeverity, AuditPolicyContext, AuditTargetKind, ConstructColumnViolationDto,
    ConstructDefectKind, DomainAttributionDto, EpistasisResolutionInput, PdbSubunitMappingDto,
    ResolvedParentChain, ResolvedParentSource, SharedPdbAssemblyDto,
};
use crate::multimer::format_homolog_complex_novelty_note;
use crate::projection::AtomConstructProjection;
use crate::rescue::{ColloidalChargeGuard, ProssRescueAbstention, SerpRescueAbstention};
use crate::structural_model::{DomainResidueMap, DomainTopologySpan};
use crate::tests::fixtures::{
    RescueEval3dContext, StandaloneRescueInput,
    evaluate_standalone_3d_rescue_without_cluster_with_abstention,
    synthesize_colabfold_with_viability, test_stub_chain,
};
use crate::variants::{VariantProtectedCys, VariantSynthesisContext, synthesize_variant_panel};
use crate::{AuditSvc, ConstructAuditDefaults, ConstructAuditQuery, VaultAuditExt};
use pvault_3d::domak::{
    Domak3dInput, DomakTemplateCompleteness, detect_interior_dssp_sse_deletion,
};
use pvault_3d::mpnn::{
    MAX_MPNN_RESIDUES, MPNN_VOCAB_SIZE, MpnnConfig, MpnnModelKind,
    format::canonical_tensor_lengths, serialize_mpnn_weights,
};
use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::{
    DisulfideCysPairDto, ExposedFreeCysDto, PerResidue3dQuality, ProssRescueMutationDto,
    ProssRescueSource, SerpPatchDto,
};
use pvault_core::biophysics::{
    AaComposition, BayesianDecisionTier, BufferZoneVerdict, BuiltInFusionTagHit,
    BuiltInFusionTagKind, CleavageEvalOptions, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    EvidenceTrail, ExpressionHost, FusionTagTerminus, IsoelectricBufferAuditDto,
    MembraneNTermTopology, NTermSpVsTm1Posterior, ProtectedCoreAnchor,
    ResolvedSignalPeptide as CoreResolvedSp, SignalPeptideHmmPosterior, SignalPeptideProvenance,
    SolubleCoreCropDto, TopologySpanKind, classify_buffer_zone_ph74, compute_soluble_core_crop,
    evaluate_cleavage_and_mature_profile_with_options, evaluate_isoelectric_buffer_audit,
};
use pvault_core::epistasis::{
    BatchRankingMode, ColumnEpistasisCoupling, ColumnEpistasisReport, ConstructFitnessSummary,
    DmsWindowTarget, EpistasisColIndex, EpistasisCoordinateFrame, EpistasisGatingMode,
    FitnessScope, FitnessSource, GLOCAL_MIN_DOMAIN_LEN, MutationalEffectClass, PottsSolvePolicy,
    PottsSolverRegime, compute_pairwise_indel_consistent_identity,
};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, CentroidCol1, ClusterId, CofactorCode, ConstructPos0,
    FrameMaskRef, Percentage, PolypeptideSlice, Residue, SeqId, SequenceTermini, StructureSource,
    TopologyMode, VaultEntityKind,
};
use pvault_query::colabfold::{
    ChainQuery, PairedMsaQuery, ParalogPairingStrategy, VaultColabFoldExt,
};
use pvault_query::reader::{
    Centroid3dCoreState, CladeConservationProfile, ClusterSelector, ColumnConservationStats,
    FoldabilityTier, MsaHeaderFormat, VaultReader, VaultSearchExt, ViolationSeverityTier,
};
use pvault_query::service::discovery::{HoistedEpistasisBuildOptions, PrecomputedCluster3d};
use pvault_query::service::{
    ConstructRescueReportDto, EpistasisPoolPass2Policy, MpnnModelSet,
    SOLUBLE_MPNN_WEIGHTS_FILENAME, VaultService,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dChainInput;
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use roaring::RoaringBitmap;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::num::{NonZeroU16, NonZeroU32};
use std::path::Path;
use std::sync::Arc;

// =============================================================================
// Shared Domain-6 Helpers
// =============================================================================

type AuditMmapSvc<'a> = crate::AuditSvc<'a, LocalMmapStorage>;

const CANONICAL_ALPH: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

fn ideal_backbone(seq: &[Residue], phi_deg: f32, psi_deg: f32) -> Vec<BackboneResidueAtoms> {
    let deg = PI / 180.0;
    synthesize_ideal_backbone(seq, &vec![(phi_deg * deg, psi_deg * deg, PI); seq.len()])
}

fn synth_p3d(
    seq: &[Residue],
    atoms: Vec<BackboneResidueAtoms>,
    acc: &str,
    wwpdb: bool,
    q: Vec<u8>,
) -> PrecomputedCluster3d {
    let n = u16::try_from(seq.len()).unwrap_or(u16::MAX);
    let mut p = build_synthetic_precomputed_3d(seq, atoms, CanonicalSpan0::from_raw(0, n));
    p.resolved_3d.ensemble.state0.quality_q = q;
    p.resolved_3d.primary_accession = Some(acc.to_owned());
    p.resolved_3d.secondary_accession = None;
    p.resolved_3d.states_3di = None;
    if wwpdb {
        p.resolved_3d.structure_source = Some(StructureSource::WwPdb);
        p.resolved_3d.mean_plddt = None;
        p.resolved_3d.mean_b_factor = Some(18.0);
        p.resolved_3d.resolution_angstroms = Some(1.8);
    } else {
        p.resolved_3d.mean_plddt = Some(92);
    }
    p
}

fn synth_helix_p3d(seq: &[Residue], acc: &str, wwpdb: bool) -> PrecomputedCluster3d {
    synth_p3d(
        seq,
        ideal_backbone(seq, -60.0, -45.0),
        acc,
        wwpdb,
        vec![92u8; seq.len()],
    )
}

fn wwpdb_helix_p3d_chain(
    acc: &str,
    secondary: Option<&str>,
    seq: &str,
    cofactors: Vec<CofactorCode>,
    contacts: Vec<u16>,
) -> P3dChainInput {
    let res = parse_res(seq);
    let mut spec = TestP3dChainSpec::new(acc, seq)
        .geometry(TestBackboneGeometry::CustomAtoms(ideal_backbone(
            &res, -60.0, -45.0,
        )))
        .quality(92)
        .cofactors(cofactors, contacts);
    if let Some(sec) = secondary {
        spec = spec.secondary(sec);
    }
    spec.build()
}

fn diverse_seq(len: usize, seed: u64) -> String {
    (0..len)
        .map(|i| {
            let mix = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .rotate_left(19);
            CANONICAL_ALPH[usize::try_from(mix % 20).unwrap_or(0)] as char
        })
        .collect()
}

fn diverse_bytes(len: usize, seed: usize) -> Vec<u8> {
    let mut state = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            CANONICAL_ALPH[usize::try_from((state >> 32) % 20).unwrap_or(0)]
        })
        .collect()
}

fn flip_aa(base: &str, idxs: &[usize], a: u8, b: u8) -> String {
    let mut bytes = base.as_bytes().to_vec();
    for &i in idxs {
        bytes[i] = if bytes[i] == a { b } else { a };
    }
    String::from_utf8(bytes).expect("ascii")
}

fn open_full_length_vault(
    dir: &Path,
    name: &str,
    sto: &str,
    pvtax: Option<Arc<TaxPvtaxView>>,
) -> Arc<VaultReader<LocalMmapStorage>> {
    let path = dir.join(format!("{name}.pvault"));
    let mut w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        w.add_cluster(c)
    })
    .expect("parse sto");
    w.finish(&path).expect("finish vault");
    let mut reader =
        VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("reader");
    if let Some(tax) = pvtax {
        reader.set_taxonomy(tax);
    }
    Arc::new(reader)
}

fn audit_epistasis(svc: &VaultService<LocalMmapStorage>, fasta: &str) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(fasta);
    q.include_epistasis = true;
    svc.audit_construct(&q).expect("audit_construct")
}

fn audit_with_parent(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    parent: &str,
    include_epistasis: bool,
) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(fasta);
    q.parent = Some(parent);
    q.include_epistasis = include_epistasis;
    svc.audit_construct(&q).expect("audit_construct")
}

fn audit_cluster(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    cid: ClusterId,
) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(fasta);
    q.cluster_selector = Some(ClusterSelector::ById(cid));
    svc.audit_construct(&q).expect("audit_construct")
}

fn audited_clade(
    n: usize,
    neff: f32,
    aligned_pct_id: f32,
    violations: Vec<ConstructColumnViolationDto>,
) -> CladeEvalOutcome {
    CladeEvalOutcome::Audited {
        cluster_homologs: n,
        aligned_homologs: n,
        neff,
        aligned_pct_id,
        aligned_cols: 60,
        aligned_span: None,
        unaudited_segments: Vec::new(),
        violations,
    }
}

fn mk_viol(
    col1: u16,
    qpos1: Option<u16>,
    cons: &str,
    act: Option<&str>,
    defect: ConstructDefectKind,
    tier: ViolationSeverityTier,
) -> ConstructColumnViolationDto {
    ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(col1).expect("col1"),
        query_pos_1based: qpos1.map(cpos),
        conserved_residue: Residue::from_ascii(cons.as_bytes()[0]).expect("cons"),
        actual_residue: act.map(|a| Residue::from_ascii(a.as_bytes()[0]).expect("act")),
        defect_kind: defect,
        shannon_entropy_bits: 0.10,
        clade_occupancy: 0.95,
        in_cofactor_contact: false,
        severity_tier: tier,
        domain_attribution: None,
    }
}

fn run_clade_fit_diags(
    chain: &ChainViabilityDto,
    clade: &CladeEvalOutcome,
    fitness: &FitnessEvalOutcome,
) -> Vec<TestDiagnosticItem> {
    TestDiagFixtureSpec::new(chain)
        .vault_name(Some("sprot2503"))
        .biology(ChainBiologyClass::default())
        .clade(clade.clone())
        .fitness(fitness.clone())
        .pross(RescueTrackOutcome::NotRequested)
        .serp(RescueTrackOutcome::NotRequested)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit()
}

fn eval_mpnn_3d(
    mature_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    mpnn_models: &MpnnModelSet,
    explicit_parent: Option<&ResolvedParentChain>,
    cache: &mut ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues,
            mature_start_offset0: 0,
            p3d,
            mpnn_models,
            explicit_parent,
        },
        cache,
    )
}

fn stub_chain_with_id(chain_id: u32, header: &str, seq_len: usize) -> ChainViabilityDto {
    let mut ch = make_minimal_chain_dto(&vec![Residue::A; seq_len]);
    ch.chain_id = chain_id;
    ch.header = header.to_owned();
    ch.neff = Some(1.0);
    ch
}

fn append_tax_cluster(sto: &mut String, fam: &str, rows: &[(&str, &str, u32, &str)]) {
    let _ = writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID {fam}");
    for &(acc, desc, tid, _) in rows {
        let _ = writeln!(sto, "#=GS {acc} DE {desc} TaxID={tid}");
    }
    for &(acc, _, _, seq) in rows {
        let _ = writeln!(sto, "{acc} {seq}");
    }
    sto.push_str("//\n");
}

// =============================================================================
// Core Burial, Signal Peptide Posterior, OMP Action Policy & Ortholog Gates
// =============================================================================

fn make_compact_3d_bundle(seq: &[Residue], plddt: Vec<u8>) -> PrecomputedCluster3d {
    let mut atoms = ideal_backbone(seq, -57.0, -47.0);
    let offsets = [
        [5.2f32, 0.0, 0.0],
        [-5.2, 0.0, 0.0],
        [0.0, 5.2, 0.0],
        [0.0, -5.2, 0.0],
    ];
    for (layer, off) in offsets.iter().enumerate() {
        let start = (layer + 1) * 16;
        if start + 16 > seq.len() {
            break;
        }
        for k in 0..16 {
            let ref_at = atoms[k];
            let dst = &mut atoms[start + k];
            let shift = [
                ref_at.ca[0] + off[0] - dst.ca[0],
                ref_at.ca[1] + off[1] - dst.ca[1],
                ref_at.ca[2] + off[2] - dst.ca[2],
            ];
            for pt in [&mut dst.n, &mut dst.ca, &mut dst.c, &mut dst.o, &mut dst.cb] {
                pt[0] += shift[0];
                pt[1] += shift[1];
                pt[2] += shift[2];
            }
        }
    }
    let mut p = synth_p3d(seq, atoms, "AF-CORE-F1", false, plddt);
    p.resolved_3d.mean_plddt = Some(90);
    p
}

#[test]
fn wave3b_buried_core_mask_requires_dssp_hse_plddt_and_strict_bijection() {
    let seq = vec![Residue::A; 80];
    let states_high = build_buried_structured_core_centroid_states(
        &make_compact_3d_bundle(&seq, vec![90u8; 80]),
        &seq,
    );
    assert_eq!(states_high.len(), 80);
    let buried_central = states_high[2..14]
        .iter()
        .filter(|&&s| s == Centroid3dCoreState::StructuredBuried)
        .count();
    assert!(buried_central >= 4, "packed helix buried={buried_central}");

    let states_low = build_buried_structured_core_centroid_states(
        &make_compact_3d_bundle(&seq, vec![55u8; 80]),
        &seq,
    );
    assert!(states_low.iter().all(|&s| s == Centroid3dCoreState::None));

    let mut p3d_surface = make_compact_3d_bundle(&seq, vec![90u8; 80]);
    p3d_surface.atoms0 = ideal_backbone(&seq, -57.0, -47.0);
    let states_surface = build_buried_structured_core_centroid_states(&p3d_surface, &seq);
    assert!(!states_surface.contains(&Centroid3dCoreState::StructuredBuried));
    assert!(states_surface.contains(&Centroid3dCoreState::StructuredExposed));

    let mut p3d_mismatch = make_compact_3d_bundle(&seq, vec![90u8; 80]);
    p3d_mismatch.resolved_3d.chain_residues.clear();
    p3d_mismatch
        .rep_residues
        .extend_from_slice(&[Residue::A; 10]);
    assert!(build_buried_structured_core_centroid_states(&p3d_mismatch, &seq).is_empty());
}

#[test]
fn wave3b_ultraconserved_internal_deletion_promotes_effect_class_in_both_modes() {
    let mut viol = mk_viol(
        11,
        Some(10),
        "V",
        None,
        ConstructDefectKind::Deleted,
        ViolationSeverityTier::UltraconservedError,
    );
    viol.shannon_entropy_bits = 1.1;
    assert!(has_high_confidence_core_deletion(
        &[viol],
        FitnessAnchoringMode::ExplicitParent
    ));

    let mut neutral_acc = MultiDomainFitnessAccumulator::default();
    neutral_acc.push(&ConstructFitnessSummary {
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_pct_id: 96.0,
        ..ConstructFitnessSummary::default()
    });
    let mk_input = |anchoring, has_del, mature_len, acc_fitness| MultiDomainFitnessInput {
        any_evaluated: true,
        max_domain_neff: 25.0,
        aligned_pct_id: 96.0,
        mature_len,
        mature_fitness_aligned_cols: mature_len,
        scored_span: (mature_len > 0).then(|| cspan(1, 100)),
        unaudited_segments: &[],
        scope_guards: DomainScopedFitnessGuards::default(),
        primary_centroid_acc: Some("P62593".to_owned()),
        explicit_parent: None,
        mature_view: None,
        parent_exact: 0,
        parent_denom: 0,
        parent_scored_cols: 0,
        parent_scored_span: None,
        parent_m1_exempt: false,
        acc_fitness,
        unanchored_guard: FitnessUnanchoredGuard {
            anchoring,
            violation_cap: FitnessViolationSeverityCap::None,
            has_unanchored_impossible_site: false,
            has_unanchored_ultraconserved_deletion: has_del,
        },
    };
    for mode in [
        FitnessAnchoringMode::Unanchored,
        FitnessAnchoringMode::ExplicitParent,
    ] {
        let out = build_multidomain_fitness_outcome(mk_input(mode, true, 100, neutral_acc.clone()));
        assert_eq!(
            out.scored().and_then(|f| f.effect_class),
            Some(MutationalEffectClass::EvolutionarilyIntolerant)
        );
    }
    let zero_mature = build_multidomain_fitness_outcome(mk_input(
        FitnessAnchoringMode::ExplicitParent,
        false,
        0,
        MultiDomainFitnessAccumulator::default(),
    ));
    assert_eq!(zero_mature, FitnessEvalOutcome::NotApplicable);
}

#[test]
fn fused_sp_cys_posterior_blocks_retracted_proline_and_tm1_refuted_leaders() {
    let mk_hmm = |p_sp: f32, tail_p: f32| {
        let mut cdf = [0.0_f32; 65];
        cdf[20..=23].fill((p_sp - tail_p).clamp(0.0, p_sp));
        cdf[24..].fill(p_sp);
        SignalPeptideHmmPosterior {
            p_sp,
            p_tm1_anchor: (1.0 - p_sp).max(0.0),
            map_cleavage_pos: Some(20),
            cleavage_cdf_prefix: cdf,
        }
    };
    let mk_fused = |p_sp: f32| NTermSpVsTm1Posterior {
        p_sp,
        p_tm1_anchor: (1.0 - p_sp).max(0.0),
        p_cytosolic: 0.0,
        sp_bg_log_odds: 0.0,
        tm1_bg_log_odds: 0.0,
        sp_tier: if p_sp >= 0.50 {
            BayesianDecisionTier::ConfidentPositive
        } else {
            BayesianDecisionTier::ConfidentNegative
        },
        tm1_tier: BayesianDecisionTier::ConfidentNegative,
        map_cleavage_pos: Some(20),
        sp_evidence_terms: EvidenceTrail::new(),
        tm1_evidence_terms: EvidenceTrail::new(),
    };
    let core_sp = |has: bool, end: u16| CoreResolvedSp {
        has_signal_peptide: has,
        cleavage_end: end,
        provenance: SignalPeptideProvenance::Predicted,
    };
    let hmm_high = mk_hmm(0.95, 0.70);
    let fused_high = mk_fused(0.95);
    let absent = ResolvedSignalPeptide::Absent;
    assert_eq!(
        fused_sp_cys_cleavage_posterior(24, absent, core_sp(false, 0), &hmm_high, &fused_high),
        0.0
    );
    assert_eq!(
        fused_sp_cys_cleavage_posterior(24, absent, core_sp(true, 20), &hmm_high, &fused_high),
        0.0
    );

    let tm1_refuted = fused_sp_cys_cleavage_posterior(
        24,
        absent,
        core_sp(false, 0),
        &mk_hmm(0.65, 0.65),
        &mk_fused(0.10),
    );
    assert!(tm1_refuted <= 0.11, "expected <= 0.11, got {tm1_refuted}");

    let active = fused_sp_cys_cleavage_posterior(
        24,
        ResolvedSignalPeptide::Active {
            cleavage_pos: cpos(20),
        },
        core_sp(true, 20),
        &hmm_high,
        &fused_high,
    );
    assert!((active - 0.70).abs() < 1e-5, "expected ~0.70, got {active}");
}

fn test_bio_class(topology: ChainTopologyClass) -> ChainBiologyClass {
    ChainBiologyClass {
        topology,
        ..ChainBiologyClass::default()
    }
}

#[test]
fn omp_pross_copy_and_disulfide_policy() {
    let msg = format_pross_skip_message(
        &RescueTrackOutcome::Skipped(ProssRescueAbstention::OuterMembraneBetaBarrel),
        VaultDepthClass::DeepHomologOrMetagenomic,
        true,
    )
    .expect("OMP PROSS skip message");
    assert!(
        msg.contains("outer-membrane") && msg.contains("β-barrel") && msg.contains("lipid-facing")
    );

    let omp_bio = test_bio_class(ChainTopologyClass::OuterMembraneBetaBarrel);
    let sol_bio = test_bio_class(ChainTopologyClass::Globular);

    let mut ompa = test_stub_chain(1, "OmpA", 346);
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&ompa, omp_bio),
        DisulfideCytosolicActionPolicy::SuppressActionMembraneOrOmp
    );
    let mut tm_chain = test_stub_chain(2, "SingleTM", 200);
    tm_chain.tm_helices = 1;
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&tm_chain, sol_bio),
        DisulfideCytosolicActionPolicy::SuppressActionMembraneOrOmp
    );
    let mut sod1 = test_stub_chain(3, "SOD1", 154);
    sod1.compartment_hints = vec!["cytoplasm".to_owned()];
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&sod1, sol_bio),
        DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority
    );
    ompa.compartment_hints = vec!["secreted".to_owned()];
    assert_eq!(
        DisulfideCytosolicActionPolicy::classify(&ompa, sol_bio),
        DisulfideCytosolicActionPolicy::SwitchToSecreted
    );
}

#[test]
fn complex_cov_range_formatting() {
    let asm = SharedPdbAssemblyDto {
        pdb_id: "1FIN".to_owned(),
        subunit_mappings: vec![
            PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: "1FIN_A".to_owned(),
                pct_id_1d: 99,
                cov_query: 100,
                tm_score: 0.98,
            },
            PdbSubunitMappingDto {
                query_chain_id: 2,
                pdb_chain: "B".to_owned(),
                template_accession: "1FIN_B".to_owned(),
                pct_id_1d: 99,
                cov_query: 60,
                tm_score: 0.96,
            },
        ],
        max_pct_id_1d: 99,
        max_cov_query: 100,
        max_tm_score: 0.98,
    };
    let formatted = format_homolog_complex_novelty_note(1, &asm, "2/2 chains");
    assert!(formatted.contains("60..100% query coverage"), "{formatted}");
}

fn build_disordered_overhang_crop_fixture(
    seq_len: usize,
    folded_start_1b: usize,
    folded_end_1b: usize,
) -> (Vec<Residue>, SolubleCoreCropDto, PrecomputedChainSpine) {
    let pattern = b"AEKQSRNDTG";
    let residues: Vec<Residue> = (0..seq_len)
        .map(|i| Residue::from_ascii(pattern[i % pattern.len()]).expect("aa"))
        .collect();
    let atoms0 = synthesize_compact_globular_backbone(&residues);
    let mut p3d = build_synthetic_precomputed_3d(&residues, atoms0, None);
    let mut q = vec![35u8; seq_len];
    q[(folded_start_1b - 1)..folded_end_1b].fill(92);
    p3d.resolved_3d.ensemble.state0.quality_q = q;
    let core =
        PrecomputedChainSpineCore::build(PolypeptideSlice::full_length(&residues), Some(&p3d));
    let mut spine = PrecomputedChainSpine::empty_short_circuit(seq_len);
    spine.pre_resolved_3d = Some(Arc::new(p3d));
    spine.core = core;
    let base_crop = SolubleCoreCropDto {
        recommended_span: Some(cspan(1, u16::try_from(seq_len).expect("u16"))),
        ..empty_crop_dto()
    };
    (residues, base_crop, spine)
}

#[test]
fn partial_trim_stop_reason_transparency_all_anchor_classes() {
    let seq_len = 160usize;
    let (residues, base_crop, clean_spine) =
        build_disordered_overhang_crop_fixture(seq_len, 60, 110);
    let slice = PolypeptideSlice::full_length(&residues);
    let cargo_cleavage = evaluate_cleavage_and_mature_profile_with_options(
        slice,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let run_crop = |crop: SolubleCoreCropDto,
                    spine: &PrecomputedChainSpine,
                    clade: Option<&CladeConservationProfile>,
                    aligned: Option<&[Option<CentroidCol0>]>| {
        resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
            construct_slice: slice,
            intent: ConstructCompartmentIntent::Cytosolic,
            requested_host: ExpressionHost::Auto,
            taxonomic_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
            topology_class: ChainTopologyClass::Globular,
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            has_signal_peptide: false,
            base_crop: crop,
            pre_abstention_reason: None,
            spine,
            admitted_domains: &[],
            clade_profile: clade,
            aligned_query_cols: aligned,
            cargo_cleavage_profile: &cargo_cleavage,
        })
    };

    // 1. Clean folded-core trim (aa 60..=110) -> no "; halted before" noise
    let clean_out = run_crop(base_crop.clone(), &clean_spine, None, None);
    assert!(clean_out.crop.crop_applied && clean_out.crop.rationale.len() == 2);
    assert!(
        clean_out
            .crop
            .rationale
            .iter()
            .all(|l| !l.contains("halted before"))
    );

    // 2. Conserved MSA island (aa 30..=34)
    let (mut clade, _) = build_single_sequence_clade_and_hoisted(&residues);
    clade.neff = 60.0;
    for (idx, col) in clade.columns.iter_mut().enumerate() {
        (col.occupancy, col.shannon_entropy_bits) = if (29..34).contains(&idx) {
            (0.85, 0.80)
        } else {
            (0.05, 4.20)
        };
    }
    let aligned_cols: Vec<Option<CentroidCol0>> =
        (0..seq_len).map(CentroidCol0::try_from_usize).collect();
    let msa_out = run_crop(
        base_crop.clone(),
        &clean_spine,
        Some(&clade),
        Some(&aligned_cols),
    );
    assert!(
        msa_out.crop.rationale[0].contains("; halted before conserved MSA island (aa 30..=34)")
    );
    assert!(!msa_out.crop.rationale[1].contains("halted before"));

    // 3. Interchain interface anchor (aa 32) & cofactor pocket anchor (aa 128..=132)
    let (_, _, mut iface_spine) = build_disordered_overhang_crop_fixture(seq_len, 60, 110);
    iface_spine.quaternary_interface_mask.as_bool_mut_slice()[31] = true;
    iface_spine.cofactor_pocket_mask.as_bool_mut_slice()[129] = true;
    let iface_out = run_crop(base_crop.clone(), &iface_spine, None, None);
    assert!(
        iface_out.crop.rationale[0].contains("; halted before interchain interface anchor (aa 32)")
    );
    assert!(
        iface_out.crop.rationale[1]
            .contains("; halted before cofactor pocket anchor (aa 128..=132)")
    );

    // 4. Coiled-coil anchor (aa 30..=42) & corroborated 3D metal/disulfide anchor (aa 126..=132)
    let mut cc_crop = base_crop;
    cc_crop
        .topology_spans
        .push(topo_span(TopologySpanKind::CoiledCoil, 30, 42, 0.9));
    let (_, _, mut core_spine) = build_disordered_overhang_crop_fixture(seq_len, 60, 110);
    core_spine
        .core
        .anchors
        .push(ProtectedCoreAnchor::metal_cluster(
            126,
            132,
            u16::try_from(seq_len).expect("u16"),
        ));
    let cc_out = run_crop(cc_crop, &core_spine, None, None);
    assert!(cc_out.crop.rationale[0].contains("; halted before coiled-coil anchor (aa 30..=42)"));
    assert!(
        cc_out.crop.rationale[1]
            .contains("; halted before corroborated 3D metal/disulfide anchor (aa 126..=132)")
    );
}

// =============================================================================
// PR3: Unified FitnessEvalOutcome, Explicit Parent, Cofactor Knockout & Micro-Islands
// =============================================================================

fn build_deep_stockholm_with_members(
    fam_id: &str,
    fam_ac: &str,
    centroid: &str,
    named_members: &[(&str, &str)],
    n_homologs: usize,
) -> String {
    const ALPH: &[u8] = b"ADEFGHIKLMNPQRSTVWY";
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID {fam_id}\n#=GF AC {fam_ac}\n{fam_id}_CENTROID {centroid}\n"
    );
    for &(acc, seq) in named_members {
        let _ = writeln!(sto, "{acc} {seq}");
    }
    let bytes = centroid.as_bytes();
    for h in 0..n_homologs {
        let mut row = bytes.to_vec();
        for p in (4..row.len()).step_by(3) {
            if !matches!(p, 30 | 33 | 35 | 38 | 45) {
                row[p] = ALPH[(h * 5 + p * 7) % ALPH.len()];
            }
        }
        let _ = writeln!(
            sto,
            "{fam_id}_H{h:02}/1-{} {}",
            row.len(),
            std::str::from_utf8(&row).expect("utf8")
        );
    }
    sto.push_str("//\n");
    sto
}

#[test]
fn pr3_req1_mpnn_3d_only_structure_template_anchor_prose_and_wt_egfp_zero_fpr() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());

    let wt_egfp_str = diverse_seq(90, 76);
    let wt_egfp = parse_res(&wt_egfp_str);
    let crystal_6l27 = parse_res(&flip_aa(&wt_egfp_str, &[15, 30, 45, 60], b'W', b'G'));
    let p3d_6l27 = synth_helix_p3d(&crystal_6l27, "6L27_A", true);
    let mut cache = ChainMpnnCache::default();

    let outcome = eval_mpnn_3d(&wt_egfp, &p3d_6l27, &models, None, &mut cache).expect("wt outcome");
    assert!(matches!(
        outcome,
        FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            reference: ReferenceAnchor::StructureTemplate { template_acc: Some(ref acc) },
            ..
        } if acc == "6L27_A"
    ));
    assert_eq!(
        ReferenceAnchor::StructureTemplate {
            template_acc: Some("6L27_A".to_owned()),
        }
        .authority(),
        crate::chain_eval::AnchorAuthority::Unanchored
    );
    let chain = make_minimal_chain_dto(&wt_egfp);
    let diags = run_clade_fit_diags(&chain, &CladeEvalOutcome::NoCluster, &outcome);
    assert_no_code(
        &diags,
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        "wt egfp",
    );
    let skip_msg = &find_code(&diags, AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("skip")
        .message;
    assert!(
        skip_msg.contains("3D template '6L27_A'")
            && !skip_msg.contains("cluster centroid")
            && !skip_msg.contains("Hopf et al., 2017")
            && !skip_msg.contains("cluster_id")
    );

    let destab = FitnessEvalOutcome::scored_from_summary_with_anchor(
        ConstructFitnessSummary {
            mutated_positions: 2,
            delta_e_indep: -5.4,
            delta_e_total: -5.4,
            effect_class: Some(MutationalEffectClass::Destabilizing3d),
            reference_accession: Some("6L27_A".to_owned()),
            reference_pct_id: 97.8,
            mpnn_3d_delta_e: Some(-5.4),
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
            ..ConstructFitnessSummary::default()
        },
        ReferenceAnchor::StructureTemplate {
            template_acc: Some("6L27_A".to_owned()),
        },
    );
    let destab_diags = run_clade_fit_diags(&chain, &CladeEvalOutcome::NoCluster, &destab);
    let warn_msg = &find_code(
        &destab_diags,
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
    )
    .expect("warn")
    .message;
    assert!(
        warn_msg.contains("Template-referenced 3D structural fitness")
            && warn_msg.contains("3D template '6L27_A'")
            && warn_msg.contains("Dauparas et al., 2022; ProteinMPNN")
            && !warn_msg.contains("Parent-anchored")
            && !warn_msg.contains("cluster centroid")
            && !warn_msg.contains("Hopf et al., 2017")
    );
}

struct Pr3Req1MpnnFixture {
    models: Arc<MpnnModelSet>,
    full_parent_str: String,
    full_parent: Vec<Residue>,
    parent_obj: ResolvedParentChain,
    p3d_9c3n: PrecomputedCluster3d,
}

fn build_pr3_req1_mpnn_fixture(dir: &Path) -> Pr3Req1MpnnFixture {
    let models = write_tiny_mpnn_model(dir);
    let full_parent_str = diverse_seq(120, 101);
    let full_parent = parse_res(&full_parent_str);
    let parent_obj = ResolvedParentChain {
        label: "P01116".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "P01116".to_owned(),
        },
        residues: full_parent.clone(),
    };
    let crystal = parse_res(&flip_aa(
        &full_parent_str[20..100],
        &[5, 15, 25, 35, 45],
        b'A',
        b'L',
    ));
    let p3d_9c3n = synth_helix_p3d(&crystal, "9C3N_A", true);
    Pr3Req1MpnnFixture {
        models,
        full_parent_str,
        full_parent,
        parent_obj,
        p3d_9c3n,
    }
}

#[test]
fn pr3_req1_mpnn_3d_only_explicit_parent_cropped_wt_and_mut_prose() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let fx = build_pr3_req1_mpnn_fixture(tmp.path());
    let mut cache = ChainMpnnCache::default();

    // 1. Cropped WT [20..100] vs full parent on mutant crystal -> 0 mutations, ΔE = 0.0
    let cropped_wt = &fx.full_parent[20..100];
    let wt_sum = eval_mpnn_3d(
        cropped_wt,
        &fx.p3d_9c3n,
        &fx.models,
        Some(&fx.parent_obj),
        &mut cache,
    )
    .expect("wt")
    .scored()
    .expect("wt scored")
    .clone();
    assert_eq!(wt_sum.mutated_positions, 0);
    assert_eq!(wt_sum.delta_e_total, 0.0);
    assert_eq!(
        wt_sum.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(wt_sum.reference_accession.as_deref(), Some("P01116"));

    // 2. Cropped 2-mut vs parent + parent-anchored MPNN prose
    let cropped_mut = parse_res(&flip_aa(
        &fx.full_parent_str[20..100],
        &[10, 50],
        b'P',
        b'W',
    ));
    let mut fake_destab = eval_mpnn_3d(
        &cropped_mut,
        &fx.p3d_9c3n,
        &fx.models,
        Some(&fx.parent_obj),
        &mut cache,
    )
    .expect("mut")
    .scored()
    .expect("mut scored")
    .clone();
    assert_eq!(fake_destab.mutated_positions, 2);
    assert_eq!(fake_destab.reference_accession.as_deref(), Some("P01116"));
    assert_eq!(fake_destab.fitness_source, Some(FitnessSource::Mpnn3dOnly));
    fake_destab.delta_e_total = -4.2;
    fake_destab.effect_class = Some(MutationalEffectClass::Destabilizing3d);
    let destab_out = FitnessEvalOutcome::scored_from_summary_with_anchor(
        fake_destab,
        ReferenceAnchor::ExplicitParent {
            label: "P01116".to_owned(),
        },
    );
    let diags = run_clade_fit_diags(
        &make_minimal_chain_dto(&cropped_mut),
        &CladeEvalOutcome::NoCluster,
        &destab_out,
    );
    let warn_msg = &find_code(&diags, AuditIssueCode::EvolutionaryFitnessDestabilizing)
        .expect("warn")
        .message;
    assert!(
        warn_msg.contains("Parent-anchored 3D structural fitness")
            && warn_msg.contains("parent 'P01116'")
            && warn_msg.contains("Dauparas et al., 2022; ProteinMPNN")
            && !warn_msg.contains("cluster centroid")
            && !warn_msg.contains("Hopf et al., 2017")
    );
}

#[test]
fn pr3_req1_mpnn_3d_only_cropped_insertion_and_unmodeled_fail_closed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let fx = build_pr3_req1_mpnn_fixture(tmp.path());
    let mut cache = ChainMpnnCache::default();

    // 3. Internal insertion scores ΔE < 0; unmodeled tail-only mutation fails closed to None
    let mut inserted = fx.full_parent[20..100].to_vec();
    inserted.splice(40..40, [Residue::G, Residue::S, Residue::G]);
    let ins_sum = eval_mpnn_3d(
        &inserted,
        &fx.p3d_9c3n,
        &fx.models,
        Some(&fx.parent_obj),
        &mut cache,
    )
    .expect("ins")
    .scored()
    .expect("ins scored")
    .clone();
    assert!(
        ins_sum.delta_e_total < 0.0,
        "insertion delta_e={}",
        ins_sum.delta_e_total
    );

    let tail_only_mut = parse_res(&flip_aa(&fx.full_parent_str, &[5], b'W', b'G'));
    assert!(
        eval_mpnn_3d(
            &tail_only_mut,
            &fx.p3d_9c3n,
            &fx.models,
            Some(&fx.parent_obj),
            &mut cache
        )
        .is_none()
    );
}

#[test]
fn pr3_req2_end_to_end_unanchored_cofactor_knockout_escalates_without_self_contradiction() {
    let wt_str = mutate_ascii(
        &diverse_seq(100, 62),
        &[(30, b'C'), (33, b'H'), (35, b'C'), (38, b'C')],
    );
    let sto = build_deep_stockholm_with_members(
        "P53_FAM",
        "PF00870.1",
        &wt_str,
        &[("P04637", &wt_str)],
        24,
    );
    let p3d_chain = wwpdb_helix_p3d_chain(
        "P53_FAM_CENTROID",
        Some("P04637"),
        &wt_str,
        vec![CofactorCode::from_ascii_trimmed("ZN").expect("zn")],
        vec![30, 33, 35, 38],
    );
    let svc = open_sto_p3d_vault_unwarmed(&sto, vec![p3d_chain]);

    let cropped_mut = mutate_ascii(&wt_str[15..85], &[(20, b'S'), (5, b'H')]);
    let rep = audit_epistasis(&svc, &cropped_mut);
    assert_eq!(rep.status, ConstructPreFlightStatus::Error);
    assert!(has_issue_sev(
        &rep.issues,
        AuditIssueCode::UltraconservedViolation,
        AuditIssueSeverity::Error
    ));
    if let Some(skip) = rep
        .checks
        .skipped
        .iter()
        .find(|s| s.code == AuditSkippedCode::EpistasisFitnessSkipped)
    {
        assert!(
            !skip
                .reason
                .contains("without confirmed active-site or buried-core defect")
        );
        assert!(skip.reason.contains("--parent") || skip.reason.contains("parent"));
    }

    assert_no_issue(
        &audit_fasta(&svc, &wt_str),
        AuditIssueCode::UltraconservedViolation,
        "exact WT",
    );

    let mut pseudo = wt_str.as_bytes().to_vec();
    pseudo[35] = b'S';
    for p in (0..100).step_by(3) {
        if p != 35 {
            pseudo[p] = if pseudo[p] == b'G' { b'A' } else { b'G' };
        }
    }
    let pseudo_str = String::from_utf8(pseudo).expect("utf8");
    assert_no_issue(
        &audit_fasta(&svc, &pseudo_str),
        AuditIssueCode::UltraconservedViolation,
        "pseudoenzyme",
    );
}

#[test]
fn pr3_req3_auto_epistasis_defaults_with_explicit_parent() {
    assert!(ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: None,
            target: AuditTargetKind::Sequence,
            has_explicit_max_active_cols: false,
            has_explicit_parent: true,
        }
    ));
    assert!(!ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: Some(false),
            target: AuditTargetKind::Sequence,
            has_explicit_max_active_cols: false,
            has_explicit_parent: true,
        }
    ));
}

#[test]
fn pr3_req3_polymorphic_parent_modes_and_validation() {
    let wt_a = diverse_seq(90, 11);
    let wt_b = diverse_seq(90, 22);
    let mut_a = flip_aa(&flip_aa(&wt_a, &[11], b'D', b'K'), &[60], b'H', b'W');
    let crystal_str = flip_aa(&wt_a, &[3, 18, 27, 34, 42, 51, 68, 79], b'A', b'V');
    let sto = format!(
        "{}{}",
        build_deep_stockholm_with_members("KRAS_FAM", "PF00071.1", &wt_a, &[("P01116", &wt_a)], 24),
        build_deep_stockholm_with_members(
            "PARTNER_FAM",
            "PF00072.1",
            &wt_b,
            &[("P02222", &wt_b)],
            24
        ),
    );
    let svc = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![
            wwpdb_helix_p3d_chain("9C3N_A", None, &crystal_str, Vec::new(), Vec::new()),
            wwpdb_helix_p3d_chain("6LU7_A", None, &wt_a, Vec::new(), Vec::new()),
        ],
    );

    let fasta_p = format!(">WT_KRAS\n{wt_a}");
    for (parent_str, expected_ref) in [
        ("P01116", "P01116"),
        ("6LU7_A", "6LU7_A"),
        (wt_a.as_str(), "explicit_parent"),
        (fasta_p.as_str(), "WT_KRAS"),
    ] {
        let rep = audit_with_parent(&svc, &mut_a, parent_str, true);
        let fit = rep.chains[0]
            .construct_fitness
            .as_ref()
            .expect("parent fitness");
        assert_eq!(fit.mutated_positions, 2, "parent={parent_str}");
        assert_eq!(fit.reference_accession.as_deref(), Some(expected_ref));
    }

    let hetero_tag_homomer = format!(">c1\nMGSSHHHHHHSSGENLYFQG{mut_a}\n>c2\nMWSHPQFEK{mut_a}");
    assert_eq!(
        audit_with_parent(&svc, &hetero_tag_homomer, "P01116", true)
            .chains
            .len(),
        2
    );

    let heteromer_q = format!(">A\n{mut_a}\n>B\n{wt_b}");
    let heteromer_p = format!(">P_A\n{wt_a}\n>P_B\n{wt_b}");
    let rep_het = audit_with_parent(&svc, &heteromer_q, &heteromer_p, true);
    assert_eq!(
        rep_het.chains[0]
            .construct_fitness
            .as_ref()
            .expect("f0")
            .mutated_positions,
        2
    );
    assert_eq!(
        rep_het.chains[1]
            .construct_fitness
            .as_ref()
            .expect("f1")
            .mutated_positions,
        0
    );

    let huge_parent = format!(">huge\n{}", "A".repeat(16_385));
    let homodimer_q = format!(">A1\n{mut_a}\n>A2\n{mut_a}");
    for (q_str, p_str) in [
        (mut_a.as_str(), "NO_SUCH_ACC_999"),
        (mut_a.as_str(), ">tiny\nACDEF"),
        (mut_a.as_str(), huge_parent.as_str()),
        (heteromer_q.as_str(), "P01116"),
        (mut_a.as_str(), heteromer_p.as_str()),
        (homodimer_q.as_str(), heteromer_p.as_str()),
    ] {
        let mut q = ConstructAuditQuery::new(q_str);
        q.parent = Some(p_str);
        assert!(
            svc.audit_construct(&q).is_err(),
            "expected err for parent={p_str}"
        );
    }
    assert!(
        audit_with_parent(&svc, &mut_a, "P02222", true).chains[0]
            .construct_fitness
            .is_none()
    );
}

#[test]
fn pr3_req3_cropped_full_symmetry_exact_member_and_raw_parent_batch_dms() {
    let centroid = diverse_seq(140, 303);
    let full_parent = flip_aa(&centroid, &[5, 6, 7, 8, 9, 10, 11], b'W', b'G');
    let sto = build_deep_stockholm_with_members(
        "SYM_FAM",
        "PF99303.1",
        &centroid,
        &[("P_FULL", &full_parent)],
        24,
    );
    let cropped_parent = &full_parent[30..115];
    let svc = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![wwpdb_helix_p3d_chain(
            "7CRP_A",
            None,
            cropped_parent,
            Vec::new(),
            Vec::new(),
        )],
    );

    let cropped_mut = flip_aa(cropped_parent, &[20], b'P', b'W');
    let rep_crop = audit_with_parent(&svc, &cropped_mut, "P_FULL", true);
    assert_eq!(
        rep_crop.chains[0]
            .construct_fitness
            .as_ref()
            .expect("crop fit")
            .mutated_positions,
        1
    );

    let rep_full_wt = audit_with_parent(&svc, &full_parent, "7CRP_A", true);
    let fit_full_wt = rep_full_wt.chains[0]
        .construct_fitness
        .as_ref()
        .expect("full WT DomainScoped");
    assert_eq!(fit_full_wt.mutated_positions, 0);
    assert_eq!(fit_full_wt.delta_e_total, 0.0);
    assert!(matches!(
        fit_full_wt.fitness_scope,
        Some(FitnessScope::DomainScoped { .. })
    ));
    assert_no_issue(
        &rep_full_wt,
        AuditIssueCode::UltraconservedViolation,
        "full WT vs cropped p3d",
    );

    let distinct_parent = flip_aa(&full_parent, &[50, 65], b'K', b'E');
    assert_eq!(
        audit_with_parent(&svc, &full_parent, "P_FULL", true).chains[0]
            .construct_fitness
            .as_ref()
            .expect("f")
            .mutated_positions,
        0
    );
    assert_eq!(
        audit_with_parent(&svc, &full_parent, &distinct_parent, true).chains[0]
            .construct_fitness
            .as_ref()
            .expect("f")
            .mutated_positions,
        2
    );

    let batch = vec![
        format!(">wt\n{distinct_parent}"),
        format!(">mut1\n{full_parent}"),
    ];
    let mut q_raw_batch = ConstructAuditQuery::new("");
    q_raw_batch.parent = Some(&distinct_parent);
    q_raw_batch.batch_construct_seqs = Some(&batch);
    q_raw_batch.dms_span = Some(cspan(40, 50));
    q_raw_batch.include_epistasis = true;
    let rep_raw_batch = svc
        .audit_construct(&q_raw_batch)
        .expect("raw parent batch+dms");
    assert!(rep_raw_batch.batch_leaderboard.is_some());
    assert_eq!(
        rep_raw_batch.dms_window.as_ref().expect("dms").window_cols,
        11
    );

    let mut q_combo = ConstructAuditQuery::new(&cropped_mut);
    q_combo.parent = Some(&distinct_parent);
    q_combo.batch_construct_seqs = Some(&batch);
    q_combo.include_epistasis = true;
    assert!(
        svc.audit_construct(&q_combo)
            .expect("combo batch")
            .batch_leaderboard
            .is_some()
    );
}

#[test]
fn pr3_req4_deletion_mixed_substitution_prose_and_2rh1_interior_micro_island_strip() {
    let chain = make_minimal_chain_dto(&parse_res(&diverse_seq(60, 44)));
    let v = |p, d| {
        let act = (d == ConstructDefectKind::Substituted).then_some("A");
        let mut x = mk_viol(
            p,
            Some(p),
            "W",
            act,
            d,
            ViolationSeverityTier::ConservativeWarning,
        );
        x.clade_occupancy = 0.98;
        x
    };
    for (viols, must_contain, must_omit) in [
        (
            vec![v(15, ConstructDefectKind::Deleted)],
            "conserved clade column deletion(s)",
            Some("substitution(s)"),
        ),
        (
            vec![
                v(15, ConstructDefectKind::Substituted),
                v(25, ConstructDefectKind::Deleted),
            ],
            "conserved clade column violation(s) (1 substitution(s), 1 deletion(s))",
            None,
        ),
        (
            vec![v(15, ConstructDefectKind::Substituted)],
            "conserved clade column substitution(s)",
            None,
        ),
    ] {
        let diags = run_clade_fit_diags(
            &chain,
            &audited_clade(30, 18.0, 96.0, viols),
            &FitnessEvalOutcome::NotApplicable,
        );
        let msg = &find_code(&diags, AuditIssueCode::ConservedColumnViolation)
            .expect("viol")
            .message;
        assert!(msg.contains(must_contain), "msg={msg}");
        if let Some(bad) = must_omit {
            assert!(!msg.contains(bad), "msg={msg}");
        }
    }

    let blk = |s1: u16, e1: u16, exact: usize| AlignedQueryBlock {
        s0: usize::from(s1) - 1,
        e0: usize::from(e1),
        exact_matches: exact,
    };
    let mut stripped = vec![blk(22, 203, 175), blk(296, 311, 5), blk(361, 426, 63)];
    strip_micro_islands_fixed_point(&mut stripped);
    assert_eq!(stripped.len(), 2);
    assert_eq!(
        (
            stripped[0].e0,
            stripped[1].s0,
            stripped[1].s0 - stripped[0].e0
        ),
        (203, 360, 157)
    );

    let mut preserved = vec![blk(22, 203, 175), blk(296, 311, 8), blk(361, 426, 63)];
    strip_micro_islands_fixed_point(&mut preserved);
    assert_eq!(preserved.len(), 3);
}

#[test]
fn pr3_req3_multidomain_explicit_parent_and_chimera_unrelated_domain_isolation() {
    let dom_a_cent = diverse_seq(75, 401);
    let dom_a_parent = flip_aa(
        &dom_a_cent,
        &[3, 9, 15, 21, 27, 33, 39, 45, 51, 57],
        b'V',
        b'I',
    );
    let dom_a_mut = flip_aa(&dom_a_parent, &[30], b'P', b'W');
    let dom_b_wt = diverse_seq(75, 402);
    let chimera = format!("{dom_a_mut}GGGGSGGGGSGGGGS{dom_b_wt}");
    let sto = format!(
        "{}{}",
        build_deep_stockholm_with_members(
            "DOM_A",
            "PF99401.1",
            &dom_a_cent,
            &[("P_DOMA", &dom_a_parent)],
            24
        ),
        build_deep_stockholm_with_members(
            "DOM_B",
            "PF99402.1",
            &dom_b_wt,
            &[("P_DOMB", &dom_b_wt)],
            24
        ),
    );
    let svc = open_sto_vault(&sto);
    let rep = audit_with_parent(&svc, &chimera, "P_DOMA", true);
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("Domain A fitness");
    assert_eq!(fit.reference_accession.as_deref(), Some("P_DOMA"));
    assert_eq!(fit.mutated_positions, 1);
    assert!(fit.reference_pct_id >= 95.0);
    assert!(!rep.issues.iter().any(|d| {
        d.code == AuditIssueCode::UltraconservedViolation
            && d.span.is_some_and(|sp| sp.start_1based() > 75)
    }));
}

#[test]
fn pr3_cr1_explicit_parent_domain_scoped_and_chimera_zero_mut_partner_isolation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());
    let dom1 = diverse_seq(80, 501);
    let full_parent = format!("{dom1}{}", diverse_seq(80, 502));
    let query_seq = flip_aa(&full_parent, &[19, 139], b'P', b'W');

    let sto1 =
        build_deep_stockholm_with_members("D1_FAM", "PF99501.1", &dom1, &[("P_D1", &dom1)], 24);
    let svc1 = open_sto_vault(&sto1);
    let rep = audit_with_parent(&svc1, &query_seq, &full_parent, true);
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("DomainScoped fitness");
    assert!(matches!(
        fit.fitness_scope,
        Some(FitnessScope::DomainScoped { .. })
    ));
    assert_eq!(fit.unscored_out_of_domain_positions, vec![cpos(140)]);
    assert_coherent(&rep, "DomainScoped explicit-parent");

    let p3d_d1 = synth_helix_p3d(&parse_res(&dom1), "8DOM1_A", true);
    let parent_obj = ResolvedParentChain {
        label: "FULL_P".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "FULL_P".to_owned(),
        },
        residues: parse_res(&full_parent),
    };
    let mut cache = ChainMpnnCache::default();
    let mpnn_sum = eval_mpnn_3d(
        &parse_res(&query_seq),
        &p3d_d1,
        &models,
        Some(&parent_obj),
        &mut cache,
    )
    .expect("mpnn")
    .scored()
    .expect("mpnn scored")
    .clone();
    assert!(matches!(
        mpnn_sum.fitness_scope,
        Some(FitnessScope::DomainScoped { .. })
    ));
    assert_eq!(mpnn_sum.unscored_out_of_domain_positions, vec![cpos(140)]);

    // Zero-mut parent domain in chimera immune to unanchored partner defect
    let dom_a = diverse_seq(75, 601);
    let dom_b_cent = diverse_seq(75, 602);
    let dom_b_orth = flip_aa(&dom_b_cent, &[35], b'P', b'W');
    let chimera = format!("{dom_a}GGGGSGGGGSGGGGS{dom_b_orth}");
    let sto2 = format!(
        "{}{}",
        build_deep_stockholm_with_members("CHIM_A", "PF99601.1", &dom_a, &[("P_DOMA", &dom_a)], 24),
        build_deep_stockholm_with_members("CHIM_B", "PF99602.1", &dom_b_cent, &[], 24),
    );
    let svc2 = open_sto_vault(&sto2);
    let rep2 = audit_with_parent(&svc2, &chimera, "P_DOMA", true);
    let fit2 = rep2.chains[0]
        .construct_fitness
        .as_ref()
        .expect("chimera fitness");
    assert_eq!(
        (
            fit2.mutated_positions,
            fit2.delta_e_total,
            fit2.effect_class
        ),
        (0, 0.0, Some(MutationalEffectClass::NearlyNeutral))
    );
    assert_no_issue(
        &rep2,
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        "chimera zero-mut",
    );
}

// =============================================================================
// PR4: Domain-Scoped Evolution (RW-12), Shallow Stabilization (RW-14) & Attribution (RW-20)
// =============================================================================

const GLOBULAR_CORE_A: &str = "EKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKAL";
const GLOBULAR_CORE_B: &str = "DPRWNFYHTCVMKLQAEIRSDYGNPTWLFKQVHEMRACIDNYKTPVWSFQELRHGADCKMNPQVYI";
const IDR_TAIL_55: &str = "GSGSGSQGPGSGSQGPGSGSGSQGPGSGSQGPGSGSGSQGPGSGSQGPGSGSGSQ";

#[test]
fn rw12_resolve_fitness_scope_enforces_glocal_floor_unaudited_and_multidomain_guards() {
    let glocal_min = usize::from(GLOCAL_MIN_DOMAIN_LEN);
    let un_seg = [cspan(1, 60)];
    let mk_cand =
        |aligned_cov_pct, mature_aligned_cols, scored_span, has_well_covered_annotated_domain| {
            FitnessScopeCandidate {
                aligned_cov_pct,
                mature_aligned_cols,
                scored_span: Some(scored_span),
                unaudited_segments: &[],
                has_well_covered_annotated_domain,
                excluded_globular_domain: false,
                has_sub_glocal_fitness_window: false,
            }
        };
    let cases: &[(FitnessScopeCandidate<'_>, Option<FitnessScope>)] = &[
        (
            FitnessScopeCandidate {
                excluded_globular_domain: true,
                has_sub_glocal_fitness_window: true,
                ..mk_cand(75.0, 40, cspan(1, 40), false)
            },
            Some(FitnessScope::WholeCargo),
        ),
        (
            mk_cand(60.84, glocal_min, cspan(51, 100), false),
            Some(FitnessScope::DomainScoped {
                scored_span: cspan(51, 100),
                cargo_coverage_pct: 60.8,
            }),
        ),
        (mk_cand(62.0, 49, cspan(20, 68), true), None),
        (mk_cand(44.4, 60, cspan(1, 60), false), None),
        (
            mk_cand(44.4, 60, cspan(1, 60), true),
            Some(FitnessScope::DomainScoped {
                scored_span: cspan(1, 60),
                cargo_coverage_pct: 44.4,
            }),
        ),
        (
            FitnessScopeCandidate {
                unaudited_segments: &un_seg,
                ..mk_cand(60.0, 60, cspan(61, 120), true)
            },
            None,
        ),
        (
            FitnessScopeCandidate {
                excluded_globular_domain: true,
                ..mk_cand(55.0, 60, cspan(1, 60), true)
            },
            None,
        ),
        (
            FitnessScopeCandidate {
                has_sub_glocal_fitness_window: true,
                ..mk_cand(55.0, 60, cspan(1, 120), true)
            },
            None,
        ),
    ];
    for (idx, (cand, expected)) in cases.iter().enumerate() {
        assert_eq!(resolve_fitness_scope(cand), *expected, "case {idx}");
    }
}

#[test]
fn rw12_internal_gap_chimera_splits_covered_intervals_while_tolerating_short_loop_and_idr() {
    let mk_cols = |gap_len: usize| -> Vec<Option<CentroidCol0>> {
        (0..66u16)
            .map(CentroidCol0::new)
            .chain(std::iter::repeat_n(None, gap_len))
            .chain((66..132u16).map(CentroidCol0::new))
            .collect()
    };

    let chimera_seq = parse_res(&format!(
        "{GLOBULAR_CORE_A}{GLOBULAR_CORE_B}{GLOBULAR_CORE_A}"
    ));
    let intervals = aligned_intervals_from_cols(Some(&mk_cols(66)), 0, 45);
    assert_eq!(intervals, vec![(0, 66), (132, 198)]);
    let (aligned_span, unaudited) =
        compute_aligned_span_and_unaudited_segments(&chimera_seq, Some((0, 198)), &intervals);
    assert_eq!(
        (aligned_span, unaudited),
        (Some(cspan(1, 198)), vec![cspan(67, 132)])
    );

    let idr_linked = parse_res(&format!("{GLOBULAR_CORE_A}{IDR_TAIL_55}{GLOBULAR_CORE_A}"));
    let idr_iv = aligned_intervals_from_cols(Some(&mk_cols(55)), 0, 45);
    let (_, idr_unaudited) = compute_aligned_span_and_unaudited_segments(
        &idr_linked,
        Some((0, idr_linked.len())),
        &idr_iv,
    );
    assert!(idr_unaudited.is_empty());

    let short_loop = parse_res(&format!(
        "{GLOBULAR_CORE_A}{}{GLOBULAR_CORE_A}",
        &GLOBULAR_CORE_B[..44]
    ));
    assert_eq!(
        aligned_intervals_from_cols(Some(&mk_cols(44)), 0, 45),
        vec![(0, short_loop.len())]
    );
}

#[test]
fn rw12_secreted_precursor_scored_span_decoupled_from_sp_and_crop_non_inflating() {
    let cols: Vec<Option<CentroidCol0>> = (0..86u16)
        .map(CentroidCol0::new)
        .chain(std::iter::repeat_n(None, 55))
        .collect();
    assert_eq!(
        compute_mature_scored_span_and_count(Some(&cols), 0, (21, 141)),
        (65, Some(cspan(22, 86)))
    );

    let scored = FitnessEvalOutcome::scored_with_aligned_cols(
        ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_total: -2.5,
            effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
            fitness_scope: Some(FitnessScope::DomainScoped {
                scored_span: cspan(22, 86),
                cargo_coverage_pct: 54.2,
            }),
            unscored_out_of_domain_positions: vec![cpos(120)],
            ..ConstructFitnessSummary::default()
        },
        ReferenceAnchor::ExplicitClusterCentroid { centroid_acc: None },
        65,
    );
    let cropped_clean = scored
        .for_cropped_span(cspan(22, 86))
        .scored()
        .expect("clean crop")
        .clone();
    assert_eq!(cropped_clean.fitness_scope, Some(FitnessScope::WholeCargo));
    assert!(cropped_clean.unscored_out_of_domain_positions.is_empty());

    let kept = scored
        .for_cropped_span(cspan(22, 125))
        .scored()
        .expect("wider crop")
        .clone();
    assert_eq!(kept.unscored_out_of_domain_positions, vec![cpos(120)]);
    assert!(
        matches!(kept.fitness_scope, Some(FitnessScope::DomainScoped { scored_span, .. }) if scored_span == cspan(22, 86))
    );

    assert_eq!(
        scored.for_cropped_span(cspan(90, 141)),
        FitnessEvalOutcome::NotApplicable
    );
    assert_eq!(
        scored.for_cropped_span(cspan(22, 65)),
        FitnessEvalOutcome::NotApplicable
    );
}

#[test]
fn rw12_small_tag_mat_s0_offset_and_bifurcated_fusion_rebasing() {
    let parent_mature = format!("{IDR_TAIL_55}{GLOBULAR_CORE_A}");
    let mut_mature = mutate_ascii(&parent_mature, &[(4, b'W')]);
    let prefix = "MGHHHHHHENLYFQGS";
    let full_tagged = parse_res(&format!("{prefix}{mut_mature}"));
    let parent_res = parse_res(&parent_mature);

    let expressed = ExpressedPolypeptide::new(PolypeptideSlice::full_length(&full_tagged));
    let cp = evaluate_cleavage_and_mature_profile_with_options(
        expressed.as_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let target_core =
        crate::chain_eval::frames::TargetCoreView::from_cleavage_profile(expressed, &cp)
            .expect("target core");
    assert!(usize::from(target_core.target_core_span().start_1based() - 1) >= 14);
    let scored_span = cspan(
        u16::try_from(prefix.len() + 56).expect("u16"),
        u16::try_from(prefix.len() + 121).expect("u16"),
    );
    assert_eq!(
        collect_unscored_out_of_domain_positions(target_core, &parent_res, scored_span),
        vec![cpos(u16::try_from(prefix.len() + 5).expect("u16"))]
    );

    let frame = CargoToExpressedFrame::from_fusion(
        Some(BuiltInFusionTagHit {
            kind: BuiltInFusionTagKind::Sumo,
            tag_label: "SUMO",
            protease_label: "Ulp1",
            terminus: FusionTagTerminus::NTerm,
            tag_span_1based: cspan(1, 100),
            scissile_cut_0based: 100,
            motif_recognition_end_0based: 100,
            cargo_span_1based: cspan(101, 221),
            identity_pct: 99,
        }),
        221,
    );
    let mut stage2 = crate::chain_eval::ChainHomologyStage2 {
        anchor: crate::chain_eval::ResolvedClusterAnchor::resolve(
            crate::chain_eval::ResolvedClusterAnchorSpec {
                annotations: crate::linkers_orthologs::ChainVaultAnnotations {
                    matched_accession: None,
                    matched_seq_id: None,
                    cluster_id: None,
                    family_name: None,
                    compartment_hints: Vec::new(),
                },
                raw_cofactor_hints: Vec::new(),
                clade_outcome: CladeEvalOutcome::Audited {
                    violations: Vec::new(),
                    cluster_homologs: 20,
                    aligned_homologs: 20,
                    neff: 12.0,
                    aligned_pct_id: 99.0,
                    aligned_cols: 66,
                    aligned_span: Some(cspan(56, 121)),
                    unaudited_segments: Vec::new(),
                },
                clade_profile: None,
                aligned_query_cols: None,
                hoisted_tuple: None,
                is_explicitly_anchored: true,
            },
        ),
        fitness_outcome: FitnessEvalOutcome::scored_with_aligned_cols(
            ConstructFitnessSummary {
                fitness_scope: Some(FitnessScope::DomainScoped {
                    scored_span: cspan(56, 121),
                    cargo_coverage_pct: 54.5,
                }),
                unscored_out_of_domain_positions: vec![cpos(5)],
                ..ConstructFitnessSummary::default()
            },
            ReferenceAnchor::ExplicitClusterCentroid { centroid_acc: None },
            66,
        ),
        domain_evo_cache: Vec::new(),
    };
    let mut stage3 = crate::chain_eval::ChainStructureStage3::default();
    frame.rebase_stage2_and_stage3(&mut stage2, &mut stage3);
    let rebased = stage2.fitness_outcome.scored().expect("rebased");
    assert_eq!(
        rebased.fitness_scope,
        Some(FitnessScope::DomainScoped {
            scored_span: cspan(156, 221),
            cargo_coverage_pct: 54.5
        })
    );
    assert_eq!(rebased.unscored_out_of_domain_positions, vec![cpos(105)]);
}

#[test]
fn rw14_shallow_cluster_near_exact_stabilization_and_tenant_isolation() {
    let wt_full = format!("{IDR_TAIL_55}{GLOBULAR_CORE_A}");
    let mut_full = mutate_ascii(&wt_full, &[(65, b'P')]);
    let shallow_cent = mutate_ascii(&wt_full, &[(65, b'P'), (70, b'D'), (75, b'K')]);
    let deep_cent = flip_aa(
        GLOBULAR_CORE_A,
        &[1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44],
        b'A',
        b'G',
    );

    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID ShallowFam\nUniRef100_A0A1234567 {shallow_cent}\n");
    for i in 1..3usize {
        let _ = writeln!(
            sto,
            "UniRef100_SHAL{i} {}",
            mutate_ascii(&shallow_cent, &[(80 + i, b'Q')])
        );
    }
    let gap55 = "-".repeat(IDR_TAIL_55.len());
    let _ = writeln!(
        sto,
        "//\n# STOCKHOLM 1.0\n#=GF ID DeepP53Fam\nUniRef100_A0A9999999 {gap55}{deep_cent}\nUniRef100_P04637 {wt_full}"
    );
    for i in 2..20usize {
        let _ = writeln!(
            sto,
            "UniRef100_DEEP{i:02} {gap55}{}",
            mutate_ascii(&deep_cent, &[(i % 60, b'T')])
        );
    }
    sto.push_str("//\n");

    let handle = open_sto_vault(&sto);
    let audit = AuditSvc(&handle.service);
    let wt_fasta = format!(">P53_WT\n{wt_full}\n");
    let mut_fasta = format!(">P53_MUT\n{mut_full}\n");
    let wt_rep = audit
        .audit_construct(&ConstructAuditQuery::new(&wt_fasta).with_vault_name("uniref30_2601"))
        .expect("wt");
    let mut_rep = audit
        .audit_construct(&ConstructAuditQuery::new(&mut_fasta).with_vault_name("uniref30_2601"))
        .expect("mut");
    assert_eq!(wt_rep.chains[0].cluster_id, mut_rep.chains[0].cluster_id);
    assert_eq!(wt_rep.chains[0].family_name.as_deref(), Some("DeepP53Fam"));

    let wt_fit = wt_rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("WT DomainScoped");
    assert!(matches!(
        wt_fit.fitness_scope,
        Some(FitnessScope::DomainScoped { .. })
    ));
    assert_eq!(
        (wt_fit.effect_class, wt_fit.delta_e_total),
        (Some(MutationalEffectClass::NearlyNeutral), 0.0)
    );
    assert!(wt_fit.unscored_out_of_domain_positions.is_empty());
    assert_coherent(&wt_rep, "WT DomainScoped");

    let mut tenant_bm = RoaringBitmap::new();
    let mut excluded_found = false;
    for raw_sid in 0u32..64u32 {
        if let Some(sid) = SeqId::new(raw_sid)
            && let Ok(acc) = handle.reader().metadata().get_accession(sid)
        {
            if acc == "UniRef100_P04637" {
                excluded_found = true;
            } else {
                tenant_bm.insert(raw_sid);
            }
        }
    }
    assert!(excluded_found);
    let mut iso_q = ConstructAuditQuery::new(&mut_fasta).with_vault_name("uniref30_2601");
    iso_q.candidate_seqs = Some(&tenant_bm);
    assert_eq!(
        audit.audit_construct(&iso_q).expect("isolated").chains[0]
            .family_name
            .as_deref(),
        Some("ShallowFam")
    );
}

#[test]
fn rw20_multidomain_secondary_violation_stamps_domain_attribution_and_rule38_bounds() {
    let dom1 = format!("{GLOBULAR_CORE_A}ELKAQIRWDVHYTFNMPESLKQAVWDIRHT");
    let dom2 = GLOBULAR_CORE_B;
    let query_seq = format!("{dom1}{}", mutate_ascii(dom2, &[(9, b'W')]));
    let expected_sec_pos = u16::try_from(dom1.len() + 10).expect("u16");

    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID PF_DOM1\nDOM1_00 {dom1}\n");
    for i in 1..18usize {
        let _ = writeln!(
            sto,
            "DOM1_{i:02} {}",
            mutate_ascii(&dom1, &[((i * 3) % 60, b'Q')])
        );
    }
    let _ = writeln!(sto, "//\n# STOCKHOLM 1.0\n#=GF ID PF_DOM2\nDOM2_00 {dom2}");
    for i in 1..18usize {
        let _ = writeln!(
            sto,
            "DOM2_{i:02} {}",
            mutate_ascii(dom2, &[(20 + (i % 40), b'S')])
        );
    }
    sto.push_str("//\n");

    let handle = open_sto_vault(&sto);
    let fasta = format!(">MULTI_2DOM\n{query_seq}\n");
    let rep = AuditSvc(&handle.service)
        .audit_construct(&ConstructAuditQuery::new(&fasta).with_vault_name("pfam_a"))
        .expect("multidomain audit");
    let ch = &rep.chains[0];
    assert_eq!(ch.family_name.as_deref(), Some("PF_DOM1"));
    let sec_viol = ch
        .violations
        .iter()
        .find(|v| v.query_pos_1based == Some(cpos(expected_sec_pos)))
        .expect("sec viol");
    let attr = sec_viol
        .domain_attribution
        .as_ref()
        .expect("domain_attribution");
    assert_eq!(attr.label, "PF_DOM2");
    assert_ne!(Some(attr.cluster_id.get()), ch.cluster_id);
    assert!(format_top_violation_detail(sec_viol, 1).contains(", domain PF_DOM2"));
    assert!(
        rep.issues
            .iter()
            .any(|d| d.message.contains(", domain PF_DOM2"))
    );
    assert_coherent(&rep, "RW-20");

    // Coherence Rule 38: valid DomainScoped + attribution vs out-of-bounds spans
    let mut c = test_stub_chain(1, "P53", 393);
    c.cluster_id = Some(41304);
    c.construct_fitness = Some(ConstructFitnessSummary {
        mutated_positions: 3,
        delta_e_indep: -2.4,
        delta_e_total: -2.4,
        effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
        fitness_scope: Some(FitnessScope::DomainScoped {
            scored_span: cspan(94, 292),
            cargo_coverage_pct: 60.8,
        }),
        unscored_out_of_domain_positions: vec![cpos(36), cpos(350)],
        ..ConstructFitnessSummary::default()
    });
    let mut v = mk_viol(
        2,
        Some(36),
        "L",
        Some("P"),
        ConstructDefectKind::Substituted,
        ViolationSeverityTier::CladeDivergenceInfo,
    );
    v.shannon_entropy_bits = 0.41;
    v.domain_attribution = Some(DomainAttributionDto {
        cluster_id: ClusterId::new(99999).expect("cid"),
        label: "PF18521".to_owned(),
    });
    c.violations.push(v);
    let mut rep38 = make_minimal_report(vec![c]);
    assert_coherent(&rep38, "Rule 38 valid");

    rep38.chains[0].construct_fitness = Some(ConstructFitnessSummary {
        fitness_scope: Some(FitnessScope::DomainScoped {
            scored_span: cspan(94, 500),
            cargo_coverage_pct: 60.8,
        }),
        ..ConstructFitnessSummary::default()
    });
    rep38.chains[0].violations[0].query_pos_1based = Some(cpos(500));
    let r38 = check_report_coherence(&rep38);
    assert!(
        r38.iter()
            .filter(|v| v.kind == CoherenceViolationKind::InvalidCoordinateSpan)
            .count()
            >= 2
    );
}

// =============================================================================
// PR5: Active-Site Caps, Buried SS Core Deletions & Stability-Function Tradeoff
// =============================================================================

fn mk_cofactor_violation(tier: ViolationSeverityTier) -> ConstructColumnViolationDto {
    let mut v = mk_viol(
        151,
        Some(150),
        "C",
        Some("S"),
        ConstructDefectKind::Substituted,
        tier,
    );
    v.shannon_entropy_bits = 0.32;
    v.clade_occupancy = 0.857;
    v.in_cofactor_contact = true;
    v
}

#[test]
fn pr5_active_site_defect_and_conserved_warning_effect_class_cap() {
    let stats = CladeAlignmentStats {
        aligned_cols: 190,
        aligned_pct_id: 96.0,
        cluster_homologs: 1559,
        aligned_homologs: 1559,
        aligned_neff: 181.9,
    };
    assert!(
        !CladeEvalOutcome::from_alignment(
            stats,
            vec![mk_cofactor_violation(
                ViolationSeverityTier::CladeDivergenceInfo
            )]
        )
        .has_confirmed_active_site_defect()
    );
    assert!(
        CladeEvalOutcome::from_alignment(
            stats,
            vec![mk_cofactor_violation(
                ViolationSeverityTier::ConservativeWarning
            )]
        )
        .has_confirmed_active_site_defect()
    );
    assert!(
        CladeEvalOutcome::from_alignment(
            stats,
            vec![mk_cofactor_violation(
                ViolationSeverityTier::UltraconservedError
            )]
        )
        .has_confirmed_active_site_defect()
    );

    let mk_input = |cap: FitnessViolationSeverityCap| {
        let mut acc = MultiDomainFitnessAccumulator::default();
        acc.push(&ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: 0.20,
            delta_e_epistatic: 0.40,
            delta_e_total: 0.60,
            effect_class: Some(MutationalEffectClass::Beneficial),
            reference_accession: Some("6LU7_A".to_owned()),
            reference_pct_id: 99.7,
            mpnn_3d_delta_e: Some(1.57),
            fitness_source: Some(FitnessSource::MsaPlusMpnn3d),
            ..ConstructFitnessSummary::default()
        });
        MultiDomainFitnessInput {
            any_evaluated: true,
            max_domain_neff: 45.0,
            aligned_pct_id: 99.7,
            mature_len: 306,
            mature_fitness_aligned_cols: 306,
            scored_span: Some(cspan(1, 306)),
            unaudited_segments: &[],
            scope_guards: DomainScopedFitnessGuards::default(),
            primary_centroid_acc: Some("6LU7_A".to_owned()),
            acc_fitness: acc,
            unanchored_guard: FitnessUnanchoredGuard {
                anchoring: FitnessAnchoringMode::ExplicitParent,
                violation_cap: cap,
                has_unanchored_impossible_site: false,
                has_unanchored_ultraconserved_deletion: false,
            },
            explicit_parent: None,
            mature_view: None,
            parent_exact: 0,
            parent_denom: 0,
            parent_scored_cols: 0,
            parent_scored_span: None,
            parent_m1_exempt: false,
        }
    };
    assert_eq!(
        build_multidomain_fitness_outcome(mk_input(FitnessViolationSeverityCap::ConservedWarning))
            .scored()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(
        build_multidomain_fitness_outcome(mk_input(FitnessViolationSeverityCap::None))
            .scored()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::Beneficial)
    );
}

fn build_compact_helix_bundle(n: usize) -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let seq = vec![Residue::A; n];
    let mut atoms = ideal_backbone(&seq, -57.0, -47.0);
    let seg = 25usize;
    for s in 0..(n / seg) {
        let lo = s * seg;
        let hi = (lo + seg).min(n);
        let base = atoms[lo].ca;
        let d = [
            ((s % 2) as f32) * 5.2 - base[0],
            ((s / 2) as f32) * 5.2 - base[1],
            -base[2],
        ];
        let shifted = shift_atoms(&atoms[lo..hi], d);
        atoms[lo..hi].copy_from_slice(&shifted);
    }
    (seq, atoms)
}

#[test]
fn pr5_internal_buried_ss_core_deletion_triggers_truncated_fold_while_intact_passes() {
    let n = 100usize;
    let (seq, atoms) = build_compact_helix_bundle(n);
    let plddts = vec![92u8; n];
    let quality = PerResidue3dQuality::PredictedPlddt(&plddts);
    let run = |map: &[Option<ConstructPos0>], q_res: &[Residue]| {
        detect_interior_dssp_sse_deletion(&Domak3dInput {
            atoms: &atoms,
            residues: Some(&seq),
            quality,
            gap_runs: &[],
            atom_to_construct: map,
            construct_len: q_res.len(),
            construct_residues: Some(q_res),
        })
    };

    let intact_map: Vec<_> = (0..n).map(ConstructPos0::try_from_usize).collect();
    assert_eq!(run(&intact_map, &seq), None);

    let (mut del_map, mut del_seq, mut q) =
        (Vec::with_capacity(n), Vec::with_capacity(n - 10), 0usize);
    for (i, &res) in seq.iter().enumerate() {
        if (30..40).contains(&i) {
            del_map.push(None);
        } else {
            del_map.push(ConstructPos0::try_from_usize(q));
            del_seq.push(res);
            q += 1;
        }
    }
    assert!(matches!(
        run(&del_map, &del_seq),
        Some(DomakTemplateCompleteness::InteriorSseDeletion { .. })
    ));

    let divergent_map: Vec<_> = (0..n)
        .map(|i| {
            (!(30..40).contains(&i))
                .then(|| ConstructPos0::try_from_usize(i))
                .flatten()
        })
        .collect();
    assert_eq!(run(&divergent_map, &seq), None);

    let low_id_seq = vec![Residue::L; del_seq.len()];
    assert_eq!(run(&del_map, &low_id_seq), None);
}

struct TradeoffFixture {
    chain: ChainViabilityDto,
    clade_clean: CladeEvalOutcome,
    clade_info: CladeEvalOutcome,
    clade_warn: CladeEvalOutcome,
    clade_err: CladeEvalOutcome,
}

fn make_tradeoff_fixture() -> TradeoffFixture {
    let mut chain = default_stub_chain("Mpro_C145A", 306);
    chain.neff = Some(45.0);
    chain.homolog_count = 120;
    chain.cys_count = 6;
    let stats = CladeAlignmentStats {
        aligned_cols: 300,
        aligned_pct_id: 99.7,
        cluster_homologs: 120,
        aligned_homologs: 120,
        aligned_neff: 45.0,
    };
    let mut viol_c145a = mk_cofactor_violation(ViolationSeverityTier::ConservativeWarning);
    viol_c145a.query_pos_1based = Some(cpos(145));
    let clade_clean = CladeEvalOutcome::from_alignment(stats, Vec::new());
    let clade_info = CladeEvalOutcome::from_alignment(
        stats,
        vec![mk_cofactor_violation(
            ViolationSeverityTier::CladeDivergenceInfo,
        )],
    );
    let clade_warn = CladeEvalOutcome::from_alignment(stats, vec![viol_c145a.clone()]);
    let mut viol_ultra = viol_c145a;
    viol_ultra.severity_tier = ViolationSeverityTier::UltraconservedError;
    let clade_err = CladeEvalOutcome::from_alignment(stats, vec![viol_ultra]);
    TradeoffFixture {
        chain,
        clade_clean,
        clade_info,
        clade_warn,
        clade_err,
    }
}

fn make_tradeoff_fit(
    mutated_positions: u16,
    source: FitnessSource,
    mpnn_3d_delta_e: Option<f32>,
    delta_e_total: f32,
    verdict: FitnessVerdict,
) -> FitnessEvalOutcome {
    let reference = if source == FitnessSource::Mpnn3dOnly {
        ReferenceAnchor::StructureTemplate {
            template_acc: Some("6LU7_A".to_owned()),
        }
    } else {
        ReferenceAnchor::ExplicitParent {
            label: "6LU7_A".to_owned(),
        }
    };
    FitnessEvalOutcome::Scored {
        summary: Box::new(ConstructFitnessSummary {
            mutated_positions,
            delta_e_indep: delta_e_total,
            delta_e_total,
            effect_class: Some(MutationalEffectClass::NearlyNeutral),
            reference_accession: Some("6LU7_A".to_owned()),
            reference_pct_id: 99.7,
            mpnn_3d_delta_e,
            fitness_source: Some(source),
            ..ConstructFitnessSummary::default()
        }),
        verdict,
        reference,
        aligned_cols_in_mature: 306,
    }
}

#[test]
fn stability_function_tradeoff_emission_matrix() {
    let fx = make_tradeoff_fixture();
    let mut diags = DiagnosticSink::new();
    append_stability_function_tradeoff_diagnostic(
        &fx.chain,
        &make_tradeoff_fit(
            1,
            FitnessSource::MsaPlusMpnn3d,
            Some(1.57),
            -0.25,
            FitnessVerdict::NeutralOrBeneficial,
        ),
        &fx.clade_warn,
        &mut diags,
    );
    let flat_diags =
        flatten_check_emissions(&diags.into_emissions(), std::slice::from_ref(&fx.chain));
    assert_eq!(flat_diags.len(), 1);
    assert_eq!(
        flat_diags[0].code,
        AuditIssueCode::StabilityFunctionTradeoff
    );
    assert_eq!(flat_diags[0].severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(
        flat_diags[0].category,
        ConstructDiagnosticCategory::EvolutionaryEpistasis
    );
    assert_eq!(
        flat_diags[0]
            .span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((145, 145))
    );
    assert!(
        flat_diags[0].message.contains("+1.57 nats")
            && flat_diags[0].message.contains("Shoichet et al. 1995")
            && flat_diags[0].message.contains("Tokuriki & Tawfik 2009")
    );

    for (fit, clade, expect_sub) in [
        (
            make_tradeoff_fit(
                1,
                FitnessSource::Mpnn3dOnly,
                Some(1.29),
                1.86,
                FitnessVerdict::DeleteriousWarning,
            ),
            &fx.clade_err,
            "+1.29 nats",
        ),
        (
            make_tradeoff_fit(
                1,
                FitnessSource::Mpnn3dOnly,
                Some(0.40),
                0.58,
                FitnessVerdict::NeutralOrBeneficial,
            ),
            &fx.clade_warn,
            "+0.58 bits",
        ),
    ] {
        let mut sink = DiagnosticSink::new();
        append_stability_function_tradeoff_diagnostic(&fx.chain, &fit, clade, &mut sink);
        let flat = flatten_check_emissions(&sink.into_emissions(), std::slice::from_ref(&fx.chain));
        assert_eq!(flat.len(), 1);
        assert_eq!(flat[0].code, AuditIssueCode::StabilityFunctionTradeoff);
        assert!(flat[0].message.contains(expect_sub));
    }
}

#[test]
fn stability_function_tradeoff_abstention_matrix() {
    let fx = make_tradeoff_fixture();
    let cases = [
        (
            0,
            FitnessSource::MsaPlusMpnn3d,
            Some(0.0),
            0.0,
            &fx.clade_warn,
        ),
        (
            1,
            FitnessSource::MsaPlusMpnn3d,
            Some(1.80),
            1.20,
            &fx.clade_clean,
        ),
        (
            1,
            FitnessSource::MsaPlusMpnn3d,
            Some(1.80),
            1.20,
            &fx.clade_info,
        ),
        (1, FitnessSource::MsaOnly, None, 1.50, &fx.clade_warn),
        (
            1,
            FitnessSource::MsaPlusMpnn3d,
            Some(0.50),
            -1.0,
            &fx.clade_warn,
        ),
        (
            1,
            FitnessSource::MsaPlusMpnn3d,
            Some(-1.40),
            -2.5,
            &fx.clade_warn,
        ),
        (
            1,
            FitnessSource::Mpnn3dOnly,
            Some(f32::NAN),
            f32::INFINITY,
            &fx.clade_warn,
        ),
    ];
    for (idx, (muts, src, mpnn, total, clade)) in cases.into_iter().enumerate() {
        let fit = make_tradeoff_fit(muts, src, mpnn, total, FitnessVerdict::NeutralOrBeneficial);
        let mut diags = DiagnosticSink::new();
        append_stability_function_tradeoff_diagnostic(&fx.chain, &fit, clade, &mut diags);
        let emitted = diags.into_emissions();
        assert!(emitted.is_empty(), "abstention case {idx}: {emitted:?}");
    }
}

// =============================================================================
// RM-145 & RM-158: MPNN Wave 2, Demand Gating, Cleaved Orphan DMS & 3D Indel Scoring
// =============================================================================

fn write_tiny_mpnn_with_soluble(dir: &Path) -> Arc<MpnnModelSet> {
    let _ = write_tiny_mpnn_model(dir);
    let cfg = MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    let owned: Vec<Vec<f32>> = canonical_tensor_lengths(cfg)
        .iter()
        .map(|&n| vec![0.01_f32; n])
        .collect();
    let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
    let sol_buf =
        serialize_mpnn_weights(cfg, MpnnModelKind::SolubleMpnn, &refs, "MIT License (test)")
            .expect("ser");
    std::fs::write(
        dir.join("mpnn").join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
        sol_buf.as_bytes(),
    )
    .expect("write");
    Arc::new(MpnnModelSet::discover_from_dir_strict(&dir.join("mpnn")).expect("mpnn set"))
}

#[test]
fn rm145_wave2_adt_sizes_demand_gating_and_max_residues_guard() {
    assert_eq!(
        (
            core::mem::size_of::<FitnessSource>(),
            core::mem::size_of::<Option<FitnessSource>>()
        ),
        (1, 1)
    );
    assert_eq!(
        (
            core::mem::size_of::<ProssRescueSource>(),
            core::mem::size_of::<Option<ProssRescueSource>>()
        ),
        (1, 1)
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_with_soluble(tmp.path());

    let seq_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID TinyFam\n#=GF AC PF99145.1\nSEQ_00 {seq_str}\nSEQ_01 {seq_str}\n//\n"
    );
    let svc = build_service_in_dir(tmp.path(), &sto, Vec::new(), false)
        .with_mpnn_models(Arc::clone(&models));
    let q_fa = format!(">q\n{seq_str}\n");
    let q = ConstructAuditQuery::new(&q_fa);
    assert!(!q.include_epistasis && !q.include_rescue);
    let rep = svc.audit_construct(&q).expect("default preflight");
    assert!(rep.chains[0].construct_fitness.is_none() && rep.chains[0].construct_rescue.is_none());

    // Exact WT zero-point + MAX_MPNN_RESIDUES fail-closed guard
    let seq = parse_res(seq_str);
    let p3d = synth_helix_p3d(&seq, "1TINY_A", false);
    let mut cache = ChainMpnnCache::default();
    let wt_sum = eval_mpnn_3d(&seq, &p3d, &models, None, &mut cache)
        .expect("wt")
        .scored()
        .expect("sum")
        .clone();
    assert_eq!(
        (
            wt_sum.fitness_source,
            wt_sum.mutated_positions,
            wt_sum.delta_e_total,
            wt_sum.mpnn_3d_delta_e
        ),
        (Some(FitnessSource::Mpnn3dOnly), 0, 0.0, Some(0.0))
    );

    let huge_seq = vec![Residue::A; MAX_MPNN_RESIDUES + 1];
    let mut huge_p3d = synth_helix_p3d(&seq, "1HUGE_A", false);
    huge_p3d.atoms0 = vec![huge_p3d.atoms0[0]; MAX_MPNN_RESIDUES + 1];
    assert!(eval_mpnn_3d(&huge_seq, &huge_p3d, &models, None, &mut cache).is_none());
}

#[test]
fn rm145_wave2_decoupled_mpnn_3d_only_diagnostics() {
    // Decoupled Mpnn3dOnly diagnostics: destabilizing suppresses skipped; benign ortholog never warns
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG");
    let chain = make_minimal_chain_dto(&seq);
    let anchor = ReferenceAnchor::StructureTemplate {
        template_acc: Some("1ABC_A".to_owned()),
    };
    let destab_out = FitnessEvalOutcome::scored_from_summary_with_anchor(
        ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: -4.5,
            delta_e_total: -4.5,
            effect_class: Some(MutationalEffectClass::Destabilizing3d),
            reference_accession: Some("1ABC_A".to_owned()),
            reference_pct_id: 97.5,
            mpnn_3d_delta_e: Some(-3.12),
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
            ..ConstructFitnessSummary::default()
        },
        anchor.clone(),
    );
    let d_destab = run_clade_fit_diags(&chain, &CladeEvalOutcome::NoCluster, &destab_out);
    assert_no_code(
        &d_destab,
        AuditSkippedCode::EpistasisFitnessSkipped,
        "destab mpnn",
    );
    assert_has_code_sev(
        &d_destab,
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        ConstructDiagnosticSeverity::Warning,
        "destab mpnn",
    );

    let benign_out = FitnessEvalOutcome::scored_from_summary_with_anchor(
        ConstructFitnessSummary {
            mutated_positions: 2,
            delta_e_indep: -2.1,
            delta_e_total: -2.1,
            reference_accession: Some("1ABC_A".to_owned()),
            reference_pct_id: 95.0,
            mpnn_3d_delta_e: Some(-1.45),
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
            ..ConstructFitnessSummary::default()
        },
        anchor,
    );
    assert_no_code(
        &run_clade_fit_diags(&chain, &CladeEvalOutcome::NoCluster, &benign_out),
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        "benign mpnn",
    );
}

#[test]
fn rm145_wave2_r1_cleaved_orphan_dms_and_terminal_truncation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());
    let core_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let core_res = parse_res(core_str);
    let p3d = Arc::new(synth_helix_p3d(&core_res, "1ORPH_A", false));

    // 1. Cleaved orphan Mpnn3dOnly DMS aligns local span against post-cleavage cargo
    let expressed_str = format!("MGSSHHHHHHSSGENLYFQG{core_str}");
    let expressed_res = parse_res(&expressed_str);
    let mut handoff = crate::chain_eval::mpnn::PrimaryChainMpnnHandoff {
        primary_3d: Some(p3d),
        cargo_residues: expressed_res.clone(),
        mpnn_cache: ChainMpnnCache::default(),
        site_track: pvault_core::epistasis::PerResidue3dSiteTrack::empty(0),
    };
    let mut query = ConstructAuditQuery::new(&expressed_str);
    query.dms_span = Some(cspan(21, 30));
    let dms_frame = crate::chain_eval::DmsConstructFrame {
        expressed_len: expressed_res.len(),
        cargo_span_expressed: Some(cspan(21, u16::try_from(expressed_res.len()).expect("len"))),
        cargo_residues: &core_res,
    };
    let dms = AuditMmapSvc::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: Some(&expressed_res),
            expressed_batch_ref: Some(&expressed_res),
            dms_frame: Some(dms_frame),
            parent_folded_core_cargo_span: None,
            invalid_entry_indices: &[],
            site_track: None,
            explicit_pin_mismatch: None,
        },
        None,
        None,
        &query,
        VaultDepthClass::CuratedReference,
        Some(&models),
        Some(&mut handoff),
    )
    .expect("orphan cleaved dms")
    .dms_window
    .expect("dms report");
    assert_eq!(
        (dms.fitness_source, dms.window_cols),
        (Some(FitnessSource::Mpnn3dOnly), 10)
    );
    assert_eq!(dms.evaluated_single_mutants, 190);
    for entry in &dms.top_single_mutants {
        assert!(entry.composite_score > 0.0);
        let pos1 = usize::from(entry.construct_pos.expect("pos").get());
        assert!((21..=30).contains(&pos1));
        let expected_wt = expressed_res[pos1 - 1].to_char();
        assert_eq!(entry.wt_aa, expected_wt);
        assert!(
            entry
                .mutation_code
                .starts_with(&format!("{expected_wt}{pos1}"))
        );
    }

    // 2. Explicit-parent terminal truncation scores Destabilizing; without explicit parent,
    // non-exact `.p3d` template comparison abstains (`INV-P0-1-MPNN-TEMPLATE-AUTHORITY-1`).
    let long_res = parse_res(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE",
    );
    let long_p3d = synth_helix_p3d(&long_res, "1LONG_A", false);
    let long_parent = ResolvedParentChain {
        label: "1LONG_A".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "1LONG_A".to_owned(),
        },
        residues: long_res.clone(),
    };
    let mut cache = ChainMpnnCache::default();
    assert!(matches!(
        eval_mpnn_3d(
            &long_res[..long_res.len() - 18],
            &long_p3d,
            &models,
            None,
            &mut cache,
        ),
        Some(FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            reference: ReferenceAnchor::StructureTemplate { .. },
            ..
        })
    ));
    let trunc_sum = eval_mpnn_3d(
        &long_res[..long_res.len() - 18],
        &long_p3d,
        &models,
        Some(&long_parent),
        &mut cache,
    )
    .expect("trunc")
    .scored()
    .expect("trunc sum")
    .clone();
    assert!(trunc_sum.delta_e_total < -1.0);
    assert_eq!(
        trunc_sum.effect_class,
        Some(MutationalEffectClass::Destabilizing3d)
    );
}

#[test]
fn rm145_wave2_r1_singleton_batch_mpnn_top_defect() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());
    let core_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let core_res = parse_res(core_str);
    let p3d = Arc::new(synth_helix_p3d(&core_res, "1ORPH_A", false));

    // Singleton-cluster Mpnn3dOnly batch retains MPNN top_defect across reanchoring
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID ORPHAN_1ROW\n#=GF AC PF99999\nSINGLE1/1-{} {core_str}\n//\n",
        core_res.len()
    );
    let svc = build_service_in_dir(tmp.path(), &sto, Vec::new(), false)
        .with_mpnn_models(Arc::clone(&models));
    let mut del_core_seq = core_str.to_owned();
    del_core_seq.replace_range(15..22, "");
    let batch_seqs = vec![
        format!(">wt\n{core_str}"),
        format!(">del_core\n{del_core_seq}"),
    ];
    let mut batch_query = ConstructAuditQuery::new(core_str);
    batch_query.batch_construct_seqs = Some(&batch_seqs);
    let mut hoisted_1row = svc
        .build_hoisted_epistasis_table(ClusterSelector::ById(ClusterId::ZERO), None, 16, 4)
        .expect("hoisted");
    hoisted_1row.sampled_rows = 1;
    let mut b_handoff = crate::chain_eval::mpnn::PrimaryChainMpnnHandoff {
        primary_3d: Some(p3d),
        cargo_residues: core_res.clone(),
        mpnn_cache: ChainMpnnCache::default(),
        site_track: pvault_core::epistasis::PerResidue3dSiteTrack::empty(0),
    };
    let mut b_outcome = AuditMmapSvc::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: Some(&core_res),
            expressed_batch_ref: Some(&core_res),
            dms_frame: None,
            parent_folded_core_cargo_span: None,
            invalid_entry_indices: &[],
            site_track: None,
            explicit_pin_mismatch: None,
        },
        Some(&hoisted_1row),
        None,
        &batch_query,
        VaultDepthClass::CuratedReference,
        Some(&models),
        Some(&mut b_handoff),
    )
    .expect("1-row mpnn batch");
    assert_eq!(
        b_outcome
            .batch_leaderboard_meta
            .as_ref()
            .map(|m| m.fitness_source),
        Some(FitnessSource::Mpnn3dOnly)
    );
    let entries = b_outcome.batch_leaderboard.as_mut().expect("leaderboard");
    let del_before = entries
        .iter()
        .find(|e| e.construct_label == "del_core")
        .expect("del_core")
        .top_defect
        .clone();
    assert!(
        matches!(
            del_before.as_deref(),
            Some("del(16..=22)" | "del_core(16..=22)")
        ),
        "got {del_before:?}"
    );
}

struct Rm158IndelFixture {
    models: Arc<MpnnModelSet>,
    wt_str: &'static str,
    wt_res: Vec<Residue>,
    hoisted: pvault_core::epistasis::HoistedClusterEpistasisTable,
    p3d: Arc<PrecomputedCluster3d>,
}

fn build_rm158_3d_indel_fixture(dir: &Path) -> Rm158IndelFixture {
    let models = write_tiny_mpnn_model(dir);
    let wt_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let wt_res = parse_res(wt_str);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HELIX_FAM\n#=GF AC PF99158\n\
         S1/1-{n} {wt_str}\nS2/1-{n} {wt_str}\nS3/1-{n} {wt_str}\n\
         S4/1-{n} {wt_str}\nS5/1-{n} {wt_str}\nS6/1-{n} {wt_str}\n//\n",
        n = wt_res.len()
    );
    let svc = build_service_in_dir(dir, &sto, Vec::new(), false);
    let hoisted = svc
        .build_hoisted_epistasis_table(ClusterSelector::ById(ClusterId::ZERO), None, 16, 4)
        .expect("hoisted");

    let deg = PI / 180.0;
    let torsions: Vec<_> = (0..wt_res.len())
        .map(|i| {
            if (18..42).contains(&i) {
                (-60.0 * deg, -45.0 * deg, PI)
            } else {
                (-120.0 * deg, 120.0 * deg, PI)
            }
        })
        .collect();
    let atoms = synthesize_ideal_backbone(&wt_res, &torsions);
    let q: Vec<u8> = (0..wt_res.len())
        .map(|i| if (18..42).contains(&i) { 95 } else { 45 })
        .collect();
    let p3d = Arc::new(synth_p3d(&wt_res, atoms, "1RM158_A", false, q));
    Rm158IndelFixture {
        models,
        wt_str,
        wt_res,
        hoisted,
        p3d,
    }
}

#[test]
fn rm158_audit_batch_with_3d_indel() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let fx = build_rm158_3d_indel_fixture(tmp.path());

    // Batch mode: no-3D vs geom-only 3D vs MPNN+3D
    let (mut del_helix, mut del_coil) = (fx.wt_str.to_owned(), fx.wt_str.to_owned());
    del_helix.replace_range(28..30, "");
    del_coil.replace_range(6..8, "");
    let sub_str = mutate_ascii(fx.wt_str, &[(10, b'A')]);
    let batch_seqs = vec![
        format!(">wt\n{}", fx.wt_str),
        format!(">del_helix\n{del_helix}"),
        format!(">del_coil\n{del_coil}"),
        format!(">sub_only\n{sub_str}"),
    ];
    let mut batch_query = ConstructAuditQuery::new(fx.wt_str);
    batch_query.batch_construct_seqs = Some(&batch_seqs);
    let res = crate::chain_eval::BatchDmsResidues {
        batch_ref: Some(&fx.wt_res),
        expressed_batch_ref: Some(&fx.wt_res),
        dms_frame: None,
        parent_folded_core_cargo_span: None,
        invalid_entry_indices: &[],
        site_track: None,
        explicit_pin_mismatch: None,
    };
    let score_of = |lb: &[pvault_core::epistasis::ConstructBatchRankEntry], label: &str| {
        lb.iter()
            .find(|e| e.construct_label == label)
            .expect(label)
            .composite_score
            .expect("scored")
    };
    let no_3d = AuditMmapSvc::evaluate_optional_batch_and_dms(
        res,
        Some(&fx.hoisted),
        None,
        &batch_query,
        VaultDepthClass::CuratedReference,
        None,
        None,
    )
    .expect("no-3d")
    .batch_leaderboard
    .expect("no-3d lb");
    let sub_no_3d = score_of(&no_3d, "sub_only");
    let msa_gap_delta = score_of(&no_3d, "del_helix") - score_of(&no_3d, "del_coil");
    assert!(msa_gap_delta.abs() < 1.0);

    let mut handoff = crate::chain_eval::mpnn::PrimaryChainMpnnHandoff {
        primary_3d: Some(Arc::clone(&fx.p3d)),
        cargo_residues: fx.wt_res.clone(),
        mpnn_cache: ChainMpnnCache::default(),
        site_track: pvault_core::epistasis::PerResidue3dSiteTrack::empty(0),
    };
    let geom = AuditMmapSvc::evaluate_optional_batch_and_dms(
        res,
        Some(&fx.hoisted),
        None,
        &batch_query,
        VaultDepthClass::CuratedReference,
        None,
        Some(&mut handoff),
    )
    .expect("geom")
    .batch_leaderboard
    .expect("geom lb");
    assert_eq!(score_of(&geom, "wt"), 0.0);
    assert_eq!(score_of(&geom, "sub_only").to_bits(), sub_no_3d.to_bits());
    assert!((score_of(&geom, "del_helix") - score_of(&geom, "del_coil")) < msa_gap_delta - 0.5);

    let mpnn = AuditMmapSvc::evaluate_optional_batch_and_dms(
        res,
        Some(&fx.hoisted),
        None,
        &batch_query,
        VaultDepthClass::CuratedReference,
        Some(&fx.models),
        Some(&mut handoff),
    )
    .expect("mpnn")
    .batch_leaderboard
    .expect("mpnn lb");
    assert_eq!(score_of(&mpnn, "wt"), 0.0);
    assert!((score_of(&mpnn, "del_helix") - score_of(&mpnn, "del_coil")) < msa_gap_delta - 0.5);
}

#[test]
fn rm158_single_construct_and_cache_isolation_with_3d_indel() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let fx = build_rm158_3d_indel_fixture(tmp.path());

    // Single-construct 3D indel + cache isolation across references
    let (mut del_h_res, mut del_c_res, mut alt_ref) =
        (fx.wt_res.clone(), fx.wt_res.clone(), fx.wt_res.clone());
    del_h_res.drain(28..30);
    del_c_res.drain(6..8);
    alt_ref[5] = Residue::A;
    let mut cache = ChainMpnnCache::default();
    let b1 = crate::chain_eval::mpnn::prepare_indel_3d_bundle(
        &fx.hoisted,
        &fx.wt_res,
        &fx.p3d,
        None,
        false,
        &mut cache,
    )
    .expect("b1");
    let mode = pvault_core::epistasis::AlignmentFrameMode::GlocalDomainOverhang;
    let s_h3 = fx.hoisted.evaluate_construct_residues_with_mode_and_3d(
        &del_h_res,
        mode,
        Some(b1.as_context()),
    );
    let s_c3 = fx.hoisted.evaluate_construct_residues_with_mode_and_3d(
        &del_c_res,
        mode,
        Some(b1.as_context()),
    );
    let s_hm = fx
        .hoisted
        .evaluate_construct_residues_with_mode_and_3d(&del_h_res, mode, None);
    let s_cm = fx
        .hoisted
        .evaluate_construct_residues_with_mode_and_3d(&del_c_res, mode, None);
    assert!(
        (s_h3.delta_e_total - s_c3.delta_e_total) < (s_hm.delta_e_total - s_cm.delta_e_total) - 0.5
    );

    let b2 = crate::chain_eval::mpnn::prepare_indel_3d_bundle(
        &fx.hoisted,
        &alt_ref,
        &fx.p3d,
        Some(&fx.models),
        true,
        &mut cache,
    )
    .expect("b2");
    assert_eq!(
        b2.as_context().col_to_atom.len(),
        fx.hoisted.centroid_residues.len()
    );
    assert_eq!(b2.as_context().sites.len(), fx.wt_str.len());
}

// =============================================================================
// Wave 1c: Mature Cargo Fitness, 15-aa PDB Surface Floor, DMS Abstention & Opt-Out Collapsing
// =============================================================================

fn build_deep_family_sto(
    id: &str,
    ac: &str,
    centroid_acc: &str,
    centroid: &str,
    member_count: usize,
) -> String {
    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID {id}\n#=GF AC {ac}\n{centroid_acc} {centroid}\n");
    let base = centroid.as_bytes();
    let alts = *b"AVLISTNQ";
    let mut_count = (base.len() / 6).max(6);
    for m in 1..member_count {
        let mut s = base.to_vec();
        for k in 0..mut_count {
            let idx = (m * 7 + k * 5) % s.len();
            let cand = alts[(m + k) % alts.len()];
            s[idx] = if cand == s[idx] { b'G' } else { cand };
        }
        let _ = writeln!(
            sto,
            "{centroid_acc}_M{m:02} {}",
            std::str::from_utf8(&s).expect("ascii")
        );
    }
    sto.push_str("//\n");
    sto
}

#[test]
fn wave1c_mature_cargo_fitness_and_multidomain_low_cov_vs_shallow_abstention() {
    let syua_core = "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK";
    let gfp_core = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL";
    let svc = open_sto_vault(&build_deep_family_sto(
        "SYUA_FAM",
        "PF01387.1",
        "SYUA_HUMAN",
        syua_core,
        24,
    ));

    let rep_tagged = audit_cluster(
        &svc,
        &format!(">His6_TEV_SYUA\nMGSSHHHHHHSSGENLYFQG{syua_core}"),
        ClusterId::ZERO,
    );
    let fit_tagged = rep_tagged.chains[0]
        .construct_fitness
        .as_ref()
        .expect("tagged fitness");
    assert_eq!(fit_tagged.mutated_positions, 0);
    assert!(fit_tagged.delta_e_total.abs() < 1e-3);

    let rep_chim = audit_cluster(
        &svc,
        &format!(">GFP_GGGGS3_SYUA\n{gfp_core}GGGGSGGGGSGGGGS{syua_core}"),
        ClusterId::ZERO,
    );
    assert!(rep_chim.chains[0].construct_fitness.is_none());
    let diags_chim = rep_chim.all_diagnostics();
    let skip_msg = &find_code(&diags_chim, AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("skip")
        .message;
    assert!(skip_msg.contains("75.0%") && skip_msg.contains("SYUA_HUMAN"));

    // Mixed deep + singleton chimera vs all-shallow chimera vs isolated single domain
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let dom_b = "PGLVAPSQSLSITCTVSGFSLTDYGVHWVRQPPGKGLEWLGVIWAGGSTNYNSALMSRLS";
    let mut sto_mixed = build_deep_family_sto("DOM_A", "PF90001.1", "DOMA_REF", dom_a, 24);
    let _ = writeln!(
        sto_mixed,
        "# STOCKHOLM 1.0\n#=GF ID DOM_B_SINGLE\n#=GF AC PF90002.1\nDOMB_SINGLE {dom_b}\n//"
    );
    let svc_mixed = open_sto_vault(&sto_mixed);
    let chim_fasta = format!(">MIXED_CHIMERA\n{dom_a}GGGGSGGGGS{dom_b}");
    let rep_mixed = audit_fasta(&svc_mixed, &chim_fasta);
    assert!(rep_mixed.chains[0].construct_fitness.is_none());
    assert!(
        find_code(
            &rep_mixed.all_diagnostics(),
            AuditSkippedCode::EpistasisFitnessSkipped
        )
        .expect("skip")
        .message
        .contains("75.0%")
    );

    let sto_shallow = format!(
        "# STOCKHOLM 1.0\n#=GF ID S_A\n#=GF AC PF90011.1\nSA_ONE {dom_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID S_B\n#=GF AC PF90012.1\nSB_ONE {dom_b}\n//\n"
    );
    let rep_shallow = audit_fasta(&open_sto_vault(&sto_shallow), &chim_fasta);
    let diags_shallow = rep_shallow.all_diagnostics();
    let s_msg = &find_code(&diags_shallow, AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("skip")
        .message;
    assert!(s_msg.contains("Neff =") && !s_msg.contains("75.0%"));

    let svc_full = open_sto_vault(&build_deep_family_sto(
        "FULL_AB",
        "PF90003.1",
        "FULL_AB_REF",
        &format!("{dom_a}{dom_b}"),
        24,
    ));
    let rep_iso = audit_cluster(
        &svc_full,
        &format!(">ISOLATED_DOMA\n{dom_a}"),
        ClusterId::ZERO,
    );
    assert_eq!(
        rep_iso.chains[0]
            .construct_fitness
            .as_ref()
            .expect("isolated fit")
            .mutated_positions,
        0
    );
}

#[test]
fn wave1c_experimental_pdb_15aa_surface_floor_admits_insulin_a_and_rejects_controls() {
    let mk_disulfide_chain = |acc: &str, sec: &str, seq: &str, source: StructureSource| {
        let res = parse_res(seq);
        let deg = PI / 180.0;
        let mut angles = vec![(-135.0 * deg, 135.0 * deg, PI); res.len()];
        if res.len() >= 11 {
            angles[6] = (-110.0 * deg, 120.0 * deg, PI);
            angles[7] = (60.0 * deg, 35.0 * deg, PI);
            angles[8] = (90.0 * deg, -10.0 * deg, PI);
            angles[9] = (-120.0 * deg, 130.0 * deg, PI);
        }
        let atoms = synthesize_ideal_backbone(&res, &angles);
        let mut spec = TestP3dChainSpec::new(acc, seq)
            .secondary(sec)
            .source(source)
            .quality(95)
            .geometry(TestBackboneGeometry::CustomAtoms(atoms));
        spec = if source.is_experimental() {
            spec.resolution(1.5)
        } else {
            spec.no_resolution()
        };
        spec.build()
    };

    let ins_a = "GIVEQCCTSICSLYQLENYCN";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID InsulinA\n#=GF AC PF00049.1\nsp|P01308|INS_HUMAN {ins_a}\n//\n"
    );
    let ins_fasta = format!(">INS_A\n{ins_a}");

    // 1. Experimental PDB (21 aa, 100% id/cov): admitted + detects Cys6-Cys11 disulfide
    let svc_exp = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![mk_disulfide_chain(
            "1BEN_A",
            "INS_HUMAN",
            ins_a,
            StructureSource::WwPdb,
        )],
    );
    let rep_exp = audit_cluster(&svc_exp, &ins_fasta, ClusterId::ZERO);
    assert!(
        rep_exp.chains[0]
            .surface_audit
            .as_ref()
            .expect("surface_audit")
            .disulfide_pairs_total_count
            >= 1
    );
    assert_no_code_str(&rep_exp.all_diagnostics(), "SURFACE_3D_SKIPPED", "21aa exp");

    // 2. Modeled AFDB (21 aa < 30 aa modeled floor): skipped
    let svc_afdb = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![mk_disulfide_chain(
            "AF-P01308-F1",
            "INS_HUMAN",
            ins_a,
            StructureSource::AfdbSwissProt,
        )],
    );
    let rep_afdb = audit_cluster(&svc_afdb, &ins_fasta, ClusterId::ZERO);
    assert!(rep_afdb.chains[0].surface_audit.is_none());
    assert_has_code_str(
        &rep_afdb.all_diagnostics(),
        "SURFACE_3D_SKIPPED",
        "21aa afdb",
    );

    // 3-4. Low identity (76% < 80%) and low coverage (84% < 90%): skipped
    let low_id = mutate_ascii(
        ins_a,
        &[(0, b'A'), (1, b'A'), (2, b'A'), (18, b'A'), (19, b'A')],
    );
    for fasta in [format!(">LOWID\n{low_id}"), format!(">LOWCOV\nAAAA{ins_a}")] {
        let rep = audit_cluster(&svc_exp, &fasta, ClusterId::ZERO);
        assert!(rep.chains[0].surface_audit.is_none());
        assert_has_code_str(&rep.all_diagnostics(), "SURFACE_3D_SKIPPED", "low id/cov");
    }

    // 5. Below 15 aa (14 aa experimental): skipped
    let tiny14 = "GIVEQCCTSICSLY";
    let sto14 = format!(
        "# STOCKHOLM 1.0\n#=GF ID Tiny14\n#=GF AC PF90099.1\nsp|Q99999|TINY14 {tiny14}\n//\n"
    );
    let svc14 = open_sto_p3d_vault_unwarmed(
        &sto14,
        vec![mk_disulfide_chain(
            "9TIN_A",
            "TINY14",
            tiny14,
            StructureSource::WwPdb,
        )],
    );
    let rep14 = audit_cluster(&svc14, &format!(">TINY14\n{tiny14}"), ClusterId::ZERO);
    assert!(rep14.chains[0].surface_audit.is_none());
    assert_has_code_str(&rep14.all_diagnostics(), "SURFACE_3D_SKIPPED", "14aa");
}

#[test]
fn wave1c_dms_abstention_notes_emit_on_tag_only_zero_cols_and_zero_epistatic_pairs() {
    let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID IndepFam\n#=GF AC PF90100.1\nREF0 {base}\n");
    for i in 1..20usize {
        let _ = writeln!(
            sto,
            "MEM{i:02} {}",
            flip_aa(base, &[i % base.len()], b'A', b'V')
        );
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);
    let tagged = format!("MHHHHHHSSGENLYFQG{base}");

    let mut q_tag = ConstructAuditQuery::new(&tagged);
    q_tag.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_tag.dms_span = Some(cspan(1, 15));
    let rep_tag = svc.audit_construct(&q_tag).expect("tag-only dms");
    assert_eq!(rep_tag.dms_window.as_ref().expect("dms").window_cols, 0);
    assert_has_code_sev(
        &rep_tag.all_diagnostics(),
        AuditIssueCode::DmsWindowUnaligned,
        ConstructDiagnosticSeverity::Warning,
        "tag-only dms",
    );

    let mut q_core = ConstructAuditQuery::new(&tagged);
    q_core.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_core.include_epistasis = true;
    q_core.dms_span = Some(cspan(20, 35));
    let rep_core = svc.audit_construct(&q_core).expect("core dms");
    let dms_core = rep_core.dms_window.as_ref().expect("dms core");
    assert!(dms_core.window_cols > 0 && dms_core.evaluated_double_mutants == 0);
    assert_has_code_sev(
        &rep_core.all_diagnostics(),
        AuditIssueCode::DmsEpistasisNoActivePairs,
        ConstructDiagnosticSeverity::Info,
        "no pairs",
    );
}

#[test]
fn wave1c_cross_chain_opt_out_skipped_collapsing_cytosolic_unit() {
    let c1 = stub_chain_with_id(1, "INS_A", 21);
    let c2 = stub_chain_with_id(2, "INS_B", 30);
    let chains = vec![c1.clone(), c2.clone()];
    let parsed = parse_audit_chains_tolerant(
        ">INS_A\nGIVEQCCTSICSLYQLENYCN\n>INS_B\nFVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    );
    let prepared = [
        crate::chain_eval::PreparedChainState::from_raw_full(parsed.chains[0].clone()),
        crate::chain_eval::PreparedChainState::from_raw_full(parsed.chains[1].clone()),
    ];
    let policy = AuditPolicyContext::new(
        ConstructCompartmentIntent::Cytosolic,
        ExpressionHost::Auto,
        false,
        false,
    );
    let mask = ComplexOptOutCollapseMask::from_prepared_and_policy(&prepared, 2, policy);
    assert!(mask.collapses_pross_rescue() && mask.collapses_secreted_nglyc());
    assert!(!mask.collapses_cytosolic_protein_sol() && !mask.collapses_n_degron());

    // Cytosolic (!include_rescue): collapses PROSS & SECRETED_NGLYC via single-pass mask;
    // preserves chain-specific SURFACE_3D per-chain
    let mut sink = DiagnosticSink::new();
    for ch in &chains {
        for em in TestDiagFixtureSpec::new(ch)
            .intent(ConstructCompartmentIntent::Cytosolic)
            .include_rescue(false)
            .stoichiometry(ComplexStoichiometryKind::Heteromer)
            .opt_out_collapse_mask(mask)
            .emit_raw()
        {
            sink.push_test_emission(em);
        }
    }
    emit_complex_opt_out_skipped_diagnostics(2, mask, policy, &mut sink);
    let flat_cyto = flatten_check_emissions(&sink.into_emissions(), &chains);
    let pross_rows: Vec<_> = flat_cyto
        .iter()
        .filter(|d| d.code == AuditSkippedCode::ProssRescueSkipped)
        .collect();
    assert_eq!(pross_rows.len(), 1);
    assert_eq!(pross_rows[0].chain_id, None);
    assert!(pross_rows[0].message.contains("All 2 unique chains"));
    let nglyc_rows: Vec<_> = flat_cyto
        .iter()
        .filter(|d| d.code == AuditSkippedCode::SecretedNglycSkipped)
        .collect();
    assert_eq!(
        (
            nglyc_rows.len(),
            nglyc_rows[0].chain_id,
            nglyc_rows[0].category
        ),
        (1, None, ConstructDiagnosticCategory::ChemicalLiability)
    );
    assert!(
        flat_cyto
            .iter()
            .any(|d| d.code == AuditSkippedCode::Surface3dSkipped && d.chain_id == Some(1))
    );
}

#[test]
fn wave1c_cross_chain_opt_out_skipped_collapsing_rescue_and_secreted_unit() {
    let c1 = stub_chain_with_id(1, "INS_A", 21);
    let c2 = stub_chain_with_id(2, "INS_B", 30);
    let chains = vec![c1.clone(), c2.clone()];
    let parsed = parse_audit_chains_tolerant(
        ">INS_A\nGIVEQCCTSICSLYQLENYCN\n>INS_B\nFVNQHLCGSHLVEALYLVCGERGFFYTPKT",
    );
    let prepared = [
        crate::chain_eval::PreparedChainState::from_raw_full(parsed.chains[0].clone()),
        crate::chain_eval::PreparedChainState::from_raw_full(parsed.chains[1].clone()),
    ];

    // include_rescue == true does NOT collapse chain-specific PROSS_RESCUE_SKIPPED
    let policy_rescue = AuditPolicyContext::new(
        ConstructCompartmentIntent::Cytosolic,
        ExpressionHost::Auto,
        true,
        false,
    );
    let mask_rescue =
        ComplexOptOutCollapseMask::from_prepared_and_policy(&prepared, 2, policy_rescue);
    assert!(!mask_rescue.collapses_pross_rescue());
    let mut rescue_sink = DiagnosticSink::new();
    for ch in &chains {
        for em in TestDiagFixtureSpec::new(ch)
            .intent(ConstructCompartmentIntent::Cytosolic)
            .include_rescue(true)
            .stoichiometry(ComplexStoichiometryKind::Heteromer)
            .opt_out_collapse_mask(mask_rescue)
            .emit_raw()
        {
            rescue_sink.push_test_emission(em);
        }
    }
    emit_complex_opt_out_skipped_diagnostics(2, mask_rescue, policy_rescue, &mut rescue_sink);
    let flat_rescue = flatten_check_emissions(&rescue_sink.into_emissions(), &chains);
    assert_eq!(
        flat_rescue
            .iter()
            .filter(|d| d.code == AuditSkippedCode::ProssRescueSkipped)
            .count(),
        2
    );

    // Secreted collapses CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED & N_DEGRON_SKIPPED
    let policy_sec = AuditPolicyContext::new(
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::Auto,
        true,
        false,
    );
    let mask_sec = ComplexOptOutCollapseMask::from_prepared_and_policy(&prepared, 2, policy_sec);
    assert!(mask_sec.collapses_cytosolic_protein_sol() && mask_sec.collapses_n_degron());
    let mut sec_sink = DiagnosticSink::new();
    emit_complex_opt_out_skipped_diagnostics(2, mask_sec, policy_sec, &mut sec_sink);
    let sec_ems = sec_sink.into_emissions();
    assert_eq!(sec_ems.len(), 2);
    assert!(sec_ems.iter().all(|d| d.chain_id().is_none()));

    // Mixed FullProtein + ShortCircuited MUST NOT collapse (prevents phantom complex skip);
    // Mixed FullProtein + ShortPeptide1d DOES collapse symmetrically (`INV-AUDIT-WRITEONLY-SINK-1`)
    let mixed_short_circuit = [
        crate::chain_eval::PreparedChainState::from_raw_full(parsed.chains[0].clone()),
        crate::chain_eval::PreparedChainState::short_circuited(
            parsed.chains[1].clone(),
            crate::chain_eval::ShortCircuitReason::TooShortPeptide,
        ),
    ];
    assert_eq!(
        ComplexOptOutCollapseMask::from_prepared_and_policy(&mixed_short_circuit, 2, policy_sec),
        ComplexOptOutCollapseMask::NONE
    );
    let mixed_short_pep = [
        crate::chain_eval::PreparedChainState::from_raw_full(parsed.chains[0].clone()),
        crate::chain_eval::PreparedChainState::from_raw_short_peptide(parsed.chains[1].clone()),
    ];
    let mixed_pep_mask =
        ComplexOptOutCollapseMask::from_prepared_and_policy(&mixed_short_pep, 2, policy_sec);
    assert!(
        mixed_pep_mask.collapses_cytosolic_protein_sol() && mixed_pep_mask.collapses_n_degron()
    );
}

#[test]
fn wave1c_cross_chain_opt_out_skipped_collapsing_end_to_end() {
    // End-to-end 2-chain audit collapses opt-out skipped with exact categories and count parity
    let ins_a = "GIVEQCCTSICSLYQLENYCN";
    let ins_b = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
    let svc = open_sto_vault(&format!(
        "# STOCKHOLM 1.0\n#=GF ID InsFam\n#=GF AC PF00049.1\nINS_A_REF {ins_a}\n//\n"
    ));
    let fasta = format!(">INS_A\n{ins_a}\n>INS_B\n{ins_b}");

    let rep_cyto = audit_with_intent(&svc, &fasta, ConstructCompartmentIntent::Cytosolic);
    let dc = rep_cyto.all_diagnostics();
    for (code, cat) in [
        (
            AuditSkippedCode::ProssRescueSkipped,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
        ),
        (
            AuditSkippedCode::SecretedNglycSkipped,
            ConstructDiagnosticCategory::ChemicalLiability,
        ),
    ] {
        let rows: Vec<_> = dc.iter().filter(|d| d.code == code).collect();
        assert_eq!(
            (rows.len(), rows[0].chain_id, rows[0].category),
            (1, None, cat)
        );
    }
    assert_eq!(
        rep_cyto.skipped_count,
        dc.iter()
            .filter(|d| d.severity == ConstructDiagnosticSeverity::Skipped)
            .count()
    );

    let rep_sec = audit_with_intent(&svc, &fasta, ConstructCompartmentIntent::Secreted);
    let ds = rep_sec.all_diagnostics();
    for (code, cat) in [
        (
            AuditSkippedCode::ProssRescueSkipped,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
        ),
        (
            AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
        ),
        (
            AuditSkippedCode::NDegronSkipped,
            ConstructDiagnosticCategory::CleavageAndTermini,
        ),
    ] {
        let rows: Vec<_> = ds.iter().filter(|d| d.code == code).collect();
        assert_eq!(
            (rows.len(), rows[0].chain_id, rows[0].category),
            (1, None, cat)
        );
    }
    assert_eq!(
        rep_sec.skipped_count,
        ds.iter()
            .filter(|d| d.severity == ConstructDiagnosticSeverity::Skipped)
            .count()
    );
}

// =============================================================================
// Wave 2 PR7: plmDCA / Potts Policy, Synthetic Initiator M1 & Pool Pass-2 Policy
// =============================================================================

fn build_deep_plmdca_stockholm(
    fam_id: &str,
    fam_ac: &str,
    centroid: &str,
    conserved_cols: &[usize],
    n_homologs: usize,
) -> String {
    const ALPH: &[u8] = b"ADEFGHIKLMNPQRSTVWY";
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID {fam_id}\n#=GF AC {fam_ac}\n{fam_id}_CENTROID {centroid}\n"
    );
    let bytes = centroid.as_bytes();
    for h in 0..n_homologs {
        let mut row = bytes.to_vec();
        let mut state = (h as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for (p, slot) in row.iter_mut().enumerate() {
            if conserved_cols.contains(&p) || (p + h) % 4 != 0 {
                continue;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let idx = usize::try_from(state % (ALPH.len() as u64)).unwrap_or(0);
            let aa = ALPH[idx];
            *slot = if aa == *slot {
                ALPH[(idx + 1) % ALPH.len()]
            } else {
                aa
            };
        }
        let _ = writeln!(
            sto,
            "{fam_id}_H{h:03}/1-{} {}",
            row.len(),
            std::str::from_utf8(&row).expect("utf8")
        );
    }
    sto.push_str("//\n");
    sto
}

#[test]
fn test_potts_policy_skip_vs_contact_mfdca_and_initial_policy_routing() {
    let centroid = diverse_seq(96, 0x1010_2020);
    let centroid_res = parse_res(&centroid);
    let sto = build_deep_plmdca_stockholm("DEEP_DOM", "PF99001", &centroid, &[15, 30, 45, 60], 110);
    let p3d = synth_helix_p3d(&centroid_res, "DEEP_DOM_CENTROID", true);
    let svc = open_sto_vault(&sto);
    let cid_deep = ClusterId::ZERO;

    let build_tbl = |potts_policy| {
        svc.build_hoisted_epistasis_table_with_options(
            cid_deep,
            HoistedEpistasisBuildOptions {
                max_active_cols: 48,
                top_k: 16,
                precomputed_3d: Some(&p3d),
                potts_policy,
                ..HoistedEpistasisBuildOptions::default()
            },
        )
        .expect("hoisted")
    };
    let (clade_skip, tbl_skip) = build_tbl(PottsSolvePolicy::Skip);
    let (clade_mfdca, tbl_mfdca) = build_tbl(PottsSolvePolicy::ContactMfDcaOnly);
    assert!(clade_mfdca.neff >= 64.0 && (clade_skip.neff - clade_mfdca.neff).abs() < 1e-6);
    assert!(tbl_skip.potts_model().is_none());
    assert_eq!(tbl_mfdca.potts_regime(), PottsSolverRegime::DualWoodbury);
    assert_eq!(
        (tbl_skip.gating_mode, tbl_mfdca.gating_mode),
        (
            EpistasisGatingMode::Contact3dGated,
            EpistasisGatingMode::Contact3dGated
        )
    );
    assert_eq!(tbl_skip.dms_delta_e, tbl_mfdca.dms_delta_e);
    assert_eq!(
        tbl_skip.dms_delta_e_epistatic(),
        tbl_mfdca.dms_delta_e_epistatic()
    );
    assert!(!tbl_mfdca.epistasis_report.top_couplings.is_empty());
    assert!(
        tbl_mfdca
            .epistasis_report
            .top_couplings
            .iter()
            .any(|c| c.distance_angstroms.is_some())
    );

    // Initial Potts solve policy routes ONLY primary epistasis / DMS to ContactMfDcaOnly
    let fasta = ">Q\nACDEFGHIKLMNPQRSTVWY\n";
    let base = ConstructAuditQuery::new(fasta);
    let mut q_cid = ConstructAuditQuery::new(fasta);
    q_cid.cluster_selector = Some(ClusterSelector::ByFamily("PF99101"));
    let mut q_rescue = ConstructAuditQuery::new(fasta);
    q_rescue.include_rescue = true;
    let batch = vec![fasta.to_owned()];
    let mut q_batch = ConstructAuditQuery::new(fasta);
    q_batch.batch_construct_seqs = Some(&batch);
    let mut q_epi = ConstructAuditQuery::new(fasta);
    q_epi.include_epistasis = true;
    let mut q_dms = ConstructAuditQuery::new(fasta);
    q_dms.dms_span = Some(cspan(1, 10));

    for (q, primary, expected) in [
        (&base, true, PottsSolvePolicy::Skip),
        (&base, false, PottsSolvePolicy::Skip),
        (&q_cid, true, PottsSolvePolicy::Skip),
        (&q_rescue, true, PottsSolvePolicy::Skip),
        (&q_batch, true, PottsSolvePolicy::Skip),
        (&q_epi, true, PottsSolvePolicy::ContactMfDcaOnly),
        (&q_epi, false, PottsSolvePolicy::Skip),
        (&q_dms, true, PottsSolvePolicy::ContactMfDcaOnly),
        (&q_dms, false, PottsSolvePolicy::Skip),
    ] {
        assert_eq!(initial_potts_solve_policy(q, primary), expected);
    }
}

#[test]
fn test_lazy_plmdca_audit_triggers_and_multidomain_domain2_knockout() {
    let dom1 = mutate_ascii(&diverse_seq(90, 0x2222_3333), &[(40, b'W')]);
    let dom2 = mutate_ascii(&diverse_seq(90, 0x4444_5555), &[(40, b'W')]);
    let sto = format!(
        "{}{}",
        build_deep_plmdca_stockholm("DOM_ONE", "PF99101", &dom1, &[20, 40, 60], 110),
        build_deep_plmdca_stockholm("DOM_TWO", "PF99102", &dom2, &[20, 40, 60], 110),
    );
    let svc = open_sto_p3d_vault_unwarmed(
        &sto,
        vec![wwpdb_helix_p3d_chain(
            "DOM_ONE_CENTROID",
            None,
            &dom1,
            Vec::new(),
            Vec::new(),
        )],
    );

    let fasta_wt = format!(">WT_DOM1\n{dom1}\n");
    let rep_def = audit_fasta(&svc, &fasta_wt);
    assert_eq!(rep_def.chains.len(), 1);
    assert!(rep_def.chains[0].epistasis.is_none());
    assert!(
        audit_epistasis(&svc, &fasta_wt).chains[0]
            .epistasis
            .is_some()
    );

    let mut q_cid = ConstructAuditQuery::new(&fasta_wt);
    q_cid.cluster_selector = Some(ClusterSelector::ByFamily("PF99101"));
    assert!(
        svc.audit_construct(&q_cid).expect("cid").chains[0]
            .construct_fitness
            .is_some()
    );

    let var_str = mutate_ascii(&dom1, &[(40, b'D')]);
    let batch = vec![dom1.clone(), var_str.clone()];
    let mut q_batch = ConstructAuditQuery::new(&fasta_wt);
    q_batch.batch_construct_seqs = Some(&batch);
    assert_eq!(
        svc.audit_construct(&q_batch)
            .expect("batch")
            .batch_leaderboard
            .as_ref()
            .map(Vec::len),
        Some(2)
    );

    let mut q_dms = ConstructAuditQuery::new(&fasta_wt);
    q_dms.dms_span = Some(cspan(35, 45));
    assert!(
        svc.audit_construct(&q_dms)
            .expect("dms")
            .dms_window
            .is_some()
    );

    let mut q_rescue = ConstructAuditQuery::new(&fasta_wt);
    q_rescue.include_rescue = true;
    assert_eq!(
        svc.audit_construct(&q_rescue).expect("rescue").chains.len(),
        1
    );

    let rep_ko = audit_fasta(&svc, &format!(">KO_DOM1\n{var_str}\n"));
    let fit_ko = rep_ko.chains[0].construct_fitness.as_ref().expect("ko fit");
    assert_eq!(
        (fit_ko.mutated_positions, fit_ko.effect_class),
        (1, Some(MutationalEffectClass::EvolutionarilyIntolerant))
    );

    let chimera = format!(
        ">CHIMERA_D2_KO\n{dom1}GGGGSGGGGSGGGGS{}\n",
        mutate_ascii(&dom2, &[(40, b'D')])
    );
    let rep_multi = audit_fasta(&svc, &chimera);
    let fit_multi = rep_multi.chains[0]
        .construct_fitness
        .as_ref()
        .expect("multi fit");
    assert!(fit_multi.mutated_positions >= 1);
    assert_eq!(
        fit_multi.effect_class,
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
    assert!(rep_multi.has_issue_code(AuditIssueCode::EvolutionaryFitnessDestabilizing));
}

struct SyntheticM1KinaseFixture {
    parent_str: String,
    parent_res: Vec<Residue>,
    mpnn: Arc<MpnnModelSet>,
    svc: VaultService<LocalMmapStorage>,
}

fn build_synthetic_m1_kinase_fixture(dir: &Path) -> SyntheticM1KinaseFixture {
    let parent_str = mutate_ascii(
        &diverse_seq(180, 0x7777_1111),
        &[(0, b'A'), (10, b'D'), (50, b'E')],
    );
    let parent_res = parse_res(&parent_str);
    let sto = build_deep_plmdca_stockholm("KINASE_FL", "PF99201", &parent_str, &[50, 71, 96], 80);
    let p3d_chain = wwpdb_helix_p3d_chain(
        "KINASE_FL_CENTROID",
        None,
        &parent_str,
        Vec::new(),
        Vec::new(),
    );
    let mpnn = write_tiny_mpnn_model(dir);
    let svc =
        build_service_in_dir(dir, &sto, vec![p3d_chain], false).with_mpnn_models(Arc::clone(&mpnn));
    SyntheticM1KinaseFixture {
        parent_str,
        parent_res,
        mpnn,
        svc,
    }
}

#[test]
fn test_synthetic_m1_subcloned_wt_and_mpnn_zero_point() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fx = build_synthetic_m1_kinase_fixture(dir.path());

    // Subcloned WT: MSA-only, MsaPlusMpnn3d, and Mpnn3dOnly all report 0 mutations / NearlyNeutral
    let subcloned_wt = format!("M{}", &fx.parent_str[51..]);
    let subcloned_wt_res = parse_res(&subcloned_wt);
    let fasta_sub_wt = format!(">SUBCLONED_WT\n{subcloned_wt}\n");
    for include_epi in [false, true] {
        let rep = audit_with_parent(&fx.svc, &fasta_sub_wt, &fx.parent_str, include_epi);
        let fit = rep.chains[0].construct_fitness.as_ref().expect("wt fit");
        assert_eq!(fit.mutated_positions, 0);
        assert!(fit.delta_e_total.abs() < 1e-5);
        assert_eq!(fit.effect_class, Some(MutationalEffectClass::NearlyNeutral));
        if !include_epi {
            assert!(
                fit.unscored_out_of_domain_positions.is_empty()
                    && rep.chains[0].violations.is_empty()
            );
        }
    }

    let p3d_pre = synth_helix_p3d(&fx.parent_res, "KINASE_FL_3D", true);
    let resolved_parent = ResolvedParentChain {
        label: "KINASE_FL".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "KINASE_FL".to_owned(),
        },
        residues: fx.parent_res,
    };
    let mut mpnn_cache = ChainMpnnCache::default();
    let mpnn_fit = eval_mpnn_3d(
        &subcloned_wt_res,
        &p3d_pre,
        &fx.mpnn,
        Some(&resolved_parent),
        &mut mpnn_cache,
    )
    .expect("mpnn")
    .scored()
    .expect("mpnn scored")
    .clone();
    assert_eq!(
        (
            mpnn_fit.fitness_source,
            mpnn_fit.mutated_positions,
            mpnn_fit.effect_class
        ),
        (
            Some(FitnessSource::Mpnn3dOnly),
            0,
            Some(MutationalEffectClass::NearlyNeutral)
        )
    );
    assert!(
        mpnn_fit.delta_e_total.abs() < 1e-5 && mpnn_fit.unscored_out_of_domain_positions.is_empty()
    );
}

#[test]
fn test_synthetic_m1_double_mutant_and_shallow_truncation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fx = build_synthetic_m1_kinase_fixture(dir.path());
    let subcloned_wt = format!("M{}", &fx.parent_str[51..]);

    // Subcloned double mutant: exact 2 mutations (never 3 with synthetic Met1) & no pos-1 violation
    let sub_2mut = flip_aa(&subcloned_wt, &[21, 46], b'P', b'W');
    let rep_mut = audit_with_parent(
        &fx.svc,
        &format!(">SUBCLONED_2MUT\n{sub_2mut}\n"),
        &fx.parent_str,
        false,
    );
    assert_eq!(
        rep_mut.chains[0]
            .construct_fitness
            .as_ref()
            .expect("2mut fit")
            .mutated_positions,
        2
    );
    assert!(
        !rep_mut.chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based == Some(cpos(1)))
    );

    // Shallow truncation (ref_pos0 = 10): 0 mutations & 0 false N-terminal Deleted violations
    let rep_shallow = audit_with_parent(
        &fx.svc,
        &format!(">SHALLOW_SUB\nM{}\n", &fx.parent_str[11..]),
        &fx.parent_str,
        false,
    );
    assert_eq!(
        rep_shallow.chains[0]
            .construct_fitness
            .as_ref()
            .expect("shallow fit")
            .mutated_positions,
        0
    );
    assert!(rep_shallow.chains[0].violations.is_empty());
}

#[test]
fn test_synthetic_m1_negative_controls_anchor_precedence_and_multidomain_clade() {
    let full_str = mutate_ascii(&diverse_seq(170, 0x8888_2222), &[(0, b'A'), (50, b'E')]);
    let full_res = parse_res(&full_str);
    let sub_wt_res = parse_res(&format!("M{}", &full_str[51..]));
    let full_l50_res = parse_res(&mutate_ascii(&full_str, &[(50, b'L')]));
    let fl_m1_res = parse_res(&mutate_ascii(&full_str, &[(0, b'M')]));
    let sub_a_res = parse_res(&format!("A{}", &full_str[51..]));
    let noisy_res = parse_res(&flip_aa(
        &format!("M{}", &full_str[51..]),
        &[1, 2, 3, 4, 5],
        b'P',
        b'W',
    ));

    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&sub_wt_res, &full_res, true),
        InitiatorMet1Exemption::ExemptLeadingMet1
    );
    assert_eq!(
        detect_synthetic_initiator_m1_vs_ref(&sub_wt_res, &full_l50_res, true),
        InitiatorMet1Exemption::ExemptLeadingMet1
    );
    for (q, starts_at_0) in [
        (&sub_wt_res, false),
        (&fl_m1_res, true),
        (&sub_a_res, true),
        (&noisy_res, true),
    ] {
        assert_eq!(
            detect_synthetic_initiator_m1_vs_ref(q, &full_res, starts_at_0),
            InitiatorMet1Exemption::None
        );
    }

    let dom2 = diverse_seq(90, 0x9999_3333);
    let sto = format!(
        "{}{}",
        build_deep_plmdca_stockholm("ANC_PREC", "PF99301", &full_str, &[50], 80),
        build_deep_plmdca_stockholm("DOM_TWO", "PF99302", &dom2, &[25], 80),
    );
    let svc = open_sto_vault(&sto);
    let subcloned_parent = format!("E{}", &full_str[51..]);
    let fasta_sub = format!(">SUB_VS_SUBPARENT\nM{}\n", &full_str[51..]);
    let rep_prec = audit_with_parent(&svc, &fasta_sub, &subcloned_parent, false);
    assert_eq!(
        rep_prec.chains[0]
            .construct_fitness
            .as_ref()
            .expect("prec fit")
            .mutated_positions,
        1
    );

    assert!(
        !audit_fasta(&svc, &fasta_sub).chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based == Some(cpos(1)))
    );
    let chimera_m1 = format!(">CHIMERA_M1\nM{}GGGGSGGGGSGGGGS{dom2}\n", &full_str[51..]);
    assert!(
        !audit_fasta(&svc, &chimera_m1).chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based == Some(cpos(1)))
    );
}

fn mk_pass2_domain_seg<'a>(
    hit: &'a pvault_query::reader::TransitiveClusterHit,
    s0: usize,
    e0: usize,
    lbl: &str,
) -> DomainCoverSegment<'a> {
    DomainCoverSegment {
        hit,
        topology: DomainTopologySpan::Contiguous(hit.query_span),
        residue_map: DomainResidueMap::contiguous(s0, e0),
        is_primary: false,
        label: lbl.to_owned(),
    }
}

#[test]
fn test_pool_pass2_policy_matrix() {
    let seq = diverse_seq(200, 0x7777_8888);
    let residues = parse_res(&seq);
    let fasta = format!(">POLY\n{seq}\n");
    let parent = ResolvedParentChain {
        label: "PARENT".to_owned(),
        residues: residues.clone(),
        source: ResolvedParentSource::P3dTemplate {
            chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
            accession: "PARENT".to_owned(),
        },
    };
    let (map_long, map_short, map_tag) = (
        DomainResidueMap::contiguous(60, 140),
        DomainResidueMap::contiguous(0, 35),
        DomainResidueMap::contiguous(0, 50),
    );

    let q_def = ConstructAuditQuery::new(&fasta);
    let ctx_def = SegmentPass2PolicyCtx {
        chain_residues: &residues[..180],
        query: &q_def,
        explicit_parent: None,
        mature_bounds: Some((0, 180)),
        stage1_topology_spans: None,
    };
    let mut lazy_topo = None;
    assert_eq!(
        initial_primary_pool_pass2_policy(&q_def, None),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_def, &map_long, true, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_def, &map_long, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert!(lazy_topo.is_none());

    let mut q_dms = ConstructAuditQuery::new(&fasta);
    q_dms.dms_span = Some(cspan(1, 10));
    let ctx_dms = SegmentPass2PolicyCtx {
        chain_residues: &residues[..180],
        query: &q_dms,
        explicit_parent: None,
        mature_bounds: Some((0, 180)),
        stage1_topology_spans: None,
    };
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_dms, &map_long, true, &mut lazy_topo),
        EpistasisPoolPass2Policy::FullAdaptive
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_dms, &map_long, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert!(lazy_topo.is_none());

    let mut q_epi = ConstructAuditQuery::new(&fasta);
    q_epi.include_epistasis = true;
    let ctx_epi = SegmentPass2PolicyCtx {
        chain_residues: &residues[..180],
        query: &q_epi,
        explicit_parent: Some(&parent),
        mature_bounds: Some((45, 180)),
        stage1_topology_spans: None,
    };
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_epi, &map_short, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_epi, &map_tag, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::Pass1Only
    );
    assert!(lazy_topo.is_none());
    assert_eq!(
        resolve_segment_pool_pass2_policy(&ctx_epi, &map_long, false, &mut lazy_topo),
        EpistasisPoolPass2Policy::FullAdaptive
    );
    assert!(lazy_topo.is_some());
}

#[test]
fn test_pool_pass2_interval_union_and_permutation_invariance() {
    let seq = diverse_seq(200, 0x7777_8888);
    let residues = parse_res(&seq);
    let fasta = format!(">POLY\n{seq}\n");

    // Exact interval-union coverage & TM preservation
    let map_55 = DomainResidueMap::contiguous(0, 55);
    let sp = topo_span(TopologySpanKind::SignalPeptide, 1, 22, 0.9);
    let idr_ov = topo_span(TopologySpanKind::LowComplexityIdr, 1, 22, 0.9);
    let tm = topo_span(TopologySpanKind::TransmembraneHelix, 1, 55, 0.95);
    let idr_dom = topo_span(TopologySpanKind::LowComplexityIdr, 1, 45, 0.95);
    assert!(!is_segment_non_globular_idr_or_sp_overhang(
        &residues[..120],
        &map_55,
        &[sp, idr_ov]
    ));
    assert!(!is_segment_non_globular_idr_or_sp_overhang(
        &residues[..120],
        &map_55,
        &[idr_ov, sp]
    ));
    assert!(!is_segment_non_globular_idr_or_sp_overhang(
        &residues[..120],
        &map_55,
        &[tm]
    ));
    assert!(is_segment_non_globular_idr_or_sp_overhang(
        &residues[..120],
        &map_55,
        &[idr_dom]
    ));

    // Pre-reduction permutation invariance
    let mut q_epi = ConstructAuditQuery::new(&fasta);
    q_epi.include_epistasis = true;
    let ctx_rep = SegmentPass2PolicyCtx {
        chain_residues: &residues,
        query: &q_epi,
        explicit_parent: None,
        mature_bounds: Some((0, 200)),
        stage1_topology_spans: None,
    };
    let mk_hit = |s1: u16, e1: u16| {
        let len = e1 - s1 + 1;
        let mut h = default_transitive_hit(7, len);
        h.query_span = cspan(s1, e1);
        h.cov_query = 40;
        h.cov_target = 90;
        h.pct_id_to_query = 80;
        h.pct_id_aligned = 80;
        h.core_pct_id = 80;
        h
    };
    let (h_short, h_long) = (mk_hit(1, 30), mk_hit(61, 140));
    let p1 = pre_reduce_multidomain_cluster_plans(
        &ctx_rep,
        true,
        &[
            mk_pass2_domain_seg(&h_short, 0, 30, "S"),
            mk_pass2_domain_seg(&h_long, 60, 140, "L"),
        ],
    );
    let p2 = pre_reduce_multidomain_cluster_plans(
        &ctx_rep,
        true,
        &[
            mk_pass2_domain_seg(&h_long, 60, 140, "L"),
            mk_pass2_domain_seg(&h_short, 0, 30, "S"),
        ],
    );
    assert_eq!(p1.len(), 1);
    assert_eq!(p1, p2);
    assert_eq!(p1[0].pass2_policy, EpistasisPoolPass2Policy::FullAdaptive);
}

#[test]
fn test_ensure_domain_table_cached_defensive_three_field_lattice_join() {
    let centroid = diverse_seq(96, 0x1010_2020);
    let centroid_res = parse_res(&centroid);
    let fasta = format!(">CACHE\n{centroid}\n");
    let mut q_epi = ConstructAuditQuery::new(&fasta);
    q_epi.include_epistasis = true;
    let sto = build_deep_plmdca_stockholm("CACHE_DOM", "PF99009", &centroid, &[15, 30, 45], 110);
    let p3d = synth_helix_p3d(&centroid_res, "CACHE_DOM_CENTROID", true);
    let handle = open_sto_vault(&sto);
    let audit_svc = AuditSvc(&handle.service);
    let mut cache: Vec<CachedDomainTableEntry> = Vec::new();

    for (use_3d, potts, pass2, expect_3d, expect_potts, expect_pass2) in [
        (
            false,
            PottsSolvePolicy::Skip,
            EpistasisPoolPass2Policy::Pass1Only,
            false,
            PottsSolvePolicy::Skip,
            EpistasisPoolPass2Policy::Pass1Only,
        ),
        (
            true,
            PottsSolvePolicy::ContactMfDcaOnly,
            EpistasisPoolPass2Policy::FullAdaptive,
            true,
            PottsSolvePolicy::ContactMfDcaOnly,
            EpistasisPoolPass2Policy::FullAdaptive,
        ),
        (
            false,
            PottsSolvePolicy::Skip,
            EpistasisPoolPass2Policy::Pass1Only,
            true,
            PottsSolvePolicy::ContactMfDcaOnly,
            EpistasisPoolPass2Policy::FullAdaptive,
        ),
    ] {
        let idx = audit_svc
            .ensure_domain_table_cached(
                &mut cache,
                &DomainTableCacheRequest {
                    cluster_id: ClusterId::ZERO,
                    query: &q_epi,
                    pre_resolved_3d: Some(&p3d),
                    use_primary_3d: use_3d,
                    potts_policy: potts,
                    pass2_policy: pass2,
                    pinned_seq_id: None,
                    precomputed_primary_hits: None,
                },
            )
            .expect("cache");
        assert_eq!((idx, cache.len()), (0, 1));
        assert_eq!(
            (
                cache[0].use_primary_3d,
                cache[0].potts_policy,
                cache[0].pass2_policy
            ),
            (expect_3d, expect_potts, expect_pass2)
        );
    }
    assert_eq!(
        cache[0].hoisted.potts_regime(),
        PottsSolverRegime::DualWoodbury
    );
}

// =============================================================================
// Wave 3a: Orphan Degradation, Unnamed UniRef Hints & Two-Mode Batch Leaderboard
// =============================================================================

#[test]
fn test_wave3a_orphan_degradation_and_validation_guards() {
    let (_tmp, svc, _wt_seqs) = build_polymorphic_audit_test_service();
    let orphan_seq = "MQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNM";
    let batch = vec![
        format!("orphan_wt:{orphan_seq}"),
        "orphan_m1:MAWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNMQWERTYIPASDFGHKLCVNM".to_owned(),
    ];

    // 1. uniref30_2601 orphan degrades batch gracefully and escalates explicit dms_span to
    // Warning: DMS_WINDOW_UNALIGNED without self-retry suggestion (`INV-P2-2-ORPHAN-DMS-NO-SILENT-PASS-1`).
    let mut q_u = ConstructAuditQuery::new(orphan_seq).with_vault_name("uniref30_2601");
    q_u.batch_construct_seqs = Some(&batch);
    q_u.dms_span = Some(cspan(1, 10));
    let rep_u = svc.audit_construct(&q_u).expect("orphan uniref");
    assert_eq!(
        (rep_u.chains.len(), rep_u.chains[0].seq_len),
        (1, orphan_seq.len())
    );
    assert!(rep_u.batch_leaderboard.is_none() && rep_u.dms_window.is_none());
    assert_eq!(rep_u.status, ConstructPreFlightStatus::Warning);
    assert_coherent(&rep_u, "orphan uniref dms");
    let b_reason = &rep_u
        .checks
        .skipped
        .iter()
        .find(|d| d.code == AuditSkippedCode::BatchRankingSkipped)
        .expect("batch skip")
        .reason;
    assert!(
        !b_reason.contains("retry against a deeper vault")
            && b_reason.contains("No deeper homologs exist in 'uniref30_2601'")
    );
    let d_warn = rep_u
        .issues
        .iter()
        .find(|d| d.code == AuditIssueCode::DmsWindowUnaligned)
        .expect("orphan dms warning");
    assert_eq!(d_warn.severity, AuditIssueSeverity::Warning);
    assert!(d_warn.message.contains("1..=10") && d_warn.message.contains("orphan/de novo"));
    assert!(
        d_warn
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("No deeper homologs exist in 'uniref30_2601'"))
    );

    // 2. sprot2503 recommends uniref30_2601 on Warning: DMS_WINDOW_UNALIGNED
    let mut q_s = ConstructAuditQuery::new(orphan_seq).with_vault_name("sprot2503");
    q_s.dms_span = Some(cspan(1, 10));
    let rep_s = svc.audit_construct(&q_s).expect("sprot");
    assert_eq!(rep_s.status, ConstructPreFlightStatus::Warning);
    assert_coherent(&rep_s, "orphan sprot dms");
    let s_rem = rep_s
        .issues
        .iter()
        .find(|d| d.code == AuditIssueCode::DmsWindowUnaligned)
        .and_then(|d| d.remediation.as_deref())
        .unwrap_or("");
    assert!(s_rem.contains("uniref30_2601"));

    // 3. Explicit validation errors still fail closed on orphan
    let mut q_bad_span = ConstructAuditQuery::new(orphan_seq).with_vault_name("uniref30_2601");
    q_bad_span.dms_span = Some(cspan(50, 90));
    assert!(svc.audit_construct(&q_bad_span).is_err());
    let empty_batch: Vec<String> = Vec::new();
    let mut q_empty = ConstructAuditQuery::new(orphan_seq);
    q_empty.batch_construct_seqs = Some(&empty_batch);
    assert!(svc.audit_construct(&q_empty).is_err());
    let two_chains = format!(">c1\n{orphan_seq}\n>c2\n{orphan_seq}");
    let mut q_multi = ConstructAuditQuery::new(&two_chains);
    q_multi.dms_span = Some(cspan(1, 5));
    assert!(svc.audit_construct(&q_multi).is_err());
}

#[test]
fn test_wave3a_unnamed_uniref_hint_and_two_mode_batch_parity() {
    // 1. Unnamed UniRef vault suppresses uniref30_2601 retry hint
    let sto_u = concat!(
        "# STOCKHOLM 1.0\n#=GF ID UniRefSingleA\n#=GF AC UniRef30_Q99999\n",
        "UniRef100_Q99999 MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID UniRefSingleB\n#=GF AC UniRef30_Q99998\n",
        "UniRef100_Q99998 ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n",
    );
    let svc_u = open_sto_vault(sto_u);
    let mut q_un =
        ConstructAuditQuery::new("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    q_un.dms_span = Some(cspan(1, 8));
    let diags_un = svc_u
        .audit_construct(&q_un)
        .expect("unnamed uniref")
        .all_diagnostics();
    let rem_un = find_code(&diags_un, AuditSkippedCode::DmsSkipped)
        .expect("DMS_SKIPPED")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(!rem_un.contains("uniref30_2601"));

    // 2. Two-mode batch & 1-based top_defect parity
    let (_tmp, svc, wt_seqs) = build_polymorphic_audit_test_service();
    let wt_seq = &wt_seqs[0];
    let mut_seq = flip_aa(wt_seq, &[11], b'W', b'A');
    let batch2 = vec![
        format!("wt:{wt_seq}"),
        format!("m12:{mut_seq}"),
        "gfp_out:MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTL".to_owned(),
    ];
    let mut q_b = ConstructAuditQuery::new(wt_seq).with_vault_name("sprot2503");
    q_b.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_b.batch_construct_seqs = Some(&batch2);
    let rep_b = svc.audit_construct(&q_b).expect("batch mode 1");
    let lb = rep_b.batch_leaderboard.as_ref().expect("leaderboard");
    assert_eq!(lb.len(), 3);
    assert_eq!(
        (
            rep_b
                .batch_leaderboard_meta
                .as_ref()
                .map(|m| m.ranking_mode),
            lb[0].construct_label.as_str(),
            lb[0].effect_class
        ),
        (
            Some(BatchRankingMode::ParentAnchored),
            "wt",
            Some(MutationalEffectClass::NearlyNeutral)
        )
    );
    assert_eq!(
        (
            lb[2].construct_label.as_str(),
            lb[2].status,
            lb[2].effect_class,
            lb[2].top_defect.as_deref()
        ),
        (
            "gfp_out",
            pvault_core::epistasis::BatchVariantStatus::Outlier(
                pvault_core::epistasis::BatchOutlierKind::UnalignedOutlier
            ),
            None,
            None
        )
    );
    assert!(
        lb.iter()
            .find(|e| e.construct_label == "m12")
            .expect("m12")
            .top_defect
            .as_deref()
            .unwrap_or("")
            .contains("12")
    );
}

// =============================================================================
// Wave 4a: Band-1/2 Anchoring, DOMAK 3D Completeness, Uniform Deep Gate & Composite 3D
// =============================================================================

fn build_dense_globular_lobe_4x4(n: usize, origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    build_dense_globular_lobe(n, origin, GlobularLobeLayout::SerpentineGrid4x4)
}

fn run_w4a_diags(
    chain: &ChainViabilityDto,
    vault_name: Option<&str>,
    clade: &CladeEvalOutcome,
    fitness: Option<&FitnessEvalOutcome>,
    domain_completeness: DomainCompleteness,
    pross: &RescueTrackOutcome<ProssRescueMutationDto, ProssRescueAbstention>,
    serp: &RescueTrackOutcome<SerpPatchDto, SerpRescueAbstention>,
) -> Vec<TestDiagnosticItem> {
    let fit = fitness
        .cloned()
        .unwrap_or_else(|| clade.reconcile_msa_fitness(FitnessEvalOutcome::NotApplicable));
    TestDiagFixtureSpec::new(chain)
        .vault_name(vault_name)
        .clade(clade.clone())
        .fitness(fit)
        .domain_completeness(domain_completeness)
        .pross(pross.clone())
        .serp(serp.clone())
        .crop_decision(CropDecision::NotNeeded)
        .emit()
}

#[test]
fn wave4a_req1_band1_parent_anchor_destabilizing_verdict_and_zero_wt_fp() {
    let mut wt_gfp = diverse_bytes(100, 1);
    let mut cent = wt_gfp.clone();
    for (pos, aa) in cent.iter_mut().enumerate() {
        if pos % 10 < 2 {
            *aa = if *aa == b'A' { b'V' } else { b'A' };
        }
    }
    (cent[42], cent[50], wt_gfp[42], wt_gfp[50]) = (b'W', b'Y', b'W', b'Y');
    let (wt_str, cent_str) = (
        std::str::from_utf8(&wt_gfp).unwrap(),
        std::str::from_utf8(&cent).unwrap(),
    );

    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID GFP_TEST\n#=GF AC PF99001.1\nCENTROID_GFP/1-100 {cent_str}--\n"
    );
    for i in 0..180usize {
        let (mut mem, rand_row) = (cent.clone(), diverse_bytes(100, 1000 + i));
        for k in 0..(28 + (i % 25)) {
            let col = (i * 13 + k * 7) % 100;
            if col != 42 && col != 50 {
                mem[col] = rand_row[col];
            }
        }
        mem.extend_from_slice(b"GG");
        let _ = writeln!(
            sto,
            "FUZZY_{i:03}/1-102 {}",
            std::str::from_utf8(&mem).unwrap()
        );
    }
    let _ = writeln!(sto, "WT_GFP_REF/1-100 {wt_str}--\n//");

    let svc = open_sto_vault(&sto);
    let rep_wt = audit_epistasis(&svc, &format!(">WT_GFP\n{wt_str}"));
    let fit_wt = rep_wt.chains[0].construct_fitness.as_ref().expect("wt fit");
    assert_eq!(
        (fit_wt.mutated_positions, fit_wt.effect_class),
        (0, Some(MutationalEffectClass::NearlyNeutral))
    );
    assert!((fit_wt.reference_pct_id - 100.0).abs() < 0.05 && fit_wt.delta_e_total.abs() < 1e-4);
    assert_no_code_str(
        &rep_wt.all_diagnostics(),
        "EVOLUTIONARY_FITNESS_DESTABILIZING",
        "WT GFP",
    );

    let destroyed = mutate_ascii(wt_str, &[(42, b'D'), (50, b'D')]);
    let rep_dest = audit_epistasis(&svc, &format!(">gfp_core_destroyed\n{destroyed}"));
    let ch_dest = &rep_dest.chains[0];
    let fit_dest = ch_dest.construct_fitness.as_ref().expect("dest fit");
    assert_eq!(
        (fit_dest.mutated_positions, fit_dest.effect_class),
        (2, Some(MutationalEffectClass::EvolutionarilyIntolerant))
    );
    assert!(fit_dest.reference_pct_id >= 97.5 && fit_dest.delta_e_total < -1.0);
    let d_dest = rep_dest.all_diagnostics();
    assert_has_code_sev(
        &d_dest,
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        ConstructDiagnosticSeverity::Warning,
        "dest",
    );
    assert_no_code_str(&d_dest, "CLADE_CONSERVATION_PASS", "dest");
    assert_ne!(ch_dest.status, ConstructPreFlightStatus::NoIssuesFound);
}

#[test]
fn wave4a_req1_radical_buried_core_3d_escalation_and_natural_ortholog_drift() {
    let mut cent_bytes = diverse_bytes(120, 21);
    let cent_res = parse_res(std::str::from_utf8(&cent_bytes).unwrap());
    let atoms = synthesize_compact_globular_backbone(&cent_res);
    let dssp =
        pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps(&atoms, Some(&cent_res), &[]);
    let (hotspots, _) = pvault_3d::compute_spatial_conservation_and_hse(&atoms, None);
    let buried_cols: Vec<usize> = (10..110)
        .filter(|&i| {
            dssp.is_core(i) && hotspots[i].hse_up > pvault_3d::SURFACE_LIABILITY_HSE_UP_MAX
        })
        .collect();
    assert!(buried_cols.len() >= 2);
    let (core_mut_col, core_wt_diff_col) = (buried_cols[0], buried_cols[1]);
    (cent_bytes[core_mut_col], cent_bytes[core_wt_diff_col]) = (b'I', b'L');
    let mut parent_bytes = cent_bytes.clone();
    parent_bytes[core_wt_diff_col] = b'V';
    let (cent_str, parent_str) = (
        std::str::from_utf8(&cent_bytes).unwrap(),
        std::str::from_utf8(&parent_bytes).unwrap(),
    );

    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID CORE3D_TEST\n#=GF AC PF99009.1\nP99009/1-120 {cent_str}\n"
    );
    for i in 0..18usize {
        let (mut mem, rand_row) = (cent_bytes.clone(), diverse_bytes(120, 2000 + i));
        for col in 0..120usize {
            if col != core_mut_col && col != core_wt_diff_col && (col + i) % 4 == 0 {
                mem[col] = rand_row[col];
            }
        }
        let _ = writeln!(
            sto,
            "CORE_M{i:02}/1-120 {}",
            std::str::from_utf8(&mem).unwrap()
        );
    }
    let _ = writeln!(sto, "PARENT_WT/1-120 {parent_str}\n//");

    let p3d_chain = TestP3dChainSpec::new("1COR_A", cent_str)
        .secondary("P99009")
        .source(StructureSource::AlphaFold3)
        .no_resolution()
        .quality(92)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    let svc = open_sto_p3d_vault_unwarmed(&sto, vec![p3d_chain]);

    let var_col = (0..120)
        .find(|&c| c != core_mut_col && c != core_wt_diff_col && !dssp.is_core(c))
        .unwrap_or(0);
    let benign = flip_aa(parent_str, &[var_col], b'S', b'T');
    assert_no_code_str(
        &audit_fasta(&svc, &format!(">benign_wt\n{benign}")).all_diagnostics(),
        "EVOLUTIONARY_FITNESS_DESTABILIZING",
        "unmutated buried",
    );

    let radical = mutate_ascii(parent_str, &[(core_mut_col, b'D')]);
    assert_has_code_sev(
        &audit_fasta(&svc, &format!(">radical_core\n{radical}")).all_diagnostics(),
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        ConstructDiagnosticSeverity::Warning,
        "radical buried",
    );

    // Natural ortholog drift (`DeleteriousInfo`) omits negative ΔE in CLADE_CONSERVATION_PASS
    let wt_bytes = diverse_bytes(100, 1);
    let mut ch_drift = make_minimal_chain_dto(&parse_res(std::str::from_utf8(&wt_bytes).unwrap()));
    (ch_drift.homolog_count, ch_drift.neff) = (60, Some(30.0));
    let drift_fit = FitnessEvalOutcome::scored_from_summary(ConstructFitnessSummary {
        mutated_positions: 4,
        delta_e_indep: -5.2,
        delta_e_total: -5.2,
        reference_accession: Some("CENTROID_GFP".to_owned()),
        reference_pct_id: 96.0,
        ..ConstructFitnessSummary::default()
    });
    let drift_diags = run_w4a_diags(
        &ch_drift,
        Some("uniref30_2601"),
        &audited_clade(60, 30.0, 96.0, Vec::new()),
        Some(&drift_fit),
        DomainCompleteness::Complete,
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
    );
    assert_no_code_str(&drift_diags, "EVOLUTIONARY_FITNESS_DESTABILIZING", "drift");
    assert!(
        !find_code(&drift_diags, AuditPassCode::CladeConservationPass)
            .expect("pass")
            .message
            .contains("ΔE = -")
    );
}

#[test]
fn wave4a_req1_src_human_splice_indel_and_inv_w4a_1_conservation() {
    let (wt_left, wt_right, splice_ins) = (
        diverse_bytes(55, 2),
        diverse_bytes(65, 3),
        diverse_bytes(23, 5),
    );
    let mut cent = Vec::with_capacity(143);
    cent.extend_from_slice(&wt_left);
    cent.extend_from_slice(&splice_ins);
    cent.extend_from_slice(&wt_right);
    let mut wt_src = Vec::with_capacity(120);
    wt_src.extend_from_slice(&wt_left);
    wt_src.extend_from_slice(&wt_right);
    let (cent_str, wt_str) = (
        std::str::from_utf8(&cent).unwrap(),
        std::str::from_utf8(&wt_src).unwrap(),
    );

    let del_plus_sub = flip_aa(&flip_aa(wt_str, &[10], b'K', b'E'), &[90], b'R', b'D');
    let pair =
        compute_pairwise_indel_consistent_identity(&parse_res(&del_plus_sub), &parse_res(cent_str));
    assert_eq!(
        (pair.internal_indel_positions, pair.total_mutated_positions),
        (23, 25)
    );
    let denom = pair.aligned_positions + pair.internal_indel_positions;
    assert_eq!(pair.exact_matches + pair.total_mutated_positions, denom);
    let expected_pct =
        (f32::from(pair.exact_matches) * 100.0 / f32::from(denom) * 10.0).round() / 10.0;
    assert!((pair.pct_id() - expected_pct).abs() < 0.06);

    let (gap21, gap23) = ("-".repeat(21), "-".repeat(23));
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SRC_TEST\n#=GF AC PF99002.1\nSRC_CENTROID/1-143 {cent_str}\n"
    );
    for i in 0..68usize {
        let (mut l, mut r) = (wt_left.clone(), wt_right.clone());
        for p in 0..16usize {
            let (lp, li) = ((i * 5 + p * 7) % l.len(), (i + p * 3) % 20);
            l[lp] = if CANONICAL_ALPH[li] == l[lp] {
                CANONICAL_ALPH[(li + 1) % 20]
            } else {
                CANONICAL_ALPH[li]
            };
            let (rp, ri) = ((i * 7 + p * 7) % r.len(), (i + p * 5) % 20);
            r[rp] = if CANONICAL_ALPH[ri] == r[rp] {
                CANONICAL_ALPH[(ri + 1) % 20]
            } else {
                CANONICAL_ALPH[ri]
            };
        }
        let _ = writeln!(
            sto,
            "SRC_FUZZ_{i:03}/1-122 {}AA{gap21}{}",
            std::str::from_utf8(&l).unwrap(),
            std::str::from_utf8(&r).unwrap()
        );
    }
    let _ = writeln!(
        sto,
        "P12931_SRC/1-120 {}{gap23}{}\n//",
        std::str::from_utf8(&wt_left).unwrap(),
        std::str::from_utf8(&wt_right).unwrap()
    );

    let svc = open_sto_vault(&sto);
    let rep = audit_epistasis(&svc, &format!(">SRC_HUMAN\n{wt_str}"));
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("WT SRC fit");
    assert_eq!(
        (fit.mutated_positions, fit.effect_class),
        (0, Some(MutationalEffectClass::NearlyNeutral))
    );
    assert!((fit.reference_pct_id - 100.0).abs() < 0.05 && fit.delta_e_total.abs() < 1e-4);
    assert_no_code_str(
        &rep.all_diagnostics(),
        "EVOLUTIONARY_FITNESS_DESTABILIZING",
        "src",
    );
}

#[test]
fn wave4a_req2_domak_3d_bisected_and_split_pdb_truncation() {
    let full_seq = parse_res(std::str::from_utf8(&diverse_bytes(140, 4)).unwrap());
    let full_atoms = build_dense_globular_lobe_4x4(140, [0.0, 0.0, 0.0]);
    let full_p3d = synth_p3d(
        &full_seq,
        full_atoms.clone(),
        "AF-FULL-F1",
        false,
        vec![92u8; 140],
    );

    // 1. Bisected globular domain (1..70 of 140) -> TruncatedTemplateFallback + warning + suppresses PASS
    let half_seq = &full_seq[..70];
    let half_comp = evaluate_construct_template_completeness(
        &full_p3d,
        &AtomConstructProjection::build(&full_p3d, half_seq),
        half_seq,
        true,
    );
    assert_eq!(
        half_comp,
        DomainCompleteness::TruncatedTemplateFallback {
            retained_aa: 70,
            domain_aa: 140,
        }
    );
    let mut ch_half = make_minimal_chain_dto(half_seq);
    (ch_half.homolog_count, ch_half.neff) = (40, Some(20.0));
    let diags = run_w4a_diags(
        &ch_half,
        Some("uniref30_2601"),
        &audited_clade(40, 20.0, 98.0, Vec::new()),
        None,
        half_comp,
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
    );
    assert_has_code_sev(
        &diags,
        AuditIssueCode::TruncatedGlobularDomain,
        ConstructDiagnosticSeverity::Warning,
        "bisected",
    );
    assert_no_code_str(&diags, "CLADE_CONSERVATION_PASS", "bisected");

    // 2. Split-PDB fragment (1..70) + parallel full-length AFDB track -> still detects truncation
    let mut split_pdb = synth_p3d(
        half_seq,
        full_atoms[..70].to_vec(),
        "1SPL_A",
        true,
        vec![40u8; 70],
    );
    split_pdb.resolved_3d.mean_b_factor = Some(20.0);
    let afdb_p3d = synth_p3d(&full_seq, full_atoms, "AF-FULL-F1", false, vec![92u8; 140]);
    let afdb_proj = AtomConstructProjection::build(&afdb_p3d, half_seq);
    let mut spine_core =
        PrecomputedChainSpineCore::build(PolypeptideSlice::full_length(half_seq), Some(&split_pdb));
    spine_core.afdb_disorder_track = Some(AfdbDisorderTrack {
        p3d: Arc::new(afdb_p3d),
        projection: afdb_proj,
    });
    let surf_split = AuditMmapSvc::compute_chain_3d_surface_and_contacts_with_spine(
        Some(&split_pdb),
        PolypeptideSlice::full_length(half_seq),
        ConstructCompartmentIntent::Cytosolic,
        &spine_core,
        &[],
    );
    assert!(surf_split.domain_completeness.is_truncated());

    // 3. Control A: intact single globular domain -> Complete
    assert_eq!(
        evaluate_construct_template_completeness(
            &full_p3d,
            &AtomConstructProjection::build(&full_p3d, &full_seq),
            &full_seq,
            true,
        ),
        DomainCompleteness::Complete
    );
}

#[test]
fn wave4a_req2_domak_3d_multidomain_and_disordered_tail_controls() {
    // Control B: autonomous 2-domain template cropped to lobe 1 -> NOT truncated
    let two_dom_seq = parse_res(std::str::from_utf8(&diverse_bytes(210, 6)).unwrap());
    let mut two_dom_atoms = build_dense_globular_lobe_4x4(100, [0.0, 0.0, 0.0]);
    for k in 0..10u16 {
        two_dom_atoms.push(place_atom_with_cb([
            15.0 + f32::from(k + 1) * 3.8,
            0.0,
            0.0,
        ]));
    }
    two_dom_atoms.extend(build_dense_globular_lobe_4x4(100, [60.0, 0.0, 0.0]));
    let two_dom_p3d = synth_p3d(
        &two_dom_seq,
        two_dom_atoms,
        "AF-2DOM-F1",
        false,
        vec![92u8; 210],
    );
    let lobe1_comp = evaluate_construct_template_completeness(
        &two_dom_p3d,
        &AtomConstructProjection::build(&two_dom_p3d, &two_dom_seq[..100]),
        &two_dom_seq[..100],
        true,
    );
    assert!(!lobe1_comp.is_truncated());

    // Control C: globular core (pLDDT=92) + disordered tail (pLDDT=40) trimmed to core -> NOT truncated
    let tail_seq = parse_res(std::str::from_utf8(&diverse_bytes(160, 7)).unwrap());
    let mut tail_atoms = build_dense_globular_lobe_4x4(120, [0.0, 0.0, 0.0]);
    for k in 0..40u16 {
        tail_atoms.push(place_atom_with_cb([20.0 + f32::from(k) * 3.8, 25.0, 25.0]));
    }
    let mut q_track = vec![92u8; 120];
    q_track.extend(std::iter::repeat_n(40u8, 40));
    let tail_p3d = synth_p3d(&tail_seq, tail_atoms, "AF-TAIL-F1", false, q_track);
    let tail_comp = evaluate_construct_template_completeness(
        &tail_p3d,
        &AtomConstructProjection::build(&tail_p3d, &tail_seq[..120]),
        &tail_seq[..120],
        true,
    );
    assert!(!tail_comp.is_truncated());
}

#[test]
fn wave4a_req3_uniform_deep_clade_gate_pross_and_serp_abstention() {
    let fx = build_partial_domain_rescue_fixture();
    let dag1_slice = PolypeptideSlice::full_length(&fx.dag1);
    let surf = AuditMmapSvc::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        dag1_slice,
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let (mut shallow_clade, mut shallow_hoisted) = (fx.full_clade.clone(), fx.full_hoisted.clone());
    (shallow_clade.neff, shallow_hoisted.sampled_rows) = (2.0, 2);

    let (rep, pross_abs, serp_abs) =
        AuditMmapSvc::evaluate_construct_rescue_report_with_3d_and_abstention(
            dag1_slice,
            &shallow_clade,
            &shallow_hoisted,
            &RescueEval3dContext {
                precomputed_3d: Some(&fx.partial_p3d),
                cached_active_hse: surf.cached_active_hse.as_deref(),
                projection: surf.projection.as_ref(),
                quaternary_interface_mask: None,
                cofactor_pocket_mask: None,
                construct_topology_exclude_mask: Some(surf.construct_topo_mask.as_ref()),
                atom_topology_exclude_mask: Some(surf.atom_topo_mask.as_ref()),
                metal_coordinated_construct_positions: None,
                intent: ConstructCompartmentIntent::Cytosolic,
                fold_authority: None,
                antibody_ig_v: false,
                topology_class: ChainTopologyClass::Globular,
                active_vault_name: None,
                mpnn_models: None,
                raw_non_titratable_cys_masked: surf.raw_non_titratable_cys_masked,
            },
            (8, 4),
        );
    assert!(rep.serp_patches.is_empty());
    assert_eq!(
        pross_abs,
        Some(ProssRescueAbstention::ShallowClade {
            clade_neff: 2.0,
            sampled_rows: 2
        })
    );
    assert_eq!(
        serp_abs,
        Some(SerpRescueAbstention::ShallowClade {
            clade_neff: 2.0,
            sampled_rows: 2
        })
    );
}

#[test]
fn wave4a_req3_serp_shallow_clade_vault_hint_and_mi_apc_suppression() {
    let fx = build_partial_domain_rescue_fixture();
    let ch = make_minimal_chain_dto(&fx.dag1);
    let serp_skip = RescueTrackOutcome::Skipped(SerpRescueAbstention::ShallowClade {
        clade_neff: 2.0,
        sampled_rows: 2,
    });
    let pross_skip = RescueTrackOutcome::Skipped(ProssRescueAbstention::ShallowClade {
        clade_neff: 2.0,
        sampled_rows: 2,
    });
    let d_sprot = run_w4a_diags(
        &ch,
        Some("sprot2503"),
        &CladeEvalOutcome::NoCluster,
        None,
        DomainCompleteness::NotApplicable,
        &pross_skip,
        &serp_skip,
    );
    assert!(
        find_code(&d_sprot, AuditSkippedCode::SerpRescueSkipped)
            .expect("serp sprot")
            .message
            .contains("uniref30_2601")
    );
    let d_u30 = run_w4a_diags(
        &ch,
        Some("uniref30_2601"),
        &CladeEvalOutcome::NoCluster,
        None,
        DomainCompleteness::NotApplicable,
        &pross_skip,
        &serp_skip,
    );
    assert!(
        !find_code(&d_u30, AuditSkippedCode::SerpRescueSkipped)
            .expect("serp u30")
            .message
            .contains("uniref30_2601")
    );

    // 2-sequence shallow cluster suppresses MI-APC couplings
    let s1 = std::str::from_utf8(&diverse_bytes(60, 8))
        .unwrap()
        .to_owned();
    let s2 = flip_aa(&s1, &(0..60).step_by(3).collect::<Vec<_>>(), b'A', b'G');
    let svc_sh = open_sto_vault(&format!(
        "# STOCKHOLM 1.0\n#=GF ID SHALLOW_2\n#=GF AC PF99003.1\nSEQ1/1-60 {s1}\nSEQ2/1-60 {s2}\n//\n"
    ));
    let rep_sh = audit_epistasis(&svc_sh, &format!(">shallow_q\n{s1}"));
    if let Some(ep) = &rep_sh.chains[0].epistasis {
        assert!(ep.top_couplings.is_empty());
    }
    assert!(DeepCladeEvidence::try_new(2.0, 2).is_none());
}

#[test]
fn wave4a_req3_twilight_zone_shallow_clade_fails_closed() {
    // Twilight-zone 28.9%-id 2-sequence match fails closed across MatureRaw and CroppedCore
    let ch2 = make_minimal_chain_dto(&parse_res(
        std::str::from_utf8(&diverse_bytes(60, 9)).unwrap(),
    ));
    let tw_stats = CladeAlignmentStats {
        aligned_cols: 60,
        aligned_pct_id: 28.9,
        cluster_homologs: 2,
        aligned_homologs: 2,
        aligned_neff: 2.0,
    };
    let twilight = CladeEvalOutcome::from_alignment(tw_stats, Vec::new());
    assert!(matches!(
        twilight,
        CladeEvalOutcome::ShallowClade {
            reason: ShallowCladeReason::TwilightZoneShallowClade,
            ..
        }
    ));
    let tw_diags = run_w4a_diags(
        &ch2,
        Some("uniref30_2601"),
        &twilight,
        None,
        DomainCompleteness::NotApplicable,
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
    );
    assert_no_code_str(&tw_diags, "CLADE_CONSERVATION_PASS", "twilight");
    let skip_msg = &find_code(&tw_diags, AuditSkippedCode::CladeConservationSkipped)
        .expect("skip")
        .message;
    assert!(!skip_msg.contains("<= 1.5") && skip_msg.contains("28.9%"));
    assert_has_code_str(&tw_diags, "EPISTASIS_FITNESS_SKIPPED", "twilight");

    let tw_viol = CladeEvalOutcome::from_alignment(
        tw_stats,
        vec![mk_viol(
            5,
            Some(5),
            "W",
            Some("P"),
            ConstructDefectKind::Substituted,
            ViolationSeverityTier::CladeDivergenceInfo,
        )],
    );
    assert!(matches!(
        tw_viol.for_cropped_span(cspan(20, 60)),
        CladeEvalOutcome::ShallowClade {
            reason: ShallowCladeReason::TwilightZoneShallowClade,
            ..
        }
    ));
}

#[test]
fn wave4a_req4_epistasis_top_couplings_construct_1based_and_fusion_rebase() {
    let aligned_query_cols: Vec<Option<CentroidCol0>> =
        (0..200u16).map(|q0| CentroidCol0::new(20 + q0)).collect();
    let mk_c = |i, j, raw, apc, d| ColumnEpistasisCoupling {
        col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(i).unwrap()),
        col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(j).unwrap()),
        raw_mi_bits: raw,
        mi_apc_bits: apc,
        potts_frob_apc: None,
        distance_angstroms: Some(d),
    };
    let raw_report = ColumnEpistasisReport {
        cluster_id: ClusterId::new(9).expect("cid"),
        evaluated_seqs: 120,
        active_columns: 12,
        coordinate_frame: EpistasisCoordinateFrame::Centroid,
        top_couplings: vec![
            mk_c(5, 50, 0.9, 0.8, 5.0),
            mk_c(30, 247, 0.85, 0.75, 6.0),
            mk_c(25, 100, 0.7, 0.65, 5.5),
        ],
    };
    assert_eq!(
        raw_report.coordinate_frame,
        EpistasisCoordinateFrame::Centroid
    );
    assert_eq!(
        raw_report.top_couplings[1]
            .col_j
            .as_centroid_col0(raw_report.coordinate_frame)
            .expect("c")
            .get(),
        247
    );

    let mut projected = raw_report.project_to_construct_1based(260, &aligned_query_cols, 0);
    assert_eq!(
        (projected.coordinate_frame, projected.top_couplings.len()),
        (EpistasisCoordinateFrame::Construct, 1)
    );
    let pair = &projected.top_couplings[0];
    assert_eq!(
        pair.col_i
            .as_construct_pos1(projected.coordinate_frame)
            .unwrap()
            .get(),
        6
    );
    assert_eq!(
        pair.col_j
            .as_construct_pos1(projected.coordinate_frame)
            .unwrap()
            .get(),
        81
    );
    assert!(
        pair.col_i.raw() >= 1
            && pair.col_i.raw() < pair.col_j.raw()
            && usize::from(pair.col_j.raw()) <= 200
    );

    projected.shift_construct_positions(50);
    assert_eq!(
        (
            projected.top_couplings[0].col_i.raw(),
            projected.top_couplings[0].col_j.raw()
        ),
        (56, 131)
    );
}

#[test]
fn wave4a_req5_chimera_composite_3d_domains_p1d_fallback_and_full_g4s_linker() {
    let dom_a_str = String::from_utf8(diverse_bytes(160, 11)).unwrap();
    let dom_b_str = String::from_utf8(diverse_bytes(76, 17)).unwrap();
    let dom_b_tandem = format!("{dom_b_str}{dom_b_str}");

    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DOM_A_CLU\n#=GF AC PF99101.1\nP99101/1-160 {dom_a_str}\n"
    );
    for i in 0..8usize {
        let _ = writeln!(
            sto,
            "P99101_M{i}/1-160 {}",
            flip_aa(&dom_a_str, &[i * 5], b'A', b'S')
        );
    }
    let _ = writeln!(
        sto,
        "//\n# STOCKHOLM 1.0\n#=GF ID DOM_B_TANDEM\n#=GF AC PF99102.1\nQ99102/1-152 {dom_b_tandem}"
    );
    for i in 0..8usize {
        let _ = writeln!(
            sto,
            "Q99102_M{i}/1-152 {}",
            flip_aa(&dom_b_tandem, &[i * 7], b'A', b'T')
        );
    }
    sto.push_str("//\n");

    let p3d_a = TestP3dChainSpec::new("1GFA_A", &dom_a_str)
        .secondary("P99101")
        .quality(36)
        .build();
    let p3d_b = TestP3dChainSpec::new("1UBQ_A", &dom_b_str)
        .secondary("P0CG48")
        .quality(36)
        .build();
    let svc = open_sto_p3d_vault_unwarmed(&sto, vec![p3d_a, p3d_b]);

    let rep3 = audit_fasta(
        &svc,
        &format!(">GFP_G4S3_Ubq\n{dom_a_str}GGGGSGGGGSGGGGS{dom_b_str}"),
    );
    let ch3 = &rep3.chains[0];
    let surf3 = ch3.surface_audit.as_ref().expect("composite surf");
    assert_eq!(surf3.projected_domains.len(), 2);
    assert_eq!(
        (
            surf3.projected_domains[0].template_accession.as_str(),
            surf3.projected_domains[0].query_span
        ),
        ("1GFA_A", cspan(1, 160))
    );
    assert_eq!(
        (
            surf3.projected_domains[1].template_accession.as_str(),
            surf3.projected_domains[1].query_span
        ),
        ("1UBQ_A", cspan(176, 251))
    );
    assert_eq!(ch3.domains.len(), 2);
    assert!(
        ch3.inter_domain_linkers
            .iter()
            .any(|l| l.span == cspan(161, 175) && l.sequence == "GGGGSGGGGSGGGGS")
    );

    let rep2 = audit_fasta(
        &svc,
        &format!(">GFP_G4S2_Ubq\n{dom_a_str}GGGGSGGGGS{dom_b_str}"),
    );
    assert_eq!(rep2.chains[0].domains.len(), 2);
    assert!(
        rep2.chains[0]
            .inter_domain_linkers
            .iter()
            .any(|l| l.span == cspan(161, 170) && l.sequence == "GGGGSGGGGS")
    );
}

#[test]
fn wave4a_req1_band2_rejects_short_motif_overlap_and_never_downgrades_centroid() {
    let cent_str = mutate_ascii(
        &String::from_utf8(diverse_bytes(121, 41)).unwrap(),
        &[(30, b'W'), (31, b'Y')],
    );
    let cent_bytes = cent_str.as_bytes();
    let mut query_bytes = Vec::with_capacity(120);
    query_bytes.extend_from_slice(&cent_bytes[..60]);
    query_bytes.extend_from_slice(&cent_bytes[61..]);
    (query_bytes[30], query_bytes[31]) = (b'D', b'P');
    let query_str = std::str::from_utf8(&query_bytes).unwrap();

    let mut decoy_bytes = diverse_bytes(122, 99);
    decoy_bytes[100..120].copy_from_slice(&query_bytes[0..20]);
    let decoy_str = std::str::from_utf8(&decoy_bytes).unwrap();
    let low_fuzzy_str = format!(
        "{}G",
        flip_aa(
            &cent_str,
            &[5, 12, 22, 40, 48, 70, 80, 90, 100, 110],
            b'A',
            b'V'
        )
    );

    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID BAND2_GUARD\n#=GF AC PF99201.1\n\
         CENT_REF/1-121 {cent_str}-\nMOTIF_DECOY/1-122 {decoy_str}\nLOW_FUZZY/1-122 {low_fuzzy_str}\n"
    );
    for i in 0..16usize {
        let (mut mem, r) = (cent_bytes.to_vec(), diverse_bytes(121, 5000 + i));
        for col in 0..121usize {
            if col != 30 && col != 31 && (col + i) % 5 == 0 {
                mem[col] = r[col];
            }
        }
        let _ = writeln!(
            sto,
            "CLADE_M{i:02}/1-121 {}-",
            std::str::from_utf8(&mem).unwrap()
        );
    }
    sto.push_str("//\n");

    let svc = open_sto_vault(&sto);
    let fasta = format!(">mut_q\n{query_str}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.include_epistasis = true;
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep = svc.audit_construct(&q).expect("band2 guard");
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("centroid fit");
    assert_eq!(fit.reference_accession.as_deref(), Some("CENT_REF/1-121"));
    assert!(fit.mutated_positions >= 3 && fit.delta_e_total < -1.0);

    let (_prof, hoisted) = svc
        .build_hoisted_epistasis_table_with_clade_and_given_3d(ClusterId::ZERO, None, 16, 8, None)
        .expect("hoisted");
    let partial_fit = hoisted
        .evaluate_construct_relative_to_parent_glocal(&parse_res(query_str), &parse_res(decoy_str));
    assert!(
        partial_fit.delta_e_total != 0.0
            || partial_fit.effect_class != Some(MutationalEffectClass::NearlyNeutral)
    );
}

// =============================================================================
// Wave 7 Lane 1a: Colloidal Charge Guard, DMS Rebasing, CxxC & OMP PROSS Abstention
// =============================================================================

fn build_deep_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
    rows: usize,
) -> String {
    StockholmClusterSpec::deep_pf97100(fam_id, centroid_acc, centroid_seq, protected_cols0, rows)
        .build()
}

fn make_pross_mut_default(pos_1based: u16, wt_aa: char, target_aa: char) -> ProssRescueMutationDto {
    make_pross_mut(pos_1based, wt_aa, target_aa, 0.72, -0.45)
}

fn make_ser_dominant_clade(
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
    (
        profile,
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect(),
    )
}

#[test]
fn lane1a_1_egfr_post_crop_colloidal_gate_and_coherence_rule5() {
    let sp_24 = "MRPSGTAGAALLALLAALCPASRA";
    let mature_80 = concat!(
        "AAAIAAAVAAAAAMAAALAAEEEEEKKKKKKEEEHHHFAA",
        "GGSSVVLLAAGGSSVVLLAAGGSSVVLLAAGGSSVVLLAA",
    );
    let tm_and_tail = "IIVLLVLLVLLVLLVLLVLLIIEEEEEEEEEEEEEEEEEEEE";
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

    assert_eq!(
        evaluate_isoelectric_buffer_audit(&full_seq[..104]).buffer_zone_verdict(),
        BufferZoneVerdict::Safe
    );
    assert_eq!(
        (
            full_seq[27],
            full_seq[31],
            full_seq[37],
            full_seq[41],
            full_seq[61]
        ),
        (Residue::I, Residue::V, Residue::M, Residue::L, Residue::F)
    );

    let crop_decision =
        resolve_intent_crop_decision(&crop, ConstructCompartmentIntent::Secreted, None, None);
    let rescue = ConstructRescueReportDto {
        pross_rescue_mutations: vec![
            make_pross_mut_default(28, 'I', 'R'),
            make_pross_mut_default(32, 'V', 'K'),
            make_pross_mut_default(38, 'M', 'R'),
            make_pross_mut_default(42, 'L', 'K'),
            make_pross_mut_default(62, 'F', 'Y'),
        ],
        serp_patches: Vec::new(),
        pross_rescue_source: None,
        rescue_note: None,
    };
    let panel = synthesize_variant_panel(&VariantSynthesisContext {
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
        protected_cys: VariantProtectedCys::NONE,
    });
    assert!(panel.iter().any(|v| v.variant_id == "wt_cropped_core"));
    for v in panel.iter().filter(|v| v.variant_id != "wt_cropped_core") {
        assert_ne!(
            classify_buffer_zone_ph74(v.isoelectric_point),
            BufferZoneVerdict::IsoelectricCrash
        );
    }
    let pross = panel
        .iter()
        .find(|v| v.variant_id == "pross_conservative")
        .expect("F62Y survives");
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
    let mut rep = make_minimal_report(vec![chain]);
    rep.intent = ConstructCompartmentIntent::Secreted;
    assert_coherent(&rep, "EGFR Rule 5");
}

#[test]
fn lane1a_2_uncropped_baseline_split_brain_coherence() {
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
    let rescue = ConstructRescueReportDto {
        pross_rescue_mutations: vec![make_pross_mut_default(
            mut_pos,
            wt_ch,
            if wt_ch == 'Y' { 'S' } else { 'Y' },
        )],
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
    let panel = synthesize_variant_panel(&VariantSynthesisContext {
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
        protected_cys: VariantProtectedCys::NONE,
    });
    let mut chain = make_minimal_chain_dto(&crash_precursor);
    chain.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 4.5,
        net_charge_ph74: -6.0,
        ..IsoelectricBufferAuditDto::default()
    });
    chain.recommended_variants = panel;
    let mut rep = make_minimal_report(vec![chain]);
    rep.checks.chain_passed.push(ChainPassedChecksDto {
        chain_id: 1,
        codes: vec![AuditPassCode::BufferSolubilityPh74Pass],
    });
    crate::fasta_input::recompute_normalized_report_counts_and_sort(&mut rep);
    assert_coherent(&rep, "Rule 5 split-brain");
}

#[test]
fn lane1a_2_low_charge_strict_guard_and_cys_scrub_hard_drop() {
    // Low-charge Safe baseline outside [6.90, 7.90] (retired |Z| < 1.50) + ColloidalChargeGuard
    // crash-crossing guard + cys_scrubbed crash hard-drop
    let low_charge_seq = parse_res("HHHDGGGGGAAAAAVVVVVLLLLLIIIIIGGGGGSSSSSTTTTT");
    let lc_comp = AaComposition::from_residues(&low_charge_seq);
    let lc_pi = (lc_comp.isoelectric_point() * 100.0).round() / 100.0;
    assert_eq!(classify_buffer_zone_ph74(lc_pi), BufferZoneVerdict::Safe);
    let mut guard = ColloidalChargeGuard::new(&low_charge_seq, 0).expect("guard");
    // Adding K pushes pI into [6.90, 7.90] -> rejected; adding E moves pI away -> accepted.
    assert!(!guard.try_accept_substitutions(&[(Residue::A, Residue::K)]));
    assert!(guard.try_accept_substitutions(&[(Residue::A, Residue::E)]));

    let cys_borderline =
        parse_res("CCCCHHHHKDDGGGGAAAAAVVVVVLLLLLIIIIIGGGGGSSSSSTTTTTAAAAAGGGGSSSS");
    let cb_buf = evaluate_isoelectric_buffer_audit(&cys_borderline);
    if cb_buf.buffer_zone_verdict() != BufferZoneVerdict::IsoelectricCrash {
        let mut after_2_ser = cys_borderline.clone();
        (after_2_ser[0], after_2_ser[1]) = (Residue::S, Residue::S);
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
                ..default_surface_audit()
            };
            let (clade, aligned) = make_ser_dominant_clade(&cys_borderline);
            let cb_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&cys_borderline));
            let panel_cb = synthesize_variant_panel(&VariantSynthesisContext {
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
                protected_cys: VariantProtectedCys::NONE,
            });
            assert!(!panel_cb.iter().any(|v| v.variant_id == "cys_scrubbed"));
        }
    }
}

const TRXA_SEQ: &str = "MSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA";

#[test]
fn lane1a_3_dms_tag_only_ctag_oob_and_overlapping_cargo_coord_and_lock_mask_rebasing() {
    let svc = open_sto_vault(&build_deep_stockholm_cluster(
        "TRXA_FAM",
        "P0AA25",
        TRXA_SEQ,
        &[31, 32, 33, 34, 35],
        28,
    ));
    let tagged_n = format!(">His6_TEV_TrxA\nMGSSHHHHHHSSGENLYFQG{TRXA_SEQ}\n");
    let run_dms = |fasta: &str, s: u16, e: u16| {
        let mut q = ConstructAuditQuery::new(fasta);
        q.dms_span = Some(cspan(s, e));
        svc.audit_construct(&q)
    };

    let rep_tag = run_dms(&tagged_n, 1, 20).expect("tag-only");
    let dms_tag = rep_tag.dms_window.as_ref().expect("dms");
    assert_eq!(
        dms_tag.target,
        DmsWindowTarget::Construct { span: cspan(1, 20) }
    );
    assert_eq!(
        (
            dms_tag.window_cols,
            dms_tag.evaluated_single_mutants,
            dms_tag.evaluated_double_mutants,
            dms_tag.centroid_span
        ),
        (0, 0, 0, None)
    );
    assert!(dms_tag.locked_positions.is_empty());
    assert!(dms_tag.top_single_mutants.is_empty());
    assert_has_code_sev(
        &rep_tag.all_diagnostics(),
        AuditIssueCode::DmsWindowUnaligned,
        ConstructDiagnosticSeverity::Warning,
        "n-tag",
    );
    assert_coherent(&rep_tag, "n-tag");

    let rep_ctag = run_dms(
        &format!(">TrxA_TEV_His6\n{TRXA_SEQ}ENLYFQGHHHHHH\n"),
        110,
        122,
    )
    .expect("c-tag");
    assert_eq!(rep_ctag.dms_window.as_ref().expect("c-tag").window_cols, 0);
    assert_has_code(
        &rep_ctag.all_diagnostics(),
        AuditIssueCode::DmsWindowUnaligned,
        "c-tag",
    );
    assert_coherent(&rep_ctag, "c-tag");

    assert!(
        run_dms(&tagged_n, 120, 135)
            .expect_err("oob")
            .to_string()
            .contains("Invalid scan_mutagenesis_span")
    );

    // Introduce a suboptimal non-consensus substitution inside the overlapping cargo window
    // (cargo pos 5 -> expressed pos 25) so stabilizing consensus reversions surface (> 0.0)
    // and exercise exact construct/centroid coordinate rebasing (`p - 20`).
    let mut trxa_subopt: Vec<u8> = TRXA_SEQ.as_bytes().to_vec();
    trxa_subopt[4] = if trxa_subopt[4] == b'W' { b'P' } else { b'W' };
    let tagged_n_subopt = format!(
        ">His6_TEV_TrxA_subopt\nMGSSHHHHHHSSGENLYFQG{}\n",
        String::from_utf8(trxa_subopt).expect("ascii")
    );
    let rep_ov = run_dms(&tagged_n_subopt, 10, 35).expect("overlap");
    let dms_ov = rep_ov.dms_window.as_ref().expect("ov dms");
    assert_eq!(
        (dms_ov.target, dms_ov.window_cols),
        (
            DmsWindowTarget::Construct {
                span: cspan(10, 35)
            },
            15
        )
    );
    assert!(!dms_ov.top_single_mutants.is_empty());
    for m in &dms_ov.top_single_mutants {
        assert!(m.composite_score > 0.0);
        let p = m.construct_pos.expect("pos").get();
        assert!((21..=35).contains(&p));
        assert_eq!(m.centroid_col.expect("col").get(), p - 20);
        assert_eq!(m.mutation_code, format!("{}{p}{}", m.wt_aa, m.mut_aa));
    }
    assert_coherent(&rep_ov, "overlap");

    let rep_lock = run_dms(&tagged_n, 15, 56).expect("lock");
    let dms_lock = rep_lock.dms_window.as_ref().expect("lock");
    assert!(dms_lock.locked_positions.iter().all(|&p| p >= 21));
    assert!(dms_lock.locked_positions.contains(&52));
}

#[test]
fn lane1a_4_catalytic_cxxc_exempted_while_mixed_structural_and_overflow_disulfides_warn() {
    let seq = parse_res(&"A".repeat(160));
    let cxxc = DisulfideCysPairDto {
        res_i_1based: cpos(33),
        res_j_1based: cpos(36),
        ca_distance_a: 5.40,
        cb_distance_a: 3.85,
    };
    let structural = DisulfideCysPairDto {
        res_i_1based: cpos(58),
        res_j_1based: cpos(147),
        ca_distance_a: 5.60,
        cb_distance_a: 3.92,
    };
    let emit_cys_diags = |ch: &ChainViabilityDto, eval: &SurfaceCysEval| {
        TestDiagFixtureSpec::new(ch)
            .vault_name(Some("sprot2503"))
            .biology(ChainBiologyClass::default())
            .clade(CladeEvalOutcome::NoCluster)
            .fitness(FitnessEvalOutcome::NotApplicable)
            .pross(RescueTrackOutcome::NotRequested)
            .serp(RescueTrackOutcome::NotRequested)
            .surface_cys(eval.clone())
            .domain_completeness(DomainCompleteness::Complete)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit()
    };

    let surf_cxxc = ChainSurfaceAuditDto {
        disulfide_pairs: vec![cxxc],
        disulfide_pairs_total_count: 1,
        ..default_surface_audit()
    };
    let eval_cxxc = SurfaceCysEval::from_surface_audit(
        Some(&surf_cxxc),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(matches!(
        eval_cxxc,
        SurfaceCysEval::Audited {
            disulfide_pairs_total_count: 1,
            structural_disulfide_pairs_count: 0,
            disulfide_in_cytosolic_actionable: false,
            ..
        }
    ));
    let mut ch_trx = make_minimal_chain_dto(&seq);
    ch_trx.surface_audit = Some(surf_cxxc);
    let diags_trx = emit_cys_diags(&ch_trx, &eval_cxxc);
    assert_no_code(&diags_trx, AuditIssueCode::DisulfideInCytosolic, "cxxc");
    let pass_diag = find_code(&diags_trx, AuditPassCode::Surface3dAndCysPass).expect("pass");
    assert_eq!(pass_diag.severity, ConstructDiagnosticSeverity::Pass);

    let surf_mixed = ChainSurfaceAuditDto {
        disulfide_pairs: vec![cxxc, structural],
        disulfide_pairs_total_count: 2,
        ..default_surface_audit()
    };
    let eval_mixed = SurfaceCysEval::from_surface_audit(
        Some(&surf_mixed),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let mut ch_mixed = make_minimal_chain_dto(&seq);
    ch_mixed.surface_audit = Some(surf_mixed);
    let diags_mixed = emit_cys_diags(&ch_mixed, &eval_mixed);
    let warn_diag = find_code(&diags_mixed, AuditIssueCode::DisulfideInCytosolic).expect("warn");
    assert_eq!(warn_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert!(
        warn_diag.message.contains("1 structural disulfide bridge")
            && warn_diag.message.contains("Cys58-Cys147")
            && !warn_diag.message.contains("Cys33-Cys36")
    );

    let surf_ov = ChainSurfaceAuditDto {
        disulfide_pairs: vec![cxxc; 16],
        disulfide_pairs_total_count: 18,
        ..default_surface_audit()
    };
    assert!(matches!(
        SurfaceCysEval::from_surface_audit(
            Some(&surf_ov),
            ConstructCompartmentIntent::Cytosolic,
            &[]
        ),
        SurfaceCysEval::Audited {
            disulfide_pairs_total_count: 18,
            structural_disulfide_pairs_count: 2,
            disulfide_in_cytosolic_actionable: true,
            ..
        }
    ));
}

fn eval_omp_clustered_pross(
    seq: &[Residue],
    p3d: &PrecomputedCluster3d,
) -> (ConstructRescueReportDto, Option<ProssRescueAbstention>) {
    let (clade, _) = make_ser_dominant_clade(seq);
    let hoisted = pvault_core::epistasis::HoistedClusterEpistasisTable::from_input(
        pvault_core::epistasis::HoistedEpistasisBuildInput {
            centroid_residues: seq.to_vec(),
            sampled_rows: 28,
            effective_neff: 25.0,
            col_residue_masks: Vec::new(),
            dms_delta_e: vec![[0.0; 20]; seq.len()],
            ultraconserved_flags: vec![false; seq.len()],
            dominant_residues: seq.to_vec(),
            epistasis_report: ColumnEpistasisReport {
                cluster_id: ClusterId::ZERO,
                evaluated_seqs: 28,
                active_columns: 0,
                coordinate_frame: EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            },
            apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
        },
    );
    let surf_ctx = AuditMmapSvc::compute_chain_3d_surface_and_contacts(
        Some(p3d),
        PolypeptideSlice::full_length(seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let (rep, pross_abs, _) = AuditMmapSvc::evaluate_construct_rescue_report_with_3d_and_abstention(
        PolypeptideSlice::full_length(seq),
        &clade,
        &hoisted,
        &RescueEval3dContext {
            precomputed_3d: Some(p3d),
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
    (rep, pross_abs)
}

fn mk_omp_beta_barrel_p3d_chain(acc: &str, s: &str) -> P3dChainInput {
    let r = parse_res(s);
    TestP3dChainSpec::afdb(acc, s)
        .secondary(acc)
        .tax_id(83333)
        .source(StructureSource::AlphaFold3)
        .quality(90)
        .geometry(TestBackboneGeometry::CustomAtoms(ideal_backbone(
            &r, -135.0, 135.0,
        )))
        .build()
}

#[test]
fn lane1a_5_omp_beta_barrel_pross_abstention_single_and_standalone() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let p3d = synth_p3d(
        &seq,
        ideal_backbone(&seq, -135.0, 135.0),
        "P0A910",
        false,
        vec![90u8; seq.len()],
    );
    let (rep_clustered, pross_abs) = eval_omp_clustered_pross(&seq, &p3d);
    assert!(rep_clustered.pross_rescue_mutations.is_empty());
    assert_eq!(
        pross_abs,
        Some(ProssRescueAbstention::OuterMembraneBetaBarrel)
    );

    let surf_ctx = AuditMmapSvc::compute_chain_3d_surface_and_contacts(
        Some(&p3d),
        PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let mut mpnn_cache = ChainMpnnCache::default();
    let (rep_orphan, orphan_abs, _) = evaluate_standalone_3d_rescue_without_cluster_with_abstention(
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
        orphan_abs,
        Some(ProssRescueAbstention::OuterMembraneBetaBarrel)
    );
}

#[test]
fn lane1a_5_omp_beta_barrel_pross_abstention_rule3_coherence() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let p3d = synth_p3d(
        &seq,
        ideal_backbone(&seq, -135.0, 135.0),
        "P0A910",
        false,
        vec![90u8; seq.len()],
    );
    let (rep_clustered, _) = eval_omp_clustered_pross(&seq, &p3d);

    let mut ch = make_minimal_chain_dto(&seq);
    ch.construct_rescue = Some(rep_clustered);
    let mut raw_emissions = TestDiagFixtureSpec::new(&ch)
        .vault_name(Some("uniref30_2601"))
        .biology(ChainBiologyClass {
            topology: ChainTopologyClass::OuterMembraneBetaBarrel,
            ..ChainBiologyClass::default()
        })
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .pross(RescueTrackOutcome::Skipped(
            ProssRescueAbstention::OuterMembraneBetaBarrel,
        ))
        .serp(RescueTrackOutcome::NoneNeeded)
        .surface_cys(SurfaceCysEval::Skipped)
        .domain_completeness(DomainCompleteness::Complete)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit_raw();
    let diags = flatten_check_emissions(&raw_emissions, std::slice::from_ref(&ch));
    assert!(
        diags
            .iter()
            .any(|d| d.code == AuditSkippedCode::ProssRescueSkipped
                && d.severity == ConstructDiagnosticSeverity::Skipped
                && d.message.contains("β-barrel"))
    );
    assert_eq!(
        diags
            .iter()
            .filter(|d| d.code == AuditSkippedCode::ProssRescueSkipped)
            .count(),
        1
    );
    raw_emissions.push(CheckEmission::from_issue(AuditIssueDto::for_chain(
        ch.chain_id,
        AuditIssueSeverity::Warning,
        None,
        AuditIssueCode::OmpBetaBarrelInCytosolic,
        "OMP detected".to_owned(),
    )));
    let (issues, checks) = partition_check_emissions(raw_emissions);
    let mut report = make_minimal_report(vec![ch]);
    report.issues = issues;
    report.checks = checks;
    crate::fasta_input::finalize_normalized_report(
        &mut report,
        crate::AuditDetailLevel::Standard,
        false,
    );
    assert_coherent(&report, "OMP Rule 3");
}

#[test]
fn lane1a_5_omp_beta_barrel_pross_abstention_composite_multidomain() {
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let dom_b = "PGLVAPSQSLSITCTVSGFSLTDYGVHWVRQPPGKGLEWLGVIWAGGSTNYNSALMSRLS";
    let full = format!("{dom_a}GGGGSGGGGS{dom_b}");
    let full_res = parse_res(&full);
    let sto_comp = format!(
        "{}{}",
        build_deep_stockholm_cluster("OMP_A", "P0A910_A", dom_a, &[], 28),
        build_deep_stockholm_cluster("OMP_B", "P0A910_B", dom_b, &[], 28),
    );
    let handle = open_sto_p3d_vault_unwarmed(
        &sto_comp,
        vec![
            mk_omp_beta_barrel_p3d_chain("1OMP_A", dom_a),
            mk_omp_beta_barrel_p3d_chain("1OMP_B", dom_b),
        ],
    );
    let hits = handle
        .reader()
        .search_homologous_clusters(&full_res, 8, None);
    let cover: Vec<&_> = hits.iter().take(2).collect();
    let spine = PrecomputedChainSpine::empty_short_circuit(full_res.len());
    let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&full_res));
    let topos = crate::chain_eval::compute_domain_cover_topologies(&cover, full_res.len());
    let segments: Vec<_> = cover
        .iter()
        .zip(topos)
        .enumerate()
        .map(
            |(idx, (&hit, (topology, residue_map)))| DomainCoverSegment {
                hit,
                topology,
                residue_map,
                is_primary: idx == 0,
                label: format!("dom_{idx}"),
            },
        )
        .collect();
    let audit_svc = AuditSvc(&handle.service);
    let construct_slice = PolypeptideSlice::full_length(&full_res);
    let cargo_cp = evaluate_cleavage_and_mature_profile_with_options(
        construct_slice,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let stage2 = crate::chain_eval::ChainHomologyStage2::default();
    let mut mpnn_cache = ChainMpnnCache::default();
    if let Some(admitted) = audit_svc.try_admit_composite_3d_domains(
        &full_res,
        &segments,
        &spine,
        &stage2,
        crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(false),
        pvault_query::service::structure3d::MonomerAssemblyPreference::Neutral,
    ) {
        let resolved_3d_mask =
            crate::structural_model::ChainStructuralModel::compute_resolved_3d_mask(
                &admitted,
                full_res.len(),
            );
        let outcome = audit_svc.evaluate_chain_domains_surface_and_rescue(
            admitted,
            &crate::surface_and_rescue::UnifiedDomain3dEvalInput {
                construct_slice,
                intent: ConstructCompartmentIntent::Cytosolic,
                include_rescue: true,
                vault_name: None,
                rescue_caps: (8, 4),
                spine: &spine,
                cargo_cleavage_profile: &cargo_cp,
                cleavage_opts: CleavageEvalOptions::default(),
                active_crop: &crop,
                has_signal_peptide: false,
                antibody_ig_v: false,
                topology_class: ChainTopologyClass::OuterMembraneBetaBarrel,
                labeled_domains: &[],
                pdom: crate::surface_and_rescue::PdomCompletenessContext::default(),
                resolved_3d_mask,
                single_track_fold_authority: None,
                suite: crate::chain_eval::AuditSuiteRequest::default(),
            },
            &mut mpnn_cache,
        );
        assert_eq!(
            outcome.pross_outcome,
            RescueTrackOutcome::Skipped(ProssRescueAbstention::OuterMembraneBetaBarrel)
        );
    }
}

const ORTH_CENTROID: &str = concat!(
    "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQ",
    "HFDFSFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLD",
    "NLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFG",
    "KEFTPPVQAAYQKVVAGVAN",
);

#[test]
fn lane1a_6a_unanchored_ortholog_retirement_and_exact_centroid() {
    // Unanchored ortholog delta_e retired while anchored & exact preserved
    let svc_a = open_sto_vault(&build_deep_stockholm_cluster(
        "ORTH_FAM",
        "UPI0000498077",
        ORTH_CENTROID,
        &[40, 41, 42, 43],
        120,
    ));
    let orth_fasta = format!(
        ">WT_ORTHOLOG\n{}\n",
        flip_aa(ORTH_CENTROID, &[2, 7, 12, 17, 22], b'A', b'S')
    );
    let rep_un = audit_fasta(&svc_a, &orth_fasta);
    assert!(rep_un.chains[0].construct_fitness.is_none());
    let d_un = rep_un.all_diagnostics();
    let skip_msg = &find_code(&d_un, AuditSkippedCode::EpistasisFitnessSkipped)
        .expect("skip")
        .message;
    assert!(skip_msg.contains("unanchored") && skip_msg.contains("UPI0000498077"));
    if let Some(p) = find_code(&d_un, AuditPassCode::CladeConservationPass) {
        assert!(!p.message.contains("ΔE ="));
    }
    assert!(
        audit_cluster(&svc_a, &orth_fasta, ClusterId::ZERO).chains[0]
            .construct_fitness
            .is_some()
    );
    let fit_ex = audit_fasta(&svc_a, &format!(">EXACT_CENTROID\n{ORTH_CENTROID}\n")).chains[0]
        .construct_fitness
        .clone()
        .expect("exact");
    assert_eq!(
        (fit_ex.mutated_positions, fit_ex.effect_class),
        (0, Some(MutationalEffectClass::NearlyNeutral))
    );
    assert!(fit_ex.delta_e_total.abs() < 1e-4);
}

#[test]
fn lane1a_6b_unanchored_ortholog_sabotage_escalation() {
    // Unanchored sabotage still escalates destabilizing warning
    let mut sto_b = format!(
        "# STOCKHOLM 1.0\n#=GF ID ORTH_FAM\n#=GF AC PF97101.1\nUPI0000498077 {ORTH_CENTROID}\n"
    );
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
                *slot = CANONICAL_ALPH[usize::try_from((seed >> 17) % 20).expect("mod20")];
            }
        }
        let _ = writeln!(
            sto_b,
            "ORTH_HOM_{row:03} {}",
            String::from_utf8(s).expect("ascii")
        );
    }
    sto_b.push_str("//\n");
    let svc_b = open_sto_vault(&sto_b);
    let sab_seq = mutate_ascii(
        ORTH_CENTROID,
        &[(37, b'D'), (40, b'P'), (41, b'P'), (42, b'P'), (43, b'P')],
    );
    let rep_sab = audit_epistasis(&svc_b, &format!(">UNANCHORED_SABOTAGE\n{sab_seq}\n"));
    assert_eq!(
        rep_sab.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
    assert_has_code_sev(
        &rep_sab.all_diagnostics(),
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        ConstructDiagnosticSeverity::Warning,
        "sabotage",
    );
    let abstained = FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
        aligned_pct_id: 94.1,
        reference: ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: Some("UPI0028CB40EE".to_owned()),
        },
    };
    assert!(abstained.scored().is_none());
}

#[test]
fn lane1a_6c_his6_tev_scar_exact_member_parity() {
    // His6-TEV-WT with 1-aa G cleavage scar preserves exact-member fitness parity
    let base = ORTH_CENTROID.as_bytes();
    let mut sto_c = format!(
        "# STOCKHOLM 1.0\n#=GF ID ORTH_FAM\n#=GF AC PF97102.1\nUPI0000498077 {ORTH_CENTROID}\n"
    );
    for row in 1..=30usize {
        let mut s = base.to_vec();
        let mut seed = (row as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x1357_9BDF;
        for slot in &mut s {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if (seed >> 33) % 100 < 25 {
                *slot = CANONICAL_ALPH[usize::try_from((seed >> 17) % 20).expect("mod20")];
            }
        }
        let _ = writeln!(
            sto_c,
            "ORTH_HOM_{row:03} {}",
            String::from_utf8(s).expect("ascii")
        );
    }
    sto_c.push_str("//\n");
    let svc_c = open_sto_vault(&sto_c);
    let rep_bare = audit_fasta(&svc_c, &format!(">BARE_WT\n{ORTH_CENTROID}\n"));
    let rep_tev = audit_fasta(
        &svc_c,
        &format!(">HIS6_TEV_WT\nMGSSHHHHHHSSGENLYFQG{ORTH_CENTROID}\n"),
    );
    assert_coherent(&rep_bare, "bare");
    assert_coherent(&rep_tev, "tev");
    let fit_bare = rep_bare.chains[0]
        .construct_fitness
        .as_ref()
        .expect("bare fit");
    let fit_tev = rep_tev.chains[0]
        .construct_fitness
        .as_ref()
        .expect("tev fit");
    assert_eq!(
        (
            fit_bare.mutated_positions,
            fit_tev.mutated_positions,
            fit_tev.effect_class
        ),
        (0, 0, Some(MutationalEffectClass::NearlyNeutral))
    );
    assert!((fit_bare.delta_e_total - fit_tev.delta_e_total).abs() < 1e-4);
}

// =============================================================================
// Wave 8 & Commit 11 (P1-9): Clade Purity, Transgenic Filtering & Taxonomic Pairing
// =============================================================================

const SEQ_A_CNIDARIA: &str =
    "MKTAYICKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKCLPDGQFEVVHS";
const SEQ_B_CHORDATA: &str =
    "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEKVRREIKILRLFM";
const SEQ_C_CHORDATA: &str =
    "MNKLIERFGYTHVWKDSPQACVLMNRTYGFEWQSDAKLVMPQIRSTUVWYACDEFGHIKLMNPQRSTVWYAA";
const SEQ_D_BACTERIA: &str =
    "MAELKQVIASTGFDPRWNYHMLVKEAQDRITGFKSPLEQVNRTYDHKMGIAFSEWLPQTVNKDYRGMAEFQL";

const RICH_PVTAX_BASE: &[(u32, u32, &str, &str)] = &[
    (1, 1, "no rank", "root"),
    (131_567, 1, "clade", "cellular organisms"),
    (2, 131_567, "domain", "Bacteria"),
    (2157, 131_567, "domain", "Archaea"),
    (2759, 131_567, "domain", "Eukaryota"),
    (28384, 1, "no rank", "other sequences"),
    (81077, 28384, "no rank", "artificial sequences"),
    (32630, 81077, "species", "synthetic construct"),
    (29278, 28384, "species", "Cloning vector pUC19"),
    (32644, 1, "species", "unidentified"),
    (33208, 2759, "kingdom", "Metazoa"),
    (6073, 33208, "phylum", "Cnidaria"),
    (7711, 33208, "phylum", "Chordata"),
    (1224, 2, "phylum", "Pseudomonadota"),
    (1239, 2, "phylum", "Bacillota"),
    (200_783, 2, "phylum", "Aquificota"),
    (28889, 2157, "phylum", "Thermoproteota"),
    (562, 1224, "species", "Escherichia coli"),
    (1423, 1239, "species", "Bacillus subtilis"),
    (224_324, 200_783, "species", "Aquifex aeolicus"),
    (2287, 28889, "species", "Sulfolobus acidocaldarius"),
    (9606, 7711, "species", "Homo sapiens"),
    (10090, 7711, "species", "Mus musculus"),
    (9031, 7711, "species", "Gallus gallus"),
    (7955, 7711, "species", "Danio rerio"),
    (6100, 6073, "species", "Aequorea victoria"),
    (6099, 33208, "species", "Metazoa incertae sedis sp."),
];

fn build_rich_pvtax(dir: &Path) -> Arc<TaxPvtaxView> {
    let (mut nodes, mut names) = (String::new(), String::new());
    for &(tid, parent, rank, name) in RICH_PVTAX_BASE {
        let _ = writeln!(nodes, "{tid}\t|\t{parent}\t|\t{rank}\t|");
        let _ = writeln!(names, "{tid}\t|\t{name}\t|\t\t|\tscientific name\t|");
    }
    for i in 0..260u32 {
        for (tid, parent, label) in [
            (50_000 + i, 6073, "Cnidaria"),
            (60_000 + i, 7711, "Chordata"),
            (70_000 + i, 1224, "Bacteria"),
        ] {
            let _ = writeln!(nodes, "{tid}\t|\t{parent}\t|\tspecies\t|");
            let _ = writeln!(names, "{tid}\t|\t{label} sp{i}\t|\t\t|\tscientific name\t|");
        }
    }
    for i in 0..8u32 {
        let _ = writeln!(nodes, "{}\t|\t28889\t|\tspecies\t|", 75_000 + i);
        let _ = writeln!(
            names,
            "{}\t|\tArchaea sp{i}\t|\t\t|\tscientific name\t|",
            75_000 + i
        );
    }
    let taxdump = dir.join("taxdump");
    std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes.dmp");
    std::fs::write(taxdump.join("names.dmp"), names).expect("names.dmp");
    let tax_path = dir.join("tax.pvtax");
    TaxPvtaxBuilder::build_to_file(
        &TaxonomyInputSource::detect(&taxdump).expect("detect"),
        &tax_path,
        "2026_03",
    )
    .expect("pvtax");
    Arc::new(
        TaxPvtaxView::open(
            &tax_path,
            pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("open pvtax"),
    )
}

fn synthesize_pair_count(reader: &VaultReader<LocalMmapStorage>, chains: &[(&str, &str)]) -> usize {
    let parsed: Vec<Vec<Residue>> = chains.iter().map(|&(_, s)| parse_res(s)).collect();
    let q_chains: Vec<ChainQuery<'_>> = chains
        .iter()
        .enumerate()
        .map(|(i, &(hdr, _))| ChainQuery {
            chain_id: u16::try_from(i).expect("id"),
            header: hdr,
            residues: &parsed[i],
        })
        .collect();
    reader
        .synthesize_paired_msa(&PairedMsaQuery {
            chains: &q_chains,
            min_centroid_pct_id: Percentage::new(40).expect("40"),
            max_clusters_per_chain: NonZeroU16::new(16).expect("16"),
            max_paired_rows: NonZeroU32::new(512).expect("512"),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::AccessionOnly,
            pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
        })
        .expect("synthesize_paired_msa")
        .slab
        .len()
}

fn make_improving_variant(base: &str, salt: usize) -> String {
    let mut bytes = base.replace('C', "S").into_bytes();
    let pos = 10 + (salt % 20);
    (bytes[pos], bytes[pos + 1]) = (b'D', b'E');
    String::from_utf8(bytes).expect("ascii")
}

fn append_tax_cluster_owned(sto: &mut String, fam: &str, rows: &[(String, &str, u32, &str)]) {
    let _ = writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID {fam}");
    for (acc, desc, tid, _) in rows {
        let _ = writeln!(sto, "#=GS {acc} DE {desc} TaxID={tid}");
    }
    for (acc, _, _, seq) in rows {
        let _ = writeln!(sto, "{acc} {seq}");
    }
    sto.push_str("//\n");
}

#[test]
fn wave8_p1_9_synthetic_vector_and_no_tax_fallback() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());
    let (v1, v2, v3, v4) = (
        make_improving_variant(SEQ_A_CNIDARIA, 1),
        make_improving_variant(SEQ_A_CNIDARIA, 2),
        make_improving_variant(SEQ_A_CNIDARIA, 3),
        make_improving_variant(SEQ_A_CNIDARIA, 4),
    );
    let mut sto = String::new();
    append_tax_cluster(
        &mut sto,
        "FamA",
        &[
            ("A_CENT", "Centroid", 6100, SEQ_A_CNIDARIA),
            ("A_VEC", "Vector", 29278, &v1),
            ("A_SYN", "Synthetic", 32630, &v2),
            ("A_UNID", "Unidentified", 32644, &v3),
            ("A_NAT", "NativeOrth", 50000, &v4),
        ],
    );
    append_tax_cluster(
        &mut sto,
        "FamB",
        &[
            ("B_CENT", "Centroid", 9606, SEQ_B_CHORDATA),
            ("B_VEC", "Vector", 29278, SEQ_B_CHORDATA),
            ("B_SYN", "Synthetic", 32630, SEQ_B_CHORDATA),
            ("B_UNID", "Unidentified", 32644, SEQ_B_CHORDATA),
        ],
    );
    let reader = open_full_length_vault(tmp.path(), "vec_rej", &sto, Some(pvtax));
    let svc = VaultService::new(Arc::clone(&reader));
    let rep = audit_fasta(
        &svc,
        &format!(">A OX=29278\n{SEQ_A_CNIDARIA}\n>B OX=29278\n{SEQ_B_CHORDATA}\n"),
    );
    assert_eq!(rep.paired_species_count, 0);
    assert_eq!(
        synthesize_pair_count(
            &reader,
            &[
                ("A OX=29278", SEQ_A_CNIDARIA),
                ("B OX=29278", SEQ_B_CHORDATA)
            ]
        ),
        0
    );

    // Without tax.pvtax: scalar 32630/32644/28384 still excluded while 10090 pairs gracefully
    let (bn, bs) = (
        make_improving_variant(SEQ_A_CNIDARIA, 7),
        make_improving_variant(SEQ_A_CNIDARIA, 8),
    );
    let mut rows_a = vec![
        ("A_CENT".to_owned(), "Centroid", 6100u32, SEQ_A_CNIDARIA),
        ("A_SYN".to_owned(), "Synthetic", 32630, bs.as_str()),
        ("A_UNID".to_owned(), "Unidentified", 32644, bs.as_str()),
        ("A_MOUSE".to_owned(), "Mouse", 10090, bn.as_str()),
    ];
    for i in 0..15u32 {
        rows_a.push((format!("A_BG_{i:02}"), "Bg", 50_000 + i, SEQ_A_CNIDARIA));
    }
    let mut sto_nt = String::new();
    append_tax_cluster_owned(&mut sto_nt, "NoTaxA", &rows_a);
    append_tax_cluster(
        &mut sto_nt,
        "NoTaxB",
        &[
            ("B_SYN", "Syn", 32630, SEQ_B_CHORDATA),
            ("B_MOUSE", "Mouse", 10090, SEQ_B_CHORDATA),
        ],
    );
    let tmp_nt = tempfile::tempdir().expect("tmp nt");
    let r_nt = open_full_length_vault(tmp_nt.path(), "no_tax", &sto_nt, None);
    assert!(r_nt.metadata().taxonomy().is_none());
    let rep_nt = audit_fasta(
        &VaultService::new(Arc::clone(&r_nt)),
        &format!(">A\n{SEQ_A_CNIDARIA}\n>B\n{SEQ_B_CHORDATA}\n"),
    );
    assert_eq!(rep_nt.paired_species_count, 1);
    assert_eq!(
        synthesize_pair_count(&r_nt, &[("A", SEQ_A_CNIDARIA), ("B", SEQ_B_CHORDATA)]),
        1
    );
}

#[test]
fn wave8_p1_9_transgenic_multihost_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    let mut sto = String::new();
    let mut gfp_rows = vec![("GFP_CENT".to_owned(), "GFP", 6100u32, SEQ_A_CNIDARIA)];
    gfp_rows.extend((0..250u32).map(|i| {
        (
            format!("GFP_CNI_{i:03}"),
            "Cnidaria",
            50_000 + i,
            SEQ_A_CNIDARIA,
        )
    }));
    for (tag, tid) in [
        ("GFP_MOUSE", 10090),
        ("GFP_HUMAN", 9606),
        ("GFP_CHICK", 9031),
        ("GFP_DANIO", 7955),
    ] {
        gfp_rows.push((tag.to_owned(), "Transgenic", tid, SEQ_A_CNIDARIA));
    }
    append_tax_cluster_owned(&mut sto, "GfpCnidaria", &gfp_rows);
    for (fam, seq) in [
        ("LyscChord", SEQ_B_CHORDATA),
        ("Adrb2Chord", SEQ_C_CHORDATA),
    ] {
        let mut rows: Vec<_> = [
            ("MOUSE", 10090u32),
            ("HUMAN", 9606),
            ("CHICK", 9031),
            ("DANIO", 7955),
        ]
        .into_iter()
        .map(|(t, tid)| (format!("{fam}_{t}"), "Chordata", tid, seq))
        .collect();
        rows.extend((0..50u32).map(|i| (format!("{fam}_C_{i:02}"), "Chordata", 60_000 + i, seq)));
        append_tax_cluster_owned(&mut sto, fam, &rows);
    }
    let r3 = open_full_length_vault(tmp.path(), "transgenic_3chain", &sto, Some(pvtax));
    let svc3 = VaultService::new(Arc::clone(&r3));
    let rep_abc = audit_fasta(
        &svc3,
        &format!(">GFP\n{SEQ_A_CNIDARIA}\n>LYSC\n{SEQ_B_CHORDATA}\n>ADRB2\n{SEQ_C_CHORDATA}\n"),
    );
    let rep_cab = audit_fasta(
        &svc3,
        &format!(">ADRB2\n{SEQ_C_CHORDATA}\n>GFP\n{SEQ_A_CNIDARIA}\n>LYSC\n{SEQ_B_CHORDATA}\n"),
    );
    assert_eq!(
        (rep_abc.paired_species_count, rep_cab.paired_species_count),
        (0, 0)
    );
    assert_eq!(
        synthesize_pair_count(
            &r3,
            &[
                ("GFP", SEQ_A_CNIDARIA),
                ("LYSC", SEQ_B_CHORDATA),
                ("ADRB2", SEQ_C_CHORDATA)
            ]
        ),
        0
    );
    assert!(
        find_code(
            &rep_abc.all_diagnostics(),
            AuditIssueCode::MultimerZeroPairedSpecies
        )
        .expect("zero")
        .message
        .contains("up to 2/3 chains share a common species")
    );
}

#[test]
fn wave8_p1_9_cross_kingdom_expression_vector_rejected() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // Cross-kingdom expression-vector contamination: P53 (250 Chordata + 4 Bacteria) + MBP (50 Bacteria)
    let mut sto_pm = String::new();
    let mut p53_rows = vec![("P53_HUMAN".to_owned(), "P53", 9606u32, SEQ_B_CHORDATA)];
    p53_rows.extend((0..250u32).map(|i| {
        (
            format!("P53_C_{i:03}"),
            "Chordata",
            60_000 + i,
            SEQ_B_CHORDATA,
        )
    }));
    for (idx, tid) in [562u32, 70_000, 70_001, 70_002].into_iter().enumerate() {
        p53_rows.push((format!("P53_BAC_{idx}"), "VectorHost", tid, SEQ_B_CHORDATA));
    }
    append_tax_cluster_owned(&mut sto_pm, "P53Chord", &p53_rows);
    let mut mbp_rows = vec![("MBP_ECOLI".to_owned(), "MBP", 562u32, SEQ_D_BACTERIA)];
    mbp_rows.extend((0..50u32).map(|i| {
        (
            format!("MBP_B_{i:02}"),
            "Bacteria",
            70_000 + i,
            SEQ_D_BACTERIA,
        )
    }));
    append_tax_cluster_owned(&mut sto_pm, "MbpBac", &mbp_rows);
    let r_pm = open_full_length_vault(tmp.path(), "p53_mbp", &sto_pm, Some(pvtax));
    assert_eq!(
        audit_fasta(
            &VaultService::new(Arc::clone(&r_pm)),
            &format!(">P53\n{SEQ_B_CHORDATA}\n>MBP\n{SEQ_D_BACTERIA}\n")
        )
        .paired_species_count,
        0
    );
    assert_eq!(
        synthesize_pair_count(&r_pm, &[("P53", SEQ_B_CHORDATA), ("MBP", SEQ_D_BACTERIA)]),
        0
    );
}

#[test]
fn wave8_p1_9_broad_multi_kingdom_and_native_heteromers() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // 1. Universal ribosomal-like complex (20 shared across Bacteria/Archaea/Chordata)
    let shared_taxa: Vec<u32> = (70_000..70_012)
        .chain(75_000..75_004)
        .chain(60_000..60_004)
        .collect();
    let mut sto_ribo = String::new();
    for (fam, seq) in [("RiboA", SEQ_B_CHORDATA), ("RiboB", SEQ_D_BACTERIA)] {
        let rows: Vec<_> = shared_taxa
            .iter()
            .map(|&tid| (format!("{fam}_{tid}"), "Ribo", tid, seq))
            .collect();
        append_tax_cluster_owned(&mut sto_ribo, fam, &rows);
    }
    let r_ribo = open_full_length_vault(
        tmp.path(),
        "ribo_multi",
        &sto_ribo,
        Some(Arc::clone(&pvtax)),
    );
    assert_eq!(
        audit_fasta(
            &VaultService::new(Arc::clone(&r_ribo)),
            &format!(">RiboA\n{SEQ_B_CHORDATA}\n>RiboB\n{SEQ_D_BACTERIA}\n")
        )
        .paired_species_count,
        20
    );
    assert_eq!(
        synthesize_pair_count(
            &r_ribo,
            &[("RiboA", SEQ_B_CHORDATA), ("RiboB", SEQ_D_BACTERIA)]
        ),
        20
    );

    // 2. Native same-clade heteromer (30 Chordata species) with permutation invariance
    let mut sto_nat = String::new();
    for (fam, seq) in [("Hba", SEQ_B_CHORDATA), ("Hbb", SEQ_C_CHORDATA)] {
        let rows: Vec<_> = (0..30u32)
            .map(|i| (format!("{fam}_{i:02}"), "Globin", 60_000 + i, seq))
            .collect();
        append_tax_cluster_owned(&mut sto_nat, fam, &rows);
    }
    let r_nat = open_full_length_vault(tmp.path(), "native_hb", &sto_nat, Some(pvtax));
    let svc_nat = VaultService::new(Arc::clone(&r_nat));
    assert_eq!(
        audit_fasta(
            &svc_nat,
            &format!(">Hba\n{SEQ_B_CHORDATA}\n>Hbb\n{SEQ_C_CHORDATA}\n")
        )
        .paired_species_count,
        30
    );
    assert_eq!(
        audit_fasta(
            &svc_nat,
            &format!(">Hbb\n{SEQ_C_CHORDATA}\n>Hba\n{SEQ_B_CHORDATA}\n")
        )
        .paired_species_count,
        30
    );
    assert_eq!(
        synthesize_pair_count(&r_nat, &[("Hba", SEQ_B_CHORDATA), ("Hbb", SEQ_C_CHORDATA)]),
        30
    );
}

fn build_p53_gfp_syua_transgenic_sto(
    gfp_chordata_taxa: &[u32],
    include_basal_metazoa: bool,
) -> String {
    let mut sto = String::new();
    let mut gfp_rows: Vec<(String, &str, u32, &str)> = (0..160u32)
        .map(|i| (format!("GFP_AV_{i:03}"), "AeqVic", 6100, SEQ_A_CNIDARIA))
        .collect();
    gfp_rows.extend((0..50u32).map(|i| {
        (
            format!("GFP_CNI_{i:02}"),
            "Cnidaria",
            50_000 + i,
            SEQ_A_CNIDARIA,
        )
    }));
    if include_basal_metazoa {
        gfp_rows.push((
            "GFP_BASAL_MET".to_owned(),
            "BasalMetazoa",
            6099,
            SEQ_A_CNIDARIA,
        ));
    }
    for (idx, &tid) in gfp_chordata_taxa.iter().enumerate() {
        gfp_rows.push((
            format!("GFP_TR_{idx:02}"),
            "Transgenic",
            tid,
            SEQ_A_CNIDARIA,
        ));
    }
    append_tax_cluster_owned(&mut sto, "GfpCnidariaReal", &gfp_rows);

    let p53_imp = make_improving_variant(SEQ_B_CHORDATA, 3);
    for (fam, seq, imp_7955) in [
        ("P53Chord", SEQ_B_CHORDATA, Some(p53_imp.as_str())),
        ("SyuaChord", SEQ_C_CHORDATA, None),
    ] {
        let mut rows: Vec<(String, &str, u32, &str)> = gfp_chordata_taxa
            .iter()
            .enumerate()
            .map(|(idx, &tid)| {
                (
                    format!("{fam}_TR_{idx:02}"),
                    "Chordata",
                    tid,
                    if tid == 7955 {
                        imp_7955.unwrap_or(seq)
                    } else {
                        seq
                    },
                )
            })
            .collect();
        rows.extend((0..50u32).map(|i| (format!("{fam}_C_{i:02}"), "Chordata", 60_000 + i, seq)));
        append_tax_cluster_owned(&mut sto, fam, &rows);
    }
    sto
}

fn has_coevolving_phrase(issues: &[AuditIssueDto]) -> bool {
    issues.iter().any(|i| {
        i.message
            .to_ascii_lowercase()
            .contains("co-evolving paired-species taxon")
    })
}

#[test]
fn commit11_p1_9_clade_breadth_transgenic_rejected_across_modes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // 1. 3-species transgenic + basal Metazoa rejected across permutations & ColabFold modes
    let r3 = open_full_length_vault(
        tmp.path(),
        "p53_gfp_syua_3",
        &build_p53_gfp_syua_transgenic_sto(&[9606, 10090, 7955], true),
        Some(Arc::clone(&pvtax)),
    );
    let svc3 = VaultService::new(r3);
    let fasta_cf =
        format!(">P53\n{SEQ_B_CHORDATA}\n>GFP\n{SEQ_A_CNIDARIA}\n>SYUA\n{SEQ_C_CHORDATA}\n");
    for fasta in [
        &fasta_cf,
        &format!(">GFP\n{SEQ_A_CNIDARIA}\n>SYUA\n{SEQ_C_CHORDATA}\n>P53\n{SEQ_B_CHORDATA}\n"),
    ] {
        let rep = audit_fasta(&svc3, fasta);
        assert_eq!(rep.paired_species_count, 0);
        assert_has_code(
            &rep.all_diagnostics(),
            AuditIssueCode::MultimerZeroPairedSpecies,
            "3-sp transgenic",
        );
        assert!(!has_coevolving_phrase(&rep.issues));
    }
    for mode in [
        pvault_query::colabfold::ColabFoldSearchMode::UnpairedAndPaired,
        pvault_query::colabfold::ColabFoldSearchMode::PairedOnly,
    ] {
        let cf = synthesize_colabfold_with_viability(
            &svc3,
            &fasta_cf,
            mode,
            NonZeroU32::new(64).expect("64"),
            ParalogPairingStrategy::BestIdentity,
        )
        .expect("cf");
        assert_eq!(cf.viability.paired_species_count, 0);
        assert!(!has_coevolving_phrase(&cf.viability.issues));
    }

    // 2. 8-species transgenic Chordata tail with basal Metazoa still rejected
    let eight = [9606, 10090, 9031, 7955, 60_100, 60_101, 60_102, 60_103];
    let svc8 = VaultService::new(open_full_length_vault(
        tmp.path(),
        "p53_gfp_syua_8",
        &build_p53_gfp_syua_transgenic_sto(&eight, true),
        Some(pvtax),
    ));
    let rep8 = audit_fasta(&svc8, &fasta_cf);
    assert_eq!(rep8.paired_species_count, 0);
    assert!(!has_coevolving_phrase(&rep8.issues));
}

#[test]
fn commit11_p1_9_partial_pdb_subassembly_non_bypass() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // Homomer PDB + partial 2-chain PDB sub-assembly must NOT bypass P1-9 guard
    let r_pdb = open_full_length_vault(
        tmp.path(),
        "pdb_non_bypass",
        &build_p53_gfp_syua_transgenic_sto(&[9606, 10090, 7955], false),
        Some(pvtax),
    );
    let p3d_path = tmp.path().join("partial.p3d");
    let mut pw = pvault_storage::p3d::StructureVaultWriter::new();
    for (acc, seq, y_off) in [
        ("1HOM_A", SEQ_B_CHORDATA, 0.0f32),
        ("1HOM_B", SEQ_B_CHORDATA, 5.0),
        ("2SUB_A", SEQ_B_CHORDATA, 0.0),
        ("2SUB_B", SEQ_C_CHORDATA, 5.0),
    ] {
        let atoms = shift_atoms(
            &synthesize_compact_globular_backbone(&parse_res(seq)),
            [0.0, y_off, 0.0],
        );
        pw.add_chain(
            TestP3dChainSpec::new(acc, seq)
                .geometry(TestBackboneGeometry::CustomAtoms(atoms))
                .build(),
        )
        .expect("add");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        pvault_storage::p3d::StructureVaultReader::open(
            pvault_storage::p3d::LocalP3dMmapStorage::open(&p3d_path).expect("mmap"),
        )
        .expect("open"),
    );
    let svc_pdb = VaultService::new(r_pdb).with_structure_vault(p3d);
    assert_eq!(
        audit_fasta(
            &svc_pdb,
            &format!(
                ">P53_1\n{SEQ_B_CHORDATA}\n>P53_2\n{SEQ_B_CHORDATA}\n>GFP\n{SEQ_A_CNIDARIA}\n"
            )
        )
        .paired_species_count,
        0
    );
    assert_eq!(
        audit_fasta(
            &svc_pdb,
            &format!(">P53\n{SEQ_B_CHORDATA}\n>SYUA\n{SEQ_C_CHORDATA}\n>GFP\n{SEQ_A_CNIDARIA}\n")
        )
        .paired_species_count,
        0
    );
}

#[test]
fn commit11_p1_9_deep_same_clade_heteromer_preservation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_rich_pvtax(tmp.path());

    // Genuine deep same-clade heteromer (6 shared Chordata species) preserves all 6 pairs + phrase
    let chain_a_liable = "MKTAYICKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKCLPDGQFEVVHS";
    let p53_imp = make_improving_variant(chain_a_liable, 4);
    let mut sto_same = String::new();
    let rows_a: Vec<_> = (0..30u32)
        .map(|i| {
            (
                format!("SA_{i:02}"),
                "Chordata",
                60_000 + i,
                if i == 0 {
                    p53_imp.as_str()
                } else {
                    chain_a_liable
                },
            )
        })
        .collect();
    append_tax_cluster_owned(&mut sto_same, "SameA", &rows_a);
    let mut rows_b: Vec<_> = (0..6u32)
        .map(|i| {
            (
                format!("SB_S_{i:02}"),
                "Chordata",
                60_000 + i,
                SEQ_C_CHORDATA,
            )
        })
        .collect();
    rows_b.extend((0..24u32).map(|i| {
        (
            format!("SB_D_{i:02}"),
            "Chordata",
            60_100 + i,
            SEQ_C_CHORDATA,
        )
    }));
    append_tax_cluster_owned(&mut sto_same, "SameB", &rows_b);
    let svc_same = VaultService::new(open_full_length_vault(
        tmp.path(),
        "same_clade_6",
        &sto_same,
        Some(pvtax),
    ));
    let same_fasta = format!(">A\n{chain_a_liable}\n>B\n{SEQ_C_CHORDATA}\n");
    let mut q_same = ConstructAuditQuery::new(&same_fasta);
    q_same.include_rescue = true;
    let rep_same = svc_same.audit_construct(&q_same).expect("same clade 6");
    assert_eq!(rep_same.paired_species_count, 6);
    assert_coherent(&rep_same, "same clade 6");
}

#[test]
fn rm168_mutations_shorthand_parity_template_precedence_and_fail_closed() {
    let (_dir, svc, seqs) = super::fixtures::build_polymorphic_audit_test_service();
    let seq0 = seqs[0].as_str();
    let b0 = seq0.as_bytes();
    let wt2 = b0[1] as char;
    let wt5 = b0[4] as char;
    let alt2 = if wt2 == 'R' { 'K' } else { 'R' };
    let alt5 = if wt5 == 'I' { 'L' } else { 'I' };
    let mut seq1_bytes = b0.to_vec();
    seq1_bytes[1] = alt2 as u8;
    let seq1 = String::from_utf8(seq1_bytes).expect("utf8");
    let mut seq2_bytes = b0.to_vec();
    seq2_bytes[1] = alt2 as u8;
    seq2_bytes[4] = alt5 as u8;
    let seq2 = String::from_utf8(seq2_bytes).expect("utf8");

    // 1. `parent` + `mutations` (empty `fasta_or_seq`) vs equivalent `batch_construct_seqs` -> 0.0 ULP parity!
    let muts = vec![
        format!("V01={wt2}2{alt2}"),
        format!("V02={wt2}2{alt2}:{wt5}5{alt5}"),
    ];
    let full_batch = vec![format!(">V01\n{seq1}"), format!(">V02\n{seq2}")];

    let mut q_mut = ConstructAuditQuery::new("");
    q_mut.parent = Some(seq0);
    q_mut.mutations = Some(&muts);
    let rep_mut = svc
        .audit_construct(&q_mut)
        .expect("parent + mutations pre-seeds and scores cleanly");

    let mut q_full = ConstructAuditQuery::new("");
    q_full.parent = Some(seq0);
    q_full.batch_construct_seqs = Some(&full_batch);
    let rep_full = svc
        .audit_construct(&q_full)
        .expect("parent + batch_construct_seqs");

    let lb_mut = rep_mut.batch_leaderboard.as_ref().expect("mut leaderboard");
    let lb_full = rep_full
        .batch_leaderboard
        .as_ref()
        .expect("full leaderboard");
    assert_eq!(lb_mut.len(), 2);
    assert_eq!(lb_mut.len(), lb_full.len());
    for (a, b) in lb_mut.iter().zip(lb_full.iter()) {
        assert_eq!(a.construct_label, b.construct_label);
        assert_eq!(
            a.composite_score.map(f32::to_bits),
            b.composite_score.map(f32::to_bits)
        );
        assert_eq!(
            a.msa_delta_e.map(f32::to_bits),
            b.msa_delta_e.map(f32::to_bits)
        );
    }

    // 2. Single-chain `fasta_or_seq` template fallback
    let mut q_seq = ConstructAuditQuery::new(seq0);
    q_seq.mutations = Some(&muts);
    let rep_seq = svc
        .audit_construct(&q_seq)
        .expect("single-chain sequence + mutations");
    assert_eq!(rep_seq.batch_leaderboard.as_ref().map(Vec::len), Some(2));

    // 3. Explicit `cluster_selector` centroid template fallback (pos 13='P', 14='Q' are invariant across all 16 rows)
    let centroid_muts = vec!["C01=P13A".to_owned(), "C02=P13A:Q14E".to_owned()];
    let mut q_cid = ConstructAuditQuery::new("");
    q_cid.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_cid.mutations = Some(&centroid_muts);
    let rep_cid = svc
        .audit_construct(&q_cid)
        .expect("cluster centroid + mutations");
    assert_eq!(rep_cid.batch_leaderboard.as_ref().map(Vec::len), Some(2));

    // 4. Mutual exclusivity with `batch_construct_seqs`
    let mut q_both = ConstructAuditQuery::new(seq0);
    q_both.mutations = Some(&muts);
    q_both.batch_construct_seqs = Some(&full_batch);
    assert!(
        svc.audit_construct(&q_both)
            .expect_err("mutations + construct_seqs must fail closed")
            .to_string()
            .contains("not both")
    );

    // 5. Short-circuited DNA sequence (dna_input_mode=Off) rejected as WT template
    let dna_seq = "ATGGCCACCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCCGCC";
    let mut q_dna = ConstructAuditQuery::new(dna_seq);
    let dna_muts = ["A1V".to_owned()];
    q_dna.mutations = Some(&dna_muts);
    assert!(
        svc.audit_construct(&q_dna).is_err(),
        "short-circuited DNA sequence must not be accepted as a mutations WT template"
    );

    // 6. Multi-chain sequence rejected
    let multi = format!(">A\n{seq0}\n>B\n{seq0}");
    let mut q_multi = ConstructAuditQuery::new(&multi);
    q_multi.mutations = Some(&muts);
    assert!(
        svc.audit_construct(&q_multi).is_err(),
        "multi-chain sequence must be rejected for mutations"
    );
}

#[test]
fn short_peptide_1d_with_unrelated_explicit_parent_emits_parent_homology_mismatch() {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID T4L_Fam\nP00720 {CANONICAL_T4L}\n//\n");
    let h = open_sto_vault(&sto);
    // 12-aa valid peptide (10..=15 aa -> PreparedChainState::ShortPeptide1d)
    let pep = ">pep12\nMWWWWWWWWWWW\n";
    let mut q = ConstructAuditQuery::new(pep);
    q.parent = Some(CANONICAL_T4L);
    let rep = h
        .service
        .audit_construct(&q)
        .expect("short peptide with explicit parent");
    assert_has_code_sev(
        &rep.all_diagnostics(),
        AuditIssueCode::ParentHomologyMismatch,
        ConstructDiagnosticSeverity::Warning,
        "ShortPeptide1d with unrelated explicit parent must emit Warning: PARENT_HOMOLOGY_MISMATCH",
    );
    assert_coherent(&rep, "short peptide explicit parent mismatch");
}

#[test]
fn audit_adt_trust_explicit_unrelated_cluster_pin() {
    // Unrelated explicit cluster pin fails closed: emits Warning: CLUSTER_HOMOLOGY_MISMATCH,
    // clears family/accession, suppresses ORPHAN_UNVERIFIED_NOVEL_FOLD, and cleanly abstains
    // from coupled mutations + scan_mutagenesis_span (`INV-AUDIT-ADT-TRUST-3`).
    let (_dir, svc, seqs) = super::fixtures::build_polymorphic_audit_test_service();
    let unrelated_seq = "MWWWWWWWWWWFYYYYYYYYYWHHHHHHHHHWCCCCCCCCCCWDDDDDDDDDDWEEEEEEEEEE";
    let mut q = ConstructAuditQuery::new(unrelated_seq);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let muts = vec!["V01=W2A".to_owned()];
    q.mutations = Some(&muts);
    q.dms_span = ConstructSpan1::from_raw_1based(1, 20);
    let rep = svc
        .audit_construct(&q)
        .expect("unrelated explicit cluster pin");
    assert_has_code_sev(
        &rep.all_diagnostics(),
        AuditIssueCode::ClusterHomologyMismatch,
        ConstructDiagnosticSeverity::Warning,
        "unrelated explicit cluster pin must emit CLUSTER_HOMOLOGY_MISMATCH",
    );
    assert_no_code(
        &rep.all_diagnostics(),
        AuditIssueCode::OrphanUnverifiedNovelFold,
        "unrelated explicit pin must not masquerade as orphan",
    );
    assert!(rep.chains[0].family_name.is_none());
    assert!(rep.batch_leaderboard.is_none());
    assert!(rep.dms_window.is_none());
    assert_has_code(
        &rep.all_diagnostics(),
        AuditSkippedCode::BatchRankingSkipped,
        "coupled mutations must abstain via BATCH_RANKING_SKIPPED",
    );
    assert_has_code(
        &rep.all_diagnostics(),
        AuditSkippedCode::DmsSkipped,
        "coupled dms_span must abstain via DMS_SKIPPED",
    );
    assert_coherent(&rep, "unrelated explicit pin");

    // Cluster-only audit (empty sequence) bypasses mismatch gate
    let mut q_empty = ConstructAuditQuery::new("");
    q_empty.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_empty = svc.audit_construct(&q_empty).expect("cluster-only audit");
    assert_no_code(
        &rep_empty.all_diagnostics(),
        AuditIssueCode::ClusterHomologyMismatch,
        "cluster-only audit with empty sequence must not emit mismatch",
    );

    // Homologous explicit pin succeeds normally
    let mut q_hom = ConstructAuditQuery::new(&seqs[0]);
    q_hom.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_hom = svc
        .audit_construct(&q_hom)
        .expect("homologous explicit pin");
    assert_no_code(
        &rep_hom.all_diagnostics(),
        AuditIssueCode::ClusterHomologyMismatch,
        "homologous explicit pin must not emit mismatch",
    );
}

#[test]
fn audit_adt_trust_rescue_and_ortholog_eligibility() {
    // 1. Post-crop-aware RescueEligibility (`INV-AUDIT-ADT-TRUST-7`)
    let empty_crop = pvault_core::biophysics::compute_soluble_core_crop(
        pvault_core::types::PolypeptideSlice::full_length(&[]),
    );
    assert_eq!(
        crate::rescue::RescueEligibility::resolve(
            true,
            ConstructCompartmentIntent::Cytosolic,
            ChainTopologyClass::MultiPassTm,
            &empty_crop,
        ),
        crate::rescue::RescueEligibility::AbstainedFatalTopologyConflict
    );
    let mut cropped_0tm = empty_crop.clone();
    cropped_0tm.crop_applied = true;
    cropped_0tm.recommended_span = ConstructSpan1::from_raw_1based(25, 200);
    assert_eq!(
        crate::rescue::RescueEligibility::resolve(
            true,
            ConstructCompartmentIntent::Cytosolic,
            ChainTopologyClass::SinglePassTm,
            &cropped_0tm,
        ),
        crate::rescue::RescueEligibility::Eligible,
        "SinglePassTm cropped to 0-TM soluble core must remain rescue-eligible"
    );
    assert_eq!(
        crate::rescue::RescueEligibility::resolve(
            true,
            ConstructCompartmentIntent::Membrane,
            ChainTopologyClass::MultiPassTm,
            &empty_crop,
        ),
        crate::rescue::RescueEligibility::AbstainedMembraneIntent,
        "AUDIT-KI-01: Membrane intent must abstain mutagenic rescue"
    );
}

#[test]
fn audit_adt_trust_parent_seeded_unrelated_pin_and_tagged_sequence_batch() {
    use pvault_core::epistasis::BatchVariantStatus;
    let (_dir, svc, seqs) = super::fixtures::build_polymorphic_audit_test_service();
    // 1. Canonical `cluster + parent + mutations` (empty sequence) MUST enforce homology gate
    //    (`INV-AUDIT-ADT-TRUST-3`): emit CLUSTER_HOMOLOGY_MISMATCH & BATCH_RANKING_SKIPPED.
    let unrelated_parent = "MWWWWWWWWWWFYYYYYYYYYWHHHHHHHHHWCCCCCCCCCCWDDDDDDDDDDWEEEEEEEEEE";
    let muts_unrel = vec!["V01=W2A".to_owned()];
    let mut q_pin = ConstructAuditQuery::new("");
    q_pin.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q_pin.parent = Some(unrelated_parent);
    q_pin.mutations = Some(&muts_unrel);
    let rep_pin = svc
        .audit_construct(&q_pin)
        .expect("parent-seeded unrelated explicit pin");
    assert_has_code_sev(
        &rep_pin.all_diagnostics(),
        AuditIssueCode::ClusterHomologyMismatch,
        ConstructDiagnosticSeverity::Warning,
        "parent-seeded unrelated cluster pin must emit CLUSTER_HOMOLOGY_MISMATCH",
    );
    assert_has_code(
        &rep_pin.all_diagnostics(),
        AuditSkippedCode::BatchRankingSkipped,
        "parent-seeded unrelated cluster pin must abstain via BATCH_RANKING_SKIPPED",
    );
    assert!(rep_pin.batch_leaderboard.is_none());
    assert_coherent(&rep_pin, "parent-seeded unrelated pin");

    // 2. Production `sequence = <His6-TEV-cargo>` + `mutations` (no `parent`) MUST route
    //    retained-cassette edits (`H5A`, `Q19A`) to UnscoredOutsideCoverage and hybrid edits
    //    (`H5A:pos31`) to Scored with expressed-frame `unscored_positions = [5]` (`INV-AUDIT-ADT-TRUST-5`).
    let tagged_seq = format!("MGSSHHHHHHSSGENLYFQG{}", seqs[0]);
    let wt31 = tagged_seq.as_bytes()[30] as char;
    let alt31 = if wt31 == 'A' { 'G' } else { 'A' };
    let muts_tag = vec![
        "h5a=H5A".to_owned(),
        "q19a=Q19A".to_owned(),
        format!("hybrid=H5A:{wt31}31{alt31}"),
    ];
    let mut q_tag = ConstructAuditQuery::new(&tagged_seq);
    q_tag.mutations = Some(&muts_tag);
    let rep_tag = svc
        .audit_construct(&q_tag)
        .expect("tagged sequence + mutations audit");
    let lb = rep_tag.batch_leaderboard.as_deref().expect("leaderboard");
    let by = |lbl: &str| lb.iter().find(|r| r.construct_label == lbl).expect(lbl);
    assert_eq!(
        by("h5a").status,
        BatchVariantStatus::UnscoredOutsideCoverage
    );
    assert_eq!(by("h5a").unscored_positions, vec![cpos(5)]);
    assert!(by("h5a").top_defect.is_none());
    assert_eq!(
        by("q19a").status,
        BatchVariantStatus::UnscoredOutsideCoverage
    );
    assert_eq!(by("q19a").unscored_positions, vec![cpos(19)]);
    assert!(by("q19a").top_defect.is_none());
    assert_eq!(by("hybrid").status, BatchVariantStatus::Scored);
    assert_eq!(by("hybrid").mutated_sites, 2);
    assert_eq!(by("hybrid").unscored_positions, vec![cpos(5)]);
    assert_coherent(&rep_tag, "tagged sequence + mutations");
}

#[test]
fn new02_explicit_parent_preserves_parent_anchored_mode_with_large_deletion() {
    let svc = TestVaultBuilder::new()
        .deep_cluster("GFP_FAM", "P42212", CANONICAL_EGFP, &[64, 65, 66])
        .build();
    // Large engineered 50-aa deletion (`~79%` pairwise identity to 238-aa WT GFP, well below 90%).
    let del50 = format!("{}{}", &CANONICAL_EGFP[..80], &CANONICAL_EGFP[130..]);
    let batch = vec![format!("WT:{CANONICAL_EGFP}"), format!("del50:{del50}")];

    let mut q = ConstructAuditQuery::new("");
    q.parent = Some(CANONICAL_EGFP);
    q.batch_construct_seqs = Some(&batch);
    let rep = svc
        .audit_construct(&q)
        .expect("explicit parent + [WT, del50] batch audit");
    assert_eq!(
        rep.batch_leaderboard_meta.as_ref().map(|m| m.ranking_mode),
        Some(BatchRankingMode::ParentAnchored),
        "NEW-02: explicit parent must keep batch in ParentAnchored despite 79%-id del50"
    );
    let lb = rep.batch_leaderboard.as_deref().expect("leaderboard");
    let wt_row = lb
        .iter()
        .find(|e| e.construct_label == "WT")
        .expect("WT row");
    assert_eq!(wt_row.mutated_sites, 0);
    assert_eq!(wt_row.top_defect.as_deref(), Some("WT"));
    assert_eq!(wt_row.delta_mass_da, Some(0.0));
    assert_coherent(&rep, "new02 explicit parent del50");

    // Without explicit `parent`, contextual primary + divergent <90% ortholog still downgrades cleanly.
    let gfp_fa = format!(">GFP_WT\n{CANONICAL_EGFP}\n");
    let mut q_ctx = ConstructAuditQuery::new(&gfp_fa);
    q_ctx.batch_construct_seqs = Some(&batch);
    let rep_ctx = svc
        .audit_construct(&q_ctx)
        .expect("contextual primary + del50 batch audit");
    assert_eq!(
        rep_ctx
            .batch_leaderboard_meta
            .as_ref()
            .map(|m| m.ranking_mode),
        Some(BatchRankingMode::DivergentOrtholog),
        "Contextual primary without explicit parent must still downgrade <90%-id batches"
    );
    assert_coherent(&rep_ctx, "new02 contextual downgrade");
}

#[test]
fn p0_3_and_p2_2_denovo_unanchored_unaligned_demotes_to_orphan_and_warns_dms() {
    use crate::chain_eval::{ResolvedClusterAnchor, ResolvedClusterAnchorSpec};
    use crate::linkers_orthologs::ChainVaultAnnotations;

    // 1. Direct ADT proof: unanchored UnalignedMismatch demotes in Stage 2 to UnmatchedOrphan,
    //    wiping cluster identity, compartment_hints, raw_cofactor_hints, and hoisted_tuple.
    let dirty_ann = ChainVaultAnnotations {
        cluster_id: Some(99),
        family_name: Some("SPURIOUS_COILED_COIL".to_owned()),
        matched_seq_id: Some(777),
        matched_accession: Some("UniRef100_BAD".to_owned()),
        compartment_hints: vec!["secreted".to_owned()],
    };
    let fx = build_partial_domain_rescue_fixture();
    let mut demoted = ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
        annotations: dirty_ann,
        raw_cofactor_hints: vec!["ZN".to_owned()],
        clade_outcome: CladeEvalOutcome::UnalignedMismatch {
            aligned_cols: 1,
            aligned_pct_id: 3.0,
        },
        clade_profile: Some(fx.full_clade.clone()),
        aligned_query_cols: Some(vec![None; 20]),
        hoisted_tuple: Some((
            EpistasisGatingMode::ApcBackgroundCorrected,
            fx.full_hoisted.epistasis_report.clone(),
            fx.full_hoisted.clone(),
        )),
        is_explicitly_anchored: false,
    });
    assert!(demoted.is_unmatched_orphan() && !demoted.is_matched_cluster());
    assert!(matches!(
        demoted.clade_outcome(),
        CladeEvalOutcome::NoCluster
    ));
    assert!(demoted.hoisted_tuple().is_none() && demoted.clade_profile().is_none());
    assert!(demoted.aligned_query_cols().is_none());
    assert!(demoted.take_raw_cofactor_hints().is_empty());
    let ann = demoted.annotations();
    assert!(
        ann.cluster_id.is_none()
            && ann.family_name.is_none()
            && ann.matched_seq_id.is_none()
            && ann.matched_accession.is_none()
            && ann.compartment_hints.is_empty()
    );

    // 2. End-to-end de novo 3-helix bundle + scan_mutagenesis_span against a vault: never
    //    fabricates DMS, emits ORPHAN_UNVERIFIED_NOVEL_FOLD + Warning: DMS_WINDOW_UNALIGNED.
    let denovo_3h = "MGSEEELEKLLKKLEELLEKLLKKGSGGSEEELEKLLKKLEELLEKLLKKGSGGSEEELEKLLKKLEELLEKLLKK";
    let (_tmp, svc, _wt_seqs) = build_polymorphic_audit_test_service();
    let mut q = ConstructAuditQuery::new(denovo_3h).with_vault_name("uniref30_2601");
    q.dms_span = Some(cspan(1, 28));
    let rep = svc.audit_construct(&q).expect("denovo_3h dms audit");
    assert_eq!(rep.status, ConstructPreFlightStatus::Warning);
    assert!(rep.dms_window.is_none());
    assert_eq!(rep.chains[0].cluster_id, None);
    assert_eq!(rep.chains[0].homolog_count, 0);
    assert!(rep.chains[0].epistasis_gating_mode.is_none());
    assert_has_code_sev(
        &rep.all_diagnostics(),
        AuditIssueCode::OrphanUnverifiedNovelFold,
        ConstructDiagnosticSeverity::Info,
        "denovo_3h orphan novel fold",
    );
    assert_has_code_sev(
        &rep.all_diagnostics(),
        AuditIssueCode::DmsWindowUnaligned,
        ConstructDiagnosticSeverity::Warning,
        "denovo_3h dms unaligned warning",
    );
    assert_coherent(&rep, "denovo_3h orphan dms");
}

#[test]
fn p0_3_rejected_partial_p3d_fragment_orphan_dms_fails_closed_across_full_and_summary() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());
    // Long orphan construct (180 aa) with only a 32-aa partial `.p3d` fragment (~18% coverage < 50%),
    // which fails Stage 3 `has_sufficient_surface_3d_coverage` (`surface_audit == None`).
    let orphan_180 = diverse_seq(180, 913);
    let p3d_frag = TestP3dChainSpec::new("9FRG_A", &orphan_180[20..52])
        .source(StructureSource::AfdbSwissProt)
        .build();
    let unrelated = diverse_seq(90, 914);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID UNREL_FAM\n#=GF AC PF99914\nU01/1-{} {unrelated}\nU02/1-{} {unrelated}\n//\n",
        unrelated.len(),
        unrelated.len()
    );
    let svc = build_service_in_dir(tmp.path(), &sto, vec![p3d_frag], true)
        .with_mpnn_models(Arc::clone(&models));

    for detail in [AuditDetailLevel::Full, AuditDetailLevel::Summary] {
        let mut q = ConstructAuditQuery::new(&orphan_180).with_detail(detail);
        q.dms_span = Some(cspan(21, 45));
        let rep = svc.audit_construct(&q).expect("partial p3d orphan audit");
        assert!(
            rep.dms_window.is_none(),
            "rejected partial .p3d fragment must not emit dms_window at {detail:?}"
        );
        assert_eq!(rep.status, ConstructPreFlightStatus::Warning);
        assert_has_code_sev(
            &rep.all_diagnostics(),
            AuditIssueCode::OrphanUnverifiedNovelFold,
            ConstructDiagnosticSeverity::Info,
            "partial fragment orphan info",
        );
        assert_has_code_sev(
            &rep.all_diagnostics(),
            AuditIssueCode::DmsWindowUnaligned,
            ConstructDiagnosticSeverity::Warning,
            "partial fragment orphan dms warning",
        );
        assert_coherent(&rep, &format!("partial p3d orphan {detail:?}"));
    }
}

#[test]
fn resolved_cluster_anchor_empty_where_clears_cluster_identity_annotations() {
    use crate::chain_eval::outcomes::{
        CladeEvalOutcome, ResolvedClusterAnchor, ResolvedClusterAnchorSpec,
    };
    use crate::linkers_orthologs::ChainVaultAnnotations;

    let dirty_ann = ChainVaultAnnotations {
        matched_accession: Some("P00918".to_owned()),
        matched_seq_id: Some(77),
        cluster_id: Some(42),
        family_name: Some("CAH2_FAMILY".to_owned()),
        compartment_hints: vec!["cytosol".to_owned()],
    };
    let mut empty_where = ResolvedClusterAnchor::resolve(ResolvedClusterAnchorSpec {
        annotations: dirty_ann,
        raw_cofactor_hints: vec!["ZN".to_owned()],
        clade_outcome: CladeEvalOutcome::EmptyWhereFilter,
        clade_profile: None,
        aligned_query_cols: None,
        hoisted_tuple: None,
        is_explicitly_anchored: true,
    });
    assert!(empty_where.is_unmatched_orphan() && !empty_where.is_matched_cluster());
    assert!(matches!(
        empty_where.clade_outcome(),
        CladeEvalOutcome::EmptyWhereFilter
    ));
    assert!(empty_where.take_raw_cofactor_hints().is_empty());
    let ann = empty_where.annotations();
    assert!(
        ann.cluster_id.is_none()
            && ann.family_name.is_none()
            && ann.matched_seq_id.is_none()
            && ann.matched_accession.is_none(),
        "EmptyWhereFilter UnmatchedOrphan must clear all cluster identity annotations (cluster_id={:?}, family_name={:?})",
        ann.cluster_id,
        ann.family_name
    );
}

#[test]
fn p2_2_orphan_with_admitted_p3d_template_without_mpnn_weights_warns_truthfully() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // De novo orphan construct (75 aa, E/L/K/G/S) with an admitted full-coverage `.p3d` crystal
    // (`surface_audit = Some`) and NO `.pvmpnn` weights (`mpnn_models = None`), against an
    // orthogonal non-ELK vault cluster so `cluster_id == None` deterministically.
    let orphan_denovo =
        "MGSEEELEKLLKKLEELLEKLLKKGSGGSEEELEKLLKKLEELLEKLLKKGSGGSEEELEKLLKKLEELLEKLLKK";
    let p3d_full = TestP3dChainSpec::new("9ORPH_A", orphan_denovo)
        .source(StructureSource::WwPdb)
        .resolution(1.6)
        .build();
    let unrelated =
        "MACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFH";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID UNREL_MPNN_NONE\n#=GF AC PF99916\nU01/1-{} {unrelated}\nU02/1-{} {unrelated}\n//\n",
        unrelated.len(),
        unrelated.len()
    );
    let svc = build_service_in_dir(tmp.path(), &sto, vec![p3d_full], true);

    let mut q = ConstructAuditQuery::new(orphan_denovo);
    q.dms_span = Some(cspan(10, 30));
    let rep = svc
        .audit_construct(&q)
        .expect("orphan admitted p3d no mpnn");
    assert!(rep.chains[0].cluster_id.is_none());
    assert!(
        rep.chains[0].surface_audit.is_some(),
        "full-coverage .p3d template must be admitted into surface_audit"
    );
    assert!(rep.dms_window.is_none());
    assert_eq!(rep.status, ConstructPreFlightStatus::Warning);
    assert!(
        !rep.issues
            .iter()
            .any(|i| i.code == AuditIssueCode::OrphanUnverifiedNovelFold),
        "admitted .p3d template must not emit ORPHAN_UNVERIFIED_NOVEL_FOLD"
    );
    let dms_warn = rep
        .issues
        .iter()
        .find(|i| {
            i.code == AuditIssueCode::DmsWindowUnaligned
                && i.severity == AuditIssueSeverity::Warning
        })
        .expect("Warning: DMS_WINDOW_UNALIGNED expected");
    assert!(
        !dms_warn
            .message
            .contains("no admitted 3D structure template is available"),
        "diagnostic must not contradict admitted surface_audit: {}",
        dms_warn.message
    );
    assert!(
        dms_warn
            .message
            .contains("ProteinMPNN 3D scoring was unavailable"),
        "diagnostic should explain MPNN 3D unavailability: {}",
        dms_warn.message
    );
    assert_coherent(&rep, "orphan admitted p3d no mpnn");
}

#[test]
fn p2_2_tagged_orphan_mpnn_3d_dms_inside_tag_preserves_source_and_coherence() {
    use pvault_core::epistasis::FitnessSource;

    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());
    // His6-TEV tagged de novo orphan with an admitted full-coverage `.p3d` template and `.pvmpnn`
    // weights; requesting `dms_span = 1..=6` strictly inside the N-terminal tag must preserve
    // `fitness_source = Some(Mpnn3dOnly)` on the 0-col unaligned DMS report and pass coherence Rule 41.
    let cargo_denovo =
        "MGSEEELEKLLKKLEELLEKLLKKGSGGSEEELEKLLKKLEELLEKLLKKGSGGSEEELEKLLKKLEELLEKLLKK";
    let tagged_denovo = format!("MGSSHHHHHHSSGENLYFQG{cargo_denovo}");
    let p3d_full = TestP3dChainSpec::new("9TAGO_A", cargo_denovo)
        .source(StructureSource::WwPdb)
        .resolution(1.6)
        .build();
    let unrelated =
        "MACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFH";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID UNREL_TAG_MPNN\n#=GF AC PF99917\nU01/1-{} {unrelated}\nU02/1-{} {unrelated}\n//\n",
        unrelated.len(),
        unrelated.len()
    );
    let svc = build_service_in_dir(tmp.path(), &sto, vec![p3d_full], true)
        .with_mpnn_models(Arc::clone(&models));

    for detail in [AuditDetailLevel::Full, AuditDetailLevel::Summary] {
        let mut q = ConstructAuditQuery::new(&tagged_denovo).with_detail(detail);
        q.dms_span = Some(cspan(1, 6));
        let rep = svc
            .audit_construct(&q)
            .expect("tagged orphan mpnn3d dms inside tag");
        assert!(rep.chains[0].cluster_id.is_none());
        let dms = rep
            .dms_window
            .as_ref()
            .expect("unaligned Mpnn3dOnly dms_window");
        assert_eq!(dms.window_cols, 0);
        assert_eq!(dms.fitness_source, Some(FitnessSource::Mpnn3dOnly));
        assert_has_code_sev(
            &rep.all_diagnostics(),
            AuditIssueCode::DmsWindowUnaligned,
            ConstructDiagnosticSeverity::Warning,
            "tagged orphan mpnn3d dms inside tag",
        );
        assert_coherent(
            &rep,
            &format!("tagged orphan mpnn3d dms inside tag {detail:?}"),
        );
    }
}

#[test]
fn chainsaw_item7_cluster_pinned_exact_wt_with_dms_no_false_violations() {
    // Build a deep polymorphic cluster where member #1 (non-centroid) diverges from the centroid
    // at an ultraconserved column (simulating TEM-1 P62593 inside cluster 12036149), then audit
    // exact WT member #1 with explicit `cluster_selector + dms_span`.
    let wt_member = mutate_ascii(CANONICAL_T4L, &[(15, b'W')]);
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID TemLikeFam\nP00001_CENT {CANONICAL_T4L}\nP62593_WT {wt_member}\n"
    );
    let aa_cycle = *b"ADEGKLNQRSTV";
    for idx in 0..40usize {
        let mut s = CANONICAL_T4L.as_bytes().to_vec();
        for pos in [4usize, 8, 12, 22, 28, 36, 44, 52, 60] {
            if pos < s.len() {
                s[pos] = aa_cycle[(idx + pos) % aa_cycle.len()];
            }
        }
        let s_str = std::str::from_utf8(&s).expect("utf8");
        let _ = writeln!(sto, "HOM_{idx:03} {s_str}");
    }
    sto.push_str("//\n");

    let svc = open_sto_vault(&sto);
    let fasta = format!(">P62593_WT\n{wt_member}\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    q.dms_span = Some(cspan(10, 20));
    let rep = svc.audit_construct(&q).expect("pinned exact wt + dms");
    assert_no_code(
        &rep.all_diagnostics(),
        AuditIssueCode::UltraconservedViolation,
        "exact WT vault member must never emit ULTRACONSERVED_VIOLATION when cluster-pinned",
    );
    assert_no_code(
        &rep.all_diagnostics(),
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
        "exact WT vault member must never emit EVOLUTIONARY_FITNESS_DESTABILIZING (dE=0)",
    );
    assert!(rep.dms_window.is_some());
    assert_coherent(&rep, "item7 pinned exact wt dms");
}

#[test]
fn chainsaw_item19_shared_pdb_assembly_coverage_weighted_ranking_and_diversity() {
    use crate::multimer::select_subset_diverse_wire_assemblies;
    let mk_asm = |pdb_id: &str, cov: u8, tm: f32| SharedPdbAssemblyDto {
        pdb_id: pdb_id.to_owned(),
        subunit_mappings: vec![
            PdbSubunitMappingDto {
                query_chain_id: 1,
                pdb_chain: "A".to_owned(),
                template_accession: format!("{pdb_id}_A"),
                pct_id_1d: 95,
                cov_query: cov,
                tm_score: tm,
            },
            PdbSubunitMappingDto {
                query_chain_id: 2,
                pdb_chain: "B".to_owned(),
                template_accession: format!("{pdb_id}_B"),
                pct_id_1d: 95,
                cov_query: cov,
                tm_score: tm,
            },
        ],
        max_pct_id_1d: 95,
        max_cov_query: cov,
        max_tm_score: tm,
    };
    let candidates = vec![
        mk_asm("6E4U", 51, 0.96),
        mk_asm("6E4W", 51, 0.95),
        mk_asm("6E4T", 51, 0.94),
        mk_asm("6E4V", 51, 0.93),
        mk_asm("4CFF", 81, 0.91),
    ];
    let selected = select_subset_diverse_wire_assemblies(candidates, 3);
    let ids: Vec<&str> = selected.iter().map(|a| a.pdb_id.as_str()).collect();
    assert!(
        ids.contains(&"4CFF"),
        "Higher-coverage 4CFF (81%) must not be crowded out by identical 51%-cov series: {ids:?}"
    );
}

fn build_lane7_two_family_vault() -> TestVaultHandle {
    let mut_seq = |base: &str, step: usize, offset: usize| -> String {
        let aa = b"ACDEFGHIKLMNPQRSTVWY";
        let mut bytes = base.as_bytes().to_vec();
        for (i, b) in bytes.iter_mut().enumerate() {
            if step > 0 && (i + offset).is_multiple_of(step) {
                *b = aa[(i.wrapping_mul(7) + offset.wrapping_mul(11)) % aa.len()];
            }
        }
        String::from_utf8(bytes).expect("ascii")
    };
    let fam_a = CANONICAL_T4L;
    let fam_a_hom1 = mut_seq(fam_a, 5, 1);
    let fam_a_hom2 = mut_seq(fam_a, 4, 2);
    let fam_b = CANONICAL_EGFP;
    let fam_b_hom1 = mut_seq(fam_b, 5, 3);
    let fam_b_hom2 = mut_seq(fam_b, 4, 4);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA0\nA0_0 {fam_a}\nA0_1 {}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamA1\nA1_0 {fam_a_hom1}\nA1_1 {}\nA1_2 {}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamA2\nA2_0 {fam_a_hom2}\nA2_1 {}\nA2_2 {}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB0\nB0_0 {fam_b}\nB0_1 {}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB1\nB1_0 {fam_b_hom1}\nB1_1 {}\nB1_2 {}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB2\nB2_0 {fam_b_hom2}\nB2_1 {}\nB2_2 {}\n//\n",
        mut_seq(fam_a, 19, 1),
        mut_seq(&fam_a_hom1, 13, 2),
        mut_seq(&fam_a_hom1, 11, 3),
        mut_seq(&fam_a_hom2, 13, 4),
        mut_seq(&fam_a_hom2, 11, 5),
        mut_seq(fam_b, 19, 6),
        mut_seq(&fam_b_hom1, 13, 7),
        mut_seq(&fam_b_hom1, 11, 8),
        mut_seq(&fam_b_hom2, 13, 9),
        mut_seq(&fam_b_hom2, 11, 10),
    );
    open_sto_vault(&sto)
}

#[test]
fn lane7_audit_stage1_provenance_gating_on_pin_forced_pass2_and_tagged_cargo() {
    use crate::search_seed::Stage1Pass1ReuseProvenance;

    let svc = build_lane7_two_family_vault();
    let wt_fa = format!(">A0_WT\n{CANONICAL_T4L}\n");
    let parsed_wt = crate::fasta_input::parse_audit_chains_tolerant(&wt_fa);
    let prep_wt = AuditSvc(&svc)
        .prepare_chain_states_for_audit(&parsed_wt, ClusterPin::None, None, None)
        .expect("prep wt");
    let s_fast = AuditSvc(&svc)
        .search_audit_chain_clusters_prepared(
            &prep_wt,
            ClusterPin::None,
            None,
            HomologSearchPassMode::SinglePassFast,
            None,
        )
        .expect("fast");
    assert_eq!(
        s_fast.pass1_reuse_provenance,
        vec![Stage1Pass1ReuseProvenance::PureFullQueryPass1]
    );
    let s_pinned = AuditSvc(&svc)
        .search_audit_chain_clusters_prepared(
            &prep_wt,
            ClusterPin::UserExplicit(ClusterId::ZERO),
            None,
            HomologSearchPassMode::SinglePassFast,
            None,
        )
        .expect("pinned");
    assert_eq!(
        s_pinned.pass1_reuse_provenance,
        vec![Stage1Pass1ReuseProvenance::Ineligible]
    );
    let s_forced_p2 = AuditSvc(&svc)
        .search_audit_chain_clusters_prepared(
            &prep_wt,
            ClusterPin::None,
            None,
            HomologSearchPassMode::TwoPassForced,
            None,
        )
        .expect("forced p2");
    assert_eq!(
        s_forced_p2.pass1_reuse_provenance,
        vec![Stage1Pass1ReuseProvenance::Ineligible]
    );

    // N-terminal His6-TEV cassette shifts `cargo_offset_in_eval > 0` -> must be Ineligible.
    let tagged_fa = format!(">TAGGED\nMGSSHHHHHHSSGENLYFQG{CANONICAL_T4L}\n");
    let parsed_tag = crate::fasta_input::parse_audit_chains_tolerant(&tagged_fa);
    let prep_tag = AuditSvc(&svc)
        .prepare_chain_states_for_audit(&parsed_tag, ClusterPin::None, None, None)
        .expect("prep tag");
    let s_tag = AuditSvc(&svc)
        .search_audit_chain_clusters_prepared(
            &prep_tag,
            ClusterPin::None,
            None,
            HomologSearchPassMode::SinglePassFast,
            None,
        )
        .expect("tag search");
    assert_eq!(
        s_tag.pass1_reuse_provenance,
        vec![Stage1Pass1ReuseProvenance::Ineligible]
    );
}

#[test]
fn lane7_audit_end_to_end_reuse_parity_monomer_mutant_heterodimer_and_flags() {
    let svc = build_lane7_two_family_vault();
    let fam_a = CANONICAL_T4L;
    let fam_b = CANONICAL_EGFP;
    let mut_a = mutate_ascii(fam_a, &[(10, b'W'), (25, b'K')]);
    let cases = [
        (
            "monomer_wt_default",
            format!(">WT\n{fam_a}\n"),
            false,
            false,
        ),
        ("monomer_wt_epi", format!(">WT\n{fam_a}\n"), true, false),
        ("monomer_wt_rescue", format!(">WT\n{fam_a}\n"), false, true),
        (
            "monomer_mut_default",
            format!(">MUT\n{mut_a}\n"),
            false,
            false,
        ),
        ("monomer_mut_epi", format!(">MUT\n{mut_a}\n"), true, false),
        (
            "heterodimer_default",
            format!(">A\n{fam_a}\n>B\n{fam_b}\n"),
            false,
            false,
        ),
        (
            "heterodimer_epi",
            format!(">A\n{fam_a}\n>B\n{fam_b}\n"),
            true,
            false,
        ),
    ];
    for (label, fasta, include_epistasis, include_rescue) in cases {
        let mut q = ConstructAuditQuery::new(&fasta).with_vault_name("test");
        q.include_epistasis = include_epistasis;
        q.include_rescue = include_rescue;
        let parsed = crate::fasta_input::parse_audit_chains_tolerant(&fasta);
        let prepared = AuditSvc(&svc)
            .prepare_chain_states_for_audit(&parsed, ClusterPin::None, None, None)
            .expect("prep");
        let search = AuditSvc(&svc)
            .search_audit_chain_clusters_prepared(
                &prepared,
                ClusterPin::None,
                None,
                q.pass_mode,
                None,
            )
            .expect("search");
        let mut empty_hits =
            pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(
                prepared.len(),
            );
        for _ in 0..prepared.len() {
            empty_hits.push_chain_hits(Vec::new());
        }
        let run_core = |prov: &[crate::search_seed::Stage1Pass1ReuseProvenance]| {
            AuditSvc(&svc)
                .build_construct_audit_report_core(crate::AuditCoreRequest {
                    prepared: &prepared,
                    precomputed_partitions: None,
                    primary_clusters: &search.clusters,
                    exact_member_anchors: &search.exact_member_anchors,
                    pass1_reuse_provenance: prov,
                    resolved_parents: &[],
                    primary_bundles: &[],
                    per_chain_hits: &empty_hits,
                    paired_msa: None,
                    precomputed_paired: None,
                    query: &q,
                    cluster_pin: ClusterPin::None,
                    explicit_pin_mismatch: None,
                    seeded_unique_member_sid: None,
                    seeded_from_parent: false,
                    input_issues: &[],
                    batch_findings: &[],
                    dna_translations: &[],
                    avoid_enzymes: &[],
                    invalid_entry_indices: &[],
                })
                .expect("audit core")
        };
        let rep_reused = run_core(&search.pass1_reuse_provenance);
        let rep_fresh = run_core(&[]);
        assert_eq!(
            rep_reused.status, rep_fresh.status,
            "{label}: status mismatch"
        );
        assert_eq!(
            format!("{rep_reused:#?}"),
            format!("{rep_fresh:#?}"),
            "{label}: full ConstructAuditReportDto must be bit-identical between reused and fresh pooling"
        );
        assert_coherent(&rep_reused, label);
    }
}

fn run_issue_2_2_cytosolic_sp_and_policy_case(
    hints: &[&str],
    tm_helices: u8,
    croppable_tm: bool,
    canonical_leader: Option<pvault_core::biophysics::ExpressionLeaderKind>,
) -> (String, DisulfideCytosolicActionPolicy) {
    use crate::chain_eval::biology::{CompartmentHintFlags, ResolvedSignalPeptide};
    use crate::diagnostics::{AuditIssueCode, append_signal_peptide_diagnostics};
    use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
    use pvault_core::biophysics::{
        CleavageMatureProfileDto, ConstructCompartmentIntent, EffectiveExpressionHost,
        ExpressionHost, TopologySpanDto, TopologySpanKind,
    };

    let mut chain = test_stub_chain(1, "GPX4_LIKE", 197);
    chain.compartment_hints = hints.iter().map(|s| (*s).to_owned()).collect();
    chain.tm_helices = tm_helices;
    chain.has_signal_peptide = true;
    chain.cleavage_profile = Some(CleavageMatureProfileDto {
        canonical_leader,
        ..CleavageMatureProfileDto::default()
    });
    let crop_span = cspan(28, 165);
    if croppable_tm {
        let mut crop_dto = empty_crop_dto();
        crop_dto.crop_applied = true;
        crop_dto.recommended_span = Some(crop_span);
        crop_dto.topology_spans = vec![TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: cspan(170, 192),
            peak_score: 2.2,
            oligomer_state: None,
            heptad_stutters: None,
            provenance: None,
        }];
        chain.soluble_core_crop = Some(crop_dto);
    }
    let crop_decision = if croppable_tm {
        crate::chain_eval::CropDecision::Recommended {
            span: crop_span,
            reason: crate::chain_eval::CropReason::TransmembraneAnchor,
            preserve_native_sp_in_variant: false,
            emit_variant: true,
        }
    } else {
        crate::chain_eval::CropDecision::NotNeeded
    };
    let term_arch = TerminalArchitecture {
        slice_kind: crate::chain_eval::SliceKind::FullConstruct,
        policy: crate::dto::AuditPolicyContext {
            intent: ConstructCompartmentIntent::Cytosolic,
            host: ExpressionHost::Auto,
            effective_host: EffectiveExpressionHost::EColi,
            include_rescue: false,
            include_epistasis: false,
        },
        topology: ChainTopologyClass::Globular,
        detected_tags: &[],
        blocked_protease_sites: &[],
        signal_peptide: SignalPeptideOrderStatus::NativeLeading { span: cspan(1, 27) },
    };
    let comp_flags = CompartmentHintFlags::from_hint_strings(&chain.compartment_hints);
    let mut sink = crate::diagnostics::DiagnosticSink::default();
    append_signal_peptide_diagnostics(
        &chain,
        &term_arch,
        comp_flags,
        &crop_decision,
        crate::chain_eval::EvaluatedHostCompatibility::default(),
        None,
        &mut sink,
    );
    let flat = flatten_check_emissions(&sink.into_emissions(), std::slice::from_ref(&chain));
    let issue = find_code(&flat, AuditIssueCode::SignalPeptideInCytosolic)
        .expect("1D SignalP warning must still emit under INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2");
    let mut bio = test_bio_class(ChainTopologyClass::Globular);
    bio.signal_peptide = ResolvedSignalPeptide::from_cleavage_pos(Some(cpos(27)));
    bio.compartment_flags = comp_flags;
    (
        issue.remediation.clone().unwrap_or_default(),
        DisulfideCytosolicActionPolicy::classify(&chain, bio),
    )
}

#[test]
fn issue_2_2_gpx4_organelle_and_pure_cytoplasmic_sp_remediation_and_disulfide_policy() {
    use crate::chain_eval::outcomes::CytosolicSpCompartmentGuidance;
    use pvault_core::biophysics::ExpressionLeaderKind;

    // 1. GPX4-like cytosolic + mitochondrial hints with 1D SignalP false positive on mTP:
    let (gpx4_rem, gpx4_pol) =
        run_issue_2_2_cytosolic_sp_and_policy_case(&["cytoplasm", "mitochondrion"], 0, false, None);
    assert!(
        !gpx4_rem.contains("Secreted"),
        "GPX4 organelle precursor must NOT advise switching to Secreted: {gpx4_rem}"
    );
    assert!(
        gpx4_rem.contains("transit peptide") && gpx4_rem.contains("mTP/cTP"),
        "GPX4 remediation must advise verifying mitochondrial/organelle transit peptide: {gpx4_rem}"
    );
    assert_eq!(
        gpx4_pol,
        DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority
    );

    // 2. Mitochondrial-only precursor & 3. Pure cytoplasmic hints (no canonical leader):
    let (mito_rem, mito_pol) =
        run_issue_2_2_cytosolic_sp_and_policy_case(&["mitochondrion"], 0, false, None);
    assert!(!mito_rem.contains("Secreted") && mito_rem.contains("transit peptide"));
    assert_eq!(
        mito_pol,
        DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority
    );

    let (cyto_rem, cyto_pol) =
        run_issue_2_2_cytosolic_sp_and_policy_case(&["cytoplasm"], 0, false, None);
    assert!(!cyto_rem.contains("Secreted"));
    assert_eq!(
        cyto_pol,
        DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority
    );

    // 4. Croppable single-pass mitochondrial inner-membrane protein (tm_helices == 1 + TM-free crop):
    let (mito_tm_rem, _) = run_issue_2_2_cytosolic_sp_and_policy_case(
        &["mitochondrion", "mitochondrion inner membrane"],
        1,
        true,
        None,
    );
    assert!(
        !mito_tm_rem.contains("Secreted")
            && mito_tm_rem.contains("transit peptide")
            && mito_tm_rem.contains("28..=165"),
        "Croppable single-pass mitochondrial membrane protein must NOT advise Secreted: {mito_tm_rem}"
    );

    // 5. True secreted / unannotated controls & 6. Canonical recombinant leader (PelB) on cytosolic:
    for (hints, leader) in [
        (&["secreted"][..], None),
        (&[][..], None),
        (&["cytoplasm"][..], Some(ExpressionLeaderKind::PelB)),
    ] {
        let (rem, pol) = run_issue_2_2_cytosolic_sp_and_policy_case(hints, 0, false, leader);
        assert!(
            rem.contains("switch compartment intent to Secreted"),
            "{rem}"
        );
        assert_eq!(pol, DisulfideCytosolicActionPolicy::SwitchToSecreted);
    }

    assert_eq!(core::mem::size_of::<CytosolicSpCompartmentGuidance>(), 1);
}
