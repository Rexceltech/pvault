//! Phase 1 ("Drop Prescriptions, Keep Facts") invariant unit tests (`Plan §5.2`).
//!
//! Covers:
//! 1. `unmodeled_3d_spans` across all 7 required cases (no 3D, experimental PDB gaps ignoring
//!    `ExperimentalHalfBFactor`, AFDB `pLDDT` 49 vs 50 + sentinel 255 + `Unannotated`, mixed
//!    experimental + AFDB composite projection, `NaN`/`Inf` fail-closed, `AuditDetailLevel::Summary`
//!    clearing, and `seq_len == 0`).
//! 2. `nglyc_sequon_spans` factual inventory (`N-{P}-[ST]-{P}` post-SP/post-tag in expressed
//!    1-based coordinates, proline exclusions, zero prescriptive issues, wire omission when empty).
//! 3. `AuditCleavageProfileDto` zero N-degron fields on wire JSON.
//! 4. `INV-TRUST-UNVERIFIED-5` detail-level invariance across `Full`, `Standard`, and `Summary`
//!    for shallow/unaligned/pin-mismatched/low-cov `< 60%`/low-id `< 30%` partial hits vs.
//!    `QualifiedDeepClade`.
//! 5. Internal-only `domain_cover/fitness_guards.rs` invariants (`StabilityFunctionTradeoff` with
//!    `CargoToExpressedFrame`-rebased offending `span`, `FitnessViolationSeverityCap`, and
//!    `has_high_confidence_core_deletion`, with zero wire `violations[]`).

use super::fixtures::cspan;
use crate::AuditObservationCode;
use crate::chain_eval::{
    CladeEvalOutcome, FitnessAnchoringMode, FitnessEvalOutcome, FitnessVerdict,
    FitnessViolationSeverityCap, InternalConservationDefect, InternalDefectKind, ReferenceAnchor,
    ShallowCladeReason, TradeoffConservationSignal, apply_clade_violation_cap_to_fitness_outcome,
    has_high_confidence_core_deletion, scan_mature_nglyc_sequon_spans,
};
use crate::diagnostics::DiagnosticSink;
use crate::dto::{
    AuditDetailLevel, ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditReportDto,
    DomainCoverageTier, EvidenceCoverageDto, HomologyCoverageTier, Structure3dCoverageTier,
};
use crate::project_report_for_detail;
use crate::projection::AtomConstructProjection;
use crate::search_seed::ExplicitClusterPinMismatch;
use crate::structural_model::{
    ChainStructuralModel, DomainResidueMap, DomainTopologySpan, ProjectedDomain3d,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, evaluate_cleavage_and_mature_profile,
};
use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, ConstructPos1, ConstructSpan1, P3dChainId, PolypeptideSlice,
    Residue, SequenceTermini, StructureSource, UNANNOTATED_PLDDT_SENTINEL,
};
use pvault_query::reader::ViolationSeverityTier;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::p3d::{EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D};
use std::sync::Arc;

fn make_synthetic_p3d_template(
    residues: &[Residue],
    source: StructureSource,
    quality_q: Vec<u8>,
    corrupt_ca_indices: &[usize],
) -> Arc<PrecomputedCluster3d> {
    let angles = vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); residues.len()];
    let mut atoms0: Vec<BackboneResidueAtoms> = synthesize_ideal_backbone(residues, &angles);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(residues, &atoms0, None).expect("build torsion frame");
    frame0.quality_q = quality_q;
    for &idx in corrupt_ca_indices {
        if let Some(a) = atoms0.get_mut(idx) {
            a.ca = if idx % 2 == 0 {
                [f32::NAN, 0.0, 0.0]
            } else {
                [f32::INFINITY, 0.0, 0.0]
            };
        }
    }
    let states_3di = extract_3di_sequence(&atoms0);
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(0).expect("cid"),
        },
        structure_source: Some(source),
        license: None,
        chain_residues: residues.to_vec(),
        ensemble: StoredEnsemble3D {
            state0: frame0,
            variant_deltas: Vec::new(),
        },
        states_3di: Some(states_3di),
        span: CanonicalSpan0::from_raw(0, len_u16),
        full_chain_len: Some(len_u16),
        termini: SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: source.is_experimental().then_some(20.0),
        resolution_angstroms: source.is_experimental().then_some(2.0),
        primary_accession: Some("SYNTH_A".to_owned()),
        secondary_accession: None,
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
        ligand_contacts: Vec::new(),
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
    };
    let mut pre = PrecomputedCluster3d::new(residues.to_vec(), resolved_3d, atoms0);
    for &idx in corrupt_ca_indices {
        if let Some(a) = pre.atoms0.get_mut(idx) {
            a.ca = if idx % 2 == 0 {
                [f32::NAN, 0.0, 0.0]
            } else {
                [f32::INFINITY, 0.0, 0.0]
            };
        }
    }
    Arc::new(pre)
}

fn make_projected_domain(
    construct_start0: usize,
    domain_len: usize,
    template: Arc<PrecomputedCluster3d>,
    local_to_atom: Vec<Option<usize>>,
) -> ProjectedDomain3d {
    let span1 = ConstructSpan1::from_raw_1based(
        u16::try_from(construct_start0 + 1).expect("s1"),
        u16::try_from(construct_start0 + domain_len).expect("e1"),
    )
    .expect("span1");
    let residue_map = DomainResidueMap::contiguous(construct_start0, construct_start0 + domain_len);
    let mut atom_to_construct = vec![None; template.atoms0.len()];
    for (q0, opt_a) in local_to_atom.iter().enumerate() {
        if let Some(a0) = *opt_a
            && a0 < atom_to_construct.len()
        {
            atom_to_construct[a0] = Some(q0);
        }
    }
    let projection = AtomConstructProjection {
        construct_to_atom: local_to_atom
            .into_iter()
            .map(|o| {
                o.and_then(|v| {
                    u16::try_from(v)
                        .ok()
                        .and_then(pvault_core::types::ModelAtomIdx0::new)
                })
            })
            .collect(),
        atom_to_construct: atom_to_construct
            .into_iter()
            .map(|o| {
                o.and_then(|v| {
                    u16::try_from(v)
                        .ok()
                        .and_then(pvault_core::types::ConstructPos0::new)
                })
            })
            .collect(),
        is_identity: false,
        template_gap_runs: Vec::new(),
    };
    let modality = crate::structural_model::Domain3dModality::classify_with_fold(
        template.resolved_3d.structure_source,
        template.resolved_3d.resolution_angstroms,
        false,
        pvault_3d::hse::GlobularFoldAuthority::GlobularCompact,
    );
    ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(span1),
        residue_map,
        template,
        projection,
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
        modality,
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
        exp_pdb_cofactor_census:
            crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
    }
}

#[test]
fn test_unmodeled_3d_spans_empty_exp_and_afdb() {
    // (a) No 3D template -> empty
    let empty_model = ChainStructuralModel::default();
    assert!(
        empty_model
            .compute_unmodeled_3d_spans(50, None, None)
            .is_empty()
    );

    // (g) seq_len == 0 degeneracy -> empty
    let seq20 = vec![Residue::A; 20];
    let exp_tpl = make_synthetic_p3d_template(
        &seq20,
        StructureSource::WwPdb,
        // Low ExperimentalHalfBFactor bytes (< 50) MUST be ignored for experimental templates.
        vec![20u8; 20],
        &[],
    );
    let full_map: Vec<Option<usize>> = (0..20).map(Some).collect();
    let mut model = ChainStructuralModel {
        surface_audit: Some(ChainSurfaceAuditDto::default()),
        domains: vec![make_projected_domain(0, 20, Arc::clone(&exp_tpl), full_map)],
        ..ChainStructuralModel::default()
    };
    assert!(model.compute_unmodeled_3d_spans(0, None, None).is_empty());

    // (b) Experimental PDB with N-terminal (1..=3), internal loop (9..=11), and C-terminal (18..=20)
    //     gaps, ignoring ExperimentalHalfBFactor values (< 50) on modeled positions.
    let exp_map: Vec<Option<usize>> = (0..20)
        .map(|i| {
            if (3..8).contains(&i) || (11..17).contains(&i) {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    model.domains = vec![make_projected_domain(0, 20, exp_tpl, exp_map)];
    assert_eq!(
        model.compute_unmodeled_3d_spans(20, None, None),
        vec![cspan(1, 3), cspan(9, 11), cspan(18, 20)]
    );
    // (b2) Cut 1 target_core_span scoping: cleaved SP (1..=3) & C-tag (18..=20) strictly excluded!
    assert_eq!(
        model.compute_unmodeled_3d_spans(20, Some(cspan(4, 17)), None),
        vec![cspan(9, 11)]
    );
    // Out-of-bounds target_core_span clamps safely without panicking.
    assert!(
        model
            .compute_unmodeled_3d_spans(20, Some(cspan(25, 30)), None)
            .is_empty()
    );

    // (c) AFDB-only model: exact pLDDT 49 (unmodeled) vs 50 (modeled), sentinel 255 (modeled),
    //     interior 1..=2 aa dips closed (`INV-W9C-PLDDT-SMOOTH-1`), terminal dips & >=3 aa interior
    //     dips preserved as unmodeled, and PerResidue3dQuality::Unannotated -> modeled.
    let mut afdb_q = vec![85u8; 20];
    afdb_q[0] = 49; // pos 1 unmodeled (terminal -> stays unmodeled)
    afdb_q[1] = 49; // pos 2 unmodeled (terminal -> stays unmodeled)
    afdb_q[2] = 50; // pos 3 modeled (exact boundary!)
    afdb_q[3] = UNANNOTATED_PLDDT_SENTINEL; // pos 4 modeled (sentinel 255)
    afdb_q[6] = 42; // pos 7-8: isolated 2-aa interior dip -> closed to modeled!
    afdb_q[7] = 48;
    afdb_q[10] = 0; // pos 11..=13: 3-aa interior dip -> stays unmodeled!
    afdb_q[11] = 49;
    afdb_q[12] = 49;
    afdb_q[13] = 50; // pos 14 modeled
    let afdb_tpl = make_synthetic_p3d_template(&seq20, StructureSource::AfdbSwissProt, afdb_q, &[]);
    model.domains = vec![make_projected_domain(
        0,
        20,
        afdb_tpl,
        (0..20).map(Some).collect(),
    )];
    assert_eq!(
        model.compute_unmodeled_3d_spans(20, None, None),
        vec![cspan(1, 2), cspan(11, 13)]
    );

    // PerResidue3dQuality::Unannotated (empty quality_q) -> all mapped positions modeled!
    let afdb_unannotated =
        make_synthetic_p3d_template(&seq20, StructureSource::AfdbSwissProt, Vec::new(), &[]);
    model.domains = vec![make_projected_domain(
        0,
        20,
        afdb_unannotated,
        (0..20).map(Some).collect(),
    )];
    assert!(model.compute_unmodeled_3d_spans(20, None, None).is_empty());
}

#[test]
fn test_unmodeled_3d_spans_composite_nan_and_summary() {
    let mut model = ChainStructuralModel {
        surface_audit: Some(ChainSurfaceAuditDto::default()),
        ..ChainStructuralModel::default()
    };

    // (d) Mixed experimental (1..=10) + AFDB (13..=22, with >=3 aa pLDDT < 50 loop at local 3..=5 -> 16..=18)
    //     composite domain projection -> linker gap 11..=12 AND AFDB low-pLDDT loop 16..=18 unmodeled!
    let seq10 = vec![Residue::A; 10];
    let exp_dom_tpl =
        make_synthetic_p3d_template(&seq10, StructureSource::WwPdb, vec![10u8; 10], &[]);
    let mut afdb_dom_q = vec![90u8; 10];
    afdb_dom_q[3] = 42;
    afdb_dom_q[4] = 48;
    afdb_dom_q[5] = 45;
    let afdb_dom_tpl =
        make_synthetic_p3d_template(&seq10, StructureSource::AfdbSwissProt, afdb_dom_q, &[]);
    model.domains = vec![
        make_projected_domain(0, 10, exp_dom_tpl, (0..10).map(Some).collect()),
        make_projected_domain(12, 10, afdb_dom_tpl, (0..10).map(Some).collect()),
    ];
    assert_eq!(
        model.compute_unmodeled_3d_spans(22, None, None),
        vec![cspan(11, 12), cspan(16, 18)]
    );

    // (e) Corrupted NaN (idx 2 -> pos 3) / Inf (idx 5 -> pos 6) ca atoms fail-closed as unmodeled
    //     on both experimental AND predicted domains.
    for src in [StructureSource::WwPdb, StructureSource::AfdbSwissProt] {
        let q = if src.is_experimental() {
            Vec::new()
        } else {
            vec![95u8; 10]
        };
        let corrupt_tpl = make_synthetic_p3d_template(&seq10, src, q, &[2, 5]);
        model.domains = vec![make_projected_domain(
            0,
            10,
            corrupt_tpl,
            (0..10).map(Some).collect(),
        )];
        assert_eq!(
            model.compute_unmodeled_3d_spans(10, None, None),
            vec![cspan(3, 3), cspan(6, 6)],
            "corrupted NaN/Inf ca must fail closed as unmodeled for {src:?}"
        );
    }

    // (f) AuditDetailLevel::Summary projection clears unmodeled_3d_spans, nglyc_sequon_spans,
    //     and surface_audit together.
    let mut chain = ChainViabilityDto::new_stub(
        1,
        None,
        "summary_test".to_owned(),
        22,
        EvidenceCoverageDto::default(),
    );
    chain.surface_audit = Some(ChainSurfaceAuditDto::default());
    chain.unmodeled_3d_spans = vec![cspan(11, 12)];
    chain.nglyc_sequon_spans = vec![cspan(4, 6)];
    let mut rep = ConstructAuditReportDto {
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    };
    project_report_for_detail(&mut rep, AuditDetailLevel::Summary, false);
    assert!(rep.chains[0].surface_audit.is_none());
    assert!(rep.chains[0].unmodeled_3d_spans.is_empty());
    assert!(rep.chains[0].nglyc_sequon_spans.is_empty());
}

#[test]
fn test_nglyc_sequon_spans_factual_inventory_and_wire_omission() {
    let parse = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    // 1..=18: SP containing a decoy N-A-S-A sequon (pos 5..=7) -> MUST be excluded post-SP!
    // 19..=22: N-A-S-A (valid -> 19..=21)
    // 23..=26: N-P-S-A (P at X -> excluded)
    // 27..=30: N-P-T-A (P at X -> excluded)
    // 31..=34: N-A-S-P (P at +3 -> excluded)
    // 35..=38: N-A-T-P (P at +3 -> excluded)
    // 39..=42: N-G-T-A (valid -> 39..=41)
    let seq = "AAAAANASAAAAAAAAAA\
               NASANPSANPTANASPNATPNGTA\
               AAAA";
    let res = parse(seq);
    assert_eq!(res.len(), 46);
    let sp_pos = ConstructPos1::new(18);
    let spans = scan_mature_nglyc_sequon_spans(&res, sp_pos, None);
    assert_eq!(spans, vec![cspan(19, 21), cspan(39, 41)]);

    // Post-cleavable-tag mature_span takes precedence cleanly & emits expressed 1-based coordinates.
    let mature_only_second = cspan(30, 46);
    assert_eq!(
        scan_mature_nglyc_sequon_spans(&res, sp_pos, Some(mature_only_second)),
        vec![cspan(39, 41)]
    );

    // No sequons -> empty Vec and omitted from wire JSON.
    let clean = parse("MAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA");
    assert!(scan_mature_nglyc_sequon_spans(&clean, None, None).is_empty());
    let chain_empty = ChainViabilityDto::new_stub(
        1,
        None,
        "clean".to_owned(),
        clean.len(),
        EvidenceCoverageDto::default(),
    );
    let wire = serde_json::to_value(&chain_empty).expect("serialize chain");
    assert!(
        wire.get("nglyc_sequon_spans").is_none(),
        "empty nglyc_sequon_spans must be omitted on wire"
    );
    assert!(
        wire.get("unmodeled_3d_spans").is_none(),
        "empty unmodeled_3d_spans must be omitted on wire"
    );
}

#[test]
fn test_audit_cleavage_profile_omits_n_degron_fields_on_wire() {
    // Construct with His6-TEV followed by destabilizing Arg neo-N-terminus (`ENLYFQ|R...`)
    let seq: Vec<Residue> = "MHHHHHHSSGENLYFQRAAAAACDEFGHIKLMNPQRSTVWY"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let core_profile: CleavageMatureProfileDto = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Cytosolic,
    );
    let wire = serde_json::to_value(&core_profile).expect("serialize CleavageMatureProfileDto");
    assert!(
        wire.get("mature_n_degron").is_none(),
        "CleavageMatureProfileDto must structurally omit mature_n_degron"
    );
    assert!(
        wire.get("n_degron_summary").is_none(),
        "CleavageMatureProfileDto must structurally omit n_degron_summary"
    );
    assert_eq!(wire["n_protease_site"].as_str(), Some("TEV (ENLYFQ↓X)"));
}

#[test]
fn test_inv_w5b_coverage_detail_invariance_and_aligned_clade_gating() {
    // Non-aligned clade outcomes MUST gate is_aligned_clade() == false (`INV-W5B-ALIGNED-CLADE-COVERAGE-8`).
    let non_aligned_outcomes = [
        CladeEvalOutcome::NoCluster,
        CladeEvalOutcome::EmptyWhereFilter,
        CladeEvalOutcome::UnalignedMismatch,
        CladeEvalOutcome::UnrelatedExplicitPin(ExplicitClusterPinMismatch {
            cluster_id: ClusterId::new(7).expect("cid"),
            family_name: Some("PF00001".to_owned()),
            aligned_cols: 0,
            aligned_pct_id: 0,
        }),
    ];
    for (idx, outcome) in non_aligned_outcomes.iter().enumerate() {
        assert!(
            !outcome.is_aligned_clade(),
            "non-aligned case {idx} must report is_aligned_clade() == false"
        );
    }

    let aligned_outcomes = [
        CladeEvalOutcome::ShallowClade {
            cluster_homologs: 3,
            neff: 1.2,
            aligned_pct_id: 85.0,
            reason: ShallowCladeReason::SingletonOrLowNeff,
        },
        CladeEvalOutcome::Audited {
            cluster_homologs: 50,
            neff: 30.0,
            aligned_pct_id: 90.0,
            aligned_span: Some(cspan(1, 59)),
            unaudited_segments: Vec::new(),
            tradeoff_signal: TradeoffConservationSignal::None,
        },
    ];
    for outcome in &aligned_outcomes {
        assert!(outcome.is_aligned_clade());
    }

    // `evidence_coverage` is invariant across Full, Standard, and Summary (`INV-W5B-COVERAGE-SUMMARY-INVARIANT-2`).
    let cov = EvidenceCoverageDto {
        homology: HomologyCoverageTier::Deep,
        domains: DomainCoverageTier::Mapped,
        structure_3d: Structure3dCoverageTier::Partial,
    };
    for detail in [
        AuditDetailLevel::Full,
        AuditDetailLevel::Standard,
        AuditDetailLevel::Summary,
    ] {
        let mut ch = ChainViabilityDto::new_stub(1, None, "brca2_like".to_owned(), 100, cov);
        ch.matched_accession = Some("P51587".to_owned());
        let mut rep = ConstructAuditReportDto {
            evidence_coverage: cov,
            chains: vec![ch],
            ..ConstructAuditReportDto::default()
        };
        project_report_for_detail(&mut rep, detail, false);
        assert_eq!(rep.evidence_coverage, cov, "detail={detail:?}");
        assert_eq!(rep.chains[0].evidence_coverage, cov, "detail={detail:?}");
    }
}

#[test]
fn test_internal_fitness_guards_tradeoff_cap_and_rebase() {
    // 1. Cargo-frame ultraconserved active-site defect (e.g. Mpro C145A at cargo pos 145)
    let defect = InternalConservationDefect {
        centroid_col_1based: 145,
        shannon_entropy_bits: 0.05,
        in_cofactor_contact: true,
        defect_kind: InternalDefectKind::Substituted,
        query_pos_1based: ConstructPos1::new(145),
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_cluster_id: None,
    };

    // Severity cap prevents Beneficial labeling on catalytic knockouts
    let cap = FitnessViolationSeverityCap::from_defects(&[defect]);
    assert_eq!(cap, FitnessViolationSeverityCap::UltraconservedError);
    let mut fitness = FitnessEvalOutcome::Scored {
        summary: Box::new(ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: 0.4,
            delta_e_epistatic: 0.0,
            delta_e_epi_struct3d: None,
            delta_e_epi_evo: None,
            delta_e_total: 0.4,
            effect_class: Some(MutationalEffectClass::FavoredConsensus3d),
            reference_accession: Some("6LU7_A".to_owned()),
            reference_pct_id: 99.7,
            struct3d_delta_e: Some(1.2),
            evo_delta_e: Some(0.4),
            fitness_source: Some(pvault_core::epistasis::FitnessSource::PvvepDual3dEvo),
            fitness_scope: None,
            unscored_out_of_domain_positions: Vec::new(),
        }),
        verdict: FitnessVerdict::NeutralOrBeneficial,
        reference: ReferenceAnchor::ExplicitParent {
            label: "6LU7_A".to_owned(),
        },
        aligned_cols_in_mature: 300,
        unblended_msa_indep: Some(0.4),
        unblended_msa_total: Some(0.4),
        stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
        evo_fallback_skip: None,
    };
    apply_clade_violation_cap_to_fitness_outcome(&mut fitness, &[defect]);
    if let FitnessEvalOutcome::Scored {
        ref summary,
        verdict,
        ..
    } = fitness
    {
        assert_ne!(
            summary.effect_class,
            Some(MutationalEffectClass::FavoredConsensus3d)
        );
        assert_eq!(verdict, FitnessVerdict::DeleteriousWarning);
    } else {
        panic!("expected Scored fitness outcome");
    }

    // TradeoffConservationSignal rebases offending site cleanly by +17 (e.g. His6-TEV offset)
    let raw_sig = TradeoffConservationSignal::from_sorted_defects(&[defect]);
    assert!(raw_sig.has_escalated_defect());
    assert_eq!(raw_sig.top_site_1based(), ConstructPos1::new(145));
    let rebased_sig = raw_sig.shift_by(17, 323);
    assert_eq!(rebased_sig.top_site_1based(), ConstructPos1::new(162));

    // Stage 4 emits STABILITY_FUNCTION_TRADEOFF with exact rebased span 162..=162 and zero
    // clade-violation codes or wire `violations[]`.
    let mut sink = DiagnosticSink::new();
    let clade = CladeEvalOutcome::Audited {
        cluster_homologs: 120,
        neff: 64.0,
        aligned_pct_id: 99.5,
        aligned_span: Some(cspan(18, 323)),
        unaudited_segments: Vec::new(),
        tradeoff_signal: rebased_sig,
    };
    let ch_stub = ChainViabilityDto::new_stub(
        1,
        None,
        "mpro".to_owned(),
        323,
        EvidenceCoverageDto::default(),
    );
    crate::diagnostics::surface_and_evolution::append_stability_function_tradeoff_diagnostic(
        &ch_stub, &fitness, &clade, None, &mut sink,
    );
    let emissions = sink.into_emissions();
    let tradeoff = emissions
        .iter()
        .filter_map(|e| e.as_observation())
        .find(|o| o.code == AuditObservationCode::StabilityFunctionTradeoff)
        .expect("STABILITY_FUNCTION_TRADEOFF must emit");
    assert_eq!(
        tradeoff.spans,
        vec![cspan(162, 162)],
        "offending span must reflect CargoToExpressedFrame rebase (+17)"
    );
}

#[test]
fn test_internal_fitness_guards_core_deletion_and_zero_wire_violations() {
    // 2. Buried-core deletion triggers has_high_confidence_core_deletion
    let core_del = InternalConservationDefect {
        centroid_col_1based: 80,
        shannon_entropy_bits: 0.1,
        in_cofactor_contact: false,
        defect_kind: InternalDefectKind::Deleted,
        query_pos_1based: None,
        severity_tier: ViolationSeverityTier::UltraconservedError,
        domain_cluster_id: None,
    };
    assert!(has_high_confidence_core_deletion(
        &[core_del],
        FitnessAnchoringMode::ExplicitParent
    ));
    assert!(!has_high_confidence_core_deletion(
        &[core_del],
        FitnessAnchoringMode::Unanchored
    ));

    // 3. ChainViabilityDto wire JSON has zero `violations`, `status`, or `net_charge_ph74` key
    let ch = ChainViabilityDto::new_stub(
        1,
        None,
        "mpro".to_owned(),
        323,
        EvidenceCoverageDto::default(),
    );
    let wire = serde_json::to_value(&ch).expect("serialize chain");
    assert!(wire.get("violations").is_none());
    assert!(wire.get("status").is_none());
    assert!(wire.get("net_charge_ph74").is_none());
}

#[test]
fn wave4b_req5_template_coverage_bijection_and_empty_bounds() {
    let mk_dom = |s0: usize, e0: usize| {
        let len = e0 - s0;
        let res = vec![Residue::A; len];
        let p3d = make_synthetic_p3d_template(&res, StructureSource::WwPdb, vec![20; len], &[]);
        make_projected_domain(s0, len, p3d, (0..len).map(Some).collect())
    };

    // N=1 tagged construct: 16-aa N-tag + 80-aa cargo (target_core_span = 17..=96), modeled 17..=96.
    let mut m1 = ChainStructuralModel {
        domains: vec![mk_dom(16, 96)],
        surface_audit: Some(ChainSurfaceAuditDto {
            template_coverage_pct: Some(83),
            ..ChainSurfaceAuditDto::default()
        }),
        ..ChainStructuralModel::default()
    };
    let core = Some(cspan(17, 96));
    m1.reconcile_surface_template_coverage_for_spans(96, core, None);
    assert_eq!(
        m1.surface_audit.as_ref().expect("sa").template_coverage_pct,
        Some(100)
    );
    assert!(m1.compute_unmodeled_3d_spans(96, core, None).is_empty());
    let sa_wire = serde_json::to_value(m1.surface_audit.as_ref().expect("sa")).expect("json");
    assert!(sa_wire.get("cargo_template_coverage_pct").is_none());

    // N=2 composite 3D with a 2-aa linker gap inside core: template_coverage_pct < 100 and non-empty unmodeled.
    let mut m2 = ChainStructuralModel {
        domains: vec![mk_dom(0, 48), mk_dom(50, 100)],
        surface_audit: Some(ChainSurfaceAuditDto {
            template_coverage_pct: Some(100),
            ..ChainSurfaceAuditDto::default()
        }),
        ..ChainStructuralModel::default()
    };
    m2.reconcile_surface_template_coverage_for_spans(100, Some(cspan(1, 100)), None);
    assert_eq!(
        m2.surface_audit.as_ref().expect("sa").template_coverage_pct,
        Some(98)
    );
    assert_eq!(
        m2.compute_unmodeled_3d_spans(100, Some(cspan(1, 100)), None),
        vec![cspan(49, 50)]
    );

    // Empty / out-of-bounds span sets template_coverage_pct = None unconditionally.
    m2.reconcile_surface_template_coverage_for_spans(0, None, None);
    assert_eq!(
        m2.surface_audit.as_ref().expect("sa").template_coverage_pct,
        None
    );
}

#[test]
fn wave4b_req5_gotoh_hole_rescue_preserves_sp_strip_monotonicity_and_blocks_45aa_inserts() {
    use crate::chain_eval::resolve_mature_scored_span_and_count_with_centroid;
    use pvault_core::types::CentroidCol0;

    let parse = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let sp = "MKALIVLGLVLLSVTVQG"; // 18 aa
    let mature_core = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"; // 129 aa
    let full = parse(&format!("{sp}{mature_core}"));
    let centroid = full.clone();
    // Simulate Swiss-cheese aligned_query_cols on a divergent UniRef30 cluster:
    // SP has 15/18 anchors, mature has 66/129 anchors with <45-aa interior None gaps.
    let mut cols: Vec<Option<CentroidCol0>> = vec![None; full.len()];
    for (i, slot) in cols.iter_mut().enumerate().take(15) {
        *slot = CentroidCol0::try_from_usize(i);
    }
    for (i, slot) in cols.iter_mut().enumerate().skip(18) {
        if (i - 18) % 2 == 0 {
            *slot = CentroidCol0::try_from_usize(i);
        }
    }
    let full_map = DomainResidueMap::contiguous(0, full.len());
    let (full_cnt, _) = resolve_mature_scored_span_and_count_with_centroid(
        Some(&cols),
        &full_map,
        &full,
        &centroid,
        (0, full.len()),
        full.len(),
    );
    let (mat_cnt, _) = resolve_mature_scored_span_and_count_with_centroid(
        Some(&cols),
        &full_map,
        &full,
        &centroid,
        (18, full.len()),
        full.len() - 18,
    );
    let full_cov = (full_cnt as f32) * 100.0 / (full.len() as f32);
    let mat_cov = (mat_cnt as f32) * 100.0 / ((full.len() - 18) as f32);
    assert!(
        mat_cov >= 95.0 && mat_cov >= full_cov - 1.0,
        "SP-strip coverage must rescue interior <45aa Swiss-cheese holes (full={full_cov:.1}%, mat={mat_cov:.1}%)"
    );

    // >= 45 aa unaligned internal insert must NOT be bridged by Gotoh rescue.
    let insert_50 = vec![Residue::G; 50];
    let mut chimeric = Vec::new();
    chimeric.extend_from_slice(&full[18..78]); // 60 aa
    chimeric.extend_from_slice(&insert_50); // 50 aa unrelated insert (None)
    chimeric.extend_from_slice(&full[78..]); // 69 aa
    let mut chim_cols: Vec<Option<CentroidCol0>> = vec![None; chimeric.len()];
    for i in (0..60).step_by(2) {
        chim_cols[i] = CentroidCol0::try_from_usize(18 + i);
    }
    for i in (110..chimeric.len()).step_by(2) {
        chim_cols[i] = CentroidCol0::try_from_usize(18 + i - 50);
    }
    let chim_map = DomainResidueMap::contiguous(0, chimeric.len());
    let (chim_cnt, _) = resolve_mature_scored_span_and_count_with_centroid(
        Some(&chim_cols),
        &chim_map,
        &chimeric,
        &centroid,
        (0, chimeric.len()),
        chimeric.len(),
    );
    assert!(
        chim_cnt <= 129,
        "50-aa unaligned internal insert must remain unbridged (got {chim_cnt} > 129)"
    );
}

#[test]
fn wave2_rca10b_bzxo_monomers_fail_closed_and_ju_preserve_exact_pi() {
    use super::fixtures::open_sto_vault;
    use crate::{AuditCheckStatus, AuditSkippedCode, ConstructAuditQuery, VaultAuditExt};

    let sto =
        "# STOCKHOLM 1.0\n#=GF ID Dummy\n#=GF AC PF99201.1\nA1/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n";
    let vh = open_sto_vault(sto);

    // Build a pI~7.40 sequence (60 aa, balanced acidic/basic so canonical sequence triggers ISOELECTRIC_CRASH_PH74)
    let pi74_canonical = "MAAAAAGGGGGDDDDDKKKKKHHHHHAAAAAGGGGGDDDDDKKKKKAAAAAGGGGGAAAA";
    let base_rep = vh
        .service
        .audit_construct(&ConstructAuditQuery::new(pi74_canonical))
        .expect("canonical pi~7.4 audit");
    let base_buf = base_rep.chains[0]
        .buffer_audit
        .as_ref()
        .expect("canonical buffer_audit must be Some");
    assert!(
        (base_buf.active_pi - 7.4).abs() <= 0.5,
        "test fixture expected pI near 7.4, got {}",
        base_buf.active_pi
    );
    assert!(
        base_rep
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74),
        "canonical pI~7.4 fixture must trigger ISOELECTRIC_CRASH_PH74"
    );

    // 1. Every ionizable-ambiguous symbol (`B`, `Z`, `X`, `O`) MUST fail closed:
    //    `buffer_audit == None`, `cleavage_profile.{expressed,mature}_{pi,charge_ph74} == None`,
    //    zero `ISOELECTRIC_CRASH_PH74`, `BUFFER_CHECK_SKIPPED` emitted citing symbol,
    //    and `audit_checks.buffer_and_pi == NotEvaluated`.
    for amb in ['B', 'Z', 'X', 'O'] {
        let mut s = pi74_canonical.to_owned();
        s.replace_range(10..11, &amb.to_string());
        let rep = vh
            .service
            .audit_construct(&ConstructAuditQuery::new(&s))
            .expect("ambiguous audit");
        let ch = &rep.chains[0];
        assert!(
            ch.buffer_audit.is_none(),
            "symbol {amb} must abstain buffer_audit"
        );
        let cp = ch.cleavage_profile.as_ref().expect("cleavage_profile");
        assert!(
            cp.expressed_pi.is_none()
                && cp.expressed_charge_ph74.is_none()
                && cp.mature_pi.is_none()
                && cp.mature_charge_ph74.is_none(),
            "symbol {amb} must abstain cleavage_profile pI & charge"
        );
        assert!(
            !rep.observations
                .iter()
                .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74),
            "symbol {amb} must never emit ISOELECTRIC_CRASH_PH74"
        );
        let skip = rep
            .skipped
            .iter()
            .find(|sk| sk.code == AuditSkippedCode::BufferCheckSkipped)
            .unwrap_or_else(|| panic!("symbol {amb} must emit BUFFER_CHECK_SKIPPED"));
        assert!(
            skip.reason.contains(amb),
            "BUFFER_CHECK_SKIPPED reason '{}' must cite symbol {amb}",
            skip.reason
        );
        assert_eq!(
            rep.audit_checks.buffer_and_pi,
            AuditCheckStatus::NotEvaluated,
            "symbol {amb} monomer must set audit_checks.buffer_and_pi = NotEvaluated"
        );
    }

    // 2. Neutral `J` (Leu/Ile) and explicit-pKa `U` (Sec, pKa=5.20) MUST still compute exact buffer_audit.
    assert_ju_canonical_exact_pi(&vh, pi74_canonical);
}

fn assert_ju_canonical_exact_pi(vh: &super::fixtures::TestVaultHandle, pi74_canonical: &str) {
    use crate::{AuditSkippedCode, ConstructAuditQuery, VaultAuditExt};

    let mut seq_l = pi74_canonical.to_owned();
    seq_l.replace_range(10..11, "L");
    let mut seq_j = pi74_canonical.to_owned();
    seq_j.replace_range(10..11, "J");
    let rep_l = vh
        .service
        .audit_construct(&ConstructAuditQuery::new(&seq_l))
        .expect("L audit");
    let rep_j = vh
        .service
        .audit_construct(&ConstructAuditQuery::new(&seq_j))
        .expect("J audit");
    let buf_l = rep_l.chains[0].buffer_audit.as_ref().expect("L buf");
    let buf_j = rep_j.chains[0].buffer_audit.as_ref().expect("J buf");
    assert_eq!(buf_j.active_pi.to_bits(), buf_l.active_pi.to_bits());
    assert_eq!(
        buf_j.net_charge_ph74.to_bits(),
        buf_l.net_charge_ph74.to_bits()
    );
    assert!(
        !rep_j
            .skipped
            .iter()
            .any(|sk| sk.code == AuditSkippedCode::BufferCheckSkipped)
    );

    let mut seq_u = pi74_canonical.to_owned();
    seq_u.replace_range(10..11, "U");
    let rep_u = vh
        .service
        .audit_construct(&ConstructAuditQuery::new(&seq_u))
        .expect("U audit");
    assert!(rep_u.chains[0].buffer_audit.is_some());
    assert!(
        !rep_u
            .skipped
            .iter()
            .any(|sk| sk.code == AuditSkippedCode::BufferCheckSkipped)
    );
}

fn make_rca10b_test_chain_pair(
    cid: u32,
    seq_str: &str,
) -> (ChainViabilityDto, crate::ChainEvaluatedSummary) {
    use super::fixtures::{make_minimal_chain_dto, parse_res, summary_from_test_chain};
    use pvault_core::biophysics::{
        CovalentChainChargeInput, IonizableAmbiguousMask, evaluate_isoelectric_buffer_audit,
        has_ionizable_ambiguous_residue,
    };

    let res = parse_res(seq_str);
    let mask = IonizableAmbiguousMask::from_residues(&res);
    let buf = evaluate_isoelectric_buffer_audit(&res);
    assert_eq!(buf.is_none(), has_ionizable_ambiguous_residue(&res));
    let mut dto = make_minimal_chain_dto(&res);
    dto.chain_id = cid;
    dto.header = format!("ch{cid}");
    dto.buffer_audit = buf;
    let mut sum = summary_from_test_chain(&dto);
    sum.buffer_audit = buf;
    sum.buffer_ionizable_ambiguous = mask;
    sum.covalent_charge_input = CovalentChainChargeInput::from_mature_residues(&res);
    (dto, sum)
}

fn make_rca10b_test_partition(
    seqs: &[&str],
) -> crate::sibling_assembly::SequenceEquivalencePartition {
    use super::fixtures::parse_res;
    use pvault_query::colabfold::ParsedFastaChain;

    let parsed: Vec<ParsedFastaChain> = seqs
        .iter()
        .enumerate()
        .map(|(i, s)| ParsedFastaChain {
            chain_id: u16::try_from(i + 1).expect("cid"),
            header: format!("ch{}", i + 1),
            raw_header: format!("ch{}", i + 1),
            residues: parse_res(s),
            termini: SequenceTermini::default(),
        })
        .collect();
    crate::sibling_assembly::SequenceEquivalencePartition::from_parsed_chains(&parsed)
}

const RCA10B_PI72_SEQ: &str = "MAAAAAGGGGGDDDDDKKKKKHHHHHAAAAAGGGGGDDDDDKKKKKAAAAAGGGGGAAAA";
const RCA10B_PI_X_SEQ: &str = "MAAAAAGGGGXDDDDDKKKKKHHHHHAAAAAGGGGGDDDDDKKKKKAAAAAGGGGGAAAA";
const RCA10B_AG_BASIC_SEQ: &str = "MAAAAAKKKKKKKKKKRRRRRRRRRRAAAAAGGGGGAAAAAKKKKKAAAAAGGGGGAAAA";
const RCA10B_AG_ACIDIC_SEQ: &str = "MAAAAADDDDDDDDDDEEEEEEEEEEAAAAAGGGGGAAAAADDDDDAAAAAGGGGGAAAA";

#[test]
fn wave2_rca10b_non_covalent_heterodimer_partial_abstention() {
    use crate::audit_ledger::{
        ApoPredictedCofactorAuthority, AuditScope, EpistemicLedgerContext,
        finalize_epistemic_ledger,
    };
    use crate::chain_eval::ComplexStoichiometryKind;
    use crate::diagnostics::DiagnosticSink;
    use crate::diagnostics::multimer::{
        ComplexBufferEvalInput, emit_complex_isoelectric_and_buffer_diagnostics,
    };
    use crate::dto::ConstructAuditReportDto;
    use crate::{AuditCheckStatus, AuditSkippedCode};

    let (c1, s1) = make_rca10b_test_chain_pair(1, RCA10B_PI72_SEQ);
    let (c2, s2) = make_rca10b_test_chain_pair(2, RCA10B_PI_X_SEQ);
    assert!(
        c1.buffer_audit
            .as_ref()
            .expect("c1 buf")
            .in_precipitation_zone
    );
    assert!(c2.buffer_audit.is_none());
    let part = make_rca10b_test_partition(&[RCA10B_PI72_SEQ, RCA10B_PI_X_SEQ]);
    let mut sink = DiagnosticSink::new();
    sink.emit_skipped_chain(2, AuditSkippedCode::BufferCheckSkipped, "abstained on X");
    let out = emit_complex_isoelectric_and_buffer_diagnostics(
        &ComplexBufferEvalInput {
            chain_summaries: &[s1, s2],
            valid_indices: &[0, 1],
            stoichiometry: ComplexStoichiometryKind::Heteromer,
            cargo_core_classes: &part,
            expressed_identity_classes: &part,
            covalent_disulfide_edges: &[],
            intent: ConstructCompartmentIntent::Cytosolic,
        },
        &mut sink,
    );
    assert!(out.complex_buffer_audit.is_none());
    assert!(out.covalent_complex_components.is_empty());
    let em = sink.into_emissions();
    assert!(
        !em.iter()
            .filter_map(|e| e.as_observation())
            .any(|o| o.code == AuditObservationCode::ComplexBufferPhMismatch)
    );
    let mut rep = ConstructAuditReportDto {
        chains: vec![c1, c2],
        skipped: em.iter().filter_map(|e| e.as_skipped().cloned()).collect(),
        ..ConstructAuditReportDto::default()
    };
    finalize_epistemic_ledger(
        &mut rep,
        Vec::new(),
        EpistemicLedgerContext {
            scope: AuditScope::MultimerConstructFull,
            valid_1d_chain_count: 2,
            any_experimental_cofactor_authority: false,
            apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority::UnverifiedApoTemplate,
        },
    );
    assert_eq!(rep.audit_checks.buffer_and_pi, AuditCheckStatus::Partial);
}

#[test]
fn wave2_rca10b_covalent_partial_abstention_3_and_4_chain_parity() {
    use crate::AuditSkippedCode;
    use crate::chain_eval::ComplexStoichiometryKind;
    use crate::diagnostics::DiagnosticSink;
    use crate::diagnostics::multimer::{
        ComplexBufferEvalInput, emit_complex_isoelectric_and_buffer_diagnostics,
    };

    // Case B: 3-chain mixed complex: Covalent(Chain 1 [pI~7.4], Chain 2 [X]) + Chain 3 [Ag basic].
    {
        let (c1, s1) = make_rca10b_test_chain_pair(1, RCA10B_PI72_SEQ);
        let (c2, s2) = make_rca10b_test_chain_pair(2, RCA10B_PI_X_SEQ);
        let (c3, s3) = make_rca10b_test_chain_pair(3, RCA10B_AG_BASIC_SEQ);
        assert!(
            c1.buffer_audit
                .as_ref()
                .expect("c1 buf")
                .in_precipitation_zone
        );
        let mut chains = [c1, c2, c3];
        let part =
            make_rca10b_test_partition(&[RCA10B_PI72_SEQ, RCA10B_PI_X_SEQ, RCA10B_AG_BASIC_SEQ]);
        let mut sink = DiagnosticSink::new();
        let out = emit_complex_isoelectric_and_buffer_diagnostics(
            &ComplexBufferEvalInput {
                chain_summaries: &[s1, s2, s3],
                valid_indices: &[0, 1, 2],
                stoichiometry: ComplexStoichiometryKind::Heteromer,
                cargo_core_classes: &part,
                expressed_identity_classes: &part,
                covalent_disulfide_edges: &[(0, 1)],
                intent: ConstructCompartmentIntent::Secreted,
            },
            &mut sink,
        );
        assert!(out.complex_buffer_audit.is_none());
        assert!(out.covalent_complex_components.is_empty());
        assert!(out.clear_precipitation_flag_rep_indices.contains(&0));
        for &rep_idx in &out.clear_precipitation_flag_rep_indices {
            if let Some(buf) = chains[rep_idx].buffer_audit.as_mut() {
                buf.in_precipitation_zone = false;
            }
        }
        assert!(
            !chains[0]
                .buffer_audit
                .as_ref()
                .expect("c1 buf")
                .in_precipitation_zone
        );
        let em = sink.into_emissions();
        assert!(
            !em.iter()
                .filter_map(|e| e.as_observation())
                .any(|o| o.code == AuditObservationCode::IsoelectricCrashPh74)
        );
        assert!(
            !em.iter()
                .filter_map(|e| e.as_observation())
                .any(|o| o.code == AuditObservationCode::ComplexBufferPhMismatch)
        );
        let comp_skip = em
            .iter()
            .filter_map(|e| e.as_skipped())
            .find(|sk| {
                sk.code == AuditSkippedCode::BufferCheckSkipped && sk.chain_ids == vec![1, 2]
            })
            .expect("component-scoped BUFFER_CHECK_SKIPPED with chain_ids=[1,2] must emit");
        assert!(comp_skip.reason.contains('X'));
    }
}

#[test]
fn wave2_rca10b_covalent_partial_abstention_4_chain_parity() {
    use crate::AuditSkippedCode;
    use crate::chain_eval::ComplexStoichiometryKind;
    use crate::diagnostics::DiagnosticSink;
    use crate::diagnostics::multimer::{
        ComplexBufferEvalInput, emit_complex_isoelectric_and_buffer_diagnostics,
    };

    // Case C: 4-chain mixed complex: Covalent(Chain 1 [pI~7.4], Chain 2 [X]) + Chain 3 [Ag acidic] + Chain 4 [Ag basic].
    {
        let (_c1, s1) = make_rca10b_test_chain_pair(1, RCA10B_PI72_SEQ);
        let (_c2, s2) = make_rca10b_test_chain_pair(2, RCA10B_PI_X_SEQ);
        let (_c3, s3) = make_rca10b_test_chain_pair(3, RCA10B_AG_ACIDIC_SEQ);
        let (_c4, s4) = make_rca10b_test_chain_pair(4, RCA10B_AG_BASIC_SEQ);
        let part = make_rca10b_test_partition(&[
            RCA10B_PI72_SEQ,
            RCA10B_PI_X_SEQ,
            RCA10B_AG_ACIDIC_SEQ,
            RCA10B_AG_BASIC_SEQ,
        ]);
        let mut sink = DiagnosticSink::new();
        let out = emit_complex_isoelectric_and_buffer_diagnostics(
            &ComplexBufferEvalInput {
                chain_summaries: &[s1, s2, s3, s4],
                valid_indices: &[0, 1, 2, 3],
                stoichiometry: ComplexStoichiometryKind::Heteromer,
                cargo_core_classes: &part,
                expressed_identity_classes: &part,
                covalent_disulfide_edges: &[(0, 1)],
                intent: ConstructCompartmentIntent::Secreted,
            },
            &mut sink,
        );
        assert!(out.complex_buffer_audit.is_none());
        assert!(out.covalent_complex_components.is_empty());
        let em = sink.into_emissions();
        assert!(
            !em.iter()
                .filter_map(|e| e.as_observation())
                .any(|o| o.code == AuditObservationCode::ComplexBufferPhMismatch)
        );
        assert!(em.iter().filter_map(|e| e.as_skipped()).any(|sk| sk.code
            == AuditSkippedCode::BufferCheckSkipped
            && sk.chain_ids == vec![1, 2]));
    }
}

#[test]
fn wave2_rca4_and_rca6_and_rca5_contract_invariants() {
    use super::fixtures::open_sto_vault;
    use crate::{AuditCheckStatus, ConstructAuditQuery, VaultAuditExt};
    use pvault_core::epistasis::{DmsWindowTarget, MAX_DMS_SINGLES_PER_SITE_U8, WindowedDmsReport};

    // 1. RCA-4: WT sequence carrying liability motifs (`@integrin_rgd`, `@hydrophobic_patch_6`)
    //    populates `chains[0].liability_motifs` cleanly, emits ZERO retired liability observations,
    //    and never flips `audit_checks.mutational_fitness` to `Observation`.
    let fam = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK\
               RGDFVAILMVWAAAAAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGA";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID LiabFam\n#=GF AC PF99202.1\n");
    for i in 0..45usize {
        use std::fmt::Write as _;
        let mut s = fam.as_bytes().to_vec();
        if i > 0 {
            for k in 0..38usize {
                let idx = (i * 11 + k * 3) % s.len();
                s[idx] = b"ACDEFGHIKLMNPQRSTVWY"[(i * 7 + k * 5) % 20];
            }
        }
        let _ = writeln!(
            sto,
            "M{i:02}/1-{} {}",
            s.len(),
            String::from_utf8(s).expect("utf8")
        );
    }
    sto.push_str("//\n");
    let vh = open_sto_vault(&sto);

    let mut q_liab = ConstructAuditQuery::new(fam);
    q_liab.parent = Some(fam);
    q_liab.intent = ConstructCompartmentIntent::Secreted;
    q_liab.host = Some(pvault_core::biophysics::ExpressionHost::Mammalian);
    let rep = vh
        .service
        .audit_construct(&q_liab)
        .expect("audit WT with liability motifs");
    assert!(
        !rep.chains[0].liability_motifs.is_empty(),
        "chains[0].liability_motifs must remain populated as factual sequence data"
    );
    assert!(
        rep.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.contains("integrin_rgd")),
        "expected @integrin_rgd in chains[0].liability_motifs, got {:?}",
        rep.chains[0].liability_motifs
    );
    assert_eq!(
        rep.audit_checks.mutational_fitness,
        AuditCheckStatus::NoModeledFlags,
        "unmutated WT with liability motifs must keep audit_checks.mutational_fitness == NoModeledFlags"
    );

    // 2. RCA-6: Secreted odd-Cys sequence emits ZERO odd-Cys observations while preserving
    //    exact `cys_count` and direct conflict rules (`DISULFIDE_IN_CYTOSOLIC`).
    let mut sec_q = ConstructAuditQuery::new(
        "MKALIVLGLVLLSVTVQGKVFGRCELAAAMKRHGLDNYRGYSLGNWVAAAKFESNFNTQATNRNTDGSTDYGILQINSRWW",
    );
    sec_q.intent = ConstructCompartmentIntent::Secreted;
    let sec_rep = vh
        .service
        .audit_construct(&sec_q)
        .expect("audit secreted odd cys");
    assert_eq!(sec_rep.chains[0].cys_count, 1);
    let sec_wire = serde_json::to_string(&sec_rep).expect("serialize");
    assert!(!sec_wire.contains("ODD_CYSTEINE_COUNT_SECRETED"));
    assert!(!sec_wire.contains("SEQUENCE_LIABILITY_MOTIF_DETECTED"));
    assert!(!sec_wire.contains("top_stabilizing"));
    assert!(!sec_wire.contains("top_compensatory_pairs"));

    // 3. RCA-5: `WindowedDmsReport::max_entries_per_site` is 3 and serialized on wire.
    let dms = WindowedDmsReport {
        target: DmsWindowTarget::Construct { span: cspan(1, 20) },
        centroid_span: None,
        window_cols: 20,
        max_entries_per_site: MAX_DMS_SINGLES_PER_SITE_U8,
        rank_note: None,
        evaluated_single_mutants: 0,
        beneficial_single_count: None,
        mutable_columns_count: 0,
        locked_columns_count: 0,
        locked_positions: Vec::new(),
        unaligned_positions: Vec::new(),
        fitness_source: None,
        score_unit: None,
        oxidizing_redox_cys_note: None,
        top_single_mutants: Vec::new(),
        most_deleterious_sites: Vec::new(),
        all_single_mutants: Vec::new(),
    };
    let dms_json = serde_json::to_value(&dms).expect("serialize WindowedDmsReport");
    assert_eq!(dms_json["max_entries_per_site"], 3);
}
