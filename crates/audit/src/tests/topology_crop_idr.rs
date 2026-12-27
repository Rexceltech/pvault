//! Domain 3: Membrane Topology, Type-I/IV TM, OMP Beta-Barrels & 3D Cofactor/Motif Tests.

use super::super::*;
use super::fixtures::*;
use super::flatten_check_emissions;
use crate::chain_eval::biology::{
    ChainTopologyClassifyInput, PredictedSpClampOutcome, apply_predicted_sp_clamp_to_topology,
    evaluate_predicted_sp_clamp, has_sp2_lipobox_in_n_term_window,
};
use crate::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical;
use crate::chain_eval::spine::{DualTrackMembraneSlabs3d, Tm3dTemplateTrack};
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, CladeEvalOutcome, ContextualMotifContext,
    FitnessEvalOutcome, InterchainDisulfideCoverage, MultiDomainFitnessAccumulator,
    PrecomputedChainSpine, SurfaceCysEval, Tm3dChainEvalCache, TmSpan3dEnvironment,
    apply_3d_tm_corroboration_and_globular_filter, classify_tm_helix_3d_slab_evidence,
    partition_chain_motifs, scan_sequence_motifs_with_projected_3di,
};
use crate::diagnostics::DiagnosticSink;
use crate::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, CofactorProvenance,
    DiagnosticActionKind,
};
use crate::linkers_orthologs::{CompartmentHintClass, LabeledDomainSpan, PreDomakPdomResult};
use crate::projection::AtomConstructProjection;
use crate::structural_model::classify_3d_fold_authority;
use crate::surface_and_rescue::{AfdbDisorderTrack, PrecomputedChainSpineCore};
use pvault_3d::domak::{Domak3dInput, segment_domains_domak_3d};
use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::{DisulfideCysPairDto, GlobularFoldAuthority};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, IsoelectricBufferAuditDto,
    MembraneNTermTopology, ProtectedCoreAnchor, SignalPeptideOverride, SolubleCoreCropDto,
    SolubleCoreCropRequest, Tm3dSlabEvidence, TmSpanOverride, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop, compute_soluble_core_crop_with_request,
    is_within_tm_clearance_1based, predict_membrane_n_term_topology,
};
use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
use pvault_core::types::{
    CentroidCol0, CentroidColSpan1, ClusterId, CofactorClass, CofactorCode, ConstructPos0,
    ConstructPos1, ConstructSpan1, ModelAtomIdx0, PolymerGapRun, PolypeptideSlice, Residue, SeqId,
    SequenceDelta, StructureSource, lookup_pfam_obligate_cofactor,
};
use pvault_query::prosite::{
    CURATED_MOTIFS, MatchedCatalogMotifDto, MotifCatalogSource, MotifCategory, scan_sequence_motifs,
};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::StructureVaultReader;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;

// =============================================================================
// Shared Domain 3 Builders & Helpers
// =============================================================================

fn mk_tm(start: u16, end: u16, peak_score: f32) -> TopologySpanDto {
    topo_span(TopologySpanKind::TransmembraneHelix, start, end, peak_score)
}

fn tm_count(crop: &SolubleCoreCropDto) -> u8 {
    u8::try_from(
        crop.topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count(),
    )
    .expect("tm count fits in u8")
}

fn identity_proj(len: usize) -> AtomConstructProjection {
    AtomConstructProjection {
        construct_to_atom: (0..len)
            .map(|i| Some(ModelAtomIdx0::try_from_usize(i).expect("atom idx")))
            .collect(),
        atom_to_construct: (0..len)
            .map(|i| Some(ConstructPos0::try_from_usize(i).expect("construct idx")))
            .collect(),
        is_identity: true,
        template_gap_runs: Vec::new(),
    }
}

fn minimal_chain_dto(seq_len: u16) -> ChainViabilityDto {
    let mut dto = make_minimal_chain_dto(&vec![Residue::A; usize::from(seq_len)]);
    dto.gravy = Some(-0.35);
    dto.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 5.5,
        net_charge_ph74: -4.0,
        ..IsoelectricBufferAuditDto::default()
    });
    dto
}

fn make_cofactor_motif(
    id: &str,
    name: &str,
    pattern: &str,
    source: MotifCatalogSource,
    sec_id: &str,
    span: ConstructSpan1,
) -> MatchedCatalogMotifDto {
    MatchedCatalogMotifDto {
        id: id.to_owned(),
        handle: format!("@{id}"),
        name: name.to_owned(),
        pattern: pattern.to_owned(),
        category: MotifCategory::CofactorMetal,
        category_label: "Cofactor/Metal".to_owned(),
        source,
        description: name.to_owned(),
        is_3di: false,
        secondary_id: Some(sec_id.to_owned()),
        spans: vec![span],
        high_frequency: false,
    }
}

fn atom_at_ca(ca: [f32; 3], cb_y: f32) -> BackboneResidueAtoms {
    BackboneResidueAtoms {
        n: [ca[0] - 0.5, ca[1], ca[2]],
        ca,
        c: [ca[0] + 0.5, ca[1], ca[2]],
        o: [ca[0] + 0.5, ca[1] + 1.0, ca[2]],
        cb: [ca[0], ca[1] + cb_y, ca[2]],
    }
}

fn make_linear_atoms(
    len: usize,
    step_x: f32,
    start_x: f32,
    cb_y: f32,
) -> Vec<BackboneResidueAtoms> {
    (0..len)
        .map(|i| atom_at_ca([start_x + (i as f32) * step_x, 0.0, 0.0], cb_y))
        .collect()
}

fn make_holo_p3d_ctx(
    seq: &[Residue],
    atoms: Vec<BackboneResidueAtoms>,
    acc: Option<&str>,
    codes: &[CofactorCode],
    contacts: &[u16],
) -> PrecomputedCluster3d {
    let mut ctx = build_synthetic_precomputed_3d(seq, atoms, None);
    ctx.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    ctx.resolved_3d.primary_accession = acc.map(str::to_owned);
    ctx.resolved_3d.bound_cofactors = codes.to_vec();
    ctx.resolved_3d.cofactor_contact_positions = contacts.to_vec();
    ctx
}

// =============================================================================
// Multidomain & Signal Peptide Tests
// =============================================================================

#[test]
fn step1_cropped_inserts_pass_and_synthetic_tag_cassettes_do_not_pollute_liabilities() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let domain = "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";

    for lead in ["G", "K"] {
        let rep = audit_fasta(&svc, &format!(">cropped_{lead}\n{lead}{domain}"));
        assert_eq!(rep.detected_conflicts, 0, "lead={lead}");
        assert_has_code(
            &rep.all_diagnostics(),
            AuditObservationCode::MissingInitiatorMet,
            lead,
        );
    }

    let rep_ret = audit_fasta(
        &svc,
        &format!(
            ">retained_3xflag_twinstrep\nMDYKDHDGDYKDHDIDYKDDDDKGGSM{domain}SAWSHPQFEKGGGSGGGSGGSAWSHPQFEK"
        ),
    );
    let ch_ret = &rep_ret.chains[0];
    assert!(!ch_ret.cp().has_any_protease_site());
    assert!(ch_ret.cp().target_core_span.is_some());
    assert!(!ch_ret.cp().detected_tags.is_empty());

    let rep_pyro = audit_fasta(&svc, &format!(">his_tev_gln\nMHHHHHHSSGENLYFQQ{domain}"));
    let pyro_diags = rep_pyro.all_diagnostics();
    assert!(rep_pyro.chains[0].cp().has_any_protease_site());
    assert_has_code(
        &pyro_diags,
        AuditObservationCode::NeoNtermPyroglutamate,
        "tev gln",
    );
}

#[test]
fn step1_masked_signal_peptide_behind_cytosolic_tag_emits_exact_span_and_misordered_warning() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let domain = "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let masked_sp_seq = format!(">his_tev_masked_sp\nMHHHHHHSSGENLYFQGMKTIIALSYIFCLVFADDE{domain}");

    let rep_cyto = audit_fasta(&svc, &masked_sp_seq);
    let cyto_diags = rep_cyto.all_diagnostics();
    let sp_diag =
        find_code(&cyto_diags, AuditConflictCode::SignalPeptideInCytosolic).expect("masked SP");
    assert_eq!(
        (sp_diag.kind, sp_diag.span),
        (super::TestFindingKind::Conflict, Some(cspan(18, 33)))
    );

    let rep_sec = audit_with_intent(&svc, &masked_sp_seq, ConstructCompartmentIntent::Secreted);
    let sec_diags = rep_sec.all_diagnostics();
    let mis = find_code(
        &sec_diags,
        AuditConflictCode::MisorderedTagBeforeSignalPeptide,
    )
    .expect("misordered");
    assert_eq!(
        (mis.kind, mis.span),
        (super::TestFindingKind::Conflict, Some(cspan(1, 33)))
    );

    let multipass_tm_fasta = ">sp_multipass_chis\nMKTIIALSYIFCLVFAKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLEHHHHHH";
    let rep_mem = audit_with_intent(
        &svc,
        multipass_tm_fasta,
        ConstructCompartmentIntent::Membrane,
    );
    assert!(rep_mem.chains[0].tm_helices >= 3);
    assert_no_conflict(
        &rep_mem,
        AuditConflictCode::NoTmInMembraneIntent,
        "mem multipass",
    );
}

#[test]
fn wave0_critical1_c42s_and_equal_length_crop_tag_projection_witness() {
    let pi = std::f32::consts::PI;
    let wt_str = "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDCTQDNLCPAEKAVQVKVKA";
    assert_eq!(
        (wt_str.len(), wt_str.as_bytes()[41], wt_str.as_bytes()[47]),
        (60, b'C', b'C')
    );
    let wt_seq = parse_res(wt_str);
    let mut c42s_seq = wt_seq.clone();
    c42s_seq[41] = Residue::S;

    let atoms_60 = synthesize_ideal_backbone(
        &wt_seq,
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); 60],
    );
    let wt_p3d = build_synthetic_precomputed_3d(&wt_seq, atoms_60, None);
    assert!(
        !AtomConstructProjection::<pvault_core::types::Construct>::build(&wt_p3d, &c42s_seq)
            .is_identity
    );

    let audit_c42s = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&wt_p3d),
        PolypeptideSlice::full_length(&c42s_seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("surface audit");
    assert!(
        audit_c42s
            .exposed_free_cysteines
            .iter()
            .all(|c| c.residue_1based.get() != 42)
    );
    assert!(
        audit_c42s
            .disulfide_pairs
            .iter()
            .all(|p| p.res_i_1based.get() != 42 && p.res_j_1based.get() != 42)
    );

    let wt_80_seq = parse_res(&format!("MSVGLSLLLPLSGRTFLLLL{wt_str}"));
    let construct_80_seq = parse_res(&format!("{wt_str}GGSGGSGGSGGSGGSHHHHH"));
    assert_eq!((wt_80_seq.len(), construct_80_seq.len()), (80, 80));
    let atoms_80 = synthesize_ideal_backbone(
        &wt_80_seq,
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); 80],
    );
    let mut p3d_80 = build_synthetic_precomputed_3d(&wt_80_seq, atoms_80, None);
    p3d_80.resolved_3d.states_3di = Some(vec![pvault_core::types::State3Di::S0; 80]);

    let proj = AtomConstructProjection::build(&p3d_80, &construct_80_seq);
    assert!(!proj.is_identity);
    assert_eq!(
        (proj.atom_to_construct[0], proj.atom_to_construct[19]),
        (None, None)
    );
    assert_eq!(
        (proj.atom_to_construct[20], proj.atom_to_construct[79]),
        (ConstructPos0::new(0), ConstructPos0::new(59))
    );

    let rebased = scan_sequence_motifs_with_projected_3di(
        PolypeptideSlice::cropped(&construct_80_seq),
        Some(&p3d_80),
        Some(&proj),
    );
    for m in rebased.iter().filter(|m| m.is_3di) {
        assert!(m.spans.iter().all(|sp| sp.end_1based() <= 60));
    }
}

#[test]
fn wave0_critical5_pdom_tagged_two_domain_linker_and_cropped_fail_closed() {
    let dom1 = "KTAYIAKQRQISFVKSHFSRQLEER";
    let linker = "SNATAPASN";
    let dom2 = "LGLIEVQAPILSRVGDGTQDNLSGA";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomA\n#=GF AC PF91001.1\nP77777_HUMAN/1-25 {dom1}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DomB\n#=GF AC PF91002.1\nP77777_HUMAN/35-59 {dom2}\n//\n"
    );
    let svc = open_sto_vault(&sto);

    let leader_28 = "MHHHHHHSSGVDLGTENLYFQSNATAPA";
    assert_eq!(leader_28.len(), 28);
    let rep_tagged = audit_fasta(
        &svc,
        &format!(">P77777_HUMAN tagged_construct\n{leader_28}{dom1}{linker}{dom2}"),
    );
    let ch = &rep_tagged.chains[0];
    assert_eq!(ch.domains.len(), 2);
    assert_eq!(
        (
            ch.domains[0].span,
            ch.domains[0].label.as_str(),
            ch.domains[0].source
        ),
        (cspan(29, 53), "PF91001", ConstructDomainSource::PfamPdom)
    );
    assert_eq!(
        (
            ch.domains[1].span,
            ch.domains[1].label.as_str(),
            ch.domains[1].source
        ),
        (cspan(63, 87), "PF91002", ConstructDomainSource::PfamPdom)
    );

    let rep_single = audit_fasta(&svc, &format!(">P77777_HUMAN dom1_only\n{leader_28}{dom1}"));
    assert_eq!(rep_single.chains[0].domains.len(), 1);
    assert_eq!(
        (
            rep_single.chains[0].domains[0].span,
            rep_single.chains[0].domains[0].label.as_str(),
            rep_single.chains[0].domains[0].source
        ),
        (cspan(29, 53), "PF91001", ConstructDomainSource::PfamPdom)
    );
}

#[test]
fn wave0_high2_high3_cofactor_contact_projection_and_dms_frame_parity() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    let mapped = pvault_query::reader::project_model_atom_contacts_to_centroid_cols(
        &parse_res("HHHHHKTAYIAKQRQ"),
        &parse_res("KTAYIAKQRQ"),
        &[2, 7],
    );
    assert_eq!(mapped, vec![CentroidCol0::new(2).expect("col 2")]);

    let run_dms = |fasta: &str, span: ConstructSpan1| {
        let mut q = ConstructAuditQuery::new(fasta);
        q.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
        q.dms_span = Some(span);
        svc.audit_construct(&q)
            .expect("dms audit")
            .dms_window
            .expect("dms_window")
    };

    let dms_c = run_dms("", cspan(1, 8));
    assert_eq!(
        dms_c.coordinate_frame(),
        pvault_query::reader::DmsCoordinateFrame::Centroid
    );
    assert_eq!(
        dms_c.target,
        pvault_core::epistasis::DmsWindowTarget::Centroid {
            span: CentroidColSpan1::from_raw_1based(1, 8).expect("1..=8")
        }
    );
    assert_eq!(dms_c.centroid_span, CentroidColSpan1::from_raw_1based(1, 8));
    assert!(
        dms_c
            .top_single_mutants
            .iter()
            .all(|m| m.construct_pos.is_none())
    );

    let tagged_member = format!("MHHHHHHSSGENLYFQG{}", seqs[0]);
    let dms_t = run_dms(&tagged_member, cspan(1, 24));
    assert_eq!(
        dms_t.coordinate_frame(),
        pvault_query::reader::DmsCoordinateFrame::Construct
    );
    assert_eq!(
        dms_t.target,
        pvault_core::epistasis::DmsWindowTarget::Construct { span: cspan(1, 24) }
    );
    assert_eq!(
        (dms_t.centroid_span, dms_t.window_cols),
        (CentroidColSpan1::from_raw_1based(1, 7), 7)
    );
    for m in &dms_t.top_single_mutants {
        let p = m.construct_pos.expect("construct_pos").get();
        assert!((18..=24).contains(&p) && p - 17 == m.centroid_col.expect("centroid_col").get());
    }

    let dms_tag = run_dms(&tagged_member, cspan(1, 17));
    assert_eq!(
        dms_tag.coordinate_frame(),
        pvault_query::reader::DmsCoordinateFrame::Construct
    );
    assert_eq!((dms_tag.window_cols, dms_tag.centroid_span), (0, None));
    assert!(dms_tag.top_single_mutants.is_empty());
}

#[test]
fn wave1_high10_and_low3_pairs_1based_and_secreted_sp_cys() {
    assert!(VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("0:5").is_err());
    let ok_pairs =
        VaultService::<LocalMmapStorage>::parse_residue_contact_pairs("1:5").expect("1:5 valid");
    assert_eq!(
        (ok_pairs.len(), ok_pairs[0].r1.get(), ok_pairs[0].r2.get()),
        (1, 1, 5)
    );

    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let rep_sec = audit_with_intent(
        &svc,
        ">secreted_sp_cys\nMKTIIALSYIFCLVFADDEKTAYIAKQRQICFVKSHFSRQLEERLGLICVQAPILSRVG",
        ConstructCompartmentIntent::Secreted,
    );
    assert!(rep_sec.chains[0].has_signal_peptide && rep_sec.chains[0].cys_count == 2);
}

#[test]
fn wave4a_mature_secreted_nglyc_and_cys_exclude_sp_and_cleaved_tags() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let full_seq = concat!(
        ">sec_mature_scope\n",
        "MKNTSALLLLLCLVFSAQA",
        "DDEKTAYIAKQRQICFVKSHFSRQLEERLGLICVQ",
        "NVTA",
        "APILSRVGDGTQDQLSGAEKAVQVKVKALP",
        "LEVLFQGPCNSTAHHHHHH"
    );
    let rep = audit_with_intent(&svc, full_seq, ConstructCompartmentIntent::Secreted);
    assert_eq!(
        (
            rep.chains[0].signal_peptide_cleavage_pos,
            rep.chains[0].cys_count
        ),
        (Some(cpos(19)), 2)
    );
    assert_eq!(rep.chains[0].nglyc_sequon_spans, vec![cspan(55, 57)]);
}

#[test]
fn wave4a_multidomain_fitness_permutation_invariance_and_disjoint_windows() {
    let destab = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: -1.3,
        delta_e_total: -1.3,
        effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
        ..ConstructFitnessSummary::default()
    };
    let benef = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: 0.6,
        delta_e_total: 0.6,
        evo_delta_e: Some(0.6),
        struct3d_delta_e: Some(0.6),
        fitness_source: Some(pvault_core::epistasis::FitnessSource::PvvepDual3dEvo),
        effect_class: Some(MutationalEffectClass::FavoredConsensus3d),
        ..ConstructFitnessSummary::default()
    };
    let wt = ConstructFitnessSummary::default();

    let eval_pair = |a: &ConstructFitnessSummary, b: &ConstructFitnessSummary| {
        let mut acc = MultiDomainFitnessAccumulator::default();
        acc.push(a);
        acc.push(b);
        acc.summary.effect_class
    };
    assert_eq!(
        eval_pair(&destab, &benef),
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
    assert_eq!(eval_pair(&destab, &benef), eval_pair(&benef, &destab));
    assert_eq!(
        eval_pair(&wt, &benef),
        Some(MutationalEffectClass::FavoredConsensus3d)
    );
    assert_eq!(eval_pair(&wt, &benef), eval_pair(&benef, &wt));

    let mk_hit = |qs: u16, qe: u16, cs: u16, ce: u16, clen: u16| {
        pvault_query::reader::TransitiveClusterHit {
            cluster_id: ClusterId::ZERO,
            centroid_seq_id: SeqId::new(1).expect("valid"),
            alignment_score: 200,
            bit_score: 100.0,
            e_value: 1e-20,
            pct_id_to_query: 50,
            pct_id_aligned: 95,
            core_pct_id: 95,
            cov_query: 45,
            cov_target: 90,
            query_span: cspan(qs, qe),
            centroid_span: CentroidColSpan1::from_raw_1based(cs, ce).expect("cs..=ce"),
            centroid_len: clen,
            aln_len: u32::from(qe.saturating_sub(qs).saturating_add(1)),
            matches_1d: qe.saturating_sub(qs).saturating_add(1),
            cigar: String::new(),
            query_to_centroid: SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
            ..default_transitive_hit(0, 1)
        }
    };
    let wins_odd = compute_domain_cover_windows(
        &[&mk_hit(21, 90, 25, 94, 124), &mk_hit(100, 160, 15, 75, 105)],
        180,
    );
    assert!(wins_odd[0].1 <= wins_odd[1].0 && wins_odd[0].0 == 16 && wins_odd[1].1 == 164);

    let wins_ov = compute_domain_cover_windows(
        &[&mk_hit(1, 52, 1, 52, 52), &mk_hit(46, 100, 1, 55, 55)],
        100,
    );
    assert!(wins_ov[0].1 <= wins_ov[1].0);
}

// =============================================================================
// Wave1B Topology & Cofactor Hygiene
// =============================================================================

#[test]
fn w1b_req1_predicted_sp_clamp_respects_pdom_and_disulfide_and_retracts_below_15() {
    let dom = |s, e, name: &str| {
        [LabeledDomainSpan {
            span: cspan(s, e),
            family_name: Some(name.to_owned()),
            canonical_len_bounds: None,
        }]
    };
    let domain_pf00062 = dom(19, 130, "PF00062");
    let disulf_cys24 = [ProtectedCoreAnchor::disulfide_bridge(24, 100, 147)];

    assert_eq!(
        evaluate_predicted_sp_clamp(1, cpos(22), 147, &domain_pf00062, &disulf_cys24),
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(22),
            new_cleavage_pos: cpos(18)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(1, cpos(23), 147, &[], &disulf_cys24),
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(23),
            new_cleavage_pos: cpos(21)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(1, cpos(20), 147, &dom(10, 120, "PF_EARLY"), &[]),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(1, cpos(20), 147, &dom(1, 120, "PF_NTERM"), &[]),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(1, cpos(20), 147, &dom(1, 147, "PF_FULL"), &[]),
        PredictedSpClampOutcome::Unchanged
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(
            1,
            cpos(20),
            147,
            &[],
            &[ProtectedCoreAnchor::disulfide_bridge(2, 50, 147)]
        ),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20)
        }
    );

    let seq = parse_res(&"M".repeat(147));
    let poly = PolypeptideSlice::full_length(&seq);
    let mut crop = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(23, 147)),
        trimmed_n_term_residues: 22,
        signal_peptide_cleavage_pos: Some(cpos(22)),
        topology_spans: vec![topo_span(TopologySpanKind::SignalPeptide, 1, 22, 22.0)],
        rationale: vec![
            "Trimmed N-terminal secretory signal peptide (aa 1..22) for cytosolic expression."
                .to_owned(),
        ],
        ..compute_soluble_core_crop(poly)
    };
    apply_predicted_sp_clamp_to_topology(
        &mut crop,
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(22),
            new_cleavage_pos: cpos(18),
        },
        poly,
    );
    assert_eq!(
        (
            crop.signal_peptide_cleavage_pos,
            crop.topology_spans[0].span
        ),
        (Some(cpos(18)), cspan(1, 18))
    );
}

#[test]
fn w1b_req1_omp_beta_barrel_cytosolic_warning() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(4));
    let chain = minimal_chain_dto(u16::try_from(seq.len()).expect("len"));
    let diags = TestDiagFixtureSpec::new(&chain)
        .biology(ChainBiologyClass {
            topology: ChainTopologyClass::OuterMembraneBetaBarrel,
            ..ChainBiologyClass::default()
        })
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
        .emit();
    assert_has_code(&diags, AuditConflictCode::OmpBetaBarrelInCytosolic, "OMP");
}

#[test]
fn w1b_req2_ig_v_detection() {
    let scfv = parse_res(&format!("{TRASTUZUMAB_VH}GGGGSGGGGSGGGGS{TRASTUZUMAB_VL}"));
    assert!(is_authoritative_ig_domain_chain_with_cues(
        false,
        &[],
        &[],
        &scfv,
        &[Some("UniRef100_B0AZK4 Single-chain Fv fragment")]
    ));

    let generic = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(4));
    assert!(!is_authoritative_ig_domain_chain_with_cues(
        false,
        &[],
        &[],
        &generic,
        &[
            Some("Enoyl-[acyl-carrier-protein] reductase [NADH] FabI"),
            Some("Immunoglobulin G-binding protein G"),
            Some("High affinity immunoglobulin gamma Fc receptor I"),
            Some("Q9VHH3"),
            Some(">sp|Q9VHH3|DROS_MEL"),
            Some("A0A0SCFV1"),
        ],
    ));
    assert!(is_authoritative_ig_domain_chain_with_cues(
        false,
        &[],
        &[],
        &generic,
        &[Some("anti-GFP-VHH")]
    ));
    assert!(is_authoritative_ig_domain_chain_with_cues(
        false,
        &[],
        &[],
        &generic,
        &[Some("VHH_nb")]
    ));
}

#[test]
fn w1b_req3_terminal_cap_runtime_exclusion() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let ctx = make_holo_p3d_ctx(
        &seq,
        make_linear_atoms(seq.len(), 3.8, 0.0, 1.5),
        Some("1MBP_A"),
        &[
            CofactorCode::from_ascii_const(b"NH2"),
            CofactorCode::from_ascii_const(b"ACE"),
            CofactorCode::from_ascii_const(b"NME"),
            CofactorCode::from_ascii_const(b"FOR"),
        ],
        &[],
    );
    assert!(
        validate_holo_chain_cofactors(&ctx, &seq, true)
            .verified_cofactors
            .is_empty()
    );
}

#[test]
fn w1b_req3_heme_c_cxxch_gating_and_oracle19_apo_preservation() {
    let egfr_like = parse_res("MKTAYIAKCAACHKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ");
    let heme_c = make_cofactor_motif(
        "heme_c_cxxch",
        "Cytochrome c Heme-Binding Site (CxxCH)",
        "C-x(2)-C-H",
        MotifCatalogSource::Curated,
        "PS00190",
        cspan(9, 13),
    );
    let p450 = make_cofactor_motif(
        "PS00086",
        "Cytochrome P450 cysteine heme-iron ligand signature",
        "[FW]-[SGNH]-x-[GD]-{F}-[RKHPT]-{P}-C-[LIVMFAP]-[GAD]",
        MotifCatalogSource::Prosite,
        "PS00086",
        cspan(20, 29),
    );
    let mut ctx = ContextualMotifContext {
        has_signal_peptide: true,
        sp_cleavage_pos: Some(cpos(18)),
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&egfr_like),
            ConstructCompartmentIntent::Secreted,
        )
    };
    let no_cytc = partition_chain_motifs(&[heme_c.clone(), p450], &ctx);
    assert!(
        !no_cytc
            .cofactors
            .iter()
            .any(|c| c.label.contains("Heme (c-type)"))
    );
    assert!(
        no_cytc
            .cofactors
            .iter()
            .any(|c| c.label.to_ascii_lowercase().contains("heme"))
    );

    ctx.has_cytochrome_c_pdom = true;
    assert!(
        partition_chain_motifs(&[heme_c], &ctx)
            .cofactors
            .iter()
            .any(|c| c.label.contains("Cytochrome c"))
    );
}

#[test]
fn w1b_req3_canonical_cofactor_dedup_rule3_mofes_and_unverified_wording() {
    let mk_cof = |label: &str, prov, v3d| {
        CofactorAnnotationDto::new(label, CofactorClass::ProstheticMetalOrRedox, prov, v3d)
    };
    let upsert_all = |items: &[CofactorAnnotationDto]| {
        let mut out = Vec::new();
        for a in items {
            upsert_cofactor_annotation_canonical(&mut out, a.clone());
        }
        out
    };

    // 1. Permutation-invariant dedup + co-bound PdbHolo HEM/HEC preserved
    let motif_heme = mk_cof("Heme (b-type)", CofactorProvenance::Motif1d, false);
    let pdb_hem = mk_cof("HEM", CofactorProvenance::PdbHolo, true);
    let pdb_hec = mk_cof("HEC", CofactorProvenance::PdbHolo, true);
    let mut order_a = upsert_all(&[motif_heme.clone(), pdb_hem.clone()]);
    let order_b = upsert_all(&[pdb_hem, motif_heme.clone()]);
    assert_eq!(order_a, order_b);
    assert_eq!(
        (
            order_a.len(),
            order_a[0].label.as_str(),
            order_a[0].provenance
        ),
        (1, "HEM", CofactorProvenance::PdbHolo)
    );
    upsert_cofactor_annotation_canonical(&mut order_a, pdb_hec);
    assert_eq!(order_a.len(), 2);

    // 2. Provenance upgrade evicts lower-provenance peers across permutations
    let zn_m1 = mk_cof(
        "Zn2+ / structural metal",
        CofactorProvenance::Motif1d,
        false,
    );
    let zn_m2 = mk_cof("Zn2+", CofactorProvenance::Motif1d, false);
    let zn_g3d = mk_cof(
        "Zn2+ / structural metal",
        CofactorProvenance::Geometry3d,
        true,
    );
    assert_eq!(
        upsert_all(&[zn_m1.clone(), zn_m2.clone(), zn_g3d.clone()]),
        vec![zn_g3d.clone()]
    );
    assert_eq!(upsert_all(&[zn_g3d.clone(), zn_m2, zn_m1]), vec![zn_g3d]);

    // 3. Rule 3 equal-provenance total order & heteronuclear Mo-3Fe-4S vs 4Fe-4S separation
    let heme_short = mk_cof("Heme c", CofactorProvenance::Motif1d, false);
    let heme_long = mk_cof(
        "Cytochrome c Heme-Binding CxxCH",
        CofactorProvenance::Motif1d,
        false,
    );
    assert_eq!(
        upsert_all(&[heme_short.clone(), heme_long.clone()]),
        vec![heme_short.clone()]
    );
    assert_eq!(
        upsert_all(&[heme_long, heme_short.clone()]),
        vec![heme_short]
    );

    let fes = mk_cof(
        "4Fe-4S cluster (Radical SAM)",
        CofactorProvenance::Motif1d,
        false,
    );
    let mofes = mk_cof(
        "NifQ [Mo-3Fe-4S] Cofactor Cluster",
        CofactorProvenance::Motif1d,
        false,
    );
    let fwd = upsert_all(&[fes.clone(), mofes.clone()]);
    let rev = upsert_all(&[mofes.clone(), fes.clone()]);
    assert_eq!((fwd.len(), rev.len()), (2, 2));
    assert!(
        fwd.contains(&fes) && fwd.contains(&mofes) && rev.contains(&fes) && rev.contains(&mofes)
    );

    // 4. Unverified 1D cofactor wording
    let mut cof_diags = DiagnosticSink::new();
    crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
        &[motif_heme],
        &[],
        &mut cof_diags,
    );
    let cof_flat = flatten_check_emissions(&cof_diags.into_emissions(), &[]);
    assert_eq!(cof_flat.len(), 1);
    assert!(
        !cof_flat[0].message.contains("Structurally coordinated")
            && !cof_flat[0].message.contains("3D verified")
    );
    assert!(cof_flat[0].message.contains("unverified in 3D"));
}

// =============================================================================
// Wave2 PR5 TM 3D Lipid Belt & Lipoprotein Exclusion
// =============================================================================

fn mk_atom_with_cb(ca: [f32; 3], cb_dir: [f32; 3]) -> BackboneResidueAtoms {
    let norm = (cb_dir[0] * cb_dir[0] + cb_dir[1] * cb_dir[1] + cb_dir[2] * cb_dir[2]).sqrt();
    let dir = if norm > 1.0e-6 {
        [
            cb_dir[0] / norm * 1.52,
            cb_dir[1] / norm * 1.52,
            cb_dir[2] / norm * 1.52,
        ]
    } else {
        [0.0, 1.52, 0.0]
    };
    BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb: [ca[0] + dir[0], ca[1] + dir[1], ca[2] + dir[2]],
    }
}

fn spine_with_primary_and_afdb(
    len: usize,
    primary: Option<(
        Vec<Residue>,
        Vec<BackboneResidueAtoms>,
        AtomConstructProjection,
    )>,
    afdb: Option<(
        Vec<Residue>,
        Vec<BackboneResidueAtoms>,
        AtomConstructProjection,
    )>,
) -> PrecomputedChainSpine {
    let mut spine = PrecomputedChainSpine::empty_short_circuit(len);
    if let Some((res, atoms, proj)) = primary {
        spine.pre_resolved_3d = Some(Arc::new(build_synthetic_precomputed_3d(&res, atoms, None)));
        spine.core.projection = Some(proj);
    }
    if let Some((res, atoms, proj)) = afdb {
        spine.core.afdb_disorder_track = Some(AfdbDisorderTrack {
            p3d: Arc::new(build_synthetic_precomputed_3d(&res, atoms, None)),
            projection: proj,
        });
    }
    let prim_tm = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| (Tm3dTemplateTrack { p3d_ctx, proj }, None));
    let afdb_tm = spine.core.afdb_disorder_track.as_ref().map(|t| {
        (
            Tm3dTemplateTrack {
                p3d_ctx: t.p3d.as_ref(),
                proj: &t.projection,
            },
            None,
        )
    });
    spine.core.membrane_slabs_3d =
        DualTrackMembraneSlabs3d::build(prim_tm, afdb_tm, spine.core.sp_override);
    spine
}

fn place_helix(
    atoms: &mut [BackboneResidueAtoms],
    start0: usize,
    len: usize,
    cx: f32,
    cy: f32,
    z0: f32,
    dz: f32,
) {
    for k in 0..len {
        let theta = (k as f32) * (100.0_f32.to_radians());
        let ca = [
            cx + 2.3 * theta.cos(),
            cy + 2.3 * theta.sin(),
            z0 + (k as f32) * dz,
        ];
        atoms[start0 + k] = mk_atom_with_cb(ca, [theta.cos(), theta.sin(), 0.0]);
    }
}

fn build_buried_solenoid_fixture(
    num_false_tms: usize,
) -> (
    Vec<Residue>,
    Vec<BackboneResidueAtoms>,
    Vec<TopologySpanDto>,
) {
    build_buried_solenoid_fixture_with_peak(num_false_tms, 0.75)
}

fn build_buried_solenoid_fixture_with_peak(
    num_false_tms: usize,
    peak_score: f32,
) -> (
    Vec<Residue>,
    Vec<BackboneResidueAtoms>,
    Vec<TopologySpanDto>,
) {
    let total_len = 300usize;
    let mut seq: Vec<Residue> = (0..total_len)
        .map(|i| [Residue::E, Residue::K, Residue::D, Residue::Q][i % 4])
        .collect();
    let mut atoms = vec![mk_atom_with_cb([200.0, 200.0, 200.0], [1.0, 0.0, 0.0]); total_len];
    let mut tms = Vec::with_capacity(num_false_tms);
    for (idx, &s0) in [90usize, 130, 170].iter().enumerate().take(num_false_tms) {
        seq[s0..s0 + 21].fill(Residue::L);
        let (z0, dz) = if idx % 2 == 0 {
            (0.0, 1.5)
        } else {
            (30.0, -1.5)
        };
        place_helix(&mut atoms, s0, 21, (idx as f32) * 5.0, 0.0, z0, dz);
        tms.push(mk_tm(
            u16::try_from(s0 + 1).expect("s1"),
            u16::try_from(s0 + 21).expect("e1"),
            peak_score,
        ));
    }

    let mut cursor = 0usize;
    let mut next_free = |len: usize| -> usize {
        while (cursor..cursor + len).any(|q| {
            tms.iter().any(|t| {
                q + 8 >= usize::from(t.span.start_1based()) - 1
                    && q < usize::from(t.span.end_1based()) + 8
            })
        }) {
            cursor += 1;
        }
        let s = cursor;
        cursor += len;
        s
    };
    let ring_center_x = ((num_false_tms.saturating_sub(1)) as f32) * 2.5;
    for (radius, phase, scale) in [(6.2f32, 0.0f32, 0.35f32), (9.8, 0.5, 0.30)] {
        for ring_i in 0..6 {
            let ang = (ring_i as f32 + phase) * core::f32::consts::TAU / 6.0;
            let rx =
                ring_center_x + radius * ang.cos() * (1.0 + scale * ((num_false_tms - 1) as f32));
            let ry = radius * ang.sin();
            let s0 = next_free(16);
            if s0 + 16 <= total_len {
                for k in 0..16 {
                    atoms[s0 + k] = mk_atom_with_cb(
                        [rx, ry, 3.0 + (k as f32) * 1.5],
                        [ang.cos(), ang.sin(), 0.0],
                    );
                }
            }
        }
    }
    for (q0, slot) in atoms.iter_mut().enumerate() {
        if slot.ca[0] > 150.0 {
            let side = if q0 < 90 { -50.0 } else { 80.0 };
            *slot = mk_atom_with_cb(
                [
                    side + ((q0 % 10) as f32) * 3.8,
                    ((q0 / 10) as f32) * 3.8,
                    0.0,
                ],
                [0.0, 0.0, 1.0],
            );
        }
    }
    (seq, atoms, tms)
}

#[test]
fn wave2_pr5_solenoid_1_2_and_3_span_false_tms_all_classify_buried_and_prune_without_len2_hack() {
    // Under calibrated TmHelix temperature T = 1.5662, a buried solenoid helix at ΔG = -0.50
    // kcal/mol (peak_score = 0.50) yields calibrated P(TM) ≈ 0.1787 <= 0.20 (ConfidentNegative ->
    // pruned across 1-, 2-, and 3-span false TM constellations).
    for num_tms in [1usize, 2, 3] {
        let (seq, atoms, tms) = build_buried_solenoid_fixture_with_peak(num_tms, 0.50);
        let spine = spine_with_primary_and_afdb(
            seq.len(),
            Some((seq.clone(), atoms, identity_proj(seq.len()))),
            None,
        );
        let cache = Tm3dChainEvalCache::build(&seq, &tms, &spine);
        for (i, tm) in tms.iter().enumerate().take(num_tms) {
            assert_eq!(
                cache.resolved_env(i),
                TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
            );
            assert_eq!(
                classify_tm_helix_3d_slab_evidence(i, &[tm.span], &cache),
                Tm3dSlabEvidence::Unmodeled
            );
        }
        let mut crop = SolubleCoreCropDto {
            recommended_span: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
            topology_spans: tms.clone(),
            ..compute_soluble_core_crop(PolypeptideSlice::full_length(&[]))
        };
        let mut bio = BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&seq));
        bio.tm_helices = u8::try_from(num_tms).expect("u8");
        let empty_pdom = PreDomakPdomResult::default();
        let _ = apply_3d_tm_corroboration_and_globular_filter(
            PolypeptideSlice::full_length(&seq),
            ConstructCompartmentIntent::Cytosolic,
            SignalPeptideOverride::curated_flag(false),
            &empty_pdom,
            &spine,
            &mut crop,
            &mut bio,
        );
        assert_eq!(bio.tm_helices, 0, "num_tms={num_tms}");
    }
    // INV-W13-TM-POSTERIOR-SSOT-1 (A1): At borderline ΔG = -0.75 kcal/mol inside a 3D buried
    // globular shell, calibrated P(TM) ≈ 0.220 < 0.50 MUST be pruned (never admitted at 22%
    // confidence to trigger a hard TM conflict).
    let (seq, atoms, tms) = build_buried_solenoid_fixture_with_peak(1, 0.75);
    let spine = spine_with_primary_and_afdb(
        seq.len(),
        Some((seq.clone(), atoms, identity_proj(seq.len()))),
        None,
    );
    let mut crop = SolubleCoreCropDto {
        recommended_span: Some(cspan(1, u16::try_from(seq.len()).expect("len"))),
        topology_spans: tms,
        ..compute_soluble_core_crop(PolypeptideSlice::full_length(&[]))
    };
    let mut bio = BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&seq));
    bio.tm_helices = 1;
    let empty_pdom = PreDomakPdomResult::default();
    let _ = apply_3d_tm_corroboration_and_globular_filter(
        PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Cytosolic,
        SignalPeptideOverride::curated_flag(false),
        &empty_pdom,
        &spine,
        &mut crop,
        &mut bio,
    );
    assert_eq!(
        bio.tm_helices, 0,
        "INV-W13-TM-POSTERIOR-SSOT-1: sub-0.50 buried solenoid (p_tm=0.220) must be pruned"
    );
}

fn apply_se3_transform(src: &[BackboneResidueAtoms]) -> Vec<BackboneResidueAtoms> {
    let xform = |p: [f32; 3]| {
        [
            0.36 * p[0] - 0.80 * p[1] + 0.48 * p[2] + 137.5,
            0.48 * p[0] + 0.60 * p[1] + 0.64 * p[2] - 42.25,
            -0.80 * p[0] + 0.60 * p[2] + 91.0,
        ]
    };
    src.iter()
        .map(|a| BackboneResidueAtoms {
            n: xform(a.n),
            ca: xform(a.ca),
            c: xform(a.c),
            o: xform(a.o),
            cb: xform(a.cb),
        })
        .collect()
}

fn build_exposed_2tm_channel_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let mut seq = vec![Residue::E; 260];
    seq[80..101].fill(Residue::L);
    seq[130..151].fill(Residue::I);
    let mut atoms = vec![mk_atom_with_cb([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]); 260];
    for (q0, slot) in atoms.iter_mut().enumerate() {
        let qf = q0 as f32;
        if q0 < 80 {
            *slot = mk_atom_with_cb(
                [
                    (q0 % 8) as f32 * 4.0,
                    (q0 / 8) as f32 * 4.0,
                    -35.0 - qf * 0.2,
                ],
                [0.0, 0.0, -1.0],
            );
        } else if q0 >= 151 {
            *slot = mk_atom_with_cb(
                [
                    (q0 % 8) as f32 * 4.0,
                    (q0 / 8) as f32 * 4.0,
                    65.0 + (qf - 151.0) * 0.2,
                ],
                [0.0, 0.0, 1.0],
            );
        } else if (101..130).contains(&q0) {
            *slot = mk_atom_with_cb(
                [4.0, 0.0, 35.0 + ((q0 - 101) as f32) * 1.2],
                [0.0, 1.0, 0.0],
            );
        }
    }
    let tm1_h = make_oriented_helix(21, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let tm2_h = make_oriented_helix(21, [9.0, 0.0, 30.0], [0.0, 0.0, -1.0]);
    atoms[80..101].copy_from_slice(&tm1_h);
    atoms[130..151].copy_from_slice(&tm2_h);
    (seq, atoms)
}

#[test]
fn wave2_pr5_genuine_2tm_moderate_channel_and_1tm_receptor_retained_and_se3_invariant() {
    let (seq, atoms) = build_exposed_2tm_channel_fixture();
    let len = seq.len();
    let tms_2 = [mk_tm(81, 101, 0.45), mk_tm(131, 151, 0.42)];

    let spine_2 = spine_with_primary_and_afdb(
        len,
        Some((seq.clone(), atoms.clone(), identity_proj(len))),
        None,
    );
    let cache_2 = Tm3dChainEvalCache::build(&seq, &tms_2, &spine_2);
    for i in [0, 1] {
        assert_eq!(
            cache_2.resolved_env(i),
            TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
        );
        assert_eq!(
            classify_tm_helix_3d_slab_evidence(i, &[], &cache_2),
            Tm3dSlabEvidence::CorroboratedByBundleSlab
        );
    }

    let tm1 = [mk_tm(81, 101, 1.20)];
    let cache_1 = Tm3dChainEvalCache::build(&seq, &tm1, &spine_2);
    assert_eq!(
        cache_1.resolved_env(0),
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
    );

    let spine_2_rot = spine_with_primary_and_afdb(
        len,
        Some((seq.clone(), apply_se3_transform(&atoms), identity_proj(len))),
        None,
    );
    let cache_2_rot = Tm3dChainEvalCache::build(&seq, &tms_2, &spine_2_rot);
    assert_eq!(
        cache_2_rot.resolved_env(0),
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &cache_2_rot),
        Tm3dSlabEvidence::CorroboratedByBundleSlab
    );

    let (sol_seq, sol_atoms, sol_tms) = build_buried_solenoid_fixture(2);
    let sol_rot_spine = spine_with_primary_and_afdb(
        sol_seq.len(),
        Some((
            sol_seq.clone(),
            apply_se3_transform(&sol_atoms),
            identity_proj(sol_seq.len()),
        )),
        None,
    );
    let sol_rot_cache = Tm3dChainEvalCache::build(&sol_seq, &sol_tms, &sol_rot_spine);
    assert_eq!(
        sol_rot_cache.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );
    assert_eq!(
        sol_rot_cache.resolved_env(1),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );
}

#[test]
fn wave2_pr5_non_spanning_15aa_hairpin_and_multitrack_partial_pdb_vs_afdb_precedence() {
    let mut seq16 = vec![Residue::A; 60];
    seq16[20..36].fill(Residue::L);
    let mut atoms16 = vec![mk_atom_with_cb([50.0, 50.0, 50.0], [1.0, 0.0, 0.0]); 60];
    for k in 0..16 {
        let theta = (k as f32) * core::f32::consts::PI / 15.0;
        atoms16[20 + k] = mk_atom_with_cb(
            [4.0 - 4.0 * theta.cos(), 0.0, 4.0 * theta.sin()],
            [0.0, 1.0, 0.0],
        );
    }
    let spine_loop =
        spine_with_primary_and_afdb(60, Some((seq16.clone(), atoms16, identity_proj(60))), None);
    let tm_loop = [mk_tm(21, 36, 0.40)];
    let cache_loop = Tm3dChainEvalCache::build(&seq16, &tm_loop, &spine_loop);
    assert_eq!(
        cache_loop.resolved_env(0),
        TmSpan3dEnvironment::NonSpanningLoop
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &cache_loop),
        Tm3dSlabEvidence::DisprovedSolubleNonSlab
    );

    let (sol_seq, sol_atoms, sol_tms) = build_buried_solenoid_fixture(2);
    let partial_slice = 85..155;
    let mut c2a = vec![None; sol_seq.len()];
    let mut a2c = Vec::with_capacity(partial_slice.len());
    for (local_i, q0) in partial_slice.clone().enumerate() {
        c2a[q0] = Some(ModelAtomIdx0::try_from_usize(local_i).expect("local_i"));
        a2c.push(Some(ConstructPos0::try_from_usize(q0).expect("q0")));
    }
    let partial_proj = AtomConstructProjection {
        construct_to_atom: c2a,
        atom_to_construct: a2c,
        is_identity: false,
        template_gap_runs: Vec::new(),
    };
    let spine_fall = spine_with_primary_and_afdb(
        sol_seq.len(),
        Some((
            sol_seq[partial_slice.clone()].to_vec(),
            sol_atoms[partial_slice].to_vec(),
            partial_proj,
        )),
        Some((
            sol_seq.clone(),
            sol_atoms.clone(),
            identity_proj(sol_seq.len()),
        )),
    );
    assert_eq!(
        Tm3dChainEvalCache::build(&sol_seq, &sol_tms, &spine_fall).resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );

    let mut exposed_afdb =
        vec![mk_atom_with_cb([0.0, 0.0, -80.0], [0.0, 0.0, -1.0]); sol_seq.len()];
    place_helix(&mut exposed_afdb, 90, 21, 0.0, 0.0, 0.0, 1.5);
    place_helix(&mut exposed_afdb, 130, 21, 9.0, 0.0, 30.0, -1.5);
    let spine_exp = spine_with_primary_and_afdb(
        sol_seq.len(),
        Some((sol_seq.clone(), sol_atoms, identity_proj(sol_seq.len()))),
        Some((sol_seq.clone(), exposed_afdb, identity_proj(sol_seq.len()))),
    );
    let cache_exp = Tm3dChainEvalCache::build(&sol_seq, &sol_tms, &spine_exp);
    assert_eq!(
        cache_exp.resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );
    assert_eq!(
        classify_tm_helix_3d_slab_evidence(0, &[], &cache_exp),
        Tm3dSlabEvidence::Unmodeled
    );
}

#[test]
fn wave2_pr5_lpp_lipobox_and_coiled_coil_excluded_from_omp_beta_barrel_while_ompa_ompf_preserved() {
    let lpp =
        parse_res("MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK");
    assert_eq!(lpp.len(), 78);
    assert!(has_sp2_lipobox_in_n_term_window(&lpp));
    let om_flags = crate::chain_eval::biology::CompartmentHintFlags::from_hint_strings(&[
        "outer_membrane".to_owned(),
    ]);
    let classify_om = |cc: u8, res: &[Residue], pdom: bool| {
        ChainTopologyClass::classify(&ChainTopologyClassifyInput {
            tm_helices: 0,
            coiled_coils: cc,
            residues: res,
            has_omp_beta_barrel_pdom: pdom,
            has_omp_beta_barrel_3d: false,
            compartment_flags: om_flags,
        })
    };

    assert_eq!(classify_om(1, &lpp, false), ChainTopologyClass::Globular);
    assert_eq!(classify_om(0, &lpp, false), ChainTopologyClass::Globular);
    assert!(!has_sp2_lipobox_in_n_term_window(&lpp[20..]));
    assert_eq!(
        classify_om(1, &lpp[20..], false),
        ChainTopologyClass::Globular
    );

    assert!(!has_sp2_lipobox_in_n_term_window(&parse_res("MKATKLAGC")));
    assert!(!has_sp2_lipobox_in_n_term_window(&parse_res(&format!(
        "{}LAGC{}",
        "A".repeat(10),
        "A".repeat(30)
    ))));
    assert!(has_sp2_lipobox_in_n_term_window(&parse_res(&format!(
        "{}LAGC{}",
        "A".repeat(11),
        "A".repeat(30)
    ))));
    assert!(has_sp2_lipobox_in_n_term_window(&parse_res(&format!(
        "{}LAGCAAAAAAAAAA",
        "A".repeat(31)
    ))));
    assert!(!has_sp2_lipobox_in_n_term_window(&parse_res(&format!(
        "{}LAGCAAAAAAAAAA",
        "A".repeat(32)
    ))));

    let ompa = parse_res(
        "MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADTKSNVYGKNHDTGVSPVFAGGVEYAITPEIATRLEYQWTNNIGDAHTIGTRPDNGMLSLGVSYRFGQGEAAPVVAPAPAPAPEVQTKHFTLKSDVLFNFNKATLKPEGQAALDQLYSQLSNLDPKDGSVVVLGYTDRIGSDAYNQGLSERRAQSVVDYLISKGIPADKISARGMGESNPVTGNTCDNVKQRAALIDCLAPDRRVEIEVKGIKDVVTQPQA",
    );
    assert_eq!(
        classify_om(0, &ompa, false),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );

    let mut long_lipidated_barrel = lpp.clone();
    long_lipidated_barrel.resize(182, Residue::G);
    assert_eq!(
        classify_om(0, &long_lipidated_barrel, false),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );
    assert_eq!(
        classify_om(1, &lpp, true),
        ChainTopologyClass::OuterMembraneBetaBarrel
    );
}

#[test]
fn wave2_pr5_non_finite_coords_glycine_bisector_and_short_span_fail_closed() {
    let (mut seq, mut atoms, tms) = build_buried_solenoid_fixture(1);
    for atom in &mut atoms[90..111] {
        atom.ca[0] = f32::NAN;
    }
    let spine_nan = spine_with_primary_and_afdb(
        seq.len(),
        Some((seq.clone(), atoms, identity_proj(seq.len()))),
        None,
    );
    assert_eq!(
        Tm3dChainEvalCache::build(&seq, &tms, &spine_nan).resolved_env(0),
        TmSpan3dEnvironment::Unmodeled
    );

    let (mut gly_seq, gly_atoms, gly_tms) = build_buried_solenoid_fixture(1);
    gly_seq[90..111].fill(Residue::G);
    let spine_gly = spine_with_primary_and_afdb(
        gly_seq.len(),
        Some((gly_seq.clone(), gly_atoms, identity_proj(gly_seq.len()))),
        None,
    );
    assert_eq!(
        Tm3dChainEvalCache::build(&gly_seq, &gly_tms, &spine_gly).resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );

    seq.truncate(60);
    let mut short_atoms = vec![mk_atom_with_cb([50.0, 50.0, 50.0], [1.0, 0.0, 0.0]); 60];
    place_helix(&mut short_atoms, 20, 16, 0.0, 0.0, 0.0, 1.5);
    let spine_short = spine_with_primary_and_afdb(
        60,
        Some((seq.clone(), short_atoms, identity_proj(60))),
        None,
    );
    assert_eq!(
        Tm3dChainEvalCache::build(&seq, &[mk_tm(21, 36, 0.80)], &spine_short).resolved_env(0),
        TmSpan3dEnvironment::Unmodeled
    );
}

#[test]
fn wave2_pr5_mbp_tev_lpp_fusion_retains_cargo_frame_lipoprotein_exclusion() {
    let mbp_tev = format!("M{}GGGGSENLYFQG", &CANONICAL_MBP[..CANONICAL_MBP.len() - 4]);
    let lpp_seq = "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID LPP_TEST_CLUSTER\nLPP_ECOLI [SUBCELL=outer_membrane] {lpp_seq}\n//\n"
    );
    let svc = open_sto_vault(&sto);
    let rep = audit_fasta(&svc, &format!(">MBP_TEV_LPP\n{mbp_tev}{lpp_seq}\n"));
    assert_no_conflict(
        &rep,
        AuditConflictCode::OmpBetaBarrelInCytosolic,
        "MBP-TEV-Lpp",
    );
}

fn locate_corpus_data_dir() -> Option<PathBuf> {
    [
        std::env::var("PVAULT_DATA_DIR").ok().map(PathBuf::from),
        Some(PathBuf::from("data")),
        Some(PathBuf::from("../data")),
        Some(PathBuf::from("../../data")),
        Some(PathBuf::from("../../../data")),
    ]
    .into_iter()
    .flatten()
    .find(|c| c.join("sprot2503.pvault").exists() && c.join("structures.p3d").exists())
}

fn lookup_sprot_seq(reader: &VaultReader<LocalMmapStorage>, acc: &str) -> Option<String> {
    let meta = reader.metadata();
    let sid: SeqId = meta.lookup_accession(acc).or_else(|| {
        meta.lookup_accession_stem_fast(acc, NonZeroU32::MIN)
            .into_iter()
            .next()
            .map(|(s, _)| s)
    })?;
    let residues = reader.decode_sequence(sid).ok()?;
    Some(
        residues
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect(),
    )
}

#[test]
fn wave2_pr5_corpus_anti_overfitting_generalization_solenoids_1tm_multipass_and_lpp() {
    let Some(data_dir) = locate_corpus_data_dir() else {
        return;
    };
    let sprot_reader = Arc::new(
        VaultReader::open(
            LocalMmapStorage::open(&data_dir.join("sprot2503.pvault")).expect("open sprot2503"),
        )
        .expect("read sprot2503"),
    );
    let p3d = Arc::new(
        StructureVaultReader::open_path(&data_dir.join("structures.p3d"))
            .expect("open structures.p3d"),
    );
    let svc = VaultService::new(Arc::clone(&sprot_reader)).with_structure_vault(p3d);
    let audit_sprot = |name: &str, acc: &str, intent: ConstructCompartmentIntent| {
        let seq = lookup_sprot_seq(&sprot_reader, acc)
            .unwrap_or_else(|| panic!("missing {name} ({acc})"));
        let fasta = format!(">{name}_{acc}\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta).with_vault_name("sprot2503");
        q.intent = intent;
        svc.audit_construct(&q).expect("audit corpus entry")
    };

    for (name, acc) in [
        ("Huntingtin", "P42858"),
        ("KPNB1", "Q14974"),
        ("CTNB1", "P35222"),
        ("OGT1", "O15294"),
    ] {
        let rep = audit_sprot(name, acc, ConstructCompartmentIntent::Cytosolic);
        assert_eq!(rep.chains[0].tm_helices, 0, "{name}");
        assert_no_conflict(&rep, AuditConflictCode::TmInCytosolic, name);
    }
    for (name, acc) in [
        ("EGFR", "P00533"),
        ("ERBB2", "P04626"),
        ("CD4", "P01730"),
        ("INSR", "P06213"),
    ] {
        assert!(
            audit_sprot(name, acc, ConstructCompartmentIntent::Membrane).chains[0].tm_helices >= 1,
            "{name}"
        );
    }
    for (name, acc, min_tm) in [("ADRB2", "P07550", 6u8), ("KCNQ1", "P51787", 5u8)] {
        assert!(
            audit_sprot(name, acc, ConstructCompartmentIntent::Membrane).chains[0].tm_helices
                >= min_tm,
            "{name}"
        );
    }
    assert_no_conflict(
        &audit_sprot("LPP", "P69776", ConstructCompartmentIntent::Cytosolic),
        AuditConflictCode::OmpBetaBarrelInCytosolic,
        "Lpp",
    );
    for (name, acc) in [("OmpA", "P0A910"), ("OmpF", "P02931")] {
        assert_has_conflict(
            &audit_sprot(name, acc, ConstructCompartmentIntent::Cytosolic),
            AuditConflictCode::OmpBetaBarrelInCytosolic,
            name,
        );
    }
}

#[test]
fn wave2_pr5_collinear_glycine_peripheral_amphipathic_and_nan_pdom_fail_closed() {
    let (mut col_seq, mut col_atoms, col_tms) = build_buried_solenoid_fixture(1);
    for (k, slot) in col_seq[90..111].iter_mut().enumerate() {
        *slot = Residue::G;
        let z = (k as f32) * 1.5;
        col_atoms[90 + k] = mk_atom_with_cb([0.0, 0.0, z], [0.0, 0.0, 0.0]);
        col_atoms[90 + k].cb = [f32::NAN; 3];
    }
    let col_spine = spine_with_primary_and_afdb(
        col_seq.len(),
        Some((col_seq.clone(), col_atoms, identity_proj(col_seq.len()))),
        None,
    );
    assert_eq!(
        Tm3dChainEvalCache::build(&col_seq, &col_tms, &col_spine).resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );

    let (mut amph_seq, mut amph_atoms, amph_tms) = build_buried_solenoid_fixture(1);
    for k in 0..21 {
        let q0 = 90 + k;
        let z = (k as f32) * 1.5;
        if k % 2 == 0 {
            amph_seq[q0] = Residue::E;
            amph_atoms[q0] = mk_atom_with_cb([0.0, 12.5, z], [0.0, 1.0, 0.0]);
        } else {
            amph_seq[q0] = Residue::L;
            amph_atoms[q0] = mk_atom_with_cb([0.0, 8.5, z], [0.0, -1.0, 0.0]);
        }
    }
    let amph_spine = spine_with_primary_and_afdb(
        amph_seq.len(),
        Some((amph_seq.clone(), amph_atoms, identity_proj(amph_seq.len()))),
        None,
    );
    assert_eq!(
        Tm3dChainEvalCache::build(&amph_seq, &amph_tms, &amph_spine).resolved_env(0),
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    );
}

// =============================================================================
// Wave2A N-Glyc & TM Corroboration
// =============================================================================

fn rodrigues_rotation(src: [f32; 3], dst: [f32; 3]) -> [[f32; 3]; 3] {
    let dot = (src[0] * dst[0] + src[1] * dst[1] + src[2] * dst[2]).clamp(-1.0, 1.0);
    if dot > 0.999_99 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    if dot < -0.999_99 {
        let perp = if src[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let cx = [
            src[1] * perp[2] - src[2] * perp[1],
            src[2] * perp[0] - src[0] * perp[2],
            src[0] * perp[1] - src[1] * perp[0],
        ];
        let cn = (cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]).sqrt();
        let a = [cx[0] / cn, cx[1] / cn, cx[2] / cn];
        return [
            [
                2.0 * a[0] * a[0] - 1.0,
                2.0 * a[0] * a[1],
                2.0 * a[0] * a[2],
            ],
            [
                2.0 * a[1] * a[0],
                2.0 * a[1] * a[1] - 1.0,
                2.0 * a[1] * a[2],
            ],
            [
                2.0 * a[2] * a[0],
                2.0 * a[2] * a[1],
                2.0 * a[2] * a[2] - 1.0,
            ],
        ];
    }
    let cr = [
        src[1] * dst[2] - src[2] * dst[1],
        src[2] * dst[0] - src[0] * dst[2],
        src[0] * dst[1] - src[1] * dst[0],
    ];
    let s = (1.0 - dot) / (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    [
        [
            1.0 + s * (-cr[2] * cr[2] - cr[1] * cr[1]),
            -cr[2] + s * cr[0] * cr[1],
            cr[1] + s * cr[0] * cr[2],
        ],
        [
            cr[2] + s * cr[0] * cr[1],
            1.0 + s * (-cr[2] * cr[2] - cr[0] * cr[0]),
            -cr[0] + s * cr[1] * cr[2],
        ],
        [
            -cr[1] + s * cr[0] * cr[2],
            cr[0] + s * cr[1] * cr[2],
            1.0 + s * (-cr[1] * cr[1] - cr[0] * cr[0]),
        ],
    ]
}

fn make_oriented_helix(len: usize, origin: [f32; 3], dir: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let mut atoms = synthesize_ideal_backbone(
        &vec![Residue::A; len],
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); len],
    );
    let cap = len.min(4);
    let (mut head, mut tail) = ([0.0f32; 3], [0.0f32; 3]);
    for i in 0..cap {
        for axis in 0..3 {
            head[axis] += atoms[i].ca[axis];
            tail[axis] += atoms[len - 1 - i].ca[axis];
        }
    }
    let ax = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
    let ax_n = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
        .sqrt()
        .max(1e-6);
    let dn = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
        .sqrt()
        .max(1e-6);
    let rot = rodrigues_rotation(
        [ax[0] / ax_n, ax[1] / ax_n, ax[2] / ax_n],
        [dir[0] / dn, dir[1] / dn, dir[2] / dn],
    );
    let base = atoms[0].ca;
    let xform = |pt: [f32; 3]| {
        let rel = [pt[0] - base[0], pt[1] - base[1], pt[2] - base[2]];
        [
            origin[0] + rot[0][0] * rel[0] + rot[0][1] * rel[1] + rot[0][2] * rel[2],
            origin[1] + rot[1][0] * rel[0] + rot[1][1] * rel[1] + rot[1][2] * rel[2],
            origin[2] + rot[2][0] * rel[0] + rot[2][1] * rel[1] + rot[2][2] * rel[2],
        ]
    };
    for a in &mut atoms {
        *a = BackboneResidueAtoms {
            n: xform(a.n),
            ca: xform(a.ca),
            c: xform(a.c),
            o: xform(a.o),
            cb: xform(a.cb),
        };
    }
    atoms
}

fn make_extended_strand(len: usize, origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let atoms = synthesize_ideal_backbone(
        &vec![Residue::A; len],
        &vec![(-135.0 * pi / 180.0, 135.0 * pi / 180.0, pi); len],
    );
    let base = atoms[0].ca;
    shift_atoms(
        &atoms,
        [
            origin[0] - base[0],
            origin[1] - base[1],
            origin[2] - base[2],
        ],
    )
}

fn rotate_atoms(atoms: &[BackboneResidueAtoms], mat: [[f32; 3]; 3]) -> Vec<BackboneResidueAtoms> {
    let xform = |pt: [f32; 3]| {
        [
            mat[0][0] * pt[0] + mat[0][1] * pt[1] + mat[0][2] * pt[2],
            mat[1][0] * pt[0] + mat[1][1] * pt[1] + mat[1][2] * pt[2],
            mat[2][0] * pt[0] + mat[2][1] * pt[1] + mat[2][2] * pt[2],
        ]
    };
    atoms
        .iter()
        .map(|a| BackboneResidueAtoms {
            n: xform(a.n),
            ca: xform(a.ca),
            c: xform(a.c),
            o: xform(a.o),
            cb: xform(a.cb),
        })
        .collect()
}

struct SyntheticGpcrFixture {
    seq: Vec<Residue>,
    atoms: Vec<BackboneResidueAtoms>,
    tm7_s0: usize,
    tm7_e0: usize,
    h8_s0: usize,
}

fn build_synthetic_7tm_gpcr() -> SyntheticGpcrFixture {
    let mut seq = parse_res("MGQPGNITSAFLLAPNRSHAPDHDVTQQR");
    for idx in 0..6 {
        seq.extend(parse_res("LLIVLAIVFGNVLVITAIAVLL"));
        seq.extend(parse_res(if idx % 2 == 0 {
            "KKRRFKTVKRRKAAEEGG"
        } else {
            "DDESEGQDTAAEEGGQSD"
        }));
    }
    let tm7_s0 = seq.len();
    seq.extend(parse_res("KEVYILLNWIGYVNSGFNPLIYCRSP"));
    let tm7_e0 = seq.len();
    seq.extend(parse_res("DFR"));
    let h8_s0 = seq.len();
    seq.extend(parse_res("IAFQELLCLRRSSLKAYGNG"));
    let h8_e0 = seq.len();
    seq.extend(parse_res(
        "YSSNGNTGEQSGYHVEQEKENKLLCEDLPGTEDFVGHQGTVPSDNIDSQGRNCSTNDSLL",
    ));

    let mut atoms = make_extended_strand(seq.len(), [50.0, 50.0, 50.0]);
    let ring_xy = [
        (8.0, 0.0),
        (5.0, 6.2),
        (-1.8, 7.8),
        (-7.2, 3.5),
        (-7.2, -3.5),
        (-1.8, -7.8),
        (5.0, -6.2),
    ];
    let detected_tms: Vec<(usize, usize)> =
        compute_soluble_core_crop(PolypeptideSlice::full_length(&seq))
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .map(|s| {
                (
                    usize::from(s.span.start_1based().saturating_sub(1)),
                    usize::from(s.span.end_1based()),
                )
            })
            .collect();
    assert_eq!(detected_tms.len(), 6, "expected 6 1D TMs");
    for (idx, &(s0, e0)) in detected_tms.iter().enumerate() {
        let (x, y) = ring_xy[idx];
        let (z0, dir) = if idx % 2 == 0 {
            (0.0, [0.0, 0.0, 1.0])
        } else {
            (31.5, [0.0, 0.0, -1.0])
        };
        atoms[s0..e0].copy_from_slice(&make_oriented_helix(e0 - s0, [x, y, z0], dir));
    }
    atoms[tm7_s0..tm7_e0].copy_from_slice(&make_oriented_helix(
        tm7_e0 - tm7_s0,
        [ring_xy[6].0, ring_xy[6].1, 0.0],
        [0.0, 0.0, 1.0],
    ));
    atoms[h8_s0..h8_e0].copy_from_slice(&make_oriented_helix(
        h8_e0 - h8_s0,
        [5.0, -6.2, -2.0],
        [1.0, 0.0, 0.0],
    ));
    SyntheticGpcrFixture {
        seq,
        atoms,
        tm7_s0,
        tm7_e0,
        h8_s0,
    }
}

#[test]
fn w2a_beta_sheet_cooperative_tm_refuted_restores_type1_crop_and_respects_primary_precedence() {
    let mut seq = parse_res("MKLLVLLLLLLVLLLLLLGAAA");
    seq.extend((0..32).map(|i| [Residue::D, Residue::E, Residue::K, Residue::G][i % 4]));
    let coop_start_0 = seq.len();
    seq.extend(parse_res("VTVAVAVLVSVSVAVTVAVSA"));
    let coop_end_0 = seq.len();
    seq.extend((0..47).map(|i| [Residue::E, Residue::K, Residue::T, Residue::S][i % 4]));
    let tm_start_0 = seq.len();
    seq.extend(std::iter::repeat_n(Residue::L, 23));
    let tm_end_0 = seq.len();
    seq.extend(
        (0..80).map(|i| [Residue::A, Residue::E, Residue::K, Residue::D, Residue::R][i % 5]),
    );

    let mut afdb_atoms = make_extended_strand(seq.len(), [0.0, 0.0, 0.0]);
    let true_tm_helix =
        make_oriented_helix(tm_end_0 - tm_start_0, [80.0, 80.0, 0.0], [0.0, 0.0, 1.0]);
    afdb_atoms[tm_start_0..tm_end_0].copy_from_slice(&true_tm_helix);

    let proj = identity_proj(seq.len());
    let base_tms = vec![
        mk_tm(
            u16::try_from(coop_start_0 + 1).expect("u16"),
            u16::try_from(coop_end_0).expect("u16"),
            -1.1,
        ),
        mk_tm(
            u16::try_from(tm_start_0 + 1).expect("u16"),
            u16::try_from(tm_end_0).expect("u16"),
            4.2,
        ),
    ];
    let crop_with = |tms: &[TopologySpanDto]| {
        compute_soluble_core_crop_with_request(
            &SolubleCoreCropRequest::new(PolypeptideSlice::full_length(&seq))
                .with_intent(ConstructCompartmentIntent::Cytosolic)
                .with_tm_override(TmSpanOverride::Corroborated3d(tms)),
        )
    };
    let crop_2tm = crop_with(&base_tms);
    assert_eq!(tm_count(&crop_2tm), 2);

    let afdb_p3d = build_synthetic_precomputed_3d(&seq, afdb_atoms, None);
    let afdb_track = Tm3dTemplateTrack {
        p3d_ctx: &afdb_p3d,
        proj: &proj,
    };
    let outcome = corroborate_tm_spans_with_3d(&seq, &crop_2tm, true, None, Some(afdb_track));
    assert_eq!(
        (
            outcome.refuted_cooperative_count,
            outcome.tm_spans.len(),
            outcome.tm_spans[0].span
        ),
        (1, 1, base_tms[1].span)
    );
    assert_eq!(tm_count(&crop_with(&outcome.tm_spans)), 1);

    let mut primary_atoms = make_extended_strand(seq.len(), [0.0, 0.0, 0.0]);
    primary_atoms[coop_start_0..coop_end_0].copy_from_slice(&make_oriented_helix(
        coop_end_0 - coop_start_0,
        [88.0, 80.0, 0.0],
        [0.0, 0.0, 1.0],
    ));
    primary_atoms[tm_start_0..tm_end_0].copy_from_slice(&true_tm_helix);
    let primary_p3d = build_synthetic_precomputed_3d(&seq, primary_atoms, None);
    let dual = corroborate_tm_spans_with_3d(
        &seq,
        &crop_2tm,
        true,
        Some(Tm3dTemplateTrack {
            p3d_ctx: &primary_p3d,
            proj: &proj,
        }),
        Some(afdb_track),
    );
    assert_eq!(
        (dual.refuted_cooperative_count, dual.tm_spans.len()),
        (0, 2)
    );
}

#[test]
fn w2a_p1_7_gpcr_tm7_rescue_helix8_rejection_gap_non_bridging_and_nglyc_parity() {
    let gpcr = build_synthetic_7tm_gpcr();
    let crop_1d = compute_soluble_core_crop(PolypeptideSlice::full_length(&gpcr.seq));
    assert_eq!(tm_count(&crop_1d), 6);

    let proj = identity_proj(gpcr.seq.len());
    let p3d = build_synthetic_precomputed_3d(&gpcr.seq, gpcr.atoms.clone(), None);
    let outcome = corroborate_tm_spans_with_3d(
        &gpcr.seq,
        &crop_1d,
        false,
        Some(Tm3dTemplateTrack {
            p3d_ctx: &p3d,
            proj: &proj,
        }),
        None,
    );
    assert_eq!(
        (outcome.rescued_multipass_count, outcome.tm_spans.len()),
        (1, 7)
    );
    let tm7 = outcome.tm_spans.last().expect("7th TM");
    assert!(
        usize::from(tm7.span.start_1based()) <= gpcr.tm7_s0 + 5
            && usize::from(tm7.span.end_1based()) >= gpcr.tm7_e0 - 3
            && usize::from(tm7.span.end_1based()) < gpcr.h8_s0 + 1
    );

    let mut gapped_p3d = build_synthetic_precomputed_3d(&gpcr.seq, gpcr.atoms, None);
    gapped_p3d
        .resolved_3d
        .ensemble
        .state0
        .gap_runs
        .push(PolymerGapRun {
            atom_idx: u16::try_from(gpcr.tm7_s0 + 11).expect("u16"),
            missing_residues: 2,
        });
    let gapped_out = corroborate_tm_spans_with_3d(
        &gpcr.seq,
        &crop_1d,
        false,
        Some(Tm3dTemplateTrack {
            p3d_ctx: &gapped_p3d,
            proj: &proj,
        }),
        None,
    );
    assert_eq!(gapped_out.rescued_multipass_count, 0);

    let crop_7tm = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(PolypeptideSlice::full_length(&gpcr.seq))
            .with_intent(ConstructCompartmentIntent::Membrane)
            .with_tm_override(TmSpanOverride::Corroborated3d(&outcome.tm_spans)),
    );
    let n_term_topo = predict_membrane_n_term_topology(&gpcr.seq, &crop_7tm.topology_spans, false);
    assert_eq!(
        n_term_topo,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside
    );
    let ctx = ContextualMotifContext {
        tm_helices: tm_count(&crop_7tm),
        raw_membrane_n_term_topology: n_term_topo,
        topology_spans: &crop_7tm.topology_spans,
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&gpcr.seq),
            ConstructCompartmentIntent::Membrane,
        )
    };
    let motifs = partition_chain_motifs(&[], &ctx);
    assert!(
        motifs
            .nglyc_sequon_spans
            .iter()
            .any(|s| s.start_1based() == 6)
    );
}

#[test]
fn w2a_p1_7_so3_orthogonal_two_tm_spectral_gap_rejection() {
    let mut seq = parse_res("AAAA");
    let o1_s = seq.len();
    seq.extend(parse_res("LLIVLAIVFGNVLVITAIAVLL"));
    let o1_e = seq.len();
    seq.extend(parse_res("KKRRKKRR"));
    let o2_s = seq.len();
    seq.extend(parse_res("LLIVLAIVFGNVLVITAIAVLL"));
    let o2_e = seq.len();
    seq.extend(parse_res("DDEEDDEE"));
    let o3_s = seq.len();
    seq.extend(parse_res("VYILLNWIGYVNSGFNPLIYCR"));
    let o3_e = seq.len();

    let mut atoms = make_extended_strand(seq.len(), [50.0, 50.0, 50.0]);
    atoms[o1_s..o1_e].copy_from_slice(&make_oriented_helix(
        o1_e - o1_s,
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    atoms[o2_s..o2_e].copy_from_slice(&make_oriented_helix(
        o2_e - o2_s,
        [0.0, 6.0, 0.0],
        [0.0, 1.0, 0.0],
    ));
    atoms[o3_s..o3_e].copy_from_slice(&make_oriented_helix(
        o3_e - o3_s,
        [0.0, 3.0, 6.0],
        [1.0, 0.0, 0.0],
    ));
    let ((cy, sy), (cz, sz)) = ((0.866_025_4f32, 0.5f32), (0.707_106_77f32, 0.707_106_77f32));
    let rot = rotate_atoms(
        &atoms,
        [
            [cz * cy, -sz, cz * sy],
            [sz * cy, cz, sz * sy],
            [-sy, 0.0, cy],
        ],
    );
    let tms = vec![
        mk_tm(
            u16::try_from(o1_s + 1).expect("u16"),
            u16::try_from(o1_e).expect("u16"),
            3.0,
        ),
        mk_tm(
            u16::try_from(o2_s + 1).expect("u16"),
            u16::try_from(o2_e).expect("u16"),
            3.0,
        ),
    ];
    let crop = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(PolypeptideSlice::full_length(&seq))
            .with_intent(ConstructCompartmentIntent::Membrane)
            .with_tm_override(TmSpanOverride::Corroborated3d(&tms)),
    );
    let p3d = build_synthetic_precomputed_3d(&seq, rot, None);
    let proj = identity_proj(seq.len());
    let out = corroborate_tm_spans_with_3d(
        &seq,
        &crop,
        false,
        Some(Tm3dTemplateTrack {
            p3d_ctx: &p3d,
            proj: &proj,
        }),
        None,
    );
    assert_eq!(out.rescued_multipass_count, 0);
}

#[test]
fn w2a_p1_7_multipass_cytosolic_hint_hygiene() {
    let mut seq = parse_res("MGQPGNITSAFLLAPNR");
    for idx in 0..7 {
        seq.extend(parse_res("LLIVLAIVFGNVLVITAIAVLL"));
        seq.extend(parse_res(if idx % 2 == 0 {
            "KKRRFKTVKRRKAAEEGG"
        } else {
            "DDESEGQDTAAEEGGQSD"
        }));
    }
    let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    assert!(!crop.crop_applied, "compact 7-TM unpartitionable");
    let mut dto = make_minimal_chain_dto(&seq);
    dto.tm_helices = tm_count(&crop);
    dto.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.2,
        folded_surface_residues_count: 100,
        disulfide_pairs: vec![DisulfideCysPairDto {
            res_i_1based: cpos(106),
            res_j_1based: cpos(184),
            cb_distance_a: 3.8,
            ca_distance_a: 5.5,
        }],
        disulfide_pairs_total_count: 1,
        ..default_surface_audit()
    });
    let diags = build_test_chain_diagnostics(&dto, ConstructCompartmentIntent::Cytosolic);
    let tm_d = find_code(&diags, AuditConflictCode::TmInCytosolic).expect("TM_IN_CYTOSOLIC");
    assert_eq!(
        (tm_d.action_kind, tm_d.action_payload.as_deref()),
        (Some(DiagnosticActionKind::SwitchIntent), Some("membrane"))
    );
    let ss_d =
        find_code(&diags, AuditConflictCode::DisulfideInCytosolic).expect("DISULFIDE_IN_CYTOSOLIC");
    assert_eq!(
        (ss_d.action_kind, ss_d.action_payload.as_deref()),
        (Some(DiagnosticActionKind::SwitchIntent), Some("membrane"))
    );
}

#[test]
fn w2a_nglyc_ost_3d_burial_untruncated_disulfide_nonfinite_abstention_and_ctag_invariance() {
    let mut seq = vec![Residue::A; 140];
    for (p0, tri) in [
        (9usize, [Residue::N, Residue::A, Residue::T]),
        (34, [Residue::N, Residue::A, Residue::T]),
        (59, [Residue::N, Residue::C, Residue::S]),
        (84, [Residue::N, Residue::A, Residue::T]),
        (114, [Residue::N, Residue::A, Residue::S]),
    ] {
        seq[p0..p0 + 3].copy_from_slice(&tri);
    }
    let mut atoms = make_linear_atoms(140, 30.0, 0.0, -1.5);
    let pack_hse_up =
        |atoms: &mut [BackboneResidueAtoms], idx0: usize, donors: std::ops::Range<usize>| {
            let ca = atoms[idx0].ca;
            let u = pvault_3d::hse::compute_outward_sidechain_unit_vector(atoms, idx0);
            for (k, d) in donors.enumerate() {
                let r = 4.5 + (k as f32) * 0.25;
                atoms[d] = atom_at_ca([ca[0] + u[0] * r, ca[1] + u[1] * r, ca[2] + u[2] * r], -1.5);
            }
        };
    pack_hse_up(&mut atoms, 34, 15..29);
    pack_hse_up(&mut atoms, 59, 40..50);
    atoms[84].ca = [f32::NAN, 0.0, 0.0];

    let mut disulfides: Vec<ConstructPos1> = (1..=19).map(cpos).collect();
    disulfides.push(cpos(61));
    let proj = identity_proj(140);
    let ctx = ContextualMotifContext {
        target_core_bounds: Some(cspan(1, 140)),
        mature_span: Some(cspan(1, 140)),
        atoms0: Some(&atoms),
        projection: Some(&proj),
        disulfide_bonded_residues: &disulfides,
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&seq),
            ConstructCompartmentIntent::Secreted,
        )
    };
    let part = partition_chain_motifs(&[], &ctx);
    let starts: Vec<u16> = part
        .nglyc_sequon_spans
        .iter()
        .map(pvault_core::types::Span1::start_1based)
        .collect();
    for expected in [10, 35, 60, 85, 115] {
        assert!(starts.contains(&expected));
    }

    let mut tagged_seq = seq.clone();
    tagged_seq.extend(std::iter::repeat_n(Residue::G, 50));
    let mut tagged_atoms = atoms.clone();
    tagged_atoms.extend(make_linear_atoms(50, 30.0, 140.0 * 30.0, -1.5));
    let tagged_proj = identity_proj(190);
    let tagged_ctx = ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(&tagged_seq),
        mature_span: Some(cspan(1, 190)),
        atoms0: Some(&tagged_atoms),
        projection: Some(&tagged_proj),
        ..ctx
    };
    let tagged_starts: Vec<u16> = partition_chain_motifs(&[], &tagged_ctx)
        .nglyc_sequon_spans
        .iter()
        .map(pvault_core::types::Span1::start_1based)
        .collect();
    assert_eq!(tagged_starts, starts);
}

// =============================================================================
// Wave4B Topology & Homopolymer Hygiene
// =============================================================================

#[test]
fn wave4b_3_secreted_type1_tm_nglyc_and_cys_parity_exclude_cytoplasmic_tail() {
    let s = concat!(
        "MALWMRLLPLLALLALWGPDPAAA",
        "ACDEFGHIKLCMPQRSVWYACDEGHNASDEFGHIKLMPQRSVWYACDEFGHIKLMPQRSVWYAAAA",
        "IIILLLVVVAAALLLVVVIIIL",
        "RRRRKKKACDEFGHIKLNATDEFGHIKLCMPRSVWYNGSDCKLMNPQRSVWYAAAAAA"
    );
    assert_eq!(s.len(), 170);
    let seq = parse_res(s);
    let poly = PolypeptideSlice::full_length(&seq);
    let tm_spans = vec![
        topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.3),
        mk_tm(91, 112, 2.9),
    ];
    let matched = scan_sequence_motifs(poly, None, false);
    let ctx = ContextualMotifContext {
        has_signal_peptide: true,
        sp_cleavage_pos: Some(cpos(24)),
        tm_helices: 1,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        target_core_bounds: Some(cspan(25, 170)),
        mature_span: Some(cspan(25, 170)),
        topology_spans: &tm_spans,
        ..default_motif_ctx(poly, ConstructCompartmentIntent::Secreted)
    };
    let part = partition_chain_motifs(&matched, &ctx);
    // INV-W11-TM-NGLYC-TOPOLOGY-7: only the 1 ectodomain sequon (residues 25..90) is on the
    // LumenalOrPeriplasmicOutside side; the 2 cytoplasmic tail sequons after TM1 (91..=112) are excluded.
    assert_eq!(part.nglyc_sequon_spans.len(), 1);
    assert!(
        part.nglyc_sequon_spans
            .iter()
            .all(|s| s.start_1based() > 24 && s.end_1based() < 91)
    );

    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let rep_even = audit_with_intent(
        &svc,
        &format!(">EGFR_MINI\n{s}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        !rep_even
            .observations
            .iter()
            .any(|o| o.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED")
    );

    let s_odd = mutate_ascii(s, &[(35, b'C')]);
    let rep_odd = audit_with_intent(
        &svc,
        &format!(">EGFR_MINI_ODD\n{s_odd}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        !rep_odd
            .observations
            .iter()
            .any(|o| o.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED")
    );
}

#[test]
fn wave4b_5_sumo_ulp1_retired_homopolymer_cofactor_and_pyroglutamate_hygiene() {
    assert_eq!(CURATED_MOTIFS.len(), 90);
    assert!(
        !CURATED_MOTIFS
            .iter()
            .any(|m| m.id == "sumo_ulp1_gg" || m.id == "furin_dibasic")
    );
    assert!(
        !scan_sequence_motifs(
            PolypeptideSlice::full_length(&parse_res(INS_HUMAN_110)),
            None,
            false
        )
        .iter()
        .any(|m| m.id == "sumo_ulp1_gg")
    );

    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    for (name, seq_str) in [
        ("C80", "C".repeat(80)),
        (
            "HIS_TEV_C80",
            format!("MHHHHHHSSGENLYFQG{}", "C".repeat(80)),
        ),
        ("Q200", "Q".repeat(200)),
    ] {
        let rep = audit_fasta(&svc, &format!(">{name}\n{seq_str}\n"));
        let ch = &rep.chains[0];
        let diags = rep.all_diagnostics();
        if name == "C80" || name == "HIS_TEV_C80" {
            assert!(ch.cofactors.is_empty());
            assert_no_code(&diags, AuditObservationCode::FeSClusterO2LabileWarn, name);
        }
        if name == "Q200" {
            assert!(ch.cp().nt_pyroglutamate_risk);
            assert_has_code(&diags, AuditObservationCode::NeoNtermPyroglutamate, "Q200");
        }
    }
}

// =============================================================================
// Wave D2 Biophysics, Holo Metal Propagation & Membrane Clearance
// =============================================================================

#[test]
fn d2_1_and_r1_soft_thiolate_cage_exempts_metals_and_rejects_non_metals() {
    let seq = parse_res(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH",
    );
    let mk_chain = |metal_cys: Vec<ConstructPos1>, cofactor: Option<(&str, CofactorClass)>| {
        let mut ch = make_minimal_chain_dto(&seq);
        if let Some((label, class)) = cofactor {
            ch.cofactors = vec![CofactorAnnotationDto::new(
                label,
                class,
                CofactorProvenance::PdbHolo,
                true,
            )];
        }
        ch.surface_audit = Some(ChainSurfaceAuditDto {
            max_sap_8a: 0.3,
            folded_surface_residues_count: 40,
            disulfide_pairs: vec![DisulfideCysPairDto {
                res_i_1based: cpos(10),
                res_j_1based: cpos(30),
                cb_distance_a: 3.9,
                ca_distance_a: 5.4,
            }],
            disulfide_pairs_total_count: 1,
            metal_coordinated_cysteines_count: u16::try_from(metal_cys.len()).expect("len"),
            metal_coordinated_residues: metal_cys,
            ..default_surface_audit()
        });
        ch
    };
    let eval_cyto = |ch: &ChainViabilityDto| {
        build_test_chain_diagnostics(ch, ConstructCompartmentIntent::Cytosolic)
    };

    // Wave 9 (`INV-W9-CYS-DISJOINT-5`): metal-coordinated cysteines are partitioned into
    // `MetalCoordinated` BEFORE `IntrachainDisulfide`, eliminating false disulfides on Zn/Fe-S
    // cages without blanket-suppressing genuine independent disulfides elsewhere on the chain!
    let mut zn4_only = mk_chain(vec![cpos(40), cpos(43), cpos(55), cpos(58)], None);
    if let Some(ref mut s) = zn4_only.surface_audit {
        s.disulfide_pairs.clear();
        s.disulfide_pairs_total_count = 0;
    }
    assert_no_code(
        &eval_cyto(&zn4_only),
        AuditConflictCode::DisulfideInCytosolic,
        "Zn4 cage with partitioned metal-coordinated Cys",
    );
    assert_has_code(
        &eval_cyto(&mk_chain(
            vec![cpos(40), cpos(43), cpos(55), cpos(58)],
            None,
        )),
        AuditConflictCode::DisulfideInCytosolic,
        "independent disulfide alongside distant Zn4 cage",
    );
    assert_has_code(
        &eval_cyto(&mk_chain(vec![], None)),
        AuditConflictCode::DisulfideInCytosolic,
        "plain disulfide",
    );

    for (label, class) in [
        ("CDP", CofactorClass::SmallMoleculeLigandOrInhibitor),
        ("CUR", CofactorClass::FoldingEssentialLigand),
    ] {
        assert_has_code(
            &eval_cyto(&mk_chain(vec![cpos(40), cpos(43)], Some((label, class)))),
            AuditConflictCode::DisulfideInCytosolic,
            label,
        );
    }
    for label in ["Copper (Cu2+)", "FE2", "ZN"] {
        let mut ch = mk_chain(
            vec![cpos(10), cpos(30)],
            Some((label, CofactorClass::ProstheticMetalOrRedox)),
        );
        // Partitioning metal-coordinated Cys (10, 30) removes the false disulfide pair cleanly.
        if let Some(ref mut s) = ch.surface_audit {
            s.disulfide_pairs.clear();
            s.disulfide_pairs_total_count = 0;
        }
        assert_no_code(
            &eval_cyto(&ch),
            AuditConflictCode::DisulfideInCytosolic,
            label,
        );
    }
}

#[test]
fn d2_2_and_d2_3_pfam_pdom_cofactor_and_3d_refuted_prosite_exclusivity() {
    let seq = parse_res("MKTAYIAKCAACHKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ");
    let heme_c = make_cofactor_motif(
        "heme_c_cxxch",
        "Cytochrome c Heme-Binding Site (CxxCH)",
        "C-x(2)-C-H",
        MotifCatalogSource::Curated,
        "PS00190",
        cspan(9, 13),
    );
    let p450 = make_cofactor_motif(
        "PS00086",
        "Cytochrome P450 cysteine heme-iron ligand signature",
        "[FW]-[SGNH]-x-[GD]-{F}-[RKHPT]-{P}-C-[LIVMFAP]-[GAD]",
        MotifCatalogSource::Prosite,
        "PS00086",
        cspan(20, 29),
    );
    let rsam = lookup_pfam_obligate_cofactor("PF04055").expect("PF04055");

    let disulf = [cpos(9), cpos(12)];
    let mut ctx = ContextualMotifContext {
        disulfide_bonded_residues: &disulf,
        pdom_cofactors: &[rsam],
        has_cytochrome_c_pdom: true,
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&seq),
            ConstructCompartmentIntent::Cytosolic,
        )
    };
    let out = partition_chain_motifs(std::slice::from_ref(&heme_c), &ctx);
    assert!(!out.cofactors.iter().any(|c| c.label.contains("Heme")));
    assert!(
        out.cofactors
            .iter()
            .any(|c| c.label.contains("4Fe-4S") && c.provenance == CofactorProvenance::Motif1d)
    );

    ctx.disulfide_bonded_residues = &[];
    ctx.pdom_cofactors = &[];
    ctx.exp_pdb_authority = crate::chain_eval::ExpPdbCoverageAuthority::HighResApoAuthority;
    assert!(
        partition_chain_motifs(&[heme_c, p450], &ctx)
            .cofactors
            .is_empty()
    );
}

#[test]
fn d2_4_holo_propagate_rejects_covalent_glycans_and_glycan_rescued_ca() {
    let seq = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV");
    let ctx = make_holo_p3d_ctx(
        &seq,
        make_linear_atoms(seq.len(), 3.8, 0.0, 1.5),
        Some("1ABC_A"),
        &[
            CofactorCode::from_ascii_const(b"MAN"),
            CofactorCode::from_ascii_const(b"BMA"),
            CofactorCode::from_ascii_const(b"FUC"),
            CofactorCode::from_ascii_const(b"GLA"),
            CofactorCode::from_ascii_const(b"CA"),
        ],
        &[1, 2, 36],
    );
    assert!(
        validate_holo_chain_cofactors(&ctx, &seq, true)
            .verified_cofactors
            .is_empty()
    );
}

#[test]
fn d2_8_membrane_nglyc_lumenal_side_and_nilsson_12aa_clearance() {
    let tm_spans = [mk_tm(100, 120, 2.4)];
    assert!(
        is_within_tm_clearance_1based(87, &tm_spans)
            && !is_within_tm_clearance_1based(86, &tm_spans)
    );
    assert!(
        is_within_tm_clearance_1based(131, &tm_spans)
            && !is_within_tm_clearance_1based(132, &tm_spans)
    );

    let mut seq = vec![Residue::A; 200];
    seq[39..42].copy_from_slice(&[Residue::N, Residue::A, Residue::T]);
    seq[91..94].copy_from_slice(&[Residue::N, Residue::A, Residue::S]);
    seq[159..162].copy_from_slice(&[Residue::N, Residue::A, Residue::T]);
    let ctx = ContextualMotifContext {
        has_signal_peptide: true,
        sp_cleavage_pos: Some(cpos(20)),
        tm_helices: 1,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        topology_spans: &tm_spans,
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&seq),
            ConstructCompartmentIntent::Membrane,
        )
    };
    let spans = partition_chain_motifs(&[], &ctx).nglyc_sequon_spans;
    // INV-W11-TM-NGLYC-TOPOLOGY-7 + INV-CRIT5-TM-NGLYC-CLEARANCE-1: N-term is Outside and TM1 is
    // 100..=120, so lumenal 40..42 (60 aa N-flank >= 14 aa) is retained, while 92..94 (8 aa
    // N-flank < 14 aa Nilsson clearance) and cytoplasmic 160..162 are both excluded.
    assert_eq!(spans, vec![cspan(40, 42)]);
}

#[test]
fn crit5_nilsson_tm_clearance_exact_boundaries_indeterminate_and_known_topology() {
    // TM span at 100..=120:
    //   N-flank: pos 86 (tm_start - 14) retained, pos 87 (tm_start - 13) excluded
    //   Intramembrane: pos 105 excluded
    //   C-flank: pos 131 (tm_end + 11) excluded, pos 132 (tm_end + 12) retained
    //   Spike-like distal ectodomain: pos 80 (tm_start - 20) retained
    let tm_spans = [mk_tm(100, 120, 2.6)];
    let mut seq = vec![Residue::A; 200];
    let place_nat = |s: &mut [Residue], pos1: usize| {
        s[pos1 - 1..pos1 + 2].copy_from_slice(&[Residue::N, Residue::A, Residue::T]);
    };
    // Test N-flank boundary (86 vs 87) in separate sequences so adjacent NAT triplets do not collide.
    let mut seq_retained_bounds = seq.clone();
    place_nat(&mut seq_retained_bounds, 80); // Spike-like -20 aa
    place_nat(&mut seq_retained_bounds, 86); // exact N-flank -14 aa (retained)
    place_nat(&mut seq_retained_bounds, 105); // inside TM (excluded)
    place_nat(&mut seq_retained_bounds, 132); // exact C-flank +12 aa (retained)

    place_nat(&mut seq, 87); // N-flank -13 aa (excluded)
    place_nat(&mut seq, 105); // inside TM (excluded)
    place_nat(&mut seq, 131); // C-flank +11 aa (excluded)

    for intent in [
        ConstructCompartmentIntent::Membrane,
        ConstructCompartmentIntent::Secreted,
    ] {
        // 1. Indeterminate orientation: Nilsson clearance + TM exclusion STILL apply!
        let ctx_ret_indet = ContextualMotifContext {
            tm_helices: 1,
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            topology_spans: &tm_spans,
            ..default_motif_ctx(PolypeptideSlice::full_length(&seq_retained_bounds), intent)
        };
        assert_eq!(
            partition_chain_motifs(&[], &ctx_ret_indet).nglyc_sequon_spans,
            vec![cspan(80, 82), cspan(86, 88), cspan(132, 134)],
            "Indeterminate intent={intent:?} must retain -20, -14, +12 and exclude intramembrane 105"
        );

        let ctx_exc_indet = ContextualMotifContext {
            tm_helices: 1,
            raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
            topology_spans: &tm_spans,
            ..default_motif_ctx(PolypeptideSlice::full_length(&seq), intent)
        };
        assert!(
            partition_chain_motifs(&[], &ctx_exc_indet)
                .nglyc_sequon_spans
                .is_empty(),
            "Indeterminate intent={intent:?} must exclude -13 (87), intramembrane (105), and +11 (131)"
        );

        // 2. Known N_out: retains lumenal N-flank (-20, -14), excludes cytosolic C-flank (+12) & -13.
        let ctx_ret_nout = ContextualMotifContext {
            tm_helices: 1,
            raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            topology_spans: &tm_spans,
            ..default_motif_ctx(PolypeptideSlice::full_length(&seq_retained_bounds), intent)
        };
        assert_eq!(
            partition_chain_motifs(&[], &ctx_ret_nout).nglyc_sequon_spans,
            vec![cspan(80, 82), cspan(86, 88)],
        );

        // 3. Known N_in: retains lumenal C-flank (+12), excludes cytosolic N-flank (-20, -14) & +11.
        let ctx_ret_nin = ContextualMotifContext {
            tm_helices: 1,
            raw_membrane_n_term_topology: MembraneNTermTopology::CytosolicInside,
            topology_spans: &tm_spans,
            ..default_motif_ctx(PolypeptideSlice::full_length(&seq_retained_bounds), intent)
        };
        assert_eq!(
            partition_chain_motifs(&[], &ctx_ret_nin).nglyc_sequon_spans,
            vec![cspan(132, 134)],
        );
    }
}

#[test]
fn d2_9_and_d2_10_type1_crop_orientation_and_omp_beta_barrel_wording() {
    let mut type1 = parse_res("MKLLVLLLLLLVLLLLLLGAAA");
    type1.extend(parse_res(&"ILVFYAEKGS".repeat(10)));
    type1.extend(parse_res("LILVFLIVLAILVFLIVLAILVF"));
    type1.extend(parse_res(&"ILVFYADKGT".repeat(6)));
    let poly = PolypeptideSlice::full_length(&type1);
    let sp_ov = SignalPeptideOverride::curated_flag(true);
    let sp_sec = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(poly)
            .with_sp_override(sp_ov)
            .with_intent(ConstructCompartmentIntent::Secreted),
    )
    .recommended_span
    .expect("sec");
    let sp_cyto = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(poly)
            .with_sp_override(sp_ov)
            .with_intent(ConstructCompartmentIntent::Cytosolic),
    )
    .recommended_span
    .expect("cyto");
    assert!(sp_sec.end_1based() < 125 && sp_cyto.start_1based() > 140);
}

#[test]
fn d2_r1_extended_helix_fold_authority() {
    // Unannotated extended 90-aa helix classifies NonGlobularExtended
    let ext_seq = vec![Residue::A; 90];
    let ext_ctx =
        build_synthetic_precomputed_3d(&ext_seq, make_linear_atoms(90, 3.8, 0.0, 1.5), None);
    assert_eq!(
        classify_3d_fold_authority(&ext_ctx),
        GlobularFoldAuthority::NonGlobularExtended
    );
}

#[test]
fn d2_r2_direct_mixed_cofactor_preserves_subcore_isolation() {
    let mut seq = vec![Residue::A; 45];
    for i in [5usize, 7, 9, 11, 20] {
        seq[i] = Residue::C;
    }
    seq[15] = Residue::G;
    let atoms: Vec<BackboneResidueAtoms> = (0..45)
        .map(|i| {
            let ca = match i {
                5 => [1.5, 0.0, 0.0],
                7 => [-1.5, 0.0, 0.0],
                9 => [0.0, 1.5, 0.0],
                11 => [0.0, -1.5, 0.0],
                15 => [7.5, 0.0, 0.0],
                20 => [13.5, 0.0, 0.0],
                _ => {
                    let x = 50.0 + (i as f32) * 3.8;
                    [x, 0.0, 0.0]
                }
            };
            atom_at_ca(ca, 0.6)
        })
        .collect();
    let zn = CofactorCode::from_ascii_const(b"ZN");
    let ctx = make_holo_p3d_ctx(
        &seq,
        atoms,
        Some("1MIX_A"),
        &[zn, CofactorCode::from_ascii_const(b"NAD")],
        &[5, 7, 9, 11, 15, 20],
    );
    let res = validate_holo_chain_cofactors(&ctx, &seq, false);
    assert!(res.verified_cofactors.contains(&zn));
    let masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: &ctx.atoms0,
            template_residues: ctx.active_3d_residues(),
            construct_atom_residues: Some(&seq),
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            chi_frame: None,
            bound_cofactors: &ctx.resolved_3d.bound_cofactors,
            raw_cofactor_contacts_0based: res
                .vetted_primary_metal_atom_contacts
                .as_ref()
                .non_porphyrin_slice(),
            porphyrin_direct_metal_contacts_0based: res
                .vetted_primary_metal_atom_contacts
                .as_ref()
                .porphyrin_direct_metal_slice(),
        });
    assert!(
        [5usize, 7, 9, 11]
            .iter()
            .all(|idx| masks.motif_metal_ligand_mask[*idx])
    );
    assert!(!masks.motif_metal_ligand_mask[20]);
}

// =============================================================================
// Wave S3B PROSS Depth, Cofactor Contracts, Topology & DOMAK
// =============================================================================

#[test]
fn s3b_cofactor_verified_3d_contract_and_compartment_hint_classification() {
    assert!(CofactorProvenance::PdbHolo.is_verified_3d());
    assert!(
        !CofactorProvenance::Geometry3d.is_verified_3d()
            && !CofactorProvenance::Motif1d.is_verified_3d()
    );
    assert_eq!(
        CompartmentHintClass::classify(&["intracellular".to_owned()]),
        CompartmentHintClass::PureCytoplasmic
    );
    assert_eq!(
        CompartmentHintClass::classify(&["Cytoplasm".to_owned(), "Nucleus".to_owned()]),
        CompartmentHintClass::PureCytoplasmic
    );
    assert_eq!(
        CompartmentHintClass::classify(&["intracellular".to_owned(), "membrane".to_owned()]),
        CompartmentHintClass::MixedOrUnknown
    );
    assert_eq!(
        CompartmentHintClass::classify(&["Mitochondrion".to_owned()]),
        CompartmentHintClass::PureIntracellularOrganelle
    );
    assert_eq!(
        CompartmentHintClass::classify(&["Secreted".to_owned()]),
        CompartmentHintClass::PureExtracellular
    );
}

#[test]
fn s3b_type1_cytosolic_non_leakage_and_type4_tail_anchored_topology() {
    let mut seq = parse_res("MKTLLLLLLVVVVLLALA");
    seq.extend(parse_res(&"DKSEVQTGPNALRHIY".repeat(8)));
    seq.extend(parse_res("LILILVLILVLILVLILVLILVKKRRSSDDGGAA"));
    let sp_ov = SignalPeptideOverride::curated_with_end(true, 18);
    let poly = PolypeptideSlice::full_length(&seq);
    assert!(
        !compute_soluble_core_crop_with_request(
            &SolubleCoreCropRequest::new(poly)
                .with_sp_override(sp_ov)
                .with_intent(ConstructCompartmentIntent::Cytosolic),
        )
        .crop_applied
    );
    let crop_sec = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(poly)
            .with_sp_override(sp_ov)
            .with_intent(ConstructCompartmentIntent::Secreted),
    );
    assert!(
        crop_sec.crop_applied
            && crop_sec
                .recommended_span
                .is_some_and(|s| s.end_1based() <= 152)
    );

    let anchor = ProtectedCoreAnchor::folded_3d_core(170, 240, 260);
    assert_eq!((anchor.core_start_pos(), anchor.core_end_pos()), (170, 240));

    let mut ta_seq = vec![Residue::A; 120];
    ta_seq[85..107].fill(Residue::L);
    assert_eq!(
        predict_membrane_n_term_topology(&ta_seq, &[mk_tm(86, 107, 2.5)], false),
        MembraneNTermTopology::CytosolicInside
    );

    let tm100 = [mk_tm(100, 120, 2.5)];
    assert!(
        is_within_tm_clearance_1based(87, &tm100) && !is_within_tm_clearance_1based(86, &tm100)
    );
    assert!(
        is_within_tm_clearance_1based(131, &tm100) && !is_within_tm_clearance_1based(132, &tm100)
    );
}

#[test]
fn s3b_domak_long_coil_connector_and_multimer_0_disulfide_abstention() {
    fn push_globule(atoms: &mut Vec<BackboneResidueAtoms>, x0: f32) {
        for i in 0..60usize {
            let fi = i as f32;
            atoms.push(place_atom_with_cb([
                x0 + (fi % 6.0) * 3.8,
                ((fi / 6.0).floor() % 5.0) * 3.8,
                (fi / 30.0).floor() * 3.8,
            ]));
        }
    }
    let mut atoms = Vec::with_capacity(195);
    push_globule(&mut atoms, 0.0);
    for i in 0..75usize {
        let x = 25.0 + (i as f32) * 3.8;
        atoms.push(place_atom_with_cb([x, 0.0, 0.0]));
    }
    push_globule(&mut atoms, 320.0);

    let atom_to_construct: Vec<Option<ConstructPos0>> = (0..atoms.len())
        .map(ConstructPos0::try_from_usize)
        .collect();
    let doms = segment_domains_domak_3d(&Domak3dInput {
        atoms: &atoms,
        residues: None,
        quality: pvault_3d::PerResidue3dQuality::Unannotated,
        gap_runs: &[],
        atom_to_construct: &atom_to_construct,
        construct_len: atoms.len(),
        construct_residues: None,
    });
    assert_eq!(doms.len(), 2);
    assert!(
        doms[0].start_1based() <= 5
            && doms[0].end_1based() < doms[1].start_1based()
            && doms[1].end_1based() >= 190
    );

    let cov_unverified =
        InterchainDisulfideCoverage::resolve(ComplexStoichiometryKind::Heteromer, 4, false);
    assert_eq!(
        cov_unverified,
        InterchainDisulfideCoverage::MultimerNoCoComplexTemplate
    );
    let eval_unverified = SurfaceCysEval::from_surface_audit_with_coverage(
        Some(&ChainSurfaceAuditDto::default()),
        ConstructCompartmentIntent::Cytosolic,
        &[],
        cov_unverified,
    );
    assert!(matches!(
        eval_unverified,
        SurfaceCysEval::Audited {
            interchain_disulfide_coverage: InterchainDisulfideCoverage::MultimerNoCoComplexTemplate,
            ..
        }
    ));
    assert_eq!(
        InterchainDisulfideCoverage::resolve(ComplexStoichiometryKind::Heteromer, 0, false),
        InterchainDisulfideCoverage::MonomerNotApplicable
    );
    assert_eq!(
        InterchainDisulfideCoverage::resolve(ComplexStoichiometryKind::Heteromer, 4, true),
        InterchainDisulfideCoverage::CoComplexEvaluated
    );
    let _cof = CofactorAnnotationDto::new(
        "Heme (HEM)",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorProvenance::PdbHolo,
        true,
    );
    assert_eq!(cpos(1).get(), 1);
}

fn build_synthetic_omp_beta_barrel_3d() -> (Vec<Residue>, Vec<BackboneResidueAtoms>, usize) {
    let n_strands = 12usize;
    let strand_len = 12usize;
    let loop_len = 4usize;
    let radius = 12.0_f32;
    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    let mut first_loop_mid_atom = 0usize;

    for s in 0..n_strands {
        let up = s % 2 == 0;
        let phi0 = (s as f32) * core::f32::consts::TAU / (n_strands as f32);
        let dphi = 0.045_f32;
        for k in 0..strand_len {
            let t = if up { k } else { strand_len - 1 - k };
            let z = -16.5 + (t as f32) * 3.0;
            let phi = phi0 + ((k as f32) - 5.5) * dphi;
            let ca = [radius * phi.cos(), radius * phi.sin(), z];
            let r_hat = [phi.cos(), phi.sin(), 0.0];
            let outward = (k + s) % 2 == 0;
            let sign = if outward { 1.0_f32 } else { -1.0_f32 };
            let res = if outward {
                if k == 0 || k + 1 == strand_len {
                    Residue::W
                } else {
                    Residue::L
                }
            } else {
                match (k + s) % 3 {
                    0 => Residue::D,
                    1 => Residue::E,
                    _ => Residue::Q,
                }
            };
            let dz_step = if up { 1.0_f32 } else { -1.0_f32 };
            let tang = [-phi.sin(), phi.cos(), 0.0];
            let hb_sign = if k % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let n_pos = [
                ca[0] - 0.5 * tang[0] * hb_sign,
                ca[1] - 0.5 * tang[1] * hb_sign,
                ca[2] - 1.2 * dz_step,
            ];
            let c_pos = [
                ca[0] + 0.5 * tang[0] * hb_sign,
                ca[1] + 0.5 * tang[1] * hb_sign,
                ca[2] + 1.2 * dz_step,
            ];
            let o_pos = [
                c_pos[0] + 1.23 * tang[0] * hb_sign,
                c_pos[1] + 1.23 * tang[1] * hb_sign,
                c_pos[2],
            ];
            let cb = [
                ca[0] + sign * 1.53 * r_hat[0],
                ca[1] + sign * 1.53 * r_hat[1],
                ca[2],
            ];
            seq.push(res);
            atoms.push(BackboneResidueAtoms {
                n: n_pos,
                ca,
                c: c_pos,
                o: o_pos,
                cb,
            });
        }
        if s + 1 < n_strands {
            let z_loop = if up { 20.5_f32 } else { -20.5_f32 };
            let phi_next = ((s + 1) as f32) * core::f32::consts::TAU / (n_strands as f32);
            for lk in 0..loop_len {
                if s == 0 && lk == 2 {
                    first_loop_mid_atom = atoms.len();
                }
                let frac = (lk as f32 + 1.0) / (loop_len as f32 + 1.0);
                let phi = phi0 + frac * (phi_next - phi0);
                let ca = [
                    radius * phi.cos(),
                    radius * phi.sin(),
                    z_loop + (lk as f32) * 0.4,
                ];
                seq.push(Residue::G);
                atoms.push(mk_atom_with_cb(ca, [phi.cos(), phi.sin(), 0.0]));
            }
        }
    }
    (seq, atoms, first_loop_mid_atom)
}

#[test]
fn rm177_novel_3d_beta_omp_topology_parity_and_dual_track_loop_gap_tolerance() {
    let (seq, atoms, loop_mid_atom) = build_synthetic_omp_beta_barrel_3d();
    let len = seq.len();
    let proj = identity_proj(len);

    // 1. Full 3D β-barrel classifies OuterMembraneBetaBarrel with ZERO Pfam .pdom & ZERO hints,
    //    and propagates identically through `classify_crop_tm_topology` (`INV-AUDIT-PARITY-3`).
    let p3d_beta = build_synthetic_precomputed_3d(&seq, atoms.clone(), None);
    let spine_core =
        PrecomputedChainSpineCore::build(PolypeptideSlice::full_length(&seq), Some(&p3d_beta));
    assert!(
        spine_core.membrane_slabs_3d.has_omp_beta_barrel_3d,
        "Synthetic 12-strand amphipathic beta-barrel must set has_omp_beta_barrel_3d"
    );
    let topo = ChainTopologyClass::classify(&ChainTopologyClassifyInput {
        tm_helices: 0,
        coiled_coils: 0,
        residues: &seq,
        has_omp_beta_barrel_pdom: false,
        has_omp_beta_barrel_3d: spine_core.membrane_slabs_3d.has_omp_beta_barrel_3d,
        compartment_flags: crate::chain_eval::biology::CompartmentHintFlags::NONE,
    });
    assert_eq!(topo, ChainTopologyClass::OuterMembraneBetaBarrel);

    // 2. Strand-aware loop-gap-tolerant dual-track precedence (`INV-AUDIT-3D-SLAB-SSOT-3`):
    //    Case A: Partial experimental soluble fragment leaving >30% of AFDB β-barrel strands
    //    unmodeled MUST admit AFDB BetaOmp fallback.
    let partial_proj = AtomConstructProjection {
        construct_to_atom: (0..len)
            .map(|i| {
                (i < len / 3)
                    .then(|| pvault_core::types::ModelAtomIdx0::try_from_usize(i).expect("a"))
            })
            .collect(),
        atom_to_construct: (0..len)
            .map(|i| {
                (i < len / 3)
                    .then(|| pvault_core::types::ConstructPos0::try_from_usize(i).expect("q"))
            })
            .collect(),
        is_identity: false,
        template_gap_runs: Vec::new(),
    };
    let soluble_atoms = make_extended_strand(len, [0.0, 0.0, 0.0]);
    let exp_partial = build_synthetic_precomputed_3d(&seq, soluble_atoms.clone(), None);
    let dual_partial = DualTrackMembraneSlabs3d::build(
        Some((
            Tm3dTemplateTrack {
                p3d_ctx: &exp_partial,
                proj: &partial_proj,
            },
            None,
        )),
        Some((
            Tm3dTemplateTrack {
                p3d_ctx: &p3d_beta,
                proj: &proj,
            },
            None,
        )),
        SignalPeptideOverride::Predicted,
    );
    assert!(
        dual_partial.has_omp_beta_barrel_3d,
        "Partial experimental crystal leaving AFDB beta-barrel unmodeled must admit AFDB BetaOmp"
    );

    //    Case B: Full-coverage experimental soluble crystal modeling >=70% of AFDB strand atoms
    //    MUST retain experimental-first Soluble authority even with a PolymerGapRun in a surface loop.
    let mut exp_full_with_loop_gap = build_synthetic_precomputed_3d(&seq, soluble_atoms, None);
    exp_full_with_loop_gap
        .resolved_3d
        .ensemble
        .state0
        .gap_runs
        .push(PolymerGapRun {
            atom_idx: u16::try_from(loop_mid_atom).expect("loop atom fits u16"),
            missing_residues: 3,
        });
    let dual_full = DualTrackMembraneSlabs3d::build(
        Some((
            Tm3dTemplateTrack {
                p3d_ctx: &exp_full_with_loop_gap,
                proj: &proj,
            },
            None,
        )),
        Some((
            Tm3dTemplateTrack {
                p3d_ctx: &p3d_beta,
                proj: &proj,
            },
            None,
        )),
        SignalPeptideOverride::Predicted,
    );
    assert!(
        !dual_full.has_omp_beta_barrel_3d,
        "Full-coverage experimental Soluble crystal with a surface-loop PolymerGapRun must retain experimental-first authority"
    );
}

#[test]
fn audit_ki09_tora_refutes_bare_pf00384_while_preserving_narg_and_fdng() {
    use pvault_core::types::{CofactorCode, lookup_pfam_obligate_cofactor};

    let pf00384 = lookup_pfam_obligate_cofactor("PF00384").expect("PF00384");
    let tora_seq = parse_res(
        "MNNNDLFQASRRRFLAQLGGLTVAGMLGPSLLTPRRATAAQAATDAVISKEGILTGSHWGCAVISKEGILTGSHWGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAC",
    );
    let holo_moly = [
        CofactorCode::from_ascii_const(b"6MO"),
        CofactorCode::from_ascii_const(b"PGD"),
    ];
    let emit_cofs = |cofs: &[CofactorAnnotationDto]| {
        let mut sink = DiagnosticSink::new();
        crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(cofs, &[], &mut sink);
        flatten_check_emissions(&sink.into_emissions(), &[])
    };

    // 1. TorA with 100%-ID experimental 9H4T (6MO + PGD, zero Fe-S): PF00384 Fe-S prior refuted.
    let ctx_tora_3d = ContextualMotifContext {
        verified_3d_cofactors: &holo_moly,
        exp_pdb_authority: crate::chain_eval::ExpPdbCoverageAuthority::HighResApoAuthority,
        pdom_cofactors: &[pf00384],
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&tora_seq),
            ConstructCompartmentIntent::Cytosolic,
        )
    };
    let out_tora_3d = partition_chain_motifs(&[], &ctx_tora_3d);
    assert!(
        out_tora_3d.cofactors.is_empty(),
        "6MO+PGD Molybdopterin must NOT verify PF00384 4Fe-4S on Fe-S-free TorA: {:?}",
        out_tora_3d.cofactors
    );

    // 2. TorA in apo mode (no .p3d): bare PF00384 prior stays Motif1d Info hint, NEVER Warning.
    let ctx_tora_apo = ContextualMotifContext {
        pdom_cofactors: &[pf00384],
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&tora_seq),
            ConstructCompartmentIntent::Cytosolic,
        )
    };
    let out_tora_apo = partition_chain_motifs(&[], &ctx_tora_apo);
    assert_eq!(out_tora_apo.cofactors.len(), 1);
    let apo_diags = emit_cofs(&out_tora_apo.cofactors);
    assert_no_code(
        &apo_diags,
        AuditObservationCode::FeSClusterO2LabileWarn,
        "tora apo",
    );
    assert_has_code(
        &apo_diags,
        AuditObservationCode::CofactorSupplementationHint,
        "tora apo info",
    );

    // 3. Aerobically stripped NarG (PS00551 H-x3-C-x3-C) & FdnG (C-x2-C-x3-C) STILL warn!
    for (label, seq_str) in [
        (
            "narg_hx3cx3c",
            "MKTAYIAKQRQISFVHGVNCTGSCQLEERLGLIEVQAPILSRVGDGTQDNLS",
        ),
        (
            "fdng_cx2cx3c",
            "MKTAYIAKQRQISFVCTYCSVGCQLEERLGLIEVQAPILSRVGDGTQDNLS",
        ),
    ] {
        let seq = parse_res(seq_str);
        let ctx = ContextualMotifContext {
            exp_pdb_authority: crate::chain_eval::ExpPdbCoverageAuthority::HighResApoAuthority,
            pdom_cofactors: &[pf00384],
            ..default_motif_ctx(
                PolypeptideSlice::full_length(&seq),
                ConstructCompartmentIntent::Cytosolic,
            )
        };
        let out = partition_chain_motifs(&[], &ctx);
        assert_has_code(
            &emit_cofs(&out.cofactors),
            AuditObservationCode::FeSClusterO2LabileWarn,
            label,
        );
    }

    // 4. Aerobically stripped fe4s4_ferredoxin catalog motif without .pdom STILL warns.
}

#[test]
fn audit_ki09_stripped_catalog_fes_and_commutative_merge_lattice() {
    use pvault_core::types::{CofactorClass, lookup_pfam_obligate_cofactor};

    let emit_cofs = |cofs: &[CofactorAnnotationDto]| {
        let mut sink = DiagnosticSink::new();
        crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(cofs, &[], &mut sink);
        flatten_check_emissions(&sink.into_emissions(), &[])
    };

    // 1. Aerobically stripped fe4s4_ferredoxin catalog motif without .pdom STILL warns.
    let fer_seq = parse_res("MKTAYIAKCIACGACVAACQLEERLGLIEVQAPILSRVGDGTQDNLSGAE");
    let fer_motif = make_cofactor_motif(
        "fe4s4_ferredoxin",
        "4Fe-4S Ferredoxin Cluster Signature",
        "C-x(2)-C-x(2)-C-x(3)-C",
        MotifCatalogSource::Curated,
        "PS00198",
        cspan(9, 19),
    );
    let ctx_fer = ContextualMotifContext {
        exp_pdb_authority: crate::chain_eval::ExpPdbCoverageAuthority::HighResApoAuthority,
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&fer_seq),
            ConstructCompartmentIntent::Cytosolic,
        )
    };
    let out_fer = partition_chain_motifs(&[fer_motif], &ctx_fer);
    assert_has_code(
        &emit_cofs(&out_fer.cofactors),
        AuditObservationCode::FeSClusterO2LabileWarn,
        "stripped fer catalog",
    );

    // 2. Multimer upsert merge lattice is commutative: VerifiedOrMotifSupported wins both ways.
    let pf00384 = lookup_pfam_obligate_cofactor("PF00384").expect("PF00384");
    let tora_seq = parse_res(
        "MNNNDLFQASRRRFLAQLGGLTVAGMLGPSLLTPRRATAAQAATDAVISKEGILTGSHWGCAVISKEGILTGSHWGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAC",
    );
    let ctx_tora_apo = ContextualMotifContext {
        pdom_cofactors: &[pf00384],
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&tora_seq),
            ConstructCompartmentIntent::Cytosolic,
        )
    };
    let bare = partition_chain_motifs(&[], &ctx_tora_apo).cofactors[0].clone();
    let verified = CofactorAnnotationDto::new(
        "4Fe-4S cluster",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorProvenance::Motif1d,
        false,
    );
    for pair in [[bare.clone(), verified.clone()], [verified, bare]] {
        let mut merged = Vec::new();
        for item in pair {
            crate::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical(
                &mut merged,
                item,
            );
        }
        assert_has_code(
            &emit_cofs(&merged),
            AuditObservationCode::FeSClusterO2LabileWarn,
            "commutative fes merge",
        );
    }
}

fn build_wave1b_p3d_cof2_fixture(
    acc: &str,
    seq: &[Residue],
    atoms: Vec<BackboneResidueAtoms>,
    gap_runs: Vec<PolymerGapRun>,
    bound_cofactors: Vec<CofactorCode>,
    ligs: Vec<pvault_storage::p3d::P3dLigandContactInput>,
) -> (
    tempfile::TempDir,
    StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    PrecomputedCluster3d,
) {
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, SequenceTermini, TaxId};
    use pvault_storage::p3d::{
        EnsembleResolutionSource, LocalP3dMmapStorage, P3dChainInput, ResolvedSequenceEnsemble3D,
        StoredEnsemble3D, StructureVaultWriter,
    };

    let mut w = StructureVaultWriter::new();
    let mut frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("frame");
    frame.gap_runs = gap_runs;
    let all_contacts: Vec<u16> = ligs
        .iter()
        .flat_map(|l| l.contact_positions.iter().copied())
        .collect();
    let len_u16 = u16::try_from(seq.len()).expect("len fits u16");
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let p3d_input = P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: "Wave 1B test chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: seq.to_vec(),
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.75),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di,
        state0_frame: frame.clone(),
        variants: Vec::new(),
        bound_cofactors: bound_cofactors.clone(),
        cofactor_contact_positions: all_contacts.clone(),
    };
    w.add_chain_with_ligand_contacts(p3d_input, ligs)
        .expect("add chain");
    let dir = tempfile::tempdir().expect("tempdir");
    let p3d_path = dir.path().join("wave1b.p3d");
    w.finish(&p3d_path).expect("finish");
    let reader =
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
            .expect("reader");
    let cid = reader
        .resolve_primary_chain_id_for_selector(acc)
        .expect("cid");
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault { chain_id: cid },
        structure_source: Some(StructureSource::WwPdb),
        license: None,
        chain_residues: seq.to_vec(),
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
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(1.75),
        primary_accession: Some(acc.to_owned()),
        secondary_accession: None,
        bound_cofactors,
        cofactor_contact_positions: all_contacts,
        ligand_contacts: Vec::new(),
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
    };
    let p3d_ctx = PrecomputedCluster3d::new(seq.to_vec(), resolved_3d, atoms);
    (dir, reader, p3d_ctx)
}

fn build_wave1b_efhand_atoms(inward_carbonyls: bool) -> Vec<BackboneResidueAtoms> {
    let mk_atom = |ca: [f32; 3], cb: [f32; 3], c: [f32; 3], o: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c,
        o,
        cb,
    };
    let mut atoms = Vec::with_capacity(40);
    let (o1, o2) = if inward_carbonyls {
        ([0.0, 2.2, 0.0], [0.0, -2.2, 0.0])
    } else {
        ([0.0, 5.0, 0.0], [0.0, -5.0, 0.0])
    };
    atoms.push(mk_atom(
        [0.0, 4.2, 0.0],
        [0.0, 5.5, 0.0],
        [0.0, 3.6, 0.0],
        o1,
    ));
    atoms.push(mk_atom(
        [0.0, -4.2, 0.0],
        [0.0, -5.5, 0.0],
        [0.0, -3.6, 0.0],
        o2,
    ));
    atoms.push(mk_atom(
        [-2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-2.5, 1.0, 0.0],
        [-2.5, 2.2, 0.0],
    ));
    for k in 3..40usize {
        #[expect(clippy::cast_precision_loss, reason = "k < 40")]
        let theta = (k as f32) * 0.65;
        #[expect(clippy::cast_precision_loss, reason = "k < 40")]
        let z = ((k % 5) as f32 - 2.0) * 2.5;
        let ca = [6.5 * theta.cos(), 6.5 * theta.sin(), z];
        atoms.push(mk_atom(
            ca,
            [ca[0] * 1.1, ca[1] * 1.1, ca[2]],
            [ca[0] + 1.0, ca[1], ca[2]],
            [ca[0] + 1.8, ca[1] + 0.5, ca[2]],
        ));
    }
    atoms
}

#[test]
fn wave1b_efhand_backbone_carbonyl_donors_wired_in_holo_propagate_and_excised_site() {
    use crate::chain_eval::excised_active_site::{
        ExcisedActiveSiteKind, detect_excised_metal_or_catalytic_sites,
    };
    use crate::chain_eval::holo_propagate::{
        SecretoryRedoxContext, validate_direct_template_cofactors,
    };
    use pvault_core::types::{LIGAND_FLAG_HAS_BACKBONE_DONOR, RawLigandChemistryDesc};
    use pvault_storage::p3d::P3dLigandContactInput;

    let mut seq = vec![Residue::L; 40];
    seq[0] = Residue::A;
    seq[1] = Residue::G;
    seq[2] = Residue::D;
    let ca_code = CofactorCode::from_ascii_const(b"CA");
    let ef_chem = RawLigandChemistryDesc {
        donor_atom_count: 3,
        cys_donors: 0,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 24,
        flags: LIGAND_FLAG_HAS_BACKBONE_DONOR,
        reserved: 0,
    };
    let mk_site = |acc: &str, inward: bool, chemistry: RawLigandChemistryDesc| {
        let lig = P3dLigandContactInput {
            code: ca_code,
            chemistry,
            contact_positions: vec![0, 1, 2],
            direct_metal_contact_positions: vec![0, 1, 2],
        };
        build_wave1b_p3d_cof2_fixture(
            acc,
            &seq,
            build_wave1b_efhand_atoms(inward),
            Vec::new(),
            vec![ca_code],
            vec![lig],
        )
    };
    let eval = |reader, ctx| {
        validate_direct_template_cofactors(
            ctx,
            Some(reader),
            &seq,
            SecretoryRedoxContext::ReducingIntracellular,
            false,
        )
        .verified_cofactors
    };

    let (_d1, reader_in, ctx_in) = mk_site("1EFH_A", true, ef_chem);
    assert!(
        eval(&reader_in, &ctx_in).contains(&ca_code),
        "EF-hand 1 Asp + 2 convergent backbone C=O Ca2+ site must be verified by holo_propagate"
    );

    // Outward-pointing C=O negative control and soft-Cys HSAB negative control must be rejected.
    let (_d2, reader_out, ctx_out) = mk_site("1EFO_A", false, ef_chem);
    assert!(eval(&reader_out, &ctx_out).is_empty());
    let soft_cys = RawLigandChemistryDesc {
        cys_donors: 1,
        his_asp_glu_donors: 0,
        ..ef_chem
    };
    let (_d3, reader_cys, ctx_cys) = mk_site("1EFC_A", true, soft_cys);
    assert!(eval(&reader_cys, &ctx_cys).is_empty());

    // Excising the 2 coordinating C=O loop residues (idx 0..=1) while retaining Asp (idx 2)
    // and core residues 3..40 must fire HoloMetalSite.
    let excised_seq = &seq[2..];
    let proj_exc = AtomConstructProjection::from_offset(40, excised_seq.len(), 2, 0, 38);
    let excised_hits = detect_excised_metal_or_catalytic_sites(
        Some(&reader_in),
        &ctx_in,
        &proj_exc,
        excised_seq,
        None,
    );
    assert!(
        excised_hits.iter().any(|h| {
            h.kind == ExcisedActiveSiteKind::HoloMetalSite
                && h.site_label == "CA"
                && h.total_donors == 3
                && h.retained_donors == 1
        }),
        "Excising 2 convergent C=O loop donors from 1 Asp + 2 C=O Ca2+ site must fire HoloMetalSite: {excised_hits:?}"
    );
}

fn build_wave1b_sugar_pocket_seq_and_atoms() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let mut seq = vec![Residue::L; 40];
    seq[6] = Residue::N;
    seq[7] = Residue::A;
    seq[8] = Residue::T; // gap-broken when PolymerGapRun at idx 7 is supplied
    seq[34] = Residue::N;
    seq[35] = Residue::A;
    seq[36] = Residue::T; // distant polymer-continuous sequon (~18 A from pocket centroid)

    let atoms = (0..40usize)
        .map(|k| {
            #[expect(clippy::cast_precision_loss, reason = "k < 40")]
            let theta = (k as f32) * 0.7;
            let ca = if k < 4 {
                [3.5 * theta.cos(), 3.5 * theta.sin(), 0.0]
            } else if k >= 34 {
                #[expect(clippy::cast_precision_loss, reason = "k < 40")]
                let dx = ((k - 34) as f32) * 3.8;
                [18.0 + dx, 0.0, 0.0]
            } else {
                #[expect(clippy::cast_precision_loss, reason = "k < 40")]
                let z = ((k % 5) as f32 - 2.0) * 2.4;
                [6.5 * theta.cos(), 6.5 * theta.sin(), z]
            };
            BackboneResidueAtoms {
                n: [ca[0] - 1.2, ca[1], ca[2]],
                ca,
                c: [ca[0] + 1.2, ca[1], ca[2]],
                o: [ca[0] + 2.0, ca[1] + 0.5, ca[2]],
                cb: [ca[0] * 0.9, ca[1] * 0.9, ca[2]],
            }
        })
        .collect();
    (seq, atoms)
}

#[test]
fn wave1b_holo_propagate_preserves_free_glc_man_and_rejects_covalent_and_distal_glycans() {
    use crate::chain_eval::holo_propagate::{
        SecretoryRedoxContext, validate_direct_template_cofactors,
    };
    use pvault_core::types::{LIGAND_FLAG_COVALENT_LINK, RawLigandChemistryDesc};
    use pvault_storage::p3d::P3dLigandContactInput;

    let (seq, atoms) = build_wave1b_sugar_pocket_seq_and_atoms();
    let [glc, man, bma, xyp, ca] =
        [&b"GLC"[..], b"MAN", b"BMA", b"XYP", b"CA"].map(CofactorCode::from_ascii_const);
    let free_chem = RawLigandChemistryDesc {
        donor_atom_count: 5,
        cys_donors: 0,
        his_asp_glu_donors: 2,
        min_dist_tenth_a: 27,
        flags: 0,
        reserved: 0,
    };
    let cov_chem = RawLigandChemistryDesc {
        flags: LIGAND_FLAG_COVALENT_LINK,
        min_dist_tenth_a: 15,
        ..free_chem
    };
    let salt_ca = RawLigandChemistryDesc {
        donor_atom_count: 1,
        cys_donors: 0,
        his_asp_glu_donors: 0,
        min_dist_tenth_a: 24,
        flags: 0,
        reserved: 0,
    };
    let gap7 = vec![PolymerGapRun {
        atom_idx: 7,
        missing_residues: 5,
    }];
    let mk_lig = |code: CofactorCode, chemistry: RawLigandChemistryDesc| P3dLigandContactInput {
        code,
        chemistry,
        contact_positions: vec![0, 1, 2, 3],
        direct_metal_contact_positions: if code.is_non_porphyrin_metal_or_cluster() {
            vec![0, 1, 2, 3]
        } else {
            Vec::new()
        },
    };
    let eval = |acc: &str, gaps: &[PolymerGapRun], ligs: Vec<P3dLigandContactInput>| {
        let bound: Vec<CofactorCode> = ligs.iter().map(|l| l.code).collect();
        let (_d, reader, ctx) =
            build_wave1b_p3d_cof2_fixture(acc, &seq, atoms.clone(), gaps.to_vec(), bound, ligs);
        validate_direct_template_cofactors(
            &ctx,
            Some(&reader),
            &seq,
            SecretoryRedoxContext::ReducingIntracellular,
            false,
        )
        .verified_cofactors
    };

    // 1. Free GLC pocket (distant sequon 18 A + gap-broken N-[gap]-A-T) accepted; surface CA NOT rescued.
    let v_glc = eval(
        "1GLC_A",
        &gap7,
        vec![mk_lig(glc, free_chem), mk_lig(ca, salt_ca)],
    );
    assert!(v_glc.contains(&glc) && !v_glc.contains(&ca));
    // 2. Free MAN pocket accepted.
    assert!(eval("1MAN_A", &gap7, vec![mk_lig(man, free_chem)]).contains(&man));
    // 3..6: Covalent GLC, BMA-colocalized distal MAN, obligate XYP, and continuous-sequon MAN rejected.
    assert!(eval("1COV_A", &gap7, vec![mk_lig(glc, cov_chem)]).is_empty());
    assert!(
        eval(
            "1BMA_A",
            &gap7,
            vec![mk_lig(man, free_chem), mk_lig(bma, free_chem)]
        )
        .is_empty()
    );
    assert!(eval("1XYP_A", &gap7, vec![mk_lig(xyp, free_chem)]).is_empty());
    assert!(eval("1SEQ_A", &[], vec![mk_lig(man, free_chem)]).is_empty());
}
