//! Domain 3: Membrane Topology, Type-I/IV TM, OMP Beta-Barrels, IDR/Disorder & 3D Cropping Tests.

use super::super::*;
use super::fixtures::*;
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::chain_eval::TaxonomicKingdom;
use crate::chain_eval::biology::{ChainTopologyClassifyInput, has_sp2_lipobox_in_n_term_window};
use crate::chain_eval::holo_propagate::{
    accept_propagated_holo_candidate, upsert_cofactor_annotation_canonical,
    validate_holo_chain_cofactors,
};
use crate::chain_eval::outcomes::{CropDecision, CropReason};
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, CladeEvalOutcome, ComplexStoichiometryKind,
    ContextualMotifContext, FitnessEvalOutcome, InterchainDisulfideCoverage, LinkerEvalOutcome,
    MultiDomainFitnessAccumulator, PrecomputedChainSpine, ProssDeepCladeEvidence,
    RescueTrackOutcome, SolubleCropAbstentionReason, SurfaceCysEval, Tm3dChainEvalCache,
    TmSpan3dEnvironment, apply_3d_tm_corroboration_and_globular_filter,
    classify_tm_helix_3d_slab_evidence, compute_domain_cover_windows, partition_chain_motifs,
    scan_sequence_motifs_with_projected_3di,
};
use crate::crop_3d::{
    FourLayerCropInput, GlobularFoldAuthority, PredictedSpClampOutcome, Tm3dTemplateTrack,
    apply_predicted_sp_clamp_to_crop, classify_3d_fold_authority, corroborate_tm_spans_with_3d,
    crop_decision_variant_span, evaluate_predicted_sp_clamp,
    filter_compartment_implausible_removed_motifs,
    is_removed_functional_motif_compartment_plausible, resolve_4layer_3d_soluble_core_crop,
    resolve_intent_crop_decision, score_nterm_cut_candidate,
};
use crate::diagnostics::complex_buffer::emit_multimer_buffer_and_colysis_diagnostics;
use crate::diagnostics::{
    CheckEmission, DiagnosticSink, OneDDiagnosticsContext, SliceKind, dedup_post_crop_against_raw,
};
use crate::domak_3d::{Domak3dInput, segment_domains_domak_3d};
use crate::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, CofactorProvenance,
    DiagnosticActionKind,
};
use crate::linkers_orthologs::{
    CompartmentHintClass, LabeledDomainSpan, PreDomakPdomResult, TAX_ID_SYNTHETIC_CONSTRUCT,
    TAX_ID_UNIDENTIFIED, is_authoritative_ig_domain_chain_with_cues, is_excluded_ortholog_tax_id,
    is_within_ortholog_mature_length_window,
};
use crate::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, PrecomputedChainSpineCore, ProssRescueAbstention, SerpRescueAbstention,
    SpineCoreBuildSpec, build_single_sequence_clade_and_hoisted,
    filter_pross_proposals_colloidal_safe, filter_serp_patches_colloidal_safe,
};
use pvault_3d::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::{DisulfideCysPairDto, ExposedFreeCysDto, ProssRescueMutationDto, SerpPatchDto};
use pvault_core::biophysics::ExpressionHost;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, DisorderSpanProvenance, IsoelectricBufferAuditDto,
    MembraneNTermTopology, NglycOccupancyTier, ProtectedCoreAnchor, RemovedFunctionalMotifDto,
    SignalPeptideOverride, SolubleCoreCropDto, SolubleCoreCropRequest, TerminalBoundaryCapAuditDto,
    Tm3dSlabEvidence, TmSpanOverride, TopologySpanDto, TopologySpanKind, compute_soluble_core_crop,
    compute_soluble_core_crop_with_anchors_sp_and_intent, compute_soluble_core_crop_with_request,
    evaluate_isoelectric_buffer_audit, is_within_tm_clearance_1based,
    predict_membrane_n_term_topology,
};
use pvault_core::epistasis::{ConstructFitnessSummary, MutationalEffectClass};
use pvault_core::types::{
    CentroidCol0, CentroidColSpan1, ClusterId, CofactorClass, CofactorCode, ConstructPos0,
    ConstructPos1, ConstructSpan1, ModelAtomIdx0, PolymerGapRun, PolypeptideSlice, Pos1, Residue,
    SeqId, SequenceDelta, SequenceTermini, StructureSource, lookup_pfam_obligate_cofactor,
};
use pvault_query::prosite::{
    CURATED_MOTIFS, MatchedCatalogMotifDto, MotifCatalogSource, MotifCategory, scan_sequence_motifs,
};
use pvault_query::reader::{
    CladeConservationProfile, ClusterSelector, ColumnConservationStats, FoldabilityTier,
    VaultReader,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::{ConstructRescueReportDto, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::StructureVaultReader;
use std::fmt::Write as _;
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
    }
}

fn minimal_chain_dto(seq_len: u16) -> ChainViabilityDto {
    let mut dto = make_minimal_chain_dto(&vec![Residue::A; usize::from(seq_len)]);
    dto.gravy = Some(-0.35);
    dto.net_charge_ph74 = Some(-4.0);
    dto.protein_sol_score = Some(0.68);
    dto.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 5.5,
        net_charge_ph74: -4.0,
        ..IsoelectricBufferAuditDto::default()
    });
    dto
}

fn make_test_spine(
    poly: PolypeptideSlice<'_>,
    pre_resolved_3d: Option<Arc<PrecomputedCluster3d>>,
) -> PrecomputedChainSpine {
    let len = poly.residues().len();
    let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
        construct_slice: poly,
        pre_resolved_3d: pre_resolved_3d.as_deref(),
        afdb_disorder_track: None,
        sp_override: SignalPeptideOverride::Predicted,
        propagated_metal_cys_construct_indices: &[],
        vetted_cofactor_contacts: crate::chain_eval::holo_propagate::VettedCofactorContacts::empty(
        ),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContacts::empty(),
        direct_primary_verified_cofactors: &[],
    });
    PrecomputedChainSpine {
        matched_motifs: Vec::new(),
        pre_resolved_3d,
        secondary_experimental_ref: None,
        core,
        quaternary_interface_mask: pvault_core::types::FrameMask::falses(len),
        interchain_3d_mask: pvault_core::types::FrameMask::falses(len),
        interchain_disulfide_mask: pvault_core::types::FrameMask::falses(len),
        cofactor_pocket_mask: pvault_core::types::FrameMask::falses(len),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        verified_3d_cofactors: Vec::new(),
        verified_3d_cofactor_spans: Vec::new(),
        has_shared_3d_co_complex: false,
    }
}

fn make_synthetic_spine_with_quality(
    full_seq: &[Residue],
    atoms0: Vec<BackboneResidueAtoms>,
    quality_q: Vec<u8>,
) -> PrecomputedChainSpine {
    let mut p3d = build_synthetic_precomputed_3d(full_seq, atoms0, None);
    p3d.resolved_3d.ensemble.state0.quality_q = quality_q;
    make_test_spine(PolypeptideSlice::full_length(full_seq), Some(Arc::new(p3d)))
}

fn run_4layer_crop(
    poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    topology_class: ChainTopologyClass,
    raw_topo: MembraneNTermTopology,
    has_signal_peptide: bool,
    base_crop: SolubleCoreCropDto,
    spine: &PrecomputedChainSpine,
) -> crate::crop_3d::FourLayerCropOutcome {
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        poly,
        intent,
        CleavageEvalOptions::default(),
    );
    resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent,
        requested_host: ExpressionHost::Auto,
        taxonomic_kingdom: TaxonomicKingdom::Unknown,
        topology_class,
        raw_membrane_n_term_topology: raw_topo,
        has_signal_peptide,
        base_crop,
        pre_abstention_reason: None,
        spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    })
}

fn make_pross_mut(pos: u16, wt_aa: char, target_aa: char, dsap: f32) -> ProssRescueMutationDto {
    ProssRescueMutationDto {
        position_1based: cpos(pos),
        wt_aa,
        target_aa,
        wt_sap_8a: 1.5,
        predicted_delta_sap_8a: dsap,
        pssm_log2_odds: Some(2.5),
        homolog_freq_pct: Some(68),
        shannon_entropy_bits: Some(1.8),
        mpnn_ddg_log_odds: None,
    }
}

fn make_serp_patch(start: u16, end: u16, motif: &str, subs: &[&str]) -> SerpPatchDto {
    SerpPatchDto {
        span: cspan(start, end),
        motif: motif.to_owned(),
        mean_hse_up: 3.0,
        mean_sap_8a: 0.35,
        mean_shannon_entropy_bits: 2.1,
        trevino_solubility_guarded: false,
        suggested_substitutions: subs.iter().map(|s| (*s).to_owned()).collect(),
    }
}

fn make_rescue_report(
    pross: Vec<ProssRescueMutationDto>,
    serp: Vec<SerpPatchDto>,
) -> ConstructRescueReportDto {
    ConstructRescueReportDto {
        pross_rescue_mutations: pross,
        serp_patches: serp,
        pross_rescue_source: None,
        rescue_note: None,
    }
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

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic len <= 200 fits in f32"
)]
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

fn synth_panel(
    header: &str,
    raw: &[Residue],
    intent: ConstructCompartmentIntent,
    crop: &SolubleCoreCropDto,
    surf: Option<&ChainSurfaceAuditDto>,
    rescue: Option<&ConstructRescueReportDto>,
    clade_and_cols: Option<(&CladeConservationProfile, &[Option<CentroidCol0>])>,
) -> Vec<crate::dto::SynthesizedConstructVariantDto> {
    let crop_decision = resolve_intent_crop_decision(crop, intent, None, None);
    synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header,
        raw_residues: raw,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent,
        soluble_core_crop: crop,
        surface_audit: surf,
        construct_rescue: rescue,
        clade_profile: clade_and_cols.map(|(c, _)| c),
        aligned_query_cols: clade_and_cols.map(|(_, cols)| cols),
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: rescue.is_some() || surf.is_some(),
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &crop_decision,
    })
}

fn make_poly_sto_cluster(
    id: &str,
    ac: &str,
    prefix: &str,
    base: &[u8],
    poly_cols: usize,
) -> String {
    let alt_aas = *b"VLISTNQKREDF";
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {id}\n#=GF AC {ac}\n");
    for row in 0..24usize {
        let mut s = base.to_vec();
        for col in 0..poly_cols {
            if row > 0 && (row + col) % 3 == 1 {
                s[col] = alt_aas[(row + col) % alt_aas.len()];
            }
        }
        let _ = writeln!(
            sto,
            "{prefix}_{row:02}/1-{} {}",
            base.len(),
            std::str::from_utf8(&s).unwrap()
        );
    }
    sto.push_str("//\n");
    sto
}

// =============================================================================
// Multidomain, Cropping & IDR Prose Guards
// =============================================================================

#[test]
fn step1_cropped_inserts_pass_and_synthetic_tag_cassettes_do_not_pollute_liabilities() {
    let (_tmp, svc, _seqs) = build_polymorphic_audit_test_service();
    let domain = "KTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";

    for lead in ["G", "K"] {
        let rep = audit_fasta(&svc, &format!(">cropped_{lead}\n{lead}{domain}"));
        assert_eq!(
            rep.status,
            ConstructPreFlightStatus::Unverified,
            "lead={lead}"
        );
        assert_has_code_sev(
            &rep.all_diagnostics(),
            AuditIssueCode::MissingInitiatorMet,
            ConstructDiagnosticSeverity::Info,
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
    assert!(ch_ret.cp().target_core_span.is_some() && ch_ret.inter_domain_linkers.is_empty());
    assert_has_code(
        &rep_ret.all_diagnostics(),
        AuditPassCode::RetainedAffinityTagDetected,
        "retained",
    );

    let rep_pyro = audit_fasta(&svc, &format!(">his_tev_gln\nMHHHHHHSSGENLYFQQ{domain}"));
    let pyro_diags = rep_pyro.all_diagnostics();
    assert_has_code(&pyro_diags, AuditPassCode::CleavableTagDetected, "tev gln");
    assert_has_code_sev(
        &pyro_diags,
        AuditIssueCode::NeoNtermPyroglutamate,
        ConstructDiagnosticSeverity::Warning,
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
        find_code(&cyto_diags, AuditIssueCode::SignalPeptideInCytosolic).expect("masked SP");
    assert_eq!(
        (sp_diag.severity, sp_diag.span),
        (ConstructDiagnosticSeverity::Warning, Some(cspan(18, 33)))
    );

    let rep_sec = audit_with_intent(&svc, &masked_sp_seq, ConstructCompartmentIntent::Secreted);
    let sec_diags = rep_sec.all_diagnostics();
    let mis = find_code(&sec_diags, AuditIssueCode::MisorderedTagBeforeSignalPeptide)
        .expect("misordered");
    assert_eq!(
        (mis.severity, mis.span),
        (ConstructDiagnosticSeverity::Warning, Some(cspan(1, 33)))
    );
    assert_no_code(
        &sec_diags,
        AuditPassCode::SignalPeptideDetected,
        "misordered",
    );

    let multipass_tm_fasta = ">sp_multipass_chis\nMKTIIALSYIFCLVFAKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLEHHHHHH";
    let rep_mem = audit_with_intent(
        &svc,
        multipass_tm_fasta,
        ConstructCompartmentIntent::Membrane,
    );
    let mem_crop = rep_mem.chains[0].crop();
    assert!(!mem_crop.crop_applied, "Membrane SP-only -> NotNeeded");
    let rec_span = mem_crop.recommended_span.expect("recommended span");
    assert_eq!((rec_span.start_1based(), rec_span.end_1based()), (1, 103));
    for tm in mem_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
    {
        assert!(
            rec_span.start_1based() <= tm.span.start_1based()
                && rec_span.end_1based() >= tm.span.end_1based()
        );
    }
    let mem_diags = rep_mem.all_diagnostics();
    assert_no_code(
        &mem_diags,
        AuditIssueCode::SolubleCoreCropAvailable,
        "mem sp-only",
    );
    assert_has_code(
        &mem_diags,
        AuditPassCode::TerminalBoundaryCapPass,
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
    assert_eq!(ch.inter_domain_linkers.len(), 1);
    assert_eq!(
        (
            ch.inter_domain_linkers[0].span,
            ch.inter_domain_linkers[0].sequence.len()
        ),
        (cspan(54, 62), 9)
    );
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
    assert!(rep_single.chains[0].inter_domain_linkers.is_empty());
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
fn wave1_high4_cropped_pross_variant_rebase_and_wt_guard() {
    let raw_residues = parse_res("GGGGCGGGGGKTAYIAKQRQLSFVCSHFSRQLEERLGLIEGGGGGGGGGG");
    assert_eq!(
        (
            raw_residues.len(),
            raw_residues[4],
            raw_residues[20],
            raw_residues[24]
        ),
        (50, Residue::C, Residue::L, Residue::C)
    );
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&raw_residues));
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(11, 40));
    let surf = ChainSurfaceAuditDto {
        max_sap_8a: 1.8,
        folded_surface_residues_count: 30,
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: cpos(5),
                hse_up: 2,
                coord_8a: 3,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(25),
                hse_up: 2,
                coord_8a: 3,
            },
        ],
        exposed_free_cysteines_total_count: 2,
        ..default_surface_audit()
    };
    let rescue = make_rescue_report(
        vec![
            make_pross_mut(1, 'G', 'S', -0.5),
            make_pross_mut(5, 'G', 'D', -0.4),
            make_pross_mut(21, 'L', 'K', -0.75),
            make_pross_mut(22, 'W', 'K', -0.6),
        ],
        Vec::new(),
    );
    let panel = synthesize_variant_panel_from_components(
        "test_crop_rebase",
        &raw_residues,
        &crop,
        Some(&surf),
        Some(&rescue),
    );
    let cons = panel
        .iter()
        .find(|v| v.variant_id == "pross_conservative")
        .expect("pross_conservative");
    let cons_seq = cons.sequence.as_deref().expect("cons sequence");
    assert_eq!(
        (
            cons_seq.len(),
            cons.crop_span,
            cons_seq.as_bytes()[10],
            cons.remaining_exposed_free_cys
        ),
        (30, cspan(11, 40), b'K', 1)
    );
    assert_eq!(
        cons.mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["L21K"]
    );
    assert!((cons.predicted_delta_sap_8a - (-0.75)).abs() < 1e-5);
    assert!(!panel.iter().any(|v| v.variant_id == "pross_aggressive"));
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
    assert!(rep_sec.chains[0].has_signal_peptide && rep_sec.chains[0].cys_count == 3);
    assert_no_code(
        &rep_sec.all_diagnostics(),
        AuditIssueCode::OddCysteineCountSecreted,
        "SP Cys excluded",
    );
}

#[test]
fn wave4a_multidomain_chimera_and_tandem_repeat_interval_isolation() {
    // 1. Multi-domain chimera audits secondary domain violations in construct frame
    let dom_a = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGE";
    let dom_b = b"QVRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAHWDKATEAAVSEEFGLAPFL";
    assert_eq!(
        (dom_a.len(), dom_b.len(), dom_b[40], dom_b[41]),
        (90, 60, b'H', b'W')
    );
    let sto_ab = format!(
        "{}{}",
        make_poly_sto_cluster("ChimeraDomA", "PF30001.1", "DOMA", dom_a, 36),
        make_poly_sto_cluster("ChimeraDomB", "PF30002.1", "DOMB", dom_b, 24),
    );
    let svc_ab = open_sto_vault(&sto_ab);
    let dom_b_mut = mutate_ascii(
        std::str::from_utf8(dom_b).unwrap(),
        &[(40, b'G'), (41, b'G')],
    );
    let rep_ab = audit_fasta(
        &svc_ab,
        &format!(
            ">chimera_ab\n{}GGGGSGGGGS{dom_b_mut}",
            std::str::from_utf8(dom_a).unwrap()
        ),
    );
    let ch_ab = &rep_ab.chains[0];
    assert_eq!(
        (ch_ab.cluster_id, ch_ab.family_name.as_deref()),
        (Some(0), Some("PF30001"))
    );
    assert!(
        ch_ab
            .violations
            .iter()
            .any(|v| matches!(v.query_pos_1based.map(Pos1::get), Some(141 | 142)))
    );
    let evo_diag = rep_ab
        .all_diagnostics()
        .into_iter()
        .find(|d| {
            matches!(
                d.code,
                TestDiagCode::Issue(
                    AuditIssueCode::UltraconservedViolation
                        | AuditIssueCode::ConservedColumnViolation
                        | AuditIssueCode::ConservedCladeDivergenceInfo
                )
            )
        })
        .expect("DomB violation diagnostic");
    let span = evo_diag.span.expect("construct span");
    assert!((101..=160).contains(&span.start_1based()), "span={span:?}");

    // 2. Tandem repeat interval isolation detects second repeat without double counting
    let rep_base = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYHWDKATEAAVSEEFGL";
    assert_eq!((rep_base.len(), rep_base[41]), (56, b'W'));
    let svc_rep = open_sto_vault(&make_poly_sto_cluster(
        "TandemRep",
        "PF30003.1",
        "TREP",
        rep_base,
        22,
    ));
    let rep2_mut = mutate_ascii(std::str::from_utf8(rep_base).unwrap(), &[(41, b'G')]);
    let rep_tr = audit_fasta(
        &svc_rep,
        &format!(
            ">repeat1_wt_repeat2_mut\n{}GGGGSGGGGSGG{rep2_mut}",
            std::str::from_utf8(rep_base).unwrap()
        ),
    );
    let ch_tr = &rep_tr.chains[0];
    assert_eq!(ch_tr.violations.len(), 1);
    assert!(
        ch_tr
            .violations
            .iter()
            .any(|v| v.query_pos_1based.map(Pos1::get) == Some(110))
    );
    assert!(ch_tr.construct_fitness.is_none());
    assert_has_code(
        &rep_tr.all_diagnostics(),
        AuditSkippedCode::EpistasisFitnessSkipped,
        "tandem repeat",
    );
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
        (Some(cpos(19)), 4)
    );
    let diags = rep.all_diagnostics();
    assert_no_code(
        &diags,
        AuditIssueCode::OddCysteineCountSecreted,
        "mature even Cys",
    );
    let nglyc = find_code(&diags, AuditIssueCode::SecretedNGlycosylation).expect("mature sequon");
    assert_eq!(nglyc.span, Some(cspan(55, 58)));
    assert!(
        nglyc.message.contains("1 N-linked glycosylation sequon"),
        "{}",
        nglyc.message
    );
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
        effect_class: Some(MutationalEffectClass::Beneficial),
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
        Some(MutationalEffectClass::Beneficial)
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

#[test]
fn wave6_4layer_cropper_microsnap_and_two_slice_rollup() {
    let flz1 = concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    );
    let kinb2 = concat!(
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP",
        "LMFAPQVPVLPLQRPDEIHIPNPSWMQSPSSLYEEASNEQGIPTMITWCHGGKEIAVEGS",
        "WDNWKTRSRLQRSGKDFTIMKVLPSGVYEYRFIVDGQWRHAPELPLARDDAGNTFNILDL",
        "QDYVPEDIQSISGFEPPQSPENSYSNLLLGAEDYSKEPPVVPPHLQMTLLNLPAANPDIP",
        "SPLPRPQHVILNHLYMQKGKSGPSVVALGSTHRFLAKYVTVVLYKSLQR"
    );
    let flz13 = concat!(
        "MILSKRPHLMIRKLSEMLVPRSRSAAIKPEEYTASPRSPLDLNFPSPVHSKRFGSGGVGL",
        "GIVAALEETSNGINRHDPVRYSGRFRCPEIDLSDEEYTYVTSPNGPTKVYYNDDGFELSE",
        "NDYRRVHKPMVTVDEPPVIERQSVRGPTEFLSSCCLCKKKLQGKDIYMYKGEMGFCSAEC",
        "RSVQIMNDERQEQCKTQVSRNADVLSSPYAAGQRLSAGVFVF"
    );
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("FLZ1_Fam", "Q9FGQ9", flz1)
        .single_seq_cluster("KINB2_Fam", "Q9SCY5", kinb2)
        .single_seq_cluster("FLZ13_Fam", "Q8GRN0", flz13)
        .p3d_chains(vec![
            build_wave6_p3d_vault_chain("Q9FGQ9", flz1, 74..=128, (0, 177)).1,
            build_wave6_p3d_vault_chain("Q9SCY5", kinb2, 73..=289, (0, 289)).1,
            build_wave6_p3d_vault_chain("Q8GRN0", flz13, 1..=181, (0, 222)).1,
        ])
        .build();

    let rep = audit_fasta(
        &svc,
        &format!(">Q9FGQ9\n{flz1}\n>Q9SCY5\n{kinb2}\n>Q8GRN0\n{flz13}\n"),
    );
    let raw = rep.all_diagnostics();
    let post = rep.all_post_crop_diagnostics();
    assert_eq!(rep.chains.len(), 3);
    assert_eq!(
        rep.error_count + rep.warning_count + rep.info_count + rep.pass_count + rep.skipped_count,
        raw.len()
    );

    let ch_flz1 = &rep.chains[0];
    assert!(ch_flz1.crop().crop_applied && ch_flz1.crop().recommended_span == Some(cspan(66, 135)));
    assert!(
        (ch_flz1.cropped_buffer_audit.expect("crop buf").active_pi - ch_flz1.buf().active_pi).abs()
            > 0.2
    );
    assert!(!raw.iter().any(|d| d.chain_id == Some(1)
        && d.code == AuditIssueCode::MissingInitiatorMet
        && d.span == Some(cspan(66, 66))));
    assert!(post.iter().any(|d| d.chain_id == Some(1)
        && d.code == AuditIssueCode::MissingInitiatorMet
        && d.span == Some(cspan(66, 66))));

    let ch_kinb2 = &rep.chains[1];
    assert_eq!(ch_kinb2.crop().recommended_span, Some(cspan(69, 289)));
    assert!(
        ch_kinb2
            .crop()
            .removed_functional_motifs
            .iter()
            .any(|m| m.motif_id == "myristoylation_n_gly" && m.span == cspan(1, 7))
    );
    assert!(
        !raw.iter()
            .any(|d| d.chain_id == Some(2) && d.code == AuditIssueCode::CropExcisesFunctionalMotif)
    );
    assert!(
        post.iter()
            .any(|d| d.chain_id == Some(2) && d.code == AuditIssueCode::CropExcisesFunctionalMotif)
    );

    assert_eq!(rep.chains[2].crop().recommended_span, Some(cspan(1, 187)));
    assert!(
        !raw.iter()
            .any(|d| d.chain_id == Some(3) && d.code == AuditIssueCode::TerminalBoundaryCap)
    );
    assert!(
        raw.iter().any(
            |d| d.chain_id == Some(3) && d.code == AuditSkippedCode::TerminalBoundaryCapSkipped
        )
    );
    for cid in [1u32, 2, 3] {
        if raw.iter().any(|d| {
            d.chain_id == Some(cid) && d.code == AuditSkippedCode::InterDomainLinkerSkipped
        }) {
            assert!(
                !post.iter().any(|d| d.chain_id == Some(cid)
                    && d.code == AuditSkippedCode::InterDomainLinkerSkipped)
            );
        }
    }
    assert!(
        raw.iter()
            .filter(|d| d.code.as_str().starts_with("ISOELECTRIC_"))
            .all(|d| d.severity == ConstructDiagnosticSeverity::Info)
    );
}

#[test]
fn wave6_partial_template_abstention_and_complex_ph_pass() {
    let partial_seq = "GGGGSGGGGSGGGGSGGGGSKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVH";
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("Partial_Fam", "PARTIAL1", partial_seq)
        .p3d_chain(build_wave6_p3d_vault_chain("PARTIAL1", partial_seq, 21..=90, (20, 70)).1)
        .build();

    let rep_partial = audit_fasta(&svc, &format!(">PARTIAL1\n{partial_seq}"));
    assert!(
        !rep_partial.chains[0].crop().crop_applied
            && rep_partial.chains[0].cropped_buffer_audit.is_none()
    );
    assert_has_code_sev(
        &rep_partial.all_diagnostics(),
        AuditSkippedCode::SolubleCoreCropSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "partial",
    );

    let rep_safe = audit_fasta(
        &svc,
        ">A\nMEEEDDDKKKAEAAEAAEAAEAEE\n>B\nMEEEDDDKKKAEAAEAAEAAEAED\n",
    );
    assert_has_code_sev(
        &rep_safe.all_diagnostics(),
        AuditPassCode::ComplexBufferPhPass,
        ConstructDiagnosticSeverity::Pass,
        "safe heteromer",
    );
    assert!(rep_safe.all_post_crop_diagnostics().is_empty());
}

#[test]
fn edge_case_5_micro_snap_penalizes_his_via_n_degron_ssot() {
    let kinb2_prefix = parse_res("MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPH");
    assert_eq!(
        (kinb2_prefix[38], kinb2_prefix[39]),
        (Residue::H, Residue::V)
    );
    let score_his = score_nterm_cut_candidate(&kinb2_prefix, 39, 39);
    let score_val = score_nterm_cut_candidate(&kinb2_prefix, 40, 39);
    assert_eq!((score_his, score_val), (100, 17));
    assert!(score_val < score_his);
    let best = (38u16..=41)
        .min_by_key(|&c| (score_nterm_cut_candidate(&kinb2_prefix, c, 39), c))
        .expect("best cut");
    assert_eq!(best, 40);
}

fn make_idr_test_chain(
    seq_len: usize,
    idr_span: (u16, u16),
    crop_applied: bool,
    rec_span: (u16, u16),
    sp_pos: Option<u16>,
) -> ChainViabilityDto {
    let mut ch = default_stub_chain("test_idr", seq_len);
    ch.neff = Some(0.0);
    ch.has_signal_peptide = sp_pos.is_some();
    ch.signal_peptide_cleavage_pos = sp_pos.map(cpos);
    ch.longest_idr = idr_span.1 - idr_span.0 + 1;
    ch.max_hydro_19 = Some(0.1);
    ch.gravy = Some(-0.4);
    ch.aliphatic_index = Some(70.0);
    ch.net_charge_ph74 = Some(-3.0);
    ch.cleavage_profile = Some(CleavageMatureProfileDto::default());
    ch.buffer_audit = Some(IsoelectricBufferAuditDto::default());
    ch.boundary_cap_audit = Some(TerminalBoundaryCapAuditDto::default());
    let mut idr_dto = topo_span(
        TopologySpanKind::LowComplexityIdr,
        idr_span.0,
        idr_span.1,
        0.9,
    );
    idr_dto.provenance = Some(DisorderSpanProvenance::Confirmed3d);
    ch.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(cspan(rec_span.0, rec_span.1)),
        crop_applied,
        trimmed_n_term_residues: rec_span.0.saturating_sub(1),
        trimmed_c_term_residues: u16::try_from(seq_len)
            .unwrap_or(u16::MAX)
            .saturating_sub(rec_span.1),
        signal_peptide_cleavage_pos: sp_pos.map(cpos),
        topology_spans: vec![idr_dto],
        ..empty_crop_dto()
    });
    ch
}

fn run_idr_diags_raw(
    ch: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    abstention: Option<&str>,
    is_cropped: bool,
) -> Vec<CheckEmission> {
    let crop_decision = abstention.map_or_else(
        || resolve_intent_crop_decision(ch.crop(), intent, None, None),
        |reason| CropDecision::Abstained {
            kind: crate::chain_eval::outcomes::CropAbstentionKind::MsaConservedMotifAnchor,
            reason: reason.to_owned(),
            span: ch.crop().recommended_span,
        },
    );
    let slice_kind = if is_cropped {
        SliceKind::CroppedCore {
            crop_span: ch
                .soluble_core_crop
                .as_ref()
                .and_then(|c| c.recommended_span)
                .unwrap_or_else(|| cspan(1, u16::try_from(ch.seq_len.max(1)).expect("u16"))),
            raw_has_native_leading_sp: false,
        }
    } else {
        SliceKind::FullConstruct
    };
    TestDiagFixtureSpec::new(ch)
        .intent(intent)
        .raw_membrane_topo(MembraneNTermTopology::CytosolicInside)
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .crop_decision(crop_decision)
        .slice_kind(slice_kind)
        .emit_raw()
}

fn run_idr_diags(
    ch: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    abstention: Option<&str>,
    is_cropped: bool,
) -> Vec<TestDiagnosticItem> {
    flatten_check_emissions(
        &run_idr_diags_raw(ch, intent, abstention, is_cropped),
        std::slice::from_ref(ch),
    )
}

fn idr_remediation(diags: &[TestDiagnosticItem]) -> String {
    find_code(diags, AuditIssueCode::LongDisorderedSegment)
        .and_then(|d| d.remediation.clone())
        .unwrap_or_default()
}

fn zero_crop_trims(ch: &mut ChainViabilityDto) {
    let crop = ch.soluble_core_crop.as_mut().expect("crop");
    crop.trimmed_n_term_residues = 0;
    crop.trimmed_c_term_residues = 0;
}

#[test]
fn edge_case_2a_terminal_idr_prose_guard_uncropped() {
    let flz1_rem = idr_remediation(&run_idr_diags(
        &make_idr_test_chain(177, (4, 67), false, (1, 177), None),
        ConstructCompartmentIntent::Cytosolic,
        Some("MSA anchor aa 6..=10"),
        false,
    ));
    assert!(
        flz1_rem.contains("Terminal low-complexity/disordered tail")
            && flz1_rem.contains("SOLUBLE_CORE_CROP_SKIPPED")
    );
    assert!(!flz1_rem.contains("Internal") && !flz1_rem.contains("Δloop -> GGS"));

    let int_rem = idr_remediation(&run_idr_diags(
        &make_idr_test_chain(177, (60, 120), false, (1, 177), None),
        ConstructCompartmentIntent::Cytosolic,
        None,
        false,
    ));
    assert!(int_rem.contains("Internal") && int_rem.contains("Δloop -> GGS"));

    for (ch, intent) in [
        (
            make_idr_test_chain(200, (26, 85), false, (1, 200), Some(22)),
            ConstructCompartmentIntent::Secreted,
        ),
        (
            make_idr_test_chain(177, (4, 67), false, (1, 177), None),
            ConstructCompartmentIntent::Membrane,
        ),
    ] {
        let rem = idr_remediation(&run_idr_diags(&ch, intent, None, false));
        assert!(
            rem.contains("Terminal low-complexity/disordered tail")
                && !rem.contains("SOLUBLE_CORE_CROP_SKIPPED")
        );
    }
}

#[test]
fn edge_case_2a_terminal_idr_prose_guard_cropped_and_partially_trimmed() {
    // 1. Cropped chain with interior IDR (140..=195) deduplicated without marking resolved
    let raw_int_ch = make_idr_test_chain(300, (140, 195), true, (61, 260), None);
    let raw_int_em = run_idr_diags_raw(
        &raw_int_ch,
        ConstructCompartmentIntent::Cytosolic,
        None,
        false,
    );
    let raw_int = flatten_check_emissions(&raw_int_em, std::slice::from_ref(&raw_int_ch));
    let mut slice_int_ch = make_idr_test_chain(200, (140, 195), false, (61, 260), None);
    zero_crop_trims(&mut slice_int_ch);
    let slice_int_em = run_idr_diags_raw(
        &slice_int_ch,
        ConstructCompartmentIntent::Cytosolic,
        None,
        true,
    );
    let slice_int = flatten_check_emissions(&slice_int_em, std::slice::from_ref(&slice_int_ch));
    assert_has_code(
        &slice_int,
        AuditIssueCode::LongDisorderedSegment,
        "pre-dedup interior",
    );
    let post_int = dedup_post_crop_against_raw(&raw_int_em, slice_int_em);
    assert_no_code(
        &flatten_check_emissions(&post_int.emissions, std::slice::from_ref(&slice_int_ch)),
        AuditIssueCode::LongDisorderedSegment,
        "post-dedup interior",
    );
    assert!(
        !post_int
            .resolved_codes
            .contains(&AuditIssueCode::LongDisorderedSegment)
    );
    assert!(idr_remediation(&raw_int).contains("Internal low-complexity/disordered linker"));

    // 2. One-sided cropped chain retaining opposite-terminus IDR
    let raw_os_ch = make_idr_test_chain(300, (4, 67), true, (1, 239), None);
    let raw_os_em = run_idr_diags_raw(
        &raw_os_ch,
        ConstructCompartmentIntent::Cytosolic,
        None,
        false,
    );
    let raw_os = flatten_check_emissions(&raw_os_em, std::slice::from_ref(&raw_os_ch));
    let mut slice_os_ch = make_idr_test_chain(239, (4, 67), false, (1, 239), None);
    zero_crop_trims(&mut slice_os_ch);
    let slice_os_em = run_idr_diags_raw(
        &slice_os_ch,
        ConstructCompartmentIntent::Cytosolic,
        None,
        true,
    );
    let slice_os = flatten_check_emissions(&slice_os_em, std::slice::from_ref(&slice_os_ch));
    assert_has_code(
        &slice_os,
        AuditIssueCode::LongDisorderedSegment,
        "pre-dedup one-sided",
    );
    let post_os = dedup_post_crop_against_raw(&raw_os_em, slice_os_em);
    assert!(
        !post_os
            .resolved_codes
            .contains(&AuditIssueCode::LongDisorderedSegment)
    );
    let os_rem = idr_remediation(&raw_os);
    assert!(
        os_rem.contains("Terminal low-complexity/disordered tail")
            && !os_rem.contains("Internal")
            && !os_rem.contains("Δloop -> GGS")
            && !os_rem.contains("SOLUBLE_CORE_CROP_SKIPPED")
    );

    // 3. Partially-trimmed terminal IDR on cropped slice
    let mut slice_partial = make_idr_test_chain(185, (16, 70), false, (16, 200), None);
    zero_crop_trims(&mut slice_partial);
    let partial_rem = idr_remediation(&run_idr_diags(
        &slice_partial,
        ConstructCompartmentIntent::Cytosolic,
        None,
        true,
    ));
    assert!(
        partial_rem.contains("Terminal low-complexity/disordered tail")
            && !partial_rem.contains("Internal")
            && !partial_rem.contains("Δloop -> GGS")
    );
}

#[test]
fn edge_case_2a_crop_abstention_reasons_msa_motif_moderate_plddt_and_min_trim() {
    let full_seq = parse_res(concat!(
        "GGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGS",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQT"
    ));
    assert_eq!(full_seq.len(), 120);
    let poly = PolypeptideSlice::full_length(&full_seq);
    let base_crop = compute_soluble_core_crop(poly);
    let atoms0 = synthesize_compact_core_with_extended_tails(&full_seq, 40, 120);
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );

    // (a) MSA-conserved motif anchor at aa 6..=10 blocks N-terminal crop
    let mut q_msa = vec![32u8; 120];
    q_msa[40..120].fill(88);
    let spine_msa = make_synthetic_spine_with_quality(&full_seq, atoms0.clone(), q_msa);
    let (mut clade, _) = build_single_sequence_clade_and_hoisted(&full_seq);
    clade.neff = 50.0;
    for (i, col) in clade.columns.iter_mut().enumerate() {
        col.occupancy = if (5..10).contains(&i) { 0.85 } else { 0.05 };
        col.shannon_entropy_bits = if (5..10).contains(&i) { 0.80 } else { 4.20 };
    }
    let aligned: Vec<Option<CentroidCol0>> = (0..120)
        .map(|i| CentroidCol0::new(u16::try_from(i).expect("u16")))
        .collect();
    let out_msa = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        requested_host: ExpressionHost::Auto,
        taxonomic_kingdom: TaxonomicKingdom::Unknown,
        topology_class: ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: base_crop.clone(),
        pre_abstention_reason: None,
        spine: &spine_msa,
        admitted_domains: &[],
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned),
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(!out_msa.crop.crop_applied);
    let (_, msa_msg) = out_msa.abstention.expect("MSA abstention");
    assert!(
        msa_msg.contains("aa 6..=10") && msa_msg.contains("conserved MSA anchor"),
        "{msa_msg}"
    );

    // (b) Moderate pLDDT 58 overhang
    let mut q_mod = vec![58u8; 120];
    q_mod[40..120].fill(88);
    let spine_mod = make_synthetic_spine_with_quality(&full_seq, atoms0.clone(), q_mod);
    let out_mod = run_4layer_crop(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        ChainTopologyClass::Globular,
        MembraneNTermTopology::Indeterminate,
        false,
        base_crop.clone(),
        &spine_mod,
    );
    assert!(!out_mod.crop.crop_applied);
    let (_, mod_msg) = out_mod.abstention.expect("mod pLDDT abstention");
    assert!(
        mod_msg.contains("moderate 3D structural confidence") && !mod_msg.contains("< 15 aa"),
        "{mod_msg}"
    );

    // (c) Quaternary-interface anchor at aa 11 leaves < 15 aa net trim
    let mut q_short = vec![32u8; 120];
    q_short[40..120].fill(88);
    let mut spine_short = make_synthetic_spine_with_quality(&full_seq, atoms0, q_short);
    spine_short.quaternary_interface_mask.as_bool_mut_slice()[10] = true;
    let out_short = run_4layer_crop(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        ChainTopologyClass::Globular,
        MembraneNTermTopology::Indeterminate,
        false,
        base_crop,
        &spine_short,
    );
    assert!(!out_short.crop.crop_applied);
    assert!(
        out_short
            .abstention
            .expect("min trim")
            .1
            .contains("< 15 aa")
    );
}

#[test]
fn edge_case_1b_1c_surface_audit_raw_cys_alignment_and_cropped_complex_ph_sweep() {
    // 80-aa acidic globular core (pI ~ 4.56 < 6.50) + 40-aa disordered tail carrying 8 K + 1 exposed Cys
    // so raw pI lands at ~7.75 inside [6.90, 7.90] (crashes at pH 7.40 -> raw COMPLEX_BUFFER_PH_CONFLICT;
    // post-crop clears to COMPLEX_BUFFER_PH_PASS).
    let chain1_seq = concat!(
        "MKTAYIAEQRQISFVESHFSRELEERLGLCEVQAPILSRVGDGTQDNLSGAEKAVQVEVKALPDAQFEVVESLAEWERQT",
        "GSSGSSKSSKSSGSSKSSKCGGSSKSSKSSGSSKSSKSSS"
    );
    let chain2_seq =
        "MEEEDDDAAEAAEAAEAAEAAEEEDDDAAEAAEAAEAAEAAEEEDDDAAEAAEAAEAAEAAEEEDDDAAEAAEAAEAAEA";
    assert_eq!(chain1_seq.len(), 120);
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("TailCys_Fam", "CH1_TPL", chain1_seq)
        .single_seq_cluster("Acidic_Partner", "CH2_TPL", chain2_seq)
        .p3d_chains(vec![
            build_wave6_p3d_vault_chain("CH1_TPL", chain1_seq, 1..=76, (0, 120)).1,
            build_wave6_p3d_vault_chain("CH2_TPL", chain2_seq, 1..=80, (0, 80)).1,
        ])
        .build();

    let rep = audit_fasta(
        &svc,
        &format!(">CH1_TPL\n{chain1_seq}\n>CH2_TPL\n{chain2_seq}\n"),
    );
    assert_eq!(rep.chains.len(), 2);
    let ch1 = &rep.chains[0];
    assert!(ch1.crop().crop_applied && ch1.buf().in_precipitation_zone);
    assert!(ch1.cropped_buffer_audit.expect("cropped buf").active_pi < 6.50);

    let surf1 = ch1.surface_audit.as_ref().expect("ch1 surface_audit");
    assert_eq!(
        (
            surf1.exposed_free_cysteines_total_count,
            surf1.exposed_free_cysteines.len()
        ),
        (2, 2)
    );
    assert_eq!(
        (surf1.template_accession.as_deref(), surf1.template_source),
        (Some("CH1_TPL"), Some(StructureSource::AfdbSwissProt))
    );

    let raw = rep.all_diagnostics();
    let post = rep.all_post_crop_diagnostics();
    let raw_cys = raw
        .iter()
        .find(|d| d.chain_id == Some(1) && d.code == AuditIssueCode::ExposedFreeCysteine3d)
        .expect("raw cys");
    let post_cys = post
        .iter()
        .find(|d| d.chain_id == Some(1) && d.code == AuditIssueCode::ExposedFreeCysteine3d)
        .expect("post cys");
    assert!(
        raw_cys.message.starts_with("2 ")
            && raw_cys.message.contains("in template CH1_TPL")
            && post_cys.message.starts_with("1 ")
            && post_cys.message.contains("in template CH1_TPL")
    );

    assert!(
        raw.iter()
            .any(|d| d.chain_id.is_none() && d.code == AuditIssueCode::ComplexBufferPhConflict)
    );
    assert!(
        !raw.iter()
            .any(|d| d.chain_id.is_none() && d.code == AuditPassCode::ComplexBufferPhPass)
    );
    assert!(
        post.iter()
            .any(|d| d.chain_id.is_none() && d.code == AuditPassCode::ComplexBufferPhPass)
    );
    assert_eq!(
        rep.warning_count,
        raw.iter()
            .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
            .count()
    );
    assert_eq!(
        rep.error_count + rep.warning_count + rep.info_count + rep.pass_count + rep.skipped_count,
        raw.len()
    );
}

#[test]
fn wave1c_dedup_post_crop_anchor_and_presence_only_pass_exemption() {
    let ch = make_idr_test_chain(150, (1, 30), true, (31, 150), None);
    let mk_issue = |sev, cat, span, code, msg: &str| {
        CheckEmission::from_issue(AuditIssueDto::for_chain(
            ch.chain_id,
            sev,
            cat,
            span,
            code,
            msg.to_owned(),
        ))
    };
    let mk_pass = |code| CheckEmission::test_pass_chain(ch.chain_id, code);
    let mk_skip = |code, msg: &str| CheckEmission::test_skipped_chain(ch.chain_id, code, msg);

    // 1. Non-Empty Resolution Anchor retains one canonical Pass row when raw warning resolved
    let raw_warn = vec![
        mk_issue(
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::CleavageAndTermini,
            Some(cspan(5, 10)),
            AuditIssueCode::EndogenousProteaseCleavageSite,
            "Tail Furin site",
        ),
        mk_skip(
            AuditSkippedCode::InterDomainLinkerSkipped,
            "Single-domain architecture [1..=150]",
        ),
        mk_pass(AuditPassCode::BufferSolubilityPh74Pass),
    ];
    let full_post = vec![
        mk_skip(
            AuditSkippedCode::InterDomainLinkerSkipped,
            "Single-domain architecture [31..=150]",
        ),
        mk_pass(AuditPassCode::BufferSolubilityPh74Pass),
    ];
    let anchored = dedup_post_crop_against_raw(&raw_warn, full_post);
    assert_eq!(anchored.emissions.len(), 1);
    let flat_anc = flatten_check_emissions(&anchored.emissions, std::slice::from_ref(&ch));
    assert_eq!(
        (flat_anc[0].code, flat_anc[0].severity),
        (
            TestDiagCode::Pass(AuditPassCode::BufferSolubilityPh74Pass),
            ConstructDiagnosticSeverity::Pass
        )
    );
    assert_eq!(
        anchored.resolved_codes,
        vec![AuditIssueCode::EndogenousProteaseCleavageSite]
    );

    // 2. Presence-only Pass code (SIGNAL_PEPTIDE_DETECTED) exempted from dedup; INTER_DOMAIN_LINKER_SKIPPED deduplicated
    let raw_sp = vec![
        mk_pass(AuditPassCode::SignalPeptideDetected),
        mk_skip(
            AuditSkippedCode::InterDomainLinkerSkipped,
            "Single-domain architecture [1..=150]",
        ),
    ];
    let post_sp = vec![
        mk_pass(AuditPassCode::SignalPeptideDetected),
        mk_skip(
            AuditSkippedCode::InterDomainLinkerSkipped,
            "Single-domain architecture [1..=120]",
        ),
    ];
    let deduped = dedup_post_crop_against_raw(&raw_sp, post_sp);
    assert_eq!(deduped.emissions.len(), 1);
    let flat_ded = flatten_check_emissions(&deduped.emissions, std::slice::from_ref(&ch));
    assert_eq!(
        flat_ded[0].code,
        TestDiagCode::Pass(AuditPassCode::SignalPeptideDetected)
    );
    assert!(deduped.resolved_codes.is_empty());
}

// =============================================================================
// Wave1B Topology, Cofactors & Rescue Hygiene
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
        evaluate_predicted_sp_clamp(cpos(22), 147, &domain_pf00062, &disulf_cys24),
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(22),
            new_cleavage_pos: cpos(18)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(23), 147, &[], &disulf_cys24),
        PredictedSpClampOutcome::Clamped {
            raw_cleavage_pos: cpos(23),
            new_cleavage_pos: cpos(21)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(20), 147, &dom(10, 120, "PF_EARLY"), &[]),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(20), 147, &dom(1, 120, "PF_NTERM"), &[]),
        PredictedSpClampOutcome::RetractedBelowMinLength {
            raw_cleavage_pos: cpos(20)
        }
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(cpos(20), 147, &dom(1, 147, "PF_FULL"), &[]),
        PredictedSpClampOutcome::Unchanged
    );
    assert_eq!(
        evaluate_predicted_sp_clamp(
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
    apply_predicted_sp_clamp_to_crop(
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
            crop.recommended_span,
            crop.trimmed_n_term_residues
        ),
        (Some(cpos(18)), Some(cspan(19, 147)), 18)
    );
    assert!(crop.rationale[0].contains("clamped before domain/disulfide"));
}

#[test]
fn w1b_req1_omp_beta_barrel_cytosolic_warning_and_crop_block() {
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(4));
    let poly = PolypeptideSlice::full_length(&seq);
    let chain = minimal_chain_dto(u16::try_from(seq.len()).expect("len"));
    let diags = TestDiagFixtureSpec::new(&chain)
        .biology(ChainBiologyClass {
            topology: ChainTopologyClass::OuterMembraneBetaBarrel,
            ..ChainBiologyClass::default()
        })
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_has_code_sev(
        &diags,
        AuditIssueCode::OmpBetaBarrelInCytosolic,
        ConstructDiagnosticSeverity::Warning,
        "OMP",
    );
    assert_no_code(&diags, AuditPassCode::CytosolicSolubleTopologyPass, "OMP");

    let spine = make_test_spine(poly, None);
    let mut base_crop = compute_soluble_core_crop(poly);
    base_crop.crop_applied = true;
    base_crop.recommended_span = Some(cspan(22, 160));
    base_crop.trimmed_n_term_residues = 21;
    let out = run_4layer_crop(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        ChainTopologyClass::OuterMembraneBetaBarrel,
        MembraneNTermTopology::Indeterminate,
        true,
        base_crop,
        &spine,
    );
    assert!(!out.crop.crop_applied);
    assert!(
        out.abstention
            .as_ref()
            .is_some_and(|(_, r)| r.to_ascii_lowercase().contains("outer-membrane β-barrel"))
    );
}

#[test]
fn w1b_req1_multipass_tm_residual_fragment_gate_and_membrane_intent_hygiene() {
    let mut seq = parse_res(&"DKEQRNST".repeat(12));
    seq.extend(parse_res(
        "LLLLVVVVIIIIFFFFWWWWLLLLVVVVIIIIFFFFWWWWLLLLVVVVIIIIFFFFWWWW",
    ));
    let poly = PolypeptideSlice::full_length(&seq);
    let seq_len_u16 = u16::try_from(seq.len()).expect("len");
    let mut base_crop = compute_soluble_core_crop(poly);
    base_crop.crop_applied = true;
    base_crop.recommended_span = Some(cspan(97, seq_len_u16));
    base_crop.trimmed_n_term_residues = 96;
    base_crop.trimmed_c_term_residues = 0;
    base_crop.topology_spans = vec![mk_tm(10, 30, 2.2), mk_tm(50, 70, 2.3)];
    base_crop.rationale = vec!["Excised 2 TM helices.".to_owned()];

    let spine = make_test_spine(poly, None);
    let out = run_4layer_crop(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        ChainTopologyClass::MultiPassTm,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        false,
        base_crop,
        &spine,
    );
    assert!(!out.crop.crop_applied);
    assert!(
        out.abstention
            .as_ref()
            .is_some_and(|(_, r)| r.contains("residual fragment") && r.contains("Membrane"))
    );
}

#[test]
fn w1b_req1_membrane_intent_skips_globular_pass_and_n_out_myristoylation() {
    let myrist_motif = RemovedFunctionalMotifDto {
        motif_id: "myristoylation_n_gly".to_owned(),
        name: "N-terminal Myristoylation Site".to_owned(),
        span: cspan(1, 7),
    };
    let seq = parse_res(&"DKEQRNST".repeat(20));
    let mut base_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    base_crop.removed_functional_motifs = vec![myrist_motif.clone()];
    let mut mem_chain = minimal_chain_dto(160);
    mem_chain.tm_helices = 6;
    mem_chain.gravy = Some(0.48);
    mem_chain.longest_idr = 10;
    mem_chain.soluble_core_crop = Some(base_crop);

    let diags = TestDiagFixtureSpec::new(&mem_chain)
        .intent(ConstructCompartmentIntent::Membrane)
        .biology(ChainBiologyClass::default())
        .raw_membrane_topo(MembraneNTermTopology::LumenalOrPeriplasmicOutside)
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_no_code(
        &diags,
        AuditPassCode::GlobularOrderAndHydropathyPass,
        "Membrane",
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditIssueCode::CropExcisesFunctionalMotif
                && d.message.contains("myristoylation_n_gly"))
    );

    assert!(!is_removed_functional_motif_compartment_plausible(
        &myrist_motif,
        &mem_chain.crop().topology_spans,
        crate::crop_3d::RemovedMotifPlausibilityCtx {
            intent: ConstructCompartmentIntent::Membrane,
            raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            has_signal_peptide: false,
            requested_host: ExpressionHost::Auto,
            taxonomic_kingdom: TaxonomicKingdom::Unknown,
        },
    ));
    assert!(is_removed_functional_motif_compartment_plausible(
        &myrist_motif,
        &mem_chain.crop().topology_spans,
        crate::crop_3d::RemovedMotifPlausibilityCtx {
            intent: ConstructCompartmentIntent::Membrane,
            raw_membrane_n_term_topology: MembraneNTermTopology::CytosolicInside,
            has_signal_peptide: false,
            requested_host: ExpressionHost::Auto,
            taxonomic_kingdom: TaxonomicKingdom::Unknown,
        },
    ));
    let mut motif_crop = mem_chain.crop().clone();
    filter_compartment_implausible_removed_motifs(
        &mut motif_crop,
        crate::crop_3d::RemovedMotifPlausibilityCtx {
            intent: ConstructCompartmentIntent::Membrane,
            raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            has_signal_peptide: false,
            requested_host: ExpressionHost::Auto,
            taxonomic_kingdom: TaxonomicKingdom::Unknown,
        },
    );
    assert!(motif_crop.removed_functional_motifs.is_empty());
}

#[test]
fn w1b_req2_ig_v_detection_and_serp_colloidal_guard() {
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

    // 9 K vs 6 D/E + 2 C -> Safe baseline (pI = 9.06, Z = +2.22 > 1.5); K6A+K11A drops pI to 7.76 inside [6.90, 7.90]!
    let basic_seq = parse_res(
        "MAAAAKAAAAKAAAAKAAAADAAAAEAAAAKAAAAKAAAAKAAAAEAAAADAAAAAAAAEAAAADAAAAKAAAAKAAAAKAAACC",
    );
    let wt_audit = evaluate_isoelectric_buffer_audit(&basic_seq);
    assert!(!wt_audit.in_precipitation_zone && wt_audit.net_charge_ph74 > 1.5);
    let crashing = make_serp_patch(6, 11, "KAAAAK", &["K6A", "K11A"]);
    let (accepted, all_blocked) = filter_serp_patches_colloidal_safe(&basic_seq, 0, &[crashing], 3);
    assert!(accepted.is_empty() && all_blocked);
}

#[test]
fn w1b_req2_pross_abstention_serp_colloidal_and_none_needed_diags() {
    let chain = minimal_chain_dto(240);
    let emit_rescue = |intent, bio, pross, serp| {
        TestDiagFixtureSpec::new(&chain)
            .intent(intent)
            .biology(bio)
            .post_sp_cys(0)
            .clade(CladeEvalOutcome::NoCluster)
            .fitness(FitnessEvalOutcome::NotApplicable)
            .pross(pross)
            .serp(serp)
            .surface_cys(SurfaceCysEval::Skipped)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit()
    };
    let diags_ig = emit_rescue(
        ConstructCompartmentIntent::Secreted,
        ChainBiologyClass {
            ig_class: crate::chain_eval::IgBiologyClass::Vhh,
            ..ChainBiologyClass::default()
        },
        RescueTrackOutcome::Skipped(ProssRescueAbstention::AntibodyIgV),
        RescueTrackOutcome::Skipped(SerpRescueAbstention::ColloidalChargeBlocked),
    );
    let p_ig = find_code(&diags_ig, AuditSkippedCode::ProssRescueSkipped).expect("PROSS skip");
    assert!(p_ig.message.contains("somatic hypermutation") && p_ig.message.contains("CDR"));
    let s_col = find_code(&diags_ig, AuditSkippedCode::SerpRescueSkipped).expect("SERp skip");
    assert!(
        s_col
            .message
            .contains("pH 7.40 isoelectric precipitation zone")
    );

    let diags_both = emit_rescue(
        ConstructCompartmentIntent::Cytosolic,
        ChainBiologyClass::default(),
        RescueTrackOutcome::NoneNeeded,
        RescueTrackOutcome::NoneNeeded,
    );
    let skip_both =
        find_code(&diags_both, AuditSkippedCode::ProssRescueSkipped).expect("both none skip");
    assert_eq!(skip_both.severity, ConstructDiagnosticSeverity::Skipped);
    assert!(skip_both.message.contains("already hydrophilic"));

    let diags_pross_only = emit_rescue(
        ConstructCompartmentIntent::Cytosolic,
        ChainBiologyClass::default(),
        RescueTrackOutcome::NoneNeeded,
        RescueTrackOutcome::Skipped(SerpRescueAbstention::ColloidalChargeBlocked),
    );
    let skip_pross = find_code(&diags_pross_only, AuditSkippedCode::ProssRescueSkipped)
        .expect("pross only skip");
    assert_eq!(skip_pross.severity, ConstructDiagnosticSeverity::Skipped);
    assert!(skip_pross.message.contains("already hydrophilic"));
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
    crate::diagnostics::multimer::emit_classified_cofactor_diagnostics_with_host(
        &[motif_heme],
        pvault_core::biophysics::EffectiveExpressionHost::EColi,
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

#[test]
fn w1b_req3_crm1_nes_compartment_gating() {
    let mk_nes = |s, e| RemovedFunctionalMotifDto {
        motif_id: "nuclear_export_nes".to_owned(),
        name: "CRM1 Leucine-Rich Nuclear Export (NES)".to_owned(),
        span: cspan(s, e),
    };
    let (nes_ecto, nes_ic) = (mk_nes(30, 42), mk_nes(80, 92));
    let tm_span = [mk_tm(45, 65, 2.2)];

    let mk_ctx = |intent, raw_topo, has_sp| crate::crop_3d::RemovedMotifPlausibilityCtx {
        intent,
        raw_membrane_n_term_topology: raw_topo,
        has_signal_peptide: has_sp,
        requested_host: ExpressionHost::Auto,
        taxonomic_kingdom: TaxonomicKingdom::Unknown,
    };
    assert!(!is_removed_functional_motif_compartment_plausible(
        &nes_ecto,
        &[],
        mk_ctx(
            ConstructCompartmentIntent::Secreted,
            MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            true,
        ),
    ));
    assert!(!is_removed_functional_motif_compartment_plausible(
        &nes_ecto,
        &tm_span,
        mk_ctx(
            ConstructCompartmentIntent::Membrane,
            MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            true,
        ),
    ));
    assert!(is_removed_functional_motif_compartment_plausible(
        &nes_ic,
        &tm_span,
        mk_ctx(
            ConstructCompartmentIntent::Membrane,
            MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            true,
        ),
    ));
    assert!(is_removed_functional_motif_compartment_plausible(
        &nes_ecto,
        &[],
        mk_ctx(
            ConstructCompartmentIntent::Cytosolic,
            MembraneNTermTopology::Indeterminate,
            false,
        ),
    ));

    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3));
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    crop.topology_spans = tm_span.to_vec();
    crop.removed_functional_motifs = vec![nes_ecto, nes_ic.clone()];
    filter_compartment_implausible_removed_motifs(
        &mut crop,
        mk_ctx(
            ConstructCompartmentIntent::Membrane,
            MembraneNTermTopology::LumenalOrPeriplasmicOutside,
            true,
        ),
    );
    assert_eq!(crop.removed_functional_motifs, vec![nes_ic]);
}

#[test]
fn w1b_req4_dlvo_buffer_calibration_narrow_colysis_window_and_ortholog_hygiene() {
    let mut ubq = minimal_chain_dto(76);
    ubq.gravy = Some(-0.49);
    ubq.protein_sol_score = Some(0.66);
    ubq.buffer_audit = Some(IsoelectricBufferAuditDto {
        in_precipitation_zone: true,
        active_pi: 6.56,
        net_charge_ph74: -0.95,
        ..IsoelectricBufferAuditDto::default()
    });
    let emit_buf = |ch: &ChainViabilityDto| {
        TestDiagFixtureSpec::new(ch)
            .biology(ChainBiologyClass::default())
            .post_sp_cys(0)
            .clade(CladeEvalOutcome::NoCluster)
            .fitness(FitnessEvalOutcome::NotApplicable)
            .surface_cys(SurfaceCysEval::Skipped)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit()
    };
    let diags_ubq = emit_buf(&ubq);
    assert_has_code_str(&diags_ubq, "BUFFER_SOLUBILITY_PH74_PASS", "ubq");
    assert_no_code(&diags_ubq, AuditIssueCode::IsoelectricCrashPh74, "ubq");

    ubq.protein_sol_score = Some(0.42);
    let diags_flz1 = emit_buf(&ubq);
    assert_has_code_str(&diags_flz1, "BUFFER_SOLUBILITY_PH74_PASS", "flz1");
    assert_no_code(&diags_flz1, AuditIssueCode::IsoelectricCrashPh74, "flz1");

    assert!(
        is_excluded_ortholog_tax_id(TAX_ID_SYNTHETIC_CONSTRUCT)
            && is_excluded_ortholog_tax_id(TAX_ID_UNIDENTIFIED)
    );
    assert!(!is_excluded_ortholog_tax_id(9606) && !is_excluded_ortholog_tax_id(562));
    assert!(
        is_within_ortholog_mature_length_window(170, 200)
            && is_within_ortholog_mature_length_window(230, 200)
    );
    assert!(
        !is_within_ortholog_mature_length_window(169, 200)
            && !is_within_ortholog_mature_length_window(231, 200)
    );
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
        crate::crop_3d::DualTrackMembraneSlabs3d::build(prim_tm, afdb_tm);
    spine
}

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic helix indices <= 30 fit losslessly in f32"
)]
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

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic solenoid ring geometry indices <= 300 fit losslessly in f32"
)]
fn build_buried_solenoid_fixture(
    num_false_tms: usize,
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
            0.75,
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
    for num_tms in [1usize, 2, 3] {
        let (seq, atoms, tms) = build_buried_solenoid_fixture(num_tms);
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
            ..empty_crop_dto()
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

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic 2-TM channel indices <= 260 fit losslessly in f32"
)]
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
        #[expect(clippy::cast_precision_loss, reason = "k < 16 exact in f32")]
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
    assert_no_issue(
        &rep,
        AuditIssueCode::OmpBetaBarrelInCytosolic,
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
        assert_no_issue(&rep, AuditIssueCode::TmInCytosolic, name);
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
    assert_no_issue(
        &audit_sprot("LPP", "P69776", ConstructCompartmentIntent::Cytosolic),
        AuditIssueCode::OmpBetaBarrelInCytosolic,
        "Lpp",
    );
    for (name, acc) in [("OmpA", "P0A910"), ("OmpF", "P02931")] {
        assert_has_issue(
            &audit_sprot(name, acc, ConstructCompartmentIntent::Cytosolic),
            AuditIssueCode::OmpBetaBarrelInCytosolic,
            name,
        );
    }
}

#[test]
fn wave2_pr5_collinear_glycine_peripheral_amphipathic_and_nan_pdom_fail_closed() {
    let (mut col_seq, mut col_atoms, col_tms) = build_buried_solenoid_fixture(1);
    for (k, slot) in col_seq[90..111].iter_mut().enumerate() {
        *slot = Residue::G;
        #[expect(clippy::cast_precision_loss, reason = "k < 21 exact in f32")]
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
        #[expect(clippy::cast_precision_loss, reason = "k < 21 exact in f32")]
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
    ctail_s0: usize,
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
    let ctail_s0 = seq.len();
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
        ctail_s0,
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
        compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
            slice: PolypeptideSlice::full_length(&seq),
            explicit_anchors: &[],
            sp_override: SignalPeptideOverride::Predicted,
            intent: ConstructCompartmentIntent::Cytosolic,
            tm_override: TmSpanOverride::Corroborated3d(tms),
        })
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

    let crop_7tm = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: PolypeptideSlice::full_length(&gpcr.seq),
        explicit_anchors: &[],
        sp_override: SignalPeptideOverride::Predicted,
        intent: ConstructCompartmentIntent::Membrane,
        tm_override: TmSpanOverride::Corroborated3d(&outcome.tm_spans),
    });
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
            .nglyc_sites
            .iter()
            .any(|s| s.span.start_1based() == 6)
    );
    assert!(
        motifs
            .nglyc_sites
            .iter()
            .all(|s| usize::from(s.span.start_1based()) <= gpcr.ctail_s0)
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
    let crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: PolypeptideSlice::full_length(&seq),
        explicit_anchors: &[],
        sp_override: SignalPeptideOverride::Predicted,
        intent: ConstructCompartmentIntent::Membrane,
        tm_override: TmSpanOverride::Corroborated3d(&tms),
    });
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
    dto.soluble_core_crop = Some(crop);
    dto.protein_sol_score = None;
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
    let diags =
        build_test_chain_diagnostics(&dto, ConstructCompartmentIntent::Cytosolic, false, &[], &[]);
    let tm_d = find_code(&diags, AuditIssueCode::TmInCytosolic).expect("TM_IN_CYTOSOLIC");
    assert_eq!(
        (tm_d.action_kind, tm_d.action_payload.as_deref()),
        (Some(DiagnosticActionKind::SwitchIntent), Some("membrane"))
    );
    let ss_d =
        find_code(&diags, AuditIssueCode::DisulfideInCytosolic).expect("DISULFIDE_IN_CYTOSOLIC");
    assert_eq!(
        (ss_d.action_kind, ss_d.action_payload.as_deref()),
        (Some(DiagnosticActionKind::SwitchIntent), Some("membrane"))
    );
    assert!(
        find_code(
            &diags,
            AuditSkippedCode::CytosolicExpressionSolubilitySkipped
        )
        .expect("psol skip")
        .message
        .contains("Multi-pass integral membrane topology")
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
                #[expect(clippy::cast_precision_loss, reason = "k < 20 fits in f32")]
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
        .nglyc_sites
        .iter()
        .map(|s| s.span.start_1based())
        .collect();
    for expected in [10, 35, 60, 85] {
        assert!(starts.contains(&expected));
    }
    let n115_tier = part
        .nglyc_sites
        .iter()
        .find(|s| s.span.start_1based() == 115)
        .expect("N115")
        .tier;
    assert_eq!(n115_tier, NglycOccupancyTier::ReducedOccupancy);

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
    let tagged_tier = partition_chain_motifs(&[], &tagged_ctx)
        .nglyc_sites
        .iter()
        .find(|s| s.span.start_1based() == 115)
        .expect("tagged N115")
        .tier;
    assert_eq!(tagged_tier, n115_tier);
}

// =============================================================================
// Wave4B Crop, Topology, Rescue Composition & Homopolymer Hygiene
// =============================================================================

#[test]
fn wave4b_1_ins_human_secreted_retains_native_sp_and_uses_mature_post_sp_gravy() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let rep = audit_with_intent(
        &svc,
        &format!(">INS_HUMAN\n{INS_HUMAN_110}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    let ch = &rep.chains[0];
    assert!(!ch.crop().crop_applied);
    assert_eq!(
        resolve_intent_crop_decision(ch.crop(), ConstructCompartmentIntent::Secreted, None, None),
        CropDecision::NotNeeded
    );
    let diags = rep.all_diagnostics();
    assert_no_code(
        &diags,
        AuditIssueCode::SolubleCoreCropAvailable,
        "INS secreted",
    );
    assert!(
        !ch.recommended_variants
            .iter()
            .any(|v| v.variant_id == "wt_cropped_core")
    );
    assert!(ch.gravy.unwrap_or(0.0) > 0.10);
    assert_no_code(
        &diags,
        AuditIssueCode::PositiveGravyHydrophobic,
        "INS mature GRAVY",
    );

    let lysc_rep = audit_fasta(&svc, &format!(">LYSC_HUMAN\n{LYSC_HUMAN_SEQ}\n"));
    assert!(lysc_rep.chains[0].crop().crop_applied);
    assert_has_code(
        &lysc_rep.all_diagnostics(),
        AuditIssueCode::SolubleCoreCropAvailable,
        "LYSC cyto",
    );
    assert!(
        lysc_rep.chains[0]
            .recommended_variants
            .iter()
            .any(|v| v.variant_id == "wt_cropped_core")
    );
}

#[test]
fn wave4b_1_secreted_high_gravy_uses_secretory_remediation_never_cytosolic_sumo() {
    let seq = parse_res(&format!("MALWMRLLPLLALLALWGPDPAAA{}", "AILVFMG".repeat(16)));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.gravy = Some(0.95);
    let diags = TestDiagFixtureSpec::new(&chain)
        .intent(ConstructCompartmentIntent::Secreted)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .one_d_ctx(OneDDiagnosticsContext {
            mature_post_sp_gravy: Some(0.62),
            ..OneDDiagnosticsContext::default()
        })
        .emit();
    let rem = find_code(&diags, AuditIssueCode::PositiveGravyHydrophobic)
        .expect("POSITIVE_GRAVY_HYDROPHOBIC")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(!rem.contains("His6-SUMO") && !rem.contains("His6-MBP"));
    assert!(rem.contains("Fc") || rem.contains("albumin") || rem.contains("secretory"));
}

#[test]
fn wave4b_1_ompa_membrane_sp_only_not_needed_and_egfr_secreted_preserves_native_sp() {
    let sp_only = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(22, 346)),
        signal_peptide_cleavage_pos: Some(cpos(21)),
        trimmed_n_term_residues: 21,
        topology_spans: vec![topo_span(TopologySpanKind::SignalPeptide, 1, 21, 2.2)],
        ..empty_crop_dto()
    };
    assert_eq!(
        resolve_intent_crop_decision(&sp_only, ConstructCompartmentIntent::Membrane, None, None),
        CropDecision::NotNeeded
    );
    assert_eq!(
        resolve_intent_crop_decision(&sp_only, ConstructCompartmentIntent::Secreted, None, None),
        CropDecision::NotNeeded
    );
    assert_eq!(
        resolve_intent_crop_decision(&sp_only, ConstructCompartmentIntent::Cytosolic, None, None),
        CropDecision::Recommended {
            span: cspan(22, 346),
            reason: CropReason::SignalPeptideOnly,
            preserve_native_sp_in_variant: false,
            emit_variant: true
        }
    );

    let egfr_crop = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(25, 649)),
        signal_peptide_cleavage_pos: Some(cpos(24)),
        trimmed_n_term_residues: 24,
        trimmed_c_term_residues: 561,
        topology_spans: vec![
            topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.4),
            mk_tm(650, 672, 2.8),
        ],
        ..empty_crop_dto()
    };
    let decision =
        resolve_intent_crop_decision(&egfr_crop, ConstructCompartmentIntent::Secreted, None, None);
    assert_eq!(
        decision,
        CropDecision::Recommended {
            span: cspan(25, 649),
            reason: CropReason::MixedOverhang,
            preserve_native_sp_in_variant: true,
            emit_variant: true
        }
    );
    assert_eq!(crop_decision_variant_span(&decision), Some(cspan(1, 649)));
}

#[test]
fn wave4b_1_secreted_sp_plus_uncroppable_c_tail_emits_crop_skipped() {
    let seq = parse_res(concat!(
        "MALWMRLLPLLALLALWGPDPAAA",
        "VKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKK",
        "GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQP"
    ));
    let poly = PolypeptideSlice::full_length(&seq);
    let spine = make_test_spine(poly, None);
    let mut base_crop = compute_soluble_core_crop(poly);
    let seq_len_u16 = u16::try_from(seq.len()).expect("len");
    if !base_crop
        .contiguous_idr_union_spans()
        .iter()
        .any(|s| s.end_1based() == seq_len_u16)
    {
        base_crop.topology_spans.push(topo_span(
            TopologySpanKind::LowComplexityIdr,
            seq_len_u16 - 49,
            seq_len_u16,
            0.9,
        ));
    }
    let outcome = run_4layer_crop(
        poly,
        ConstructCompartmentIntent::Secreted,
        ChainTopologyClass::Globular,
        MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        true,
        base_crop,
        &spine,
    );
    assert!(!outcome.crop.crop_applied && outcome.abstention.is_some());
    match resolve_intent_crop_decision(
        &outcome.crop,
        ConstructCompartmentIntent::Secreted,
        outcome.abstention.as_ref().map(|(k, r)| (*k, r.as_ref())),
        None,
    ) {
        CropDecision::Abstained { span, .. } => {
            assert!(span.expect("C-tail span").end_1based() + 10 >= seq_len_u16);
        }
        other => panic!("expected Abstained, got {other:?}"),
    }
}

#[test]
fn wave4b_1_internal_linker_idr_never_triggers_terminal_overhang_abstention() {
    let dom = "VKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKK";
    let seq = parse_res(&format!(
        "M{dom}GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPESS{dom}"
    ));
    let poly = PolypeptideSlice::full_length(&seq);
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let int_crop = SolubleCoreCropDto {
        recommended_span: Some(cspan(1, len_u16)),
        topology_spans: vec![topo_span(TopologySpanKind::LowComplexityIdr, 82, 121, 0.92)],
        ..empty_crop_dto()
    };
    let p3d = Arc::new(build_synthetic_precomputed_3d(
        &seq[..80],
        synthesize_compact_globular_backbone(&seq[..80]),
        None,
    ));
    let spine = make_test_spine(poly, Some(p3d));
    let out = run_4layer_crop(
        poly,
        ConstructCompartmentIntent::Cytosolic,
        ChainTopologyClass::Globular,
        MembraneNTermTopology::Indeterminate,
        false,
        int_crop.clone(),
        &spine,
    );
    assert!(out.abstention.is_none());
    match resolve_intent_crop_decision(
        &int_crop,
        ConstructCompartmentIntent::Cytosolic,
        Some((
            crate::chain_eval::outcomes::CropAbstentionKind::MsaConservedMotifAnchor,
            "synthetic abstention",
        )),
        Some(cspan(1, len_u16)),
    ) {
        CropDecision::Abstained { span, .. } => assert_eq!(span, None),
        other => panic!("expected Abstained with None span, got {other:?}"),
    }
}

fn assert_variant_remapped_slice(
    panel: &[crate::dto::SynthesizedConstructVariantDto],
    variant_id: &str,
    expected_span: ConstructSpan1,
    expected_len: usize,
    expected_muts: &[&str],
    expected_bytes: &[(usize, u8)],
) {
    let var = panel
        .iter()
        .find(|v| v.variant_id == variant_id)
        .unwrap_or_else(|| panic!("missing {variant_id}"));
    let var_seq = var.sequence.as_deref().expect("variant sequence");
    assert_eq!(
        (var.crop_span, var_seq.len()),
        (expected_span, expected_len)
    );
    assert_eq!(
        var.mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        expected_muts
    );
    for &(idx0, byte) in expected_bytes {
        assert_eq!(var_seq.as_bytes()[idx0], byte);
    }
    let expected_buf = evaluate_isoelectric_buffer_audit(&parse_res(var_seq));
    assert_eq!(
        (
            var.isoelectric_point.to_bits(),
            var.net_charge_ph74.to_bits()
        ),
        (
            expected_buf.active_pi.to_bits(),
            expected_buf.net_charge_ph74.to_bits()
        )
    );
}

#[test]
fn wave4b_2_rescue_variants_compose_onto_recommended_crop_with_remapped_coords_and_guards() {
    let full_seq = parse_res(&format!(
        "MQC{}AKCDEFGHIKLMNPQRSTVWYAKCDEFGHIKLMNPQRSTVWYEEKKRRDDGGSSVKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHG",
        "GSQEP".repeat(15)
    ));
    assert_eq!(
        (
            full_seq.len(),
            full_seq[83],
            full_seq[104],
            full_seq[120],
            full_seq[122]
        ),
        (198, Residue::F, Residue::F, Residue::E, Residue::K)
    );
    let crop = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(79, 198)),
        trimmed_n_term_residues: 78,
        ..empty_crop_dto()
    };
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            ExposedFreeCysDto {
                residue_1based: cpos(3),
                hse_up: 2,
                coord_8a: 1,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(81),
                hse_up: 3,
                coord_8a: 2,
            },
            ExposedFreeCysDto {
                residue_1based: cpos(102),
                hse_up: 3,
                coord_8a: 3,
            },
        ],
        ..default_surface_audit()
    };
    let rescue = make_rescue_report(
        vec![
            make_pross_mut(10, 'E', 'D', -0.45),
            make_pross_mut(84, 'F', 'Y', -0.45),
            make_pross_mut(105, 'F', 'Y', -0.45),
        ],
        vec![
            make_serp_patch(5, 7, "QEP", &["Q5A", "E6A"]),
            make_serp_patch(121, 124, "EEKK", &["E121A", "K123A"]),
        ],
    );
    let (clade, aligned_cols) = make_unconserved_cys_clade(&full_seq);
    let panel = synth_panel(
        "SRC_LIKE",
        &full_seq,
        ConstructCompartmentIntent::Cytosolic,
        &crop,
        Some(&surf),
        Some(&rescue),
        Some((&clade, &aligned_cols)),
    );
    assert_variant_remapped_slice(&panel, "wt_cropped_core", cspan(79, 198), 120, &[], &[]);
    assert_variant_remapped_slice(
        &panel,
        "cys_scrubbed",
        cspan(79, 198),
        120,
        &["C81S", "C102S"],
        &[(2, b'S'), (23, b'S')],
    );
    assert_variant_remapped_slice(
        &panel,
        "pross_conservative",
        cspan(79, 198),
        120,
        &["F84Y", "F105Y"],
        &[(5, b'Y'), (26, b'Y')],
    );
    assert!(!panel.iter().any(|v| v.variant_id == "pross_aggressive"));
    assert_variant_remapped_slice(
        &panel,
        "serp_crystallography",
        cspan(79, 198),
        120,
        &["E121A", "K123A"],
        &[(42, b'A'), (44, b'A')],
    );
}

#[test]
fn wave4b_2_pross_aggressive_emits_distinct_panel_when_gt3_mutations_survive_crop() {
    let full_seq = parse_res(
        "MGSQEPGSQEPGSQEPGSQEAKFDEGDIDLFNPQRSFVWYAKEFGDEDLMNPQRSTVWYDDEEDDGGSSAAVVLLIIPPQ",
    );
    assert_eq!(
        (full_seq[22], full_seq[30], full_seq[36], full_seq[43]),
        (Residue::F, Residue::F, Residue::F, Residue::F)
    );
    let crop = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(21, 80)),
        trimmed_n_term_residues: 20,
        ..empty_crop_dto()
    };
    let rescue = make_rescue_report(
        vec![
            make_pross_mut(5, 'E', 'D', -0.45),
            make_pross_mut(23, 'F', 'Y', -0.45),
            make_pross_mut(31, 'F', 'Y', -0.45),
            make_pross_mut(37, 'F', 'Y', -0.45),
            make_pross_mut(44, 'F', 'Y', -0.45),
        ],
        Vec::new(),
    );
    let panel = synth_panel(
        "PROSS_GT3",
        &full_seq,
        ConstructCompartmentIntent::Cytosolic,
        &crop,
        None,
        Some(&rescue),
        None,
    );
    assert_variant_remapped_slice(
        &panel,
        "pross_conservative",
        cspan(21, 80),
        60,
        &["F23Y", "F31Y", "F37Y"],
        &[(2, b'Y'), (10, b'Y'), (16, b'Y')],
    );
    assert_variant_remapped_slice(
        &panel,
        "pross_aggressive",
        cspan(21, 80),
        60,
        &["F23Y", "F31Y", "F37Y", "F44Y"],
        &[(2, b'Y'), (10, b'Y'), (16, b'Y'), (23, b'Y')],
    );
}

#[test]
fn wave4b_2_adrb2_membrane_tail_crop_and_egfr_secreted_ectodomain_sp_preservation() {
    // A. ADRB2-like membrane tail crop emits wt_cropped_core retaining TM bundle
    let seq_mem = parse_res(concat!(
        "MGSQEPGSQEPGSQEPGSQEPGS",
        "VKLSDGEWQLVLNVWGKVEAILVFMLLLVVVIIILLLFWAGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTA",
        "GSQEPGSQEPGSQEPGSQEPGSQEP"
    ));
    let crop_mem = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(24, 120)),
        trimmed_n_term_residues: 23,
        trimmed_c_term_residues: 25,
        topology_spans: vec![mk_tm(44, 65, 2.7)],
        ..empty_crop_dto()
    };
    let panel_mem = synth_panel(
        "ADRB2_LIKE",
        &seq_mem,
        ConstructCompartmentIntent::Membrane,
        &crop_mem,
        None,
        None,
        None,
    );
    let wt_mem = panel_mem
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("ADRB2 wt_cropped_core");
    assert_eq!(
        (wt_mem.crop_span, wt_mem.sequence.as_deref().map(str::len)),
        (cspan(24, 120), Some(97))
    );

    // B. EGFR-like Type I TM secreted ectodomain preserves native SP 1..=24 and never mutates SP
    let egfr_seq = parse_res(concat!(
        "MALWMRLLPLLALLALWGPDPAAA",
        "AKCDEFGHIKLMNPQRSTVWYAKCDEFGHIKLMNPQRSTVWYVKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLF",
        "IIILLLVVVAAALLLVVVIIILKKKKKRRRRRDDDDDEEEEE"
    ));
    assert_eq!(egfr_seq[29], Residue::F);
    let egfr_crop = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(25, 100)),
        signal_peptide_cleavage_pos: Some(cpos(24)),
        trimmed_n_term_residues: 24,
        trimmed_c_term_residues: 42,
        topology_spans: vec![
            topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.3),
            mk_tm(101, 122, 2.9),
        ],
        ..empty_crop_dto()
    };
    let egfr_rescue = make_rescue_report(
        vec![
            make_pross_mut(5, 'M', 'L', -0.45),
            make_pross_mut(30, 'F', 'Y', -0.45),
        ],
        Vec::new(),
    );
    let egfr_panel = synth_panel(
        "EGFR_LIKE",
        &egfr_seq,
        ConstructCompartmentIntent::Secreted,
        &egfr_crop,
        None,
        Some(&egfr_rescue),
        None,
    );
    let egfr_wt = egfr_panel
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("EGFR wt");
    let wt_s = egfr_wt.sequence.as_deref().expect("egfr wt seq");
    assert_eq!((egfr_wt.crop_span, wt_s.len()), (cspan(1, 100), 100));
    assert!(wt_s.starts_with("MALWMRLLPLLALLALWGPDPAAA"));
    let egfr_pross = egfr_panel
        .iter()
        .find(|v| v.variant_id == "pross_conservative")
        .expect("EGFR pross");
    assert_eq!(egfr_pross.crop_span, cspan(1, 100));
    assert_eq!(
        egfr_pross
            .mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["F30Y"]
    );
}

#[test]
fn wave4b_2_cropped_serp_colloidal_guard_blocks_precipitation_inducing_patch() {
    let core_seq = "KKKKGGGGGEEEEGGGGGHHHHGGGGGAAAAAVVVVVLLLLLIIIIIGGGGGSSSSSTTTTTAAAAAEE";
    let full_seq = parse_res(&format!("MGSQEPGSQEPGSQEPGSQE{core_seq}"));
    assert!(!evaluate_isoelectric_buffer_audit(&parse_res(core_seq)).in_precipitation_zone);
    assert_eq!((full_seq[29], full_seq[30]), (Residue::E, Residue::E));
    let crop = SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(21, u16::try_from(full_seq.len()).expect("len"))),
        trimmed_n_term_residues: 20,
        ..empty_crop_dto()
    };
    let rescue = make_rescue_report(
        Vec::new(),
        vec![make_serp_patch(30, 32, "EEE", &["E30A", "E31A"])],
    );
    let panel = synth_panel(
        "SERP_COLLOIDAL_GUARD",
        &full_seq,
        ConstructCompartmentIntent::Cytosolic,
        &crop,
        None,
        Some(&rescue),
        None,
    );
    assert!(!panel.iter().any(|v| v.variant_id == "serp_crystallography"));
}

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
    assert_eq!(part.nglyc_sites.len(), 1);
    assert!(part.nglyc_sites[0].span.start_1based() < 91);

    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let rep_even = audit_with_intent(
        &svc,
        &format!(">EGFR_MINI\n{s}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    assert_no_code(
        &rep_even.all_diagnostics(),
        AuditIssueCode::OddCysteineCountSecreted,
        "4 ecto Cys",
    );

    let s_odd = mutate_ascii(s, &[(35, b'C')]);
    let rep_odd = audit_with_intent(
        &svc,
        &format!(">EGFR_MINI_ODD\n{s_odd}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    assert_has_code(
        &rep_odd.all_diagnostics(),
        AuditIssueCode::OddCysteineCountSecreted,
        "5 ecto Cys",
    );
}

#[test]
fn wave4b_4_homomer_never_emits_complex_buffer_conflict_and_hba_hbb_compatible() {
    // 1. 16x cytosolic homomer NEVER emits COMPLEX_BUFFER_PH_CONFLICT (`INV-3`).
    let mut flat_chain = make_minimal_chain_dto(&parse_res(UBQ_SEQ));
    let mut buf = evaluate_isoelectric_buffer_audit(&parse_res("MGGSSTTAALLGGSSTTAALL"));
    buf.active_pi = 7.35;
    buf.in_precipitation_zone = true;
    flat_chain.buffer_audit = Some(buf);
    let flat_summaries: Vec<_> = (1..=16)
        .map(|cid| {
            let mut c = flat_chain.clone();
            c.chain_id = cid;
            c.header = format!("FLAT_UBQ_{cid}");
            if cid > 1 {
                c.identical_to_chain_id = Some(1);
            }
            summary_from_test_chain(&c)
        })
        .collect();
    let (mut homomer_sink, mut post_sink) = (DiagnosticSink::new(), DiagnosticSink::new());
    emit_multimer_buffer_and_colysis_diagnostics(
        &flat_summaries,
        ComplexStoichiometryKind::Homomer,
        AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        &mut homomer_sink,
        &mut post_sink,
    );
    let flat_homomer = flatten_check_emissions(&homomer_sink.into_emissions(), &[]);
    assert!(
        flat_homomer.is_empty(),
        "Homomers must not emit complex buffer conflict or pass: {flat_homomer:?}"
    );

    // 2. HBA+HBB cytosolic heteromer shares a safe window -> COMPLEX_BUFFER_PH_PASS
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let hb_rep = audit_fasta(
        &svc,
        &format!(">HBA_HUMAN\n{HBA_SEQ}\n>HBB_HUMAN\n{HBB_SEQ}\n"),
    );
    assert!(
        hb_rep
            .checks
            .any_passed_has(AuditPassCode::ComplexBufferPhPass)
    );
    assert!(
        !hb_rep
            .issues
            .iter()
            .any(|d| d.code == AuditIssueCode::ComplexBufferPhConflict)
    );
}

#[test]
fn wave4b_5_sumo_ulp1_retired_seg_gate_homopolymers_and_poly_gln_rebased_warning() {
    assert_eq!(CURATED_MOTIFS.len(), 89);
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
        ("A200", "A".repeat(200)),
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
        assert!(ch.protein_sol_score.is_none(), "{name}");
        assert_no_code(
            &diags,
            AuditPassCode::CytosolicExpressionSolubilityPass,
            name,
        );
        let skip = find_code(
            &diags,
            AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
        )
        .expect("psol skip");
        assert!(
            skip.severity == ConstructDiagnosticSeverity::Skipped
                && skip.message.contains("entropy")
        );
        if name == "C80" || name == "HIS_TEV_C80" {
            assert!(ch.cofactors.is_empty());
            assert_no_code(&diags, AuditIssueCode::FeSClusterO2LabileWarn, name);
        }
        if name == "Q200" {
            assert!(ch.cp().nt_pyroglutamate_risk);
            assert_has_code(&diags, AuditIssueCode::NeoNtermPyroglutamate, "Q200");
            let pq = find_code(&diags, AuditIssueCode::PolyGlnAmyloidRisk).expect("polyQ");
            assert_eq!(
                (pq.severity, pq.span),
                (ConstructDiagnosticSeverity::Warning, Some(cspan(1, 200)))
            );
            assert!(ch.status >= ConstructPreFlightStatus::Warning);
        }
    }

    let rep_tq = audit_fasta(
        &svc,
        &format!(">HIS_TEV_Q40\nMHHHHHHSSGENLYFQG{}\n", "Q".repeat(40)),
    );
    let pq_diags = rep_tq.all_diagnostics();
    assert_eq!(
        find_code(&pq_diags, AuditIssueCode::PolyGlnAmyloidRisk)
            .expect("HIS_TEV_Q40")
            .span,
        Some(cspan(18, 57))
    );
}

#[test]
fn wave4b_r1_long_idr_secreted_crop_preserves_native_sp() {
    let seq = parse_res(concat!(
        "MALWMRLLPLLALLALWGPDPAAA",
        "VKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKVKLSDGEWQLVLNVWGK",
        "GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPGSQEP"
    ));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.longest_idr = 55;
    let mut idr = topo_span(TopologySpanKind::LowComplexityIdr, 121, 175, 0.95);
    idr.provenance = Some(DisorderSpanProvenance::Confirmed3d);
    chain.soluble_core_crop = Some(SolubleCoreCropDto {
        crop_applied: true,
        recommended_span: Some(cspan(25, 120)),
        signal_peptide_cleavage_pos: Some(cpos(24)),
        trimmed_n_term_residues: 24,
        trimmed_c_term_residues: 55,
        topology_spans: vec![topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.4), idr],
        ..empty_crop_dto()
    });
    let crop_decision = resolve_intent_crop_decision(
        chain.crop(),
        ConstructCompartmentIntent::Secreted,
        None,
        None,
    );
    let diags = TestDiagFixtureSpec::new(&chain)
        .intent(ConstructCompartmentIntent::Secreted)
        .raw_membrane_topo(MembraneNTermTopology::LumenalOrPeriplasmicOutside)
        .post_sp_cys(0)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(crop_decision)
        .emit();
    let idr_diag =
        find_code(&diags, AuditIssueCode::LongDisorderedSegment).expect("LONG_DISORDERED_SEGMENT");
    assert_eq!(idr_diag.action_payload.as_deref(), Some("1:120"));
    assert!(
        idr_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("preserving native signal peptide"))
    );
}

#[test]
fn wave4b_r1_tag_internal_idr_and_x40_canonical_length() {
    let tagged_crop = SolubleCoreCropDto {
        recommended_span: Some(cspan(1, 550)),
        topology_spans: vec![topo_span(TopologySpanKind::LowComplexityIdr, 1, 20, 0.9)],
        ..empty_crop_dto()
    };
    match resolve_intent_crop_decision(
        &tagged_crop,
        ConstructCompartmentIntent::Cytosolic,
        Some((
            crate::chain_eval::outcomes::CropAbstentionKind::MsaConservedMotifAnchor,
            "abstention",
        )),
        Some(cspan(396, 550)),
    ) {
        CropDecision::Abstained { span, .. } => assert_eq!(span, None),
        other => panic!("expected Abstained with None span, got {other:?}"),
    }

    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let rep = audit_fasta(&svc, ">AMBIG_16CANON_5X\nMKTAYIAKQRQISFVKXXXXX\n");
    let diags = rep.all_diagnostics();
    let skip = find_code(
        &diags,
        AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
    )
    .expect("psol skip");
    assert!(skip.message.contains("(16 aa)") && !skip.message.contains("(21 aa)"));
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
        build_test_chain_diagnostics(ch, ConstructCompartmentIntent::Cytosolic, false, &[], &[])
    };

    assert_no_code(
        &eval_cyto(&mk_chain(
            vec![cpos(40), cpos(43), cpos(55), cpos(58)],
            None,
        )),
        AuditIssueCode::DisulfideInCytosolic,
        "Zn4 cage",
    );
    assert_has_code(
        &eval_cyto(&mk_chain(vec![], None)),
        AuditIssueCode::DisulfideInCytosolic,
        "plain disulfide",
    );

    for (label, class) in [
        ("CDP", CofactorClass::SmallMoleculeLigandOrInhibitor),
        ("CUR", CofactorClass::FoldingEssentialLigand),
    ] {
        assert_has_code(
            &eval_cyto(&mk_chain(vec![cpos(40), cpos(43)], Some((label, class)))),
            AuditIssueCode::DisulfideInCytosolic,
            label,
        );
    }
    for label in ["Copper (Cu2+)", "FE2", "ZN"] {
        assert_no_code(
            &eval_cyto(&mk_chain(
                vec![cpos(40), cpos(43)],
                Some((label, CofactorClass::ProstheticMetalOrRedox)),
            )),
            AuditIssueCode::DisulfideInCytosolic,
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
    ctx.has_full_cov_exp_pdb = true;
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
fn d2_5_and_d2_6_serp_non_globular_abstention_and_pross_colloidal_charge_filter() {
    // 4 basic + 2 His vs 3 acidic -> Safe pI = 8.19; L11E drops pI to 6.93 inside [6.90, 7.90]; L11K -> 9.11 Safe!
    let raw_30 = parse_res("KTAYIAKQRQLSFVCSHFSHQLEERLGLIE");
    assert!(
        filter_pross_proposals_colloidal_safe(&raw_30, 0, &[make_pross_mut(11, 'L', 'E', -0.9)], 4)
            .is_empty()
    );
    let kept = filter_pross_proposals_colloidal_safe(
        &raw_30,
        0,
        &[
            make_pross_mut(11, 'L', 'E', -0.9),
            make_pross_mut(11, 'L', 'K', -0.7),
        ],
        4,
    );
    assert_eq!((kept.len(), kept[0].target_aa), (1, 'K'));

    let mut chain = make_minimal_chain_dto(&raw_30);
    chain.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.4,
        folded_surface_residues_count: 25,
        ..default_surface_audit()
    });
    let diags = TestDiagFixtureSpec::new(&chain)
        .clade(CladeEvalOutcome::Audited {
            cluster_homologs: 50,
            aligned_homologs: 50,
            neff: 30.0,
            aligned_pct_id: 95.0,
            aligned_cols: 30,
            violations: Vec::new(),
            aligned_span: None,
            unaudited_segments: Vec::new(),
        })
        .fitness(FitnessEvalOutcome::NotApplicable)
        .pross(RescueTrackOutcome::Skipped(
            ProssRescueAbstention::ColloidalChargeBlocked,
        ))
        .serp(RescueTrackOutcome::Skipped(
            SerpRescueAbstention::NonGlobularFold,
        ))
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_has_code_sev(
        &diags,
        AuditSkippedCode::SerpRescueSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "non-globular",
    );
    let pross_skip = find_code(&diags, AuditSkippedCode::ProssRescueSkipped).expect("pross skip");
    assert!(
        pross_skip.severity == ConstructDiagnosticSeverity::Skipped
            && pross_skip.message.contains("isoelectric precipitation")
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
    let spans: Vec<ConstructSpan1> = partition_chain_motifs(&[], &ctx)
        .nglyc_sites
        .iter()
        .map(|s| s.span)
        .collect();
    assert_eq!(spans, vec![cspan(40, 43)]);
}

#[test]
fn d2_9_and_d2_10_type1_crop_orientation_and_omp_beta_barrel_wording() {
    let mut type1 = parse_res("MKLLVLLLLLLVLLLLLLGAAA");
    type1.extend(parse_res(&"ILVFYAEKGS".repeat(10)));
    type1.extend(parse_res("LILVFLIVLAILVFLIVLAILVF"));
    type1.extend(parse_res(&"ILVFYADKGT".repeat(6)));
    let poly = PolypeptideSlice::full_length(&type1);
    let sp_ov = SignalPeptideOverride::curated_flag(true);
    let sp_sec = compute_soluble_core_crop_with_anchors_sp_and_intent(
        poly,
        &[],
        sp_ov,
        ConstructCompartmentIntent::Secreted,
    )
    .recommended_span
    .expect("sec");
    let sp_cyto = compute_soluble_core_crop_with_anchors_sp_and_intent(
        poly,
        &[],
        sp_ov,
        ConstructCompartmentIntent::Cytosolic,
    )
    .recommended_span
    .expect("cyto");
    assert!(sp_sec.end_1based() < 125 && sp_cyto.start_1based() > 140);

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
    assert_no_code(
        &diags,
        AuditIssueCode::SolubleOrthologRescueAvailable,
        "OMP no ortholog",
    );
}

#[test]
fn d2_r1_holo_propagate_cross_pdb_metal_replication_and_extended_helix_fold_authority() {
    let mut seq = vec![Residue::A; 40];
    (seq[10], seq[12], seq[14], seq[16]) = (Residue::C, Residue::H, Residue::D, Residue::E);
    let atoms: Vec<BackboneResidueAtoms> = (0..40)
        .map(|i| {
            let ca = match i {
                10 => [1.5, 0.0, 0.0],
                12 => [-1.5, 0.0, 0.0],
                14 => [0.0, 1.5, 0.0],
                16 => [0.0, -1.5, 0.0],
                _ => {
                    #[expect(clippy::cast_precision_loss, reason = "i < 40 fits in f32")]
                    let x = 20.0 + (i as f32) * 3.8;
                    [x, 0.0, 0.0]
                }
            };
            atom_at_ca(ca, 0.8)
        })
        .collect();
    let (ca, zn, mg) = (
        CofactorCode::from_ascii_const(b"CA"),
        CofactorCode::from_ascii_const(b"ZN"),
        CofactorCode::from_ascii_const(b"MG"),
    );
    let mut seen = Vec::new();
    let mk = |acc, codes: &[CofactorCode]| {
        make_holo_p3d_ctx(&seq, atoms.clone(), acc, codes, &[10, 12, 14, 16])
    };

    assert!(
        accept_propagated_holo_candidate(&mk(None, &[zn]), &seq, true, &mut seen).is_none()
            && seen.is_empty()
    );
    assert!(
        accept_propagated_holo_candidate(&mk(Some("1AAA_A"), &[ca]), &seq, true, &mut seen)
            .is_none()
    );
    assert!(
        accept_propagated_holo_candidate(&mk(Some("2BBB_A"), &[zn]), &seq, true, &mut seen)
            .is_none()
    );
    assert!(
        accept_propagated_holo_candidate(&mk(Some("2BBB_B"), &[zn]), &seq, true, &mut seen)
            .is_none()
    );
    let accepted =
        accept_propagated_holo_candidate(&mk(Some("3CCC_A"), &[zn, mg]), &seq, true, &mut seen)
            .expect("ZN replicated");
    assert_eq!(accepted.verified_cofactors, vec![zn]);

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
fn d2_r2_propagated_mixed_cofactor_preserves_subcore_isolation() {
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
                    #[expect(clippy::cast_precision_loss, reason = "i < 45 fits in f32")]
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
    let res = validate_holo_chain_cofactors(&ctx, &seq, true);
    assert!(res.verified_cofactors.contains(&zn));
    assert!(
        [5usize, 7, 9, 11]
            .iter()
            .all(|idx| res.propagated_metal_cys_construct_indices.contains(idx))
    );
    assert!(
        !res.propagated_metal_cys_construct_indices
            .contains(&20usize)
    );
}

fn make_disjoint_pocket_ctx(
    seq: &[Residue],
    acc: &str,
    codes: &[CofactorCode],
    contacts: &[u16],
) -> PrecomputedCluster3d {
    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            let ca = match i {
                10 => [1.5, 0.0, 0.0],
                12 => [-1.5, 0.0, 0.0],
                14 => [0.0, 1.5, 0.0],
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
                    #[expect(clippy::cast_precision_loss, reason = "i < 45 fits in f32")]
                    let x = 100.0 + (i as f32) * 3.8;
                    [x, 0.0, 0.0]
                }
            };
            atom_at_ca(ca, 0.6)
        })
        .collect();
    make_holo_p3d_ctx(seq, atoms, Some(acc), codes, contacts)
}

#[test]
fn d2_r2_and_r3_replicated_metal_subset_recomputes_pocket_mask_and_preserves_atp_mg() {
    let (ca, atp, mg, zn) = (
        CofactorCode::from_ascii_const(b"CA"),
        CofactorCode::from_ascii_const(b"ATP"),
        CofactorCode::from_ascii_const(b"MG"),
        CofactorCode::from_ascii_const(b"ZN"),
    );

    // 1. CA replicated across 1AAA and 2BBB; unreplicated ZN pocket/Cys cleared
    let mut seq_ca = vec![Residue::A; 45];
    (seq_ca[10], seq_ca[12], seq_ca[14]) = (Residue::D, Residue::E, Residue::D);
    (seq_ca[25], seq_ca[27], seq_ca[29], seq_ca[31]) =
        (Residue::C, Residue::C, Residue::H, Residue::H);
    let mut seen_ca = Vec::new();
    assert!(
        accept_propagated_holo_candidate(
            &make_disjoint_pocket_ctx(&seq_ca, "1AAA_A", &[ca], &[10, 12, 14]),
            &seq_ca,
            true,
            &mut seen_ca
        )
        .is_none()
    );
    let acc_ca = accept_propagated_holo_candidate(
        &make_disjoint_pocket_ctx(&seq_ca, "2BBB_A", &[ca, zn], &[10, 12, 14, 25, 27, 29, 31]),
        &seq_ca,
        true,
        &mut seen_ca,
    )
    .expect("CA accepted");
    assert_eq!(acc_ca.verified_cofactors, vec![ca]);
    assert!(acc_ca.propagated_metal_cys_construct_indices.is_empty());
    assert!([10, 12, 14].iter().all(|&i| acc_ca.cofactor_pocket_mask[i]));
    assert!(
        [25, 27, 29, 31]
            .iter()
            .all(|&i| !acc_ca.cofactor_pocket_mask[i])
    );

    // 2. ATP-supported MG replicated across 1AAA and 2BBB survives metal subset recompute
    let mut seq_mg = seq_ca;
    (seq_mg[12], seq_mg[14]) = (Residue::G, Residue::K);
    let mut seen_mg = Vec::new();
    assert!(
        accept_propagated_holo_candidate(
            &make_disjoint_pocket_ctx(&seq_mg, "1AAA_A", &[atp, mg], &[10, 12, 14]),
            &seq_mg,
            true,
            &mut seen_mg
        )
        .is_none()
    );
    let acc_mg = accept_propagated_holo_candidate(
        &make_disjoint_pocket_ctx(
            &seq_mg,
            "2BBB_A",
            &[atp, mg, zn],
            &[10, 12, 14, 25, 27, 29, 31],
        ),
        &seq_mg,
        true,
        &mut seen_mg,
    )
    .expect("MG accepted");
    assert_eq!(acc_mg.verified_cofactors, vec![mg]);
    assert!(acc_mg.propagated_metal_cys_construct_indices.is_empty());
    assert!([10, 12, 14].iter().all(|&i| acc_mg.cofactor_pocket_mask[i]));
    assert!(
        [25, 27, 29, 31]
            .iter()
            .all(|&i| !acc_mg.cofactor_pocket_mask[i])
    );
}

// =============================================================================
// Wave S3B PROSS Depth, Cofactor Contracts, Topology & DOMAK
// =============================================================================

#[test]
fn s3b_pross_depth_threshold_and_wt_rebasing_with_serp_msa_preservation() {
    let seq = parse_res("LVWFILVWFILVWFILVWFILVWFILVWFI");
    let atoms: Vec<BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test len = 30")]
            let x = (i as f32) * 18.0;
            place_atom_with_cb([x, 0.0, 0.0])
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let (_, mut hoisted) = build_single_sequence_clade_and_hoisted(&seq);
    hoisted.sampled_rows = 40;
    let cid = ClusterId::new(1).expect("cid");

    let build_clade = |neff: f32| CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 40,
        total_cluster_seqs: 40,
        neff,
        neff_per_sqrt_len: 2.0,
        foldability_tier: FoldabilityTier::InsufficientShallow,
        centroid_residues: vec![Residue::A; seq.len()],
        columns: (0..seq.len())
            .map(|idx| {
                let mut counts = [0u32; Residue::COUNT];
                counts[Residue::A.as_usize()] = 20;
                counts[Residue::E.as_usize()] = 18;
                counts[seq[idx].as_usize()] += 2;
                ColumnConservationStats::from_counts(
                    CentroidCol0::try_from_usize(idx).expect("col"),
                    &counts,
                    40,
                    Residue::A,
                )
            })
            .collect(),
    };
    let eval_priors = |clade: &CladeConservationProfile| {
        build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
            active_3d_residues: &seq,
            construct_residues: &seq,
            residue_map: None,
            clade_profile: clade,
            hoisted: &hoisted,
            resolved_3d: &p3d.resolved_3d,
            projection: None,
            quaternary_interface_mask: None,
            cofactor_pocket_mask: None,
            construct_topology_exclude_mask: None,
            atom_topology_exclude_mask: None,
            metal_coordinated_construct_positions: None,
        })
    };

    assert!(ProssDeepCladeEvidence::try_new(15.0, 40).is_none());
    let shallow_priors = eval_priors(&build_clade(15.0));
    assert!(shallow_priors.iter().all(|p| p.has_msa_coverage));
    assert!(
        shallow_priors
            .iter()
            .all(|p| p.aa_log2_odds.iter().all(|&v| !v.is_finite()))
    );

    assert!(ProssDeepCladeEvidence::try_new(25.0, 40).is_some());
    let deep_priors = eval_priors(&build_clade(25.0));
    assert!(deep_priors[0].aa_log2_odds[seq[0].as_usize()].abs() < 1e-4);
    assert!(deep_priors[0].aa_log2_odds[Residue::E.as_usize()] > 1.0);
    assert!(deep_priors[0].aa_log2_odds[Residue::W.as_usize()] < -0.5);
}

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
        !compute_soluble_core_crop_with_anchors_sp_and_intent(
            poly,
            &[],
            sp_ov,
            ConstructCompartmentIntent::Cytosolic
        )
        .crop_applied
    );
    let crop_sec = compute_soluble_core_crop_with_anchors_sp_and_intent(
        poly,
        &[],
        sp_ov,
        ConstructCompartmentIntent::Secreted,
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
            #[expect(clippy::cast_precision_loss, reason = "i < 60")]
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
        #[expect(clippy::cast_precision_loss, reason = "i < 75")]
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
    assert!(
        SolubleCropAbstentionReason::NoFoldedCytosolicCore
            .as_message()
            .contains("Type I")
    );
    let _cof = CofactorAnnotationDto::new(
        "Heme (HEM)",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorProvenance::PdbHolo,
        true,
    );
    assert_eq!(cpos(1).get(), 1);
}

#[expect(
    clippy::cast_precision_loss,
    reason = "synthetic 12-strand beta-barrel indices <= 250 fit losslessly in f32"
)]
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
    assert_eq!(
        crate::rescue::classify_crop_tm_topology(
            &spine_core.soluble_core_crop,
            spine_core.membrane_slabs_3d.has_omp_beta_barrel_3d,
        ),
        ChainTopologyClass::OuterMembraneBetaBarrel,
        "evaluate_cluster_3d_surface_and_rescue helper must preserve INV-AUDIT-PARITY-3 for 3D beta-OMPs"
    );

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
    };
    let soluble_atoms = make_extended_strand(len, [0.0, 0.0, 0.0]);
    let exp_partial = build_synthetic_precomputed_3d(&seq, soluble_atoms.clone(), None);
    let dual_partial = crate::crop_3d::DualTrackMembraneSlabs3d::build(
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
    let dual_full = crate::crop_3d::DualTrackMembraneSlabs3d::build(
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
        crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
            cofs,
            pvault_core::biophysics::EffectiveExpressionHost::EColi,
            &mut sink,
        );
        flatten_check_emissions(&sink.into_emissions(), &[])
    };

    // 1. TorA with 100%-ID experimental 9H4T (6MO + PGD, zero Fe-S): PF00384 Fe-S prior refuted.
    let ctx_tora_3d = ContextualMotifContext {
        verified_3d_cofactors: &holo_moly,
        has_full_cov_exp_pdb: true,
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
        AuditIssueCode::FeSClusterO2LabileWarn,
        "tora apo",
    );
    assert_has_code_sev(
        &apo_diags,
        AuditIssueCode::CofactorSupplementationHint,
        ConstructDiagnosticSeverity::Info,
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
            has_full_cov_exp_pdb: true,
            pdom_cofactors: &[pf00384],
            ..default_motif_ctx(
                PolypeptideSlice::full_length(&seq),
                ConstructCompartmentIntent::Cytosolic,
            )
        };
        let out = partition_chain_motifs(&[], &ctx);
        assert_has_code_sev(
            &emit_cofs(&out.cofactors),
            AuditIssueCode::FeSClusterO2LabileWarn,
            ConstructDiagnosticSeverity::Warning,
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
        crate::diagnostics::multimer::emit_complex_cofactor_diagnostics(
            cofs,
            pvault_core::biophysics::EffectiveExpressionHost::EColi,
            &mut sink,
        );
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
        has_full_cov_exp_pdb: true,
        ..default_motif_ctx(
            PolypeptideSlice::full_length(&fer_seq),
            ConstructCompartmentIntent::Cytosolic,
        )
    };
    let out_fer = partition_chain_motifs(&[fer_motif], &ctx_fer);
    assert_has_code_sev(
        &emit_cofs(&out_fer.cofactors),
        AuditIssueCode::FeSClusterO2LabileWarn,
        ConstructDiagnosticSeverity::Warning,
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
        assert_has_code_sev(
            &emit_cofs(&merged),
            AuditIssueCode::FeSClusterO2LabileWarn,
            ConstructDiagnosticSeverity::Warning,
            "commutative fes merge",
        );
    }
}

#[test]
fn audit_retirements_psol_binary_ndegron_cleaved_only_and_pross_skip() {
    let seq60 = parse_res("MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMN");

    // 1. Protein-Sol binary boundary at 0.35 (0.34 -> LOW, 0.35/0.408 -> PASS, NaN -> abstain).
    for (score, exp_low, exp_pass) in [
        (0.34_f32, true, false),
        (0.35_f32, false, true),
        (0.408_f32, false, true),
        (f32::NAN, false, false),
    ] {
        let mut ch = make_minimal_chain_dto(&seq60);
        ch.protein_sol_score = Some(score);
        let diags = TestDiagFixtureSpec::new(&ch)
            .clade(CladeEvalOutcome::NoCluster)
            .surface_cys(SurfaceCysEval::Skipped)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit();
        assert_eq!(
            find_code(&diags, AuditIssueCode::CytosolicExpressionSolubilityLow).is_some(),
            exp_low,
            "score={score}"
        );
        assert_eq!(
            find_code(&diags, AuditPassCode::CytosolicExpressionSolubilityPass).is_some(),
            exp_pass,
            "score={score}"
        );
    }

    // 2. Uncleaved intact cytosolic GPX1-like N-terminus emits N_DEGRON_SKIPPED and zero risk,
    //    and clears mature_n_degron / n_degron_summary in full end-to-end audit.
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let gpx1_rep = audit_fasta(
        &svc,
        ">GPX1_INTACT\nMCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLCGTTVRDYTQMN",
    );
    let gpx1_cp = gpx1_rep.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cleavage_profile");
    assert!(gpx1_cp.mature_n_degron.is_none() && gpx1_cp.n_degron_summary.is_none());
    let gpx1_diags = gpx1_rep.all_diagnostics();
    assert_no_code(&gpx1_diags, AuditIssueCode::NDegronHalfLifeRisk, "gpx1");
    assert_has_code_sev(
        &gpx1_diags,
        AuditSkippedCode::NDegronSkipped,
        ConstructDiagnosticSeverity::Skipped,
        "gpx1 skip",
    );
}

#[test]
fn audit_retirements_gravy_unmodeled_long_sap3d_outcome_and_ortholog_gating() {
    let orth = OrthologBackupDto {
        seq_id: 2,
        accession: "ORTH_01".to_owned(),
        taxon_label: "Bos taurus".to_owned(),
        seq_len: 260,
        pct_id_to_centroid: 90,
        pct_id_to_query: Some(88),
        tm_helices: 0,
        gravy: -0.5,
        cys_count: 1,
        aliphatic_index: 75.0,
        sequence: None,
    };

    // 1. Short < 50 aa hydrophobic peptide (Insulin B-like 30 aa): zero GRAVY issue & zero Pass.
    let ins_b = parse_res("FVNQHLCGSHLVEALYLVCGERGFFYTPKT");
    let mut ch_short = make_minimal_chain_dto(&ins_b);
    ch_short.gravy = Some(0.35);
    ch_short.backup_orthologs = vec![orth.clone()];
    let d_short = TestDiagFixtureSpec::new(&ch_short)
        .clade(CladeEvalOutcome::NoCluster)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_no_code(&d_short, AuditIssueCode::PositiveGravyHydrophobic, "ins_b");
    assert_no_code(
        &d_short,
        AuditPassCode::GlobularOrderAndHydropathyPass,
        "ins_b pass",
    );
    assert_no_code(
        &d_short,
        AuditIssueCode::SolubleOrthologRescueAvailable,
        "ins_b orth",
    );

    // 2. >= 50 aa 3D-covered benign SAP (0.90) with positive GRAVY: zero GRAVY issue, zero
    //    unprompted ortholog nag, emits GLOBULAR_ORDER_AND_HYDROPATHY_PASS.
    let seq60 = parse_res("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let mut ch_3d_ok = make_minimal_chain_dto(&seq60);
    ch_3d_ok.gravy = Some(0.45);
    ch_3d_ok.protein_sol_score = Some(0.408);
    ch_3d_ok.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.90,
        folded_surface_residues_count: 55,
        ..default_surface_audit()
    });
    ch_3d_ok.backup_orthologs = vec![orth.clone()];
    let d_3d_ok = TestDiagFixtureSpec::new(&ch_3d_ok)
        .clade(CladeEvalOutcome::NoCluster)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_no_code(&d_3d_ok, AuditIssueCode::PositiveGravyHydrophobic, "3d ok");
    assert_no_code(
        &d_3d_ok,
        AuditIssueCode::SolubleOrthologRescueAvailable,
        "3d ok orth",
    );
    assert_has_code_sev(
        &d_3d_ok,
        AuditPassCode::GlobularOrderAndHydropathyPass,
        ConstructDiagnosticSeverity::Pass,
        "3d ok pass",
    );

    // 3. >= 50 aa 3D-covered extreme SAP (1.80 >= 1.65): triggers HYDROPHOBIC_SURFACE_PATCH_3D
    //    and SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE, and suppresses GLOBULAR_ORDER_AND_HYDROPATHY_PASS.
    let mut ch_3d_sap = ch_3d_ok.clone();
    ch_3d_sap.surface_audit.as_mut().expect("surf").max_sap_8a = 1.80;
    let d_3d_sap = TestDiagFixtureSpec::new(&ch_3d_sap)
        .clade(CladeEvalOutcome::NoCluster)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .emit();
    assert_has_code_sev(
        &d_3d_sap,
        AuditIssueCode::HydrophobicSurfacePatch3d,
        ConstructDiagnosticSeverity::Warning,
        "3d sap warn",
    );
    assert_has_code_sev(
        &d_3d_sap,
        AuditIssueCode::SolubleOrthologRescueAvailable,
        ConstructDiagnosticSeverity::Info,
        "3d sap orth",
    );
    assert_no_code(
        &d_3d_sap,
        AuditPassCode::GlobularOrderAndHydropathyPass,
        "3d sap no pass",
    );
}

#[test]
fn audit_retirements_hydropathy_pass_abstention_safety() {
    // Abstention safety: NaN/Inf max_sap_8a, NaN/None GRAVY, AllDisordered3d,
    // SeveredGlobularCore, tm_helices > 0, and OMP beta-barrel NEVER emit false Pass.
    let seq60 = parse_res(&"AILVFMG".repeat(9));
    let mut ch_3d_ok = make_minimal_chain_dto(&seq60);
    ch_3d_ok.gravy = Some(0.45);
    ch_3d_ok.surface_audit = Some(ChainSurfaceAuditDto {
        max_sap_8a: 0.90,
        folded_surface_residues_count: 55,
        ..default_surface_audit()
    });
    let mut ch_nan_sap = ch_3d_ok.clone();
    ch_nan_sap.surface_audit.as_mut().expect("surf").max_sap_8a = f32::NAN;
    let mut ch_nan_gravy = make_minimal_chain_dto(&seq60);
    ch_nan_gravy.gravy = Some(f32::NAN);
    let mut ch_tm = ch_3d_ok.clone();
    ch_tm.tm_helices = 1;
    let intact_3d = crate::chain_eval::Structural3dRegime::resolve(
        true,
        55,
        crate::chain_eval::DomainCompleteness::Complete,
        None,
    );
    for (label, ch_case, bio, regime) in [
        (
            "nan_sap",
            ch_nan_sap,
            ChainBiologyClass::default(),
            intact_3d,
        ),
        (
            "nan_gravy",
            ch_nan_gravy,
            ChainBiologyClass::default(),
            crate::chain_eval::Structural3dRegime::UnmodeledNo3d,
        ),
        (
            "all_disordered",
            ch_3d_ok.clone(),
            ChainBiologyClass::default(),
            crate::chain_eval::Structural3dRegime::AllDisordered3d,
        ),
        (
            "severed_core",
            ch_3d_ok.clone(),
            ChainBiologyClass::default(),
            crate::chain_eval::Structural3dRegime::SeveredGlobularCore,
        ),
        (
            "tm_cyto",
            ch_tm,
            ChainBiologyClass {
                topology: ChainTopologyClass::SinglePassTm,
                ..ChainBiologyClass::default()
            },
            intact_3d,
        ),
        (
            "omp_cyto",
            ch_3d_ok,
            ChainBiologyClass {
                topology: ChainTopologyClass::OuterMembraneBetaBarrel,
                ..ChainBiologyClass::default()
            },
            intact_3d,
        ),
    ] {
        let diags = TestDiagFixtureSpec::new(&ch_case)
            .biology(bio)
            .structural_regime(regime)
            .clade(CladeEvalOutcome::NoCluster)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit();
        assert_no_code(&diags, AuditPassCode::GlobularOrderAndHydropathyPass, label);
    }
}

#[test]
fn nit3_prokaryotic_eukaryotic_nuclear_motif_suppression_and_dto_issue_lockstep() {
    let mk_motif = |id: &str, name: &str| RemovedFunctionalMotifDto {
        motif_id: id.to_owned(),
        name: name.to_owned(),
        span: cspan(12, 24),
    };
    let nes = mk_motif(
        "nuclear_export_nes",
        "CRM1 Leucine-Rich Nuclear Export (NES)",
    );
    let nls = mk_motif("nls_monopartite", "Classical Monopartite NLS");
    let bi_nls = mk_motif("bipartite_nls", "Classical Bipartite NLS");
    let myr = mk_motif("myristoylation_n_gly", "N-Myristoylation (N-terminal Gly)");

    let mk_ctx = |host, kingdom| crate::crop_3d::RemovedMotifPlausibilityCtx {
        intent: ConstructCompartmentIntent::Cytosolic,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        requested_host: host,
        taxonomic_kingdom: kingdom,
    };

    // Suppressed under explicit E. coli host OR prokaryotic taxonomy (Bacteria / Archaea).
    for (host, kingdom) in [
        (ExpressionHost::EColi, TaxonomicKingdom::Unknown),
        (ExpressionHost::EColi, TaxonomicKingdom::Metazoa),
        (ExpressionHost::Auto, TaxonomicKingdom::Bacteria),
        (ExpressionHost::Auto, TaxonomicKingdom::Archaea),
    ] {
        let ctx = mk_ctx(host, kingdom);
        for m in [&nes, &nls, &bi_nls] {
            assert!(
                !is_removed_functional_motif_compartment_plausible(m, &[], ctx),
                "{} must be suppressed for ({host:?}, {kingdom:?})",
                m.motif_id
            );
        }
        // Non-nuclear motif keeps existing plausibility rules.
        assert!(is_removed_functional_motif_compartment_plausible(
            &myr,
            &[],
            ctx
        ));
    }

    // Preserved for eukaryotic or unclassified synthetic proteins under Auto / Mammalian hosts.
    for (host, kingdom) in [
        (ExpressionHost::Auto, TaxonomicKingdom::Metazoa),
        (ExpressionHost::Mammalian, TaxonomicKingdom::Unknown),
        (ExpressionHost::Auto, TaxonomicKingdom::Unknown),
    ] {
        let ctx = mk_ctx(host, kingdom);
        for m in [&nes, &nls, &bi_nls] {
            assert!(
                is_removed_functional_motif_compartment_plausible(m, &[], ctx),
                "{} must be preserved for ({host:?}, {kingdom:?})",
                m.motif_id
            );
        }
    }

    // DTO filter + Stage-4 diagnostic lockstep on bacterial TorA-like crop.
    let seq = parse_res(&"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV".repeat(3));
    let mut crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(35, 120));
    crop.removed_functional_motifs = vec![nes.clone(), nls, bi_nls];
    let mut dto_crop = crop.clone();
    filter_compartment_implausible_removed_motifs(
        &mut dto_crop,
        mk_ctx(ExpressionHost::Auto, TaxonomicKingdom::Bacteria),
    );
    assert!(
        dto_crop.removed_functional_motifs.is_empty(),
        "bacterial crop must strip all eukaryotic nuclear motifs"
    );

    // Even if raw crop still carries CRM1 NES, Stage-4 emitter applies the exact same predicate.
    let mut ch = minimal_chain_dto(120);
    ch.soluble_core_crop = Some(crop);
    let diags = TestDiagFixtureSpec::new(&ch)
        .slice_kind(crate::diagnostics::SliceKind::CroppedCore {
            crop_span: cspan(35, 120),
            raw_has_native_leading_sp: false,
        })
        .biology(ChainBiologyClass {
            taxonomic_kingdom: TaxonomicKingdom::Bacteria,
            ..ChainBiologyClass::default()
        })
        .emit();
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditIssueCode::CropExcisesFunctionalMotif),
        "bacterial cropped core must emit zero CropExcisesFunctionalMotif for CRM1 NES/NLS: {diags:?}"
    );
}
