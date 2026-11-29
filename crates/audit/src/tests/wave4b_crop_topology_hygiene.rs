//! Wave 4B regression tests:
//! 1. Intent-safe `CropDecision` & native SP retention under `Secreted`/`Membrane`
//!    (`INS_HUMAN`, `OMPA_ECOLI`, `LYSC_HUMAN`, `EGFR_HUMAN`), mature post-SP GRAVY, and
//!    internal-linker `SOLUBLE_CORE_CROP_SKIPPED` abstention guard (`INV-W4B-CROP-INTENT-1`).
//! 2. Rescue variant composition onto `CropDecision::Recommended` (including `SRC_HUMAN`-like
//!    N-tail crop, native SP preservation, pre-truncation mature-core filtering, `SERp` colloidal
//!    guard, PROSS deduplication) and `ADRB2`-like membrane tail-crop `wt_cropped_core`
//!    (`INV-W4B-VARIANT-COMPOSE-2`).
//! 3. Lumenal/ectodomain sidedness for secreted N-glycosylation & disulfide Cys parity on
//!    Type I TM receptors (`EGFR_HUMAN`) and multi-TM `CroppedCore` slices
//!    (`INV-W4B-ECTODOMAIN-SIDE-3`).
//! 4. Homo-oligomer buffer remediation (`16x Ubq`) and typed `ComplexBufferOutcome`
//!    cross-references (`HBA+HBB` -> `COMPLEX_BUFFER_PH_NARROW_WINDOW`)
//!    (`INV-W4B-HOMOMER-BUFFER-4`).
//! 5. Retirement of `@sumo_ulp1_gg` (`CURATED_MOTIFS.len() == 90`), tag-invariant Wootton-Federhen
//!    SEG applicability gate (`A*200`, `C*80`, `His6-TEV-C*80`, `Q*200`), uninitiated `^Q`
//!    pyroglutamate consistency, and `>= 36 Q` `POLY_GLN_AMYLOID_RISK` with expressed-frame
//!    coordinate rebasing (`INV-W4B-SEG-GATE-5`).

use super::fixtures::{
    build_polymorphic_audit_test_service, build_synthetic_precomputed_3d, cpos, cspan,
    derive_test_biology_class, make_minimal_chain_dto, make_unconserved_cys_clade,
    synthesize_compact_globular_backbone,
};
use crate::chain_eval::outcomes::{CropDecision, CropReason};
use crate::chain_eval::{
    ChainAuditExecutionMode, ChainTopologyClass, CladeEvalOutcome, ComplexStoichiometryKind,
    ContextualMotifContext, DomainCompleteness, LinkerEvalOutcome, PrecomputedChainSpine,
    RescueTrackOutcome, SurfaceCysEval, partition_chain_motifs,
};
use crate::crop_3d::{
    FourLayerCropInput, crop_decision_variant_span, resolve_4layer_3d_soluble_core_crop,
    resolve_intent_crop_decision,
};
use crate::diagnostics::{
    AuditedSlice, OneDDiagnosticsContext, OrthologComplexContext,
    complex_buffer::{
        ComplexBufferDirective, evaluate_complex_colysis_ph_diagnostics,
        reconcile_chain_isoelectric_cross_refs,
    },
    emit_slice_diagnostics,
};
use crate::dto::{ChainSurfaceAuditDto, ChainViabilityDto, ConstructDiagnosticItemDto};
use crate::surface_and_rescue::{PrecomputedChainSpineCore, SpineCoreBuildSpec};
use crate::{
    ConstructAuditQuery, ConstructPreFlightStatus, VariantSynthesisContext, VaultAuditExt,
    synthesize_variant_panel_with_context,
};
use pvault_3d::{ExposedFreeCysDto, ProssRescueMutationDto, SerpPatchDto};
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, DisorderSpanProvenance, MembraneNTermTopology,
    SignalPeptideOverride, SolubleCoreCropDto, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop, evaluate_isoelectric_buffer_audit,
};
use pvault_core::types::{PolypeptideSlice, Residue, SequenceTermini};
use pvault_query::prosite::{CURATED_MOTIFS, scan_sequence_motifs};
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::discovery::PrecomputedCluster3d;
use std::sync::Arc;

const INS_HUMAN_SEQ: &str = "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN";

// Human lysozyme P61626 (native 1..=18 SP + 130 aa mature soluble enzyme)
const LYSC_HUMAN_SEQ: &str = "MKALIVLGLVLLSVTVQGKVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV";

// Ubiquitin (76 aa, neutral/low charge at pH 7.4)
const UBQ_SEQ: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";

// Hemoglobin alpha + beta (narrow safe co-lysis window ~6.00..=6.25)
const HBA_SEQ: &str = "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR";
const HBB_SEQ: &str = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH";

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn empty_crop_dto() -> SolubleCoreCropDto {
    compute_soluble_core_crop(PolypeptideSlice::full_length(&[]))
}

fn topo_span(kind: TopologySpanKind, start: u16, end: u16, score: f32) -> TopologySpanDto {
    TopologySpanDto {
        kind,
        span: cspan(start, end),
        peak_score: score,
        provenance: Some(DisorderSpanProvenance::Fallback1d),
        oligomer_state: None,
        heptad_stutters: None,
    }
}

fn make_spine(
    poly: PolypeptideSlice<'_>,
    pre_resolved_3d: Option<Arc<PrecomputedCluster3d>>,
) -> PrecomputedChainSpine {
    let len = poly.residues().len();
    let core = PrecomputedChainSpineCore::build_with_spec(SpineCoreBuildSpec {
        construct_slice: poly,
        pre_resolved_3d: pre_resolved_3d.as_deref(),
        afdb_disorder_track: None,
        sp_override: SignalPeptideOverride::Predicted,
        curated_stored_tm_helices: None,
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

fn make_pross_mut(pos: u16, wt_aa: char, target_aa: char) -> ProssRescueMutationDto {
    ProssRescueMutationDto {
        position_1based: cpos(pos),
        wt_aa,
        target_aa,
        wt_sap_8a: 0.72,
        predicted_delta_sap_8a: -0.45,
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

#[test]
fn wave4b_1_ins_human_secreted_retains_native_sp_and_uses_mature_post_sp_gravy() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let ins_fasta = format!(">INS_HUMAN\n{INS_HUMAN_SEQ}\n");
    let mut query = ConstructAuditQuery::new(&ins_fasta);
    query.intent = ConstructCompartmentIntent::Secreted;
    let rep = svc
        .audit_construct(&query)
        .expect("INS_HUMAN secreted audit");
    let ch = &rep.chains[0];

    // Native SP is required under Secreted intent -> must NOT recommend cropping 25..=110
    assert!(
        !ch.crop().crop_applied,
        "INS_HUMAN under Secreted intent must NOT mark SP-only trim as crop_applied: {:?}",
        ch.soluble_core_crop
    );
    assert_eq!(
        resolve_intent_crop_decision(ch.crop(), ConstructCompartmentIntent::Secreted, None, None,),
        CropDecision::NotNeeded
    );
    assert!(
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_CORE_CROP_AVAILABLE"),
        "INS_HUMAN secreted must never emit SOLUBLE_CORE_CROP_AVAILABLE: {:?}",
        rep.all_diagnostics()
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !ch.recommended_variants
            .iter()
            .any(|v| v.variant_id == "wt_cropped_core"),
        "INS_HUMAN secreted must never emit wt_cropped_core stripping native SP"
    );

    // Pre-cleavage INS_HUMAN GRAVY is > +0.15, while mature proinsulin (25..=110) GRAVY is negative (~-0.10):
    // POSITIVE_GRAVY_HYDROPHOBIC must evaluate strictly on the mature post-SP sequence!
    assert!(
        ch.gravy.unwrap_or(0.0) > 0.10,
        "Sanity check: full preproinsulin GRAVY ({:?}) should be > 0.10",
        ch.gravy
    );
    assert!(
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "POSITIVE_GRAVY_HYDROPHOBIC"),
        "INS_HUMAN secreted mature proinsulin GRAVY is negative so POSITIVE_GRAVY_HYDROPHOBIC must not fire: {:?}",
        rep.all_diagnostics()
    );

    // Conversely, under Cytosolic intent, LYSC_HUMAN SP-only trim MUST remain Recommended.
    let lysc_fasta = format!(">LYSC_HUMAN\n{LYSC_HUMAN_SEQ}\n");
    let mut lysc_q = ConstructAuditQuery::new(&lysc_fasta);
    lysc_q.intent = ConstructCompartmentIntent::Cytosolic;
    let lysc_rep = svc
        .audit_construct(&lysc_q)
        .expect("LYSC_HUMAN cytosolic audit");
    let lysc_ch = &lysc_rep.chains[0];
    assert!(
        lysc_ch.crop().crop_applied,
        "LYSC_HUMAN under Cytosolic intent must continue cropping the N-terminal SP"
    );
    assert!(
        lysc_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_CORE_CROP_AVAILABLE"),
        "LYSC_HUMAN cytosolic must emit SOLUBLE_CORE_CROP_AVAILABLE"
    );
    assert!(
        lysc_ch
            .recommended_variants
            .iter()
            .any(|v| v.variant_id == "wt_cropped_core"),
        "LYSC_HUMAN cytosolic must emit wt_cropped_core"
    );
}

#[test]
fn wave4b_1_secreted_high_gravy_uses_secretory_remediation_never_cytosolic_sumo() {
    let seq = parse_res(&format!("MALWMRLLPLLALLALWGPDPAAA{}", "AILVFMG".repeat(16)));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.gravy = Some(0.95);
    let clade = CladeEvalOutcome::NoCluster;
    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let surface_cys = SurfaceCysEval::Skipped;
    let linkers = LinkerEvalOutcome::Unannotated;
    let diags = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_name: None,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(&chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &clade,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross,
        serp_outcome: &serp,
        surface_cys_eval: &surface_cys,
        domain_completeness: DomainCompleteness::NotApplicable,
        linker_eval: &linkers,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        one_d_ctx: OneDDiagnosticsContext {
            mature_post_sp_gravy: Some(0.62),
            ..OneDDiagnosticsContext::default()
        },
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
    });
    let gravy_diag = diags
        .iter()
        .find(|d| d.code.as_str() == "POSITIVE_GRAVY_HYDROPHOBIC")
        .expect("mature secreted GRAVY 0.62 must emit POSITIVE_GRAVY_HYDROPHOBIC");
    let rem = gravy_diag.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("His6-SUMO") && !rem.contains("His6-MBP"),
        "Secreted POSITIVE_GRAVY_HYDROPHOBIC must never advise cytosolic His6-SUMO/His6-MBP: {rem}"
    );
    assert!(
        rem.contains("Fc") || rem.contains("albumin") || rem.contains("secretory"),
        "Secreted POSITIVE_GRAVY_HYDROPHOBIC should offer secretory-appropriate guidance: {rem}"
    );
}

#[test]
fn wave4b_1_ompa_membrane_sp_only_not_needed_and_egfr_secreted_preserves_native_sp() {
    // 1. OMPA-like Membrane construct with SP-only trim resolves to CropDecision::NotNeeded
    let mut sp_only_crop = empty_crop_dto();
    sp_only_crop.crop_applied = true;
    sp_only_crop.recommended_span = Some(cspan(22, 346));
    sp_only_crop.signal_peptide_cleavage_pos = Some(cpos(21));
    sp_only_crop.trimmed_n_term_residues = 21;
    sp_only_crop.trimmed_c_term_residues = 0;
    sp_only_crop.topology_spans = vec![topo_span(TopologySpanKind::SignalPeptide, 1, 21, 2.2)];

    assert_eq!(
        resolve_intent_crop_decision(
            &sp_only_crop,
            ConstructCompartmentIntent::Membrane,
            None,
            None,
        ),
        CropDecision::NotNeeded
    );
    assert_eq!(
        resolve_intent_crop_decision(
            &sp_only_crop,
            ConstructCompartmentIntent::Secreted,
            None,
            None,
        ),
        CropDecision::NotNeeded
    );
    assert_eq!(
        resolve_intent_crop_decision(
            &sp_only_crop,
            ConstructCompartmentIntent::Cytosolic,
            None,
            None,
        ),
        CropDecision::Recommended {
            span: cspan(22, 346),
            reason: CropReason::SignalPeptideOnly,
            preserve_native_sp_in_variant: false,
            emit_variant: true,
        }
    );

    // 2. EGFR-like Type I TM secreted ectodomain crop (SP 1..=24, TM 650..=672 -> recommended_span 25..=649)
    //    must set preserve_native_sp_in_variant = true so cloneable variant span is 1..=649!
    let mut egfr_crop = empty_crop_dto();
    egfr_crop.crop_applied = true;
    egfr_crop.recommended_span = Some(cspan(25, 649));
    egfr_crop.signal_peptide_cleavage_pos = Some(cpos(24));
    egfr_crop.trimmed_n_term_residues = 24;
    egfr_crop.trimmed_c_term_residues = 561;
    egfr_crop.topology_spans = vec![
        topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.4),
        topo_span(TopologySpanKind::TransmembraneHelix, 650, 672, 2.8),
    ];

    let decision =
        resolve_intent_crop_decision(&egfr_crop, ConstructCompartmentIntent::Secreted, None, None);
    assert_eq!(
        decision,
        CropDecision::Recommended {
            span: cspan(25, 649),
            reason: CropReason::MixedOverhang,
            preserve_native_sp_in_variant: true,
            emit_variant: true,
        }
    );
    assert_eq!(crop_decision_variant_span(&decision), Some(cspan(1, 649)));
}

#[test]
fn wave4b_1_secreted_sp_plus_uncroppable_c_tail_emits_crop_skipped() {
    // Secreted protein with native SP (1..=24) + uncroppable C-terminal IDR (no .p3d):
    // SP-only reset sets crop_applied = false AND abstention gate fires SOLUBLE_CORE_CROP_SKIPPED
    // targeting strictly the C-terminal IDR span.
    let seq_str = format!(
        "MALWMRLLPLLALLALWGPDPAAA{}{}",
        "VKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKK",
        "GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQP"
    );
    let seq = parse_res(&seq_str);
    let poly = PolypeptideSlice::full_length(&seq);
    let spine = make_spine(poly, None);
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
    let cargo_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Secreted,
        CleavageEvalOptions::default(),
    );
    let outcome = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Secreted,
        topology_class: ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        has_signal_peptide: true,
        base_crop,
        pre_abstention_reason: None,
        spine: &spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &cargo_cleavage,
    });
    assert!(
        !outcome.crop.crop_applied,
        "Secreted SP + uncroppable C-tail IDR must reset SP-only crop_applied to false"
    );
    assert!(
        outcome.abstention_reason.is_some(),
        "Secreted SP + uncroppable C-tail IDR with no .p3d must return crop abstention reason"
    );
    let decision = resolve_intent_crop_decision(
        &outcome.crop,
        ConstructCompartmentIntent::Secreted,
        outcome.abstention_reason.as_deref(),
        None,
    );
    match decision {
        CropDecision::Abstained { span, .. } => {
            let sp = span.expect("Abstained C-tail IDR must attach terminal span");
            assert!(
                sp.end_1based() + 10 >= seq_len_u16,
                "Abstained span must be the C-terminal IDR, got {sp:?}"
            );
        }
        other => panic!("expected CropDecision::Abstained, got {other:?}"),
    }
}

#[test]
fn wave4b_1_internal_linker_idr_never_triggers_terminal_overhang_abstention() {
    // Internal-linker IDR flanked by folded globular domains + partial 3D crystal template
    // must NEVER trigger SOLUBLE_CORE_CROP_SKIPPED as a "terminal overhang" and must NEVER
    // attach the internal linker span to CropDecision::Abstained.
    let dom = "VKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKK";
    let internal_seq = parse_res(&format!(
        "M{dom}{}{dom}",
        "GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPESS"
    ));
    let int_poly = PolypeptideSlice::full_length(&internal_seq);
    let int_len = u16::try_from(internal_seq.len()).expect("len");
    let mut int_crop = empty_crop_dto();
    int_crop.crop_applied = false;
    int_crop.recommended_span = Some(cspan(1, int_len));
    int_crop.topology_spans = vec![topo_span(TopologySpanKind::LowComplexityIdr, 82, 121, 0.92)];

    let atoms_dom1 = synthesize_compact_globular_backbone(&internal_seq[..80]);
    let p3d_partial = Arc::new(build_synthetic_precomputed_3d(
        &internal_seq[..80],
        atoms_dom1,
        None,
    ));
    let int_spine = make_spine(int_poly, Some(p3d_partial));
    let int_cleavage = pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
        int_poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let int_outcome = resolve_4layer_3d_soluble_core_crop(&FourLayerCropInput {
        construct_slice: int_poly,
        intent: ConstructCompartmentIntent::Cytosolic,
        topology_class: ChainTopologyClass::Globular,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        has_signal_peptide: false,
        base_crop: int_crop.clone(),
        pre_abstention_reason: None,
        spine: &int_spine,
        admitted_domains: &[],
        clade_profile: None,
        aligned_query_cols: None,
        cargo_cleavage_profile: &int_cleavage,
    });
    assert!(
        int_outcome.abstention_reason.is_none(),
        "Internal-linker IDR with no terminal IDR must NEVER emit SOLUBLE_CORE_CROP_SKIPPED: {:?}",
        int_outcome.abstention_reason
    );
    match resolve_intent_crop_decision(
        &int_crop,
        ConstructCompartmentIntent::Cytosolic,
        Some("synthetic abstention"),
        Some(cspan(1, int_len)),
    ) {
        CropDecision::Abstained { span, .. } => {
            assert_eq!(
                span, None,
                "Internal-linker IDR must never be bound as Abstained.span"
            );
        }
        other => panic!("expected Abstained with None span, got {other:?}"),
    }
}

fn assert_variant_remapped_slice(
    panel: &[crate::dto::SynthesizedConstructVariantDto],
    variant_id: &str,
    expected_span: pvault_core::types::ConstructSpan1,
    expected_len: usize,
    expected_muts: &[&str],
    expected_bytes: &[(usize, u8)],
) {
    let var = panel
        .iter()
        .find(|v| v.variant_id == variant_id)
        .unwrap_or_else(|| panic!("expected variant {variant_id}"));
    let var_seq = var.sequence.as_deref().expect("variant sequence");
    assert_eq!(var.crop_span, expected_span);
    assert_eq!(var_seq.len(), expected_len);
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
        var.isoelectric_point.to_bits(),
        expected_buf.active_pi.to_bits()
    );
    assert_eq!(
        var.net_charge_ph74.to_bits(),
        expected_buf.net_charge_ph74.to_bits()
    );
}

#[test]
fn wave4b_2_rescue_variants_compose_onto_recommended_crop_with_remapped_coords_and_guards() {
    // SRC-like construct: 78-aa N-tail + 120-aa structured core (positions 79..=198)
    let tail_78 = format!("MQC{}", "GSQEP".repeat(15));
    let core_120 = "AKCDEFGHIKLMNPQRSTVWYAKCDEFGHIKLMNPQRSTVWYEEKKRRDDGGSSVKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHG";
    let full_seq = parse_res(&format!("{tail_78}{core_120}"));
    assert_eq!(full_seq.len(), 198);

    let mut crop = empty_crop_dto();
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(79, 198));
    crop.trimmed_n_term_residues = 78;

    // Exposed Cys at pos 3 (excised N-tail — filtered out before top-4 cap!), plus pos 81 & 102.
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
        ..ChainSurfaceAuditDto::default()
    };

    assert_eq!(full_seq[83], Residue::F);
    assert_eq!(full_seq[104], Residue::F);
    assert_eq!(full_seq[120], Residue::E);
    assert_eq!(full_seq[122], Residue::K);

    let rescue = make_rescue_report(
        vec![
            make_pross_mut(10, 'E', 'D'),
            make_pross_mut(84, 'F', 'Y'),
            make_pross_mut(105, 'F', 'Y'),
        ],
        vec![
            make_serp_patch(5, 7, "QEP", &["Q5A", "E6A"]),
            make_serp_patch(121, 124, "EEKK", &["E121A", "K123A"]),
        ],
    );

    let (clade, aligned_cols) = make_unconserved_cys_clade(&full_seq);
    let crop_decision =
        resolve_intent_crop_decision(&crop, ConstructCompartmentIntent::Cytosolic, None, None);
    let panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "SRC_LIKE",
        raw_residues: &full_seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: Some(&rescue),
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &crop_decision,
    });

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
    assert!(
        !panel.iter().any(|v| v.variant_id == "pross_aggressive"),
        "pross_aggressive must NOT be duplicated when <= 3 mutations survive in-span"
    );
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
    // 20-aa N-tail + 60-aa acidic core (pI < 5.0, colloidally safe) with 4 valid F->Y mutations.
    let tail_20 = "MGSQEPGSQEPGSQEPGSQE";
    let core_60 = "AKFDEGDIDLFNPQRSFVWYAKEFGDEDLMNPQRSTVWYDDEEDDGGSSAAVVLLIIPPQ";
    let full_seq = parse_res(&format!("{tail_20}{core_60}"));
    assert_eq!(full_seq[22], Residue::F); // pos 23 -> local 3
    assert_eq!(full_seq[30], Residue::F); // pos 31 -> local 11
    assert_eq!(full_seq[36], Residue::F); // pos 37 -> local 17
    assert_eq!(full_seq[43], Residue::F); // pos 44 -> local 24

    let mut crop = empty_crop_dto();
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(21, 80));
    crop.trimmed_n_term_residues = 20;

    let rescue = make_rescue_report(
        vec![
            make_pross_mut(5, 'E', 'D'),
            make_pross_mut(23, 'F', 'Y'),
            make_pross_mut(31, 'F', 'Y'),
            make_pross_mut(37, 'F', 'Y'),
            make_pross_mut(44, 'F', 'Y'),
        ],
        Vec::new(),
    );
    let crop_decision =
        resolve_intent_crop_decision(&crop, ConstructCompartmentIntent::Cytosolic, None, None);
    let panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "PROSS_GT3",
        raw_residues: &full_seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: None,
        construct_rescue: Some(&rescue),
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &crop_decision,
    });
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
fn wave4b_2_adrb2_membrane_tail_crop_emits_wt_cropped_core_and_egfr_sp_is_never_mutated() {
    // A. ADRB2-like 7-TM membrane construct with disordered N/C tails trimmed (24..=120)
    //    while keeping TM helix intact MUST emit wt_cropped_core under Membrane intent.
    let seq_mem = parse_res(&format!(
        "{}{}{}",
        "MGSQEPGSQEPGSQEPGSQEPGS",
        "VKLSDGEWQLVLNVWGKVEAILVFMLLLVVVIIILLLFWAGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTA",
        "GSQEPGSQEPGSQEPGSQEPGSQEP"
    ));
    let mut crop_mem = empty_crop_dto();
    crop_mem.crop_applied = true;
    crop_mem.recommended_span = Some(cspan(24, 120));
    crop_mem.trimmed_n_term_residues = 23;
    crop_mem.trimmed_c_term_residues = 25;
    crop_mem.topology_spans = vec![topo_span(TopologySpanKind::TransmembraneHelix, 44, 65, 2.7)];

    let crop_mem_decision =
        resolve_intent_crop_decision(&crop_mem, ConstructCompartmentIntent::Membrane, None, None);
    let panel_mem = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "ADRB2_LIKE",
        raw_residues: &seq_mem,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Membrane,
        soluble_core_crop: &crop_mem,
        surface_audit: None,
        construct_rescue: None,
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: false,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &crop_mem_decision,
    });
    let wt_crop_mem = panel_mem
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("ADRB2 membrane tail-crop must emit wt_cropped_core retaining TM bundle");
    assert_eq!(wt_crop_mem.crop_span, cspan(24, 120));
    assert_eq!(wt_crop_mem.sequence.as_deref().map(str::len), Some(97));
}

#[test]
fn wave4b_2_egfr_secreted_ectodomain_crop_preserves_native_sp_and_never_mutates_sp() {
    // B. EGFR-like Type I TM secreted ectodomain crop preserves native SP (1..=24) in variant
    //    sequence (1..=100) while NEVER mutating residues inside SP 1..=24.
    let egfr_seq = parse_res(&format!(
        "MALWMRLLPLLALLALWGPDPAAA{}{}{}",
        "AKCDEFGHIKLMNPQRSTVWYAKCDEFGHIKLMNPQRSTVWYVKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLF",
        "IIILLLVVVAAALLLVVVIIIL",
        "KKKKKRRRRRDDDDDEEEEE"
    ));
    // Verify pos 30 is F (24 + 6 = 30 -> index 29)
    assert_eq!(egfr_seq[29], Residue::F);
    let mut egfr_crop = empty_crop_dto();
    egfr_crop.crop_applied = true;
    egfr_crop.recommended_span = Some(cspan(25, 100));
    egfr_crop.signal_peptide_cleavage_pos = Some(cpos(24));
    egfr_crop.trimmed_n_term_residues = 24;
    egfr_crop.trimmed_c_term_residues = 42;
    egfr_crop.topology_spans = vec![
        topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.3),
        topo_span(TopologySpanKind::TransmembraneHelix, 101, 122, 2.9),
    ];
    let egfr_rescue = make_rescue_report(
        vec![
            // Inside native SP (pos 5) — MUST NEVER be applied!
            make_pross_mut(5, 'M', 'L'),
            // Inside mature ectodomain (pos 30, F->Y) — MUST apply at variant pos 30!
            make_pross_mut(30, 'F', 'Y'),
        ],
        Vec::new(),
    );
    let egfr_crop_decision =
        resolve_intent_crop_decision(&egfr_crop, ConstructCompartmentIntent::Secreted, None, None);
    let egfr_panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "EGFR_LIKE",
        raw_residues: &egfr_seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Secreted,
        soluble_core_crop: &egfr_crop,
        surface_audit: None,
        construct_rescue: Some(&egfr_rescue),
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &egfr_crop_decision,
    });
    let egfr_wt = egfr_panel
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("EGFR secreted ectodomain crop emits wt_cropped_core retaining SP");
    let egfr_seq = egfr_wt.sequence.as_deref().expect("egfr wt sequence");
    assert_eq!(egfr_wt.crop_span, cspan(1, 100));
    assert_eq!(egfr_seq.len(), 100);
    assert!(
        egfr_seq.starts_with("MALWMRLLPLLALLALWGPDPAAA"),
        "EGFR wt_cropped_core must preserve native SP 1..=24"
    );
    let egfr_pross = egfr_panel
        .iter()
        .find(|v| v.variant_id == "pross_conservative")
        .expect("EGFR pross_conservative");
    assert_eq!(egfr_pross.crop_span, cspan(1, 100));
    assert_eq!(
        egfr_pross
            .mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["F30Y"],
        "SP mutation M5L must be rejected while mature ectodomain F30Y is kept"
    );
}

#[test]
fn wave4b_2_cropped_serp_colloidal_guard_blocks_precipitation_inducing_patch() {
    // Craft a cropped core whose active pI is safe (~6.65) before SERp, where mutating 2 Glu->Ala
    // shifts pI right into the 7.40 ± 0.50 precipitation zone (and must be blocked by
    // filter_serp_patches_colloidal_safe!).
    let tail_20 = "MGSQEPGSQEPGSQEPGSQE";
    let core_seq = "KKKKGGGGGEEEEGGGGGHHHHGGGGGAAAAAVVVVVLLLLLIIIIIGGGGGSSSSSTTTTTAAAAAEE";
    let full_seq = parse_res(&format!("{tail_20}{core_seq}"));
    let core_res = parse_res(core_seq);
    let core_buf = evaluate_isoelectric_buffer_audit(&core_res);
    assert!(
        !core_buf.in_precipitation_zone,
        "Pre-SERp cropped core must start outside pH 7.4 precipitation zone (pI={})",
        core_buf.active_pi
    );

    let mut crop = empty_crop_dto();
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(21, u16::try_from(full_seq.len()).expect("len")));
    crop.trimmed_n_term_residues = 20;
    crop.trimmed_c_term_residues = 0;

    // Patch mutates E30A, E31A (full-length coords 30..=31 = core positions 10..=11 in EEEE run)
    assert_eq!(full_seq[29], Residue::E);
    assert_eq!(full_seq[30], Residue::E);
    let rescue = make_rescue_report(
        Vec::new(),
        vec![make_serp_patch(30, 32, "EEE", &["E30A", "E31A"])],
    );
    let crop_decision =
        resolve_intent_crop_decision(&crop, ConstructCompartmentIntent::Cytosolic, None, None);
    let panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "SERP_COLLOIDAL_GUARD",
        raw_residues: &full_seq,
        raw_termini: SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: None,
        construct_rescue: Some(&rescue),
        clade_profile: None,
        aligned_query_cols: None,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,
        crop_decision: &crop_decision,
    });
    assert!(
        !panel.iter().any(|v| v.variant_id == "serp_crystallography"),
        "SERp patch driving cropped core into pH 7.4 precipitation zone must be rejected: {panel:?}"
    );
}

#[test]
fn wave4b_3_secreted_type1_tm_nglyc_and_cys_parity_exclude_cytoplasmic_tail() {
    // Type I TM receptor (SP 1..=24, ectodomain 25..=90 with 1 lumenal N-glyc at 50 and 4 Cys = even,
    // TM helix 91..=112, cytoplasmic C-tail 113..=170 with 2 cytoplasmic N-glyc sequons and
    // 3 cytoplasmic Cys -> total post-SP Cys = 7 (odd), but lumenal ectodomain Cys = 4 (even)!).
    let mut s = String::new();
    s.push_str("MALWMRLLPLLALLALWGPDPAAA"); // 1..=24 SP (24 aa)
    // 25..=90 ectodomain (66 aa): 4 Cys + 1 N-glyc (N-A-S)
    s.push_str("ACDEFGHIKLCMPQRSVWYACDEGHNASDEFGHIKLMPQRSVWYACDEFGHIKLMPQRSVWYAAAA");
    assert_eq!(s.len(), 90);
    // 91..=112 TM helix (22 aa)
    s.push_str("IIILLLVVVAAALLLVVVIIIL");
    assert_eq!(s.len(), 112);
    // 113..=170 cytoplasmic tail (58 aa): 3 Cys + 2 cytoplasmic N-glyc sequons (N-A-T, N-G-S)
    s.push_str("RRRRKKKACDEFGHIKLNATDEFGHIKLCMPRSVWYNGSDCKLMNPQRSVWYAAAAAA");
    assert_eq!(s.len(), 170);

    let seq = parse_res(&s);
    let poly = PolypeptideSlice::full_length(&seq);
    let tm_spans = vec![
        topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.3),
        topo_span(TopologySpanKind::TransmembraneHelix, 91, 112, 2.9),
    ];
    let matched = scan_sequence_motifs(poly, None, false);
    let ctx = ContextualMotifContext {
        construct_slice: poly,
        intent: ConstructCompartmentIntent::Secreted,
        has_signal_peptide: true,
        sp_cleavage_pos: Some(cpos(24)),
        tm_helices: 1,
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        target_core_bounds: Some(cspan(25, 170)),
        mature_span: Some(cspan(25, 170)),
        topology_spans: &tm_spans,
        atoms0: None,
        gap_runs: &[],
        projection: None,
        states_3di: None,
        refuted_3d_metal_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
    };
    let partitioned = partition_chain_motifs(&matched, &ctx);
    assert_eq!(
        partitioned.nglyc_sites.len(),
        1,
        "Only the lumenal ectodomain N-glyc should fire; cytoplasmic C-tail sequons must be excluded: {:?}",
        partitioned.nglyc_sites
    );
    assert!(
        partitioned.nglyc_sites[0].span.start_1based() < 91,
        "Detected N-glyc must lie in ectodomain (< 91), got {:?}",
        partitioned.nglyc_sites[0]
    );

    // End-to-end Secreted audit on this Type I TM chain must suppress ODD_CYSTEINE_COUNT_SECRETED
    // because ectodomain has 4 Cys (even), ignoring the 3 cytoplasmic C-tail Cys!
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta_even = format!(">EGFR_MINI\n{s}\n");
    let mut query = ConstructAuditQuery::new(&fasta_even);
    query.intent = ConstructCompartmentIntent::Secreted;
    let rep = svc
        .audit_construct(&query)
        .expect("EGFR_MINI secreted audit");
    assert!(
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"),
        "Type I TM Secreted chain with 4 ectodomain Cys + 3 cytoplasmic Cys must NOT emit ODD_CYSTEINE_COUNT_SECRETED: {:?}",
        rep.all_diagnostics()
    );

    // Adding 1 extra Cys inside the ectodomain (5 ectodomain Cys = odd) MUST fire ODD_CYSTEINE_COUNT_SECRETED.
    let mut s_odd = s.clone();
    s_odd.replace_range(35..36, "C");
    let fasta_odd = format!(">EGFR_MINI_ODD\n{s_odd}\n");
    let mut q_odd = ConstructAuditQuery::new(&fasta_odd);
    q_odd.intent = ConstructCompartmentIntent::Secreted;
    let rep_odd = svc
        .audit_construct(&q_odd)
        .expect("EGFR_MINI_ODD secreted audit");
    assert!(
        rep_odd
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"),
        "Type I TM Secreted chain with 5 ectodomain Cys (odd) MUST emit ODD_CYSTEINE_COUNT_SECRETED"
    );
}

#[test]
fn wave4b_4_homomer_buffer_remediation_never_advises_splitting_subcomplexes() {
    let ubq_res = parse_res(UBQ_SEQ);
    let mut flat_chain = make_minimal_chain_dto(&ubq_res);
    flat_chain.buffer_audit = Some(evaluate_isoelectric_buffer_audit(&parse_res(
        "MGGSSTTAALLGGSSTTAALL",
    )));
    flat_chain.buffer_audit.as_mut().expect("buf").active_pi = 7.35;
    flat_chain
        .buffer_audit
        .as_mut()
        .expect("buf")
        .in_precipitation_zone = true;
    let flat_homomer: Vec<ChainViabilityDto> = (1..=16)
        .map(|cid| {
            let mut c = flat_chain.clone();
            c.chain_id = cid;
            c.header = format!("FLAT_UBQ_{cid}");
            if cid > 1 {
                c.identical_to_chain_id = Some(1);
            }
            c
        })
        .collect();
    let mut homomer_diags: Vec<ConstructDiagnosticItemDto> = vec![ConstructDiagnosticItemDto {
        chain_id: Some(1),
        chain_ids: Vec::new(),
        chain_header: Some("FLAT_UBQ_1".to_owned()),
        severity: ConstructDiagnosticSeverity::Warning,
        category: ConstructDiagnosticCategory::BufferAndIsoelectric,
        code: crate::AuditDiagnosticCode::IsoelectricCrashPh74,
        message: "Isoelectric precipitation risk".to_owned(),
        remediation: Some(
            "Avoid pH 7.4 lysis/purification; use the complex-wide safe co-lysis pH window (see COMPLEX_BUFFER_PH_CONFLICT)."
                .to_owned(),
        ),
        span: None,
        action_kind: None,
        action_payload: None,
        posterior_probability: None,
        evidence_terms: Vec::new(),
    }];
    let mut post_crop_diags = Vec::new();
    let flat_summaries: Vec<_> = flat_homomer
        .iter()
        .map(super::fixtures::summary_from_test_chain)
        .collect();
    evaluate_complex_colysis_ph_diagnostics(
        &flat_summaries,
        ComplexStoichiometryKind::Homomer,
        &mut homomer_diags,
        &mut post_crop_diags,
    );
    let conflict = homomer_diags
        .iter()
        .find(|d| d.code.as_str() == "COMPLEX_BUFFER_PH_CONFLICT")
        .expect("flat 16x homomer emits COMPLEX_BUFFER_PH_CONFLICT");
    let rem = conflict.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("acidic and basic sub-complexes"),
        "Homomer COMPLEX_BUFFER_PH_CONFLICT must NEVER advise splitting acidic and basic sub-complexes: {rem}"
    );
    assert!(
        rem.contains("identical")
            || rem.contains("ionic strength")
            || rem.contains("solubility tag"),
        "Homomer remediation must offer single-species mitigation: {rem}"
    );
}

#[test]
fn wave4b_4_hba_hbb_typed_narrow_window_cross_reference() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let hb_fasta = format!(">HBA_HUMAN\n{HBA_SEQ}\n>HBB_HUMAN\n{HBB_SEQ}\n");
    let hb_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&hb_fasta))
        .expect("HBA+HBB audit");
    assert!(
        hb_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "COMPLEX_BUFFER_PH_NARROW_WINDOW"),
        "HBA+HBB must emit COMPLEX_BUFFER_PH_NARROW_WINDOW: {:?}",
        hb_rep
            .all_diagnostics()
            .iter()
            .map(|d| d.code.as_str())
            .collect::<Vec<_>>()
    );
    for iso in hb_rep
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.code.as_str() == "ISOELECTRIC_CRASH_PH74")
    {
        let r = iso.remediation.as_deref().unwrap_or("");
        assert!(
            !r.contains("see COMPLEX_BUFFER_PH_CONFLICT"),
            "HBA+HBB ISOELECTRIC_CRASH_PH74 must never hardcode COMPLEX_BUFFER_PH_CONFLICT when narrow window is emitted: {r}"
        );
        if r.contains("COMPLEX_BUFFER_PH_") {
            assert!(
                r.contains("COMPLEX_BUFFER_PH_NARROW_WINDOW"),
                "HBA+HBB cross-reference must point to COMPLEX_BUFFER_PH_NARROW_WINDOW: {r}"
            );
        }
    }

    let mut synth_diags = vec![ConstructDiagnosticItemDto {
        chain_id: Some(1),
        chain_ids: Vec::new(),
        chain_header: Some("HBB_HUMAN".to_owned()),
        severity: ConstructDiagnosticSeverity::Warning,
        category: ConstructDiagnosticCategory::BufferAndIsoelectric,
        code: crate::AuditDiagnosticCode::IsoelectricCrashPh74,
        message: "Isoelectric risk".to_owned(),
        remediation: Some(
            "Superseded by complex co-lysis pH directive (see COMPLEX_BUFFER_PH_CONFLICT). Monomer note: Shift buffer pH."
                .to_owned(),
        ),
        span: None,
        action_kind: None,
        action_payload: None,
        posterior_probability: None,
        evidence_terms: Vec::new(),
    }];
    reconcile_chain_isoelectric_cross_refs(
        &mut synth_diags,
        ComplexBufferDirective::NarrowWindow {
            ph_min: 6.50,
            ph_max: 6.75,
            optimal_ph: 6.60,
            recommended_buffer: "MES",
        },
    );
    assert!(
        synth_diags[0]
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("COMPLEX_BUFFER_PH_NARROW_WINDOW")
                && r.contains("6.60")
                && !r.contains("COMPLEX_BUFFER_PH_CONFLICT")),
        "reconcile_chain_isoelectric_cross_refs must rewrite to exact concrete narrow directive"
    );
}

#[test]
fn wave4b_5_sumo_ulp1_retired_seg_gate_homopolymers_and_poly_gln_rebased_warning() {
    // 1. @sumo_ulp1_gg and @furin_dibasic are retired (CURATED_MOTIFS.len() == 89).
    assert_eq!(CURATED_MOTIFS.len(), 89);
    assert!(
        !CURATED_MOTIFS
            .iter()
            .any(|m| m.id == "sumo_ulp1_gg" || m.id == "furin_dibasic"),
        "sumo_ulp1_gg and furin_dibasic must be retired from CURATED_MOTIFS"
    );
    let ins_res = parse_res(INS_HUMAN_SEQ);
    let ins_motifs = scan_sequence_motifs(PolypeptideSlice::full_length(&ins_res), None, false);
    assert!(
        !ins_motifs.iter().any(|m| m.id == "sumo_ulp1_gg"),
        "Internal LGGG in Insulin must never trigger @sumo_ulp1_gg"
    );

    // 2. Extreme homopolymers (A*200, C*80, His6-TEV-C*80, Q*200):
    //    - Never emit CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS; emit CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED
    //    - C*80 and tagged His6-TEV-C*80 emit ZERO Motif1d Fe-S/ZnF cofactors & ZERO FE_S_CLUSTER_O2_LABILE_WARN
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
        let fasta = format!(">{name}\n{seq_str}\n");
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&fasta))
            .expect("homopolymer audit");
        let ch = &rep.chains[0];
        assert!(
            ch.protein_sol_score.is_none(),
            "{name} must have protein_sol_score == None under SEG applicability gate"
        );
        assert!(
            !rep.all_diagnostics()
                .iter()
                .any(|d| d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS"),
            "{name} must never emit CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS"
        );
        assert!(
            rep.all_diagnostics().iter().any(|d| {
                d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED"
                    && d.severity == ConstructDiagnosticSeverity::Skipped
                    && d.message.contains("entropy")
            }),
            "{name} must emit CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED citing SEG entropy: {:?}",
            rep.all_diagnostics()
        );
        if name == "C80" || name == "HIS_TEV_C80" {
            assert!(
                ch.cofactors.is_empty(),
                "{name} must suppress uncorroborated 1D Fe-S/ZnF cofactor regexes: {:?}",
                ch.cofactors
            );
            assert!(
                !rep.all_diagnostics()
                    .iter()
                    .any(|d| d.code.as_str() == "FE_S_CLUSTER_O2_LABILE_WARN"),
                "{name} must never emit FE_S_CLUSTER_O2_LABILE_WARN"
            );
        }
        if name == "Q200" {
            assert!(
                ch.cp().nt_pyroglutamate_risk,
                "Q*200 uninitiated ^Q must have nt_pyroglutamate_risk == true"
            );
            assert!(
                rep.all_diagnostics()
                    .iter()
                    .any(|d| d.code.as_str() == "NEO_NTERM_PYROGLUTAMATE"),
                "Q*200 must emit NEO_NTERM_PYROGLUTAMATE consistent with cleavage_profile"
            );
            let poly_q = rep
                .all_diagnostics()
                .into_iter()
                .find(|d| d.code.as_str() == "POLY_GLN_AMYLOID_RISK")
                .expect("Q*200 must emit POLY_GLN_AMYLOID_RISK");
            assert_eq!(poly_q.severity, ConstructDiagnosticSeverity::Warning);
            assert_eq!(poly_q.span, Some(cspan(1, 200)));
            assert!(
                ch.status >= ConstructPreFlightStatus::Warning,
                "Q*200 must not have Pass status"
            );
        }
    }

    // 3. Tagged His6-TEV-Q*40: POLY_GLN_AMYLOID_RISK span must be rebased to expressed-frame
    //    coordinates (18..=57 after MHHHHHHSSGENLYFQG = 17 aa, where cleavage_pos = 16 -> mature starts at 17 = G, Q40 starts at 18..=57).
    let tagged_q40 = format!("MHHHHHHSSGENLYFQG{}", "Q".repeat(40));
    let fasta_tq = format!(">HIS_TEV_Q40\n{tagged_q40}\n");
    let rep_tq = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_tq))
        .expect("HIS_TEV_Q40 audit");
    let poly_q_diag = rep_tq
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "POLY_GLN_AMYLOID_RISK")
        .expect("HIS_TEV_Q40 must emit POLY_GLN_AMYLOID_RISK");
    assert_eq!(
        poly_q_diag.span,
        Some(cspan(18, 57)),
        "POLY_GLN_AMYLOID_RISK span must be expressed-frame 18..=57 (not mature-local 2..=41)"
    );
}

#[test]
fn wave4b_r1_long_idr_secreted_crop_preserves_native_sp() {
    // Secreted chain with native pos-1 SP (1..=24) + 3D-confirmed >= 50 aa C-terminal IDR
    // trimmed by cropping (recommended_span = 25..=120): LONG_DISORDERED_SEGMENT MUST route
    // through CropDecision + crop_decision_variant_span and emit action_payload == "1:120"
    // (preserving native SP, NEVER "25:120").
    let seq = parse_res(&format!(
        "MALWMRLLPLLALLALWGPDPAAA{}{}",
        "VKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILKKVKLSDGEWQLVLNVWGK",
        "GSQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPESSGQEPSSGQQPGSQEP"
    ));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.longest_idr = 55;
    chain.soluble_core_crop.as_mut().expect("crop").crop_applied = true;
    chain
        .soluble_core_crop
        .as_mut()
        .expect("crop")
        .recommended_span = Some(cspan(25, 120));
    chain
        .soluble_core_crop
        .as_mut()
        .expect("crop")
        .signal_peptide_cleavage_pos = Some(cpos(24));
    chain
        .soluble_core_crop
        .as_mut()
        .expect("crop")
        .trimmed_n_term_residues = 24;
    chain
        .soluble_core_crop
        .as_mut()
        .expect("crop")
        .trimmed_c_term_residues = 55;
    chain
        .soluble_core_crop
        .as_mut()
        .expect("crop")
        .topology_spans = vec![
        topo_span(TopologySpanKind::SignalPeptide, 1, 24, 2.4),
        TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span: cspan(121, 175),
            peak_score: 0.95,
            provenance: Some(DisorderSpanProvenance::Confirmed3d),
            oligomer_state: None,
            heptad_stutters: None,
        },
    ];
    let clade = CladeEvalOutcome::NoCluster;
    let pross = RescueTrackOutcome::NotRequested;
    let serp = RescueTrackOutcome::NotRequested;
    let surface_cys = SurfaceCysEval::Skipped;
    let linkers = LinkerEvalOutcome::Unannotated;
    let crop_decision = resolve_intent_crop_decision(
        chain.crop(),
        ConstructCompartmentIntent::Secreted,
        None,
        None,
    );
    let diags = emit_slice_diagnostics(&AuditedSlice {
        chain: &chain,
        vault_name: None,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted),
        stoichiometry: ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(&chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::LumenalOrPeriplasmicOutside,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: 0,
        clade_outcome: &clade,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross,
        serp_outcome: &serp,
        surface_cys_eval: &surface_cys,
        domain_completeness: DomainCompleteness::NotApplicable,
        linker_eval: &linkers,
        crop_decision: &crop_decision,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        one_d_ctx: OneDDiagnosticsContext::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
    });
    let idr_diag = diags
        .iter()
        .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
        .expect("LONG_DISORDERED_SEGMENT diagnostic");
    assert_eq!(
        idr_diag.action_payload.as_deref(),
        Some("1:120"),
        "Secreted LONG_DISORDERED_SEGMENT CropCore payload must preserve native SP (1:120): {idr_diag:?}"
    );
    assert!(
        idr_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("preserving native signal peptide")),
        "Remediation must state native SP preservation: {idr_diag:?}"
    );
}

#[test]
fn wave4b_r1_tag_internal_idr_and_x40_canonical_length() {
    // 1. IDR completely inside a cleaved N-terminal fusion tag (1..=20) with active_bio_window
    //    396..=550 must NOT populate CropDecision::Abstained.span.
    let mut tagged_crop = empty_crop_dto();
    tagged_crop.recommended_span = Some(cspan(1, 550));
    tagged_crop.topology_spans = vec![topo_span(TopologySpanKind::LowComplexityIdr, 1, 20, 0.9)];
    match resolve_intent_crop_decision(
        &tagged_crop,
        ConstructCompartmentIntent::Cytosolic,
        Some("abstention"),
        Some(cspan(396, 550)),
    ) {
        CropDecision::Abstained { span, .. } => {
            assert_eq!(
                span, None,
                "Tag-internal IDR completely outside active_bio_window must not attach to Abstained.span"
            );
        }
        other => panic!("expected Abstained with span=None, got {other:?}"),
    }

    // 2. Partially ambiguous 21-aa construct (16 canonical + 5 X -> mature_len = 21, canonical_len = 16)
    //    passes preflight (>= 15 canonical) and MUST report exact canonical length (16 aa) —
    //    NEVER the contradictory "(21 aa) is below the Protein-Sol minimum (20 aa)".
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let ambig_21 = ">AMBIG_16CANON_5X\nMKTAYIAKQRQISFVKXXXXX\n";
    let ambig_rep = svc
        .audit_construct(&ConstructAuditQuery::new(ambig_21))
        .expect("16-canon+5X audit");
    let skip_diag = ambig_rep
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED")
        .expect("16-canon+5X must emit CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED");
    assert!(
        skip_diag.message.contains("(16 aa)"),
        "Protein-Sol skip message must report exact canonical length 16 aa (never 21 aa): {}",
        skip_diag.message
    );
    assert!(
        !skip_diag.message.contains("(21 aa)"),
        "Protein-Sol skip message must never say 21 aa < 20 aa: {}",
        skip_diag.message
    );
}
