//! Domain 2: Tags, Signal Peptides, Cleavage, N-Degron, Pyroglutamate, Terminal Caps & Expression Host Tests.

use super::super::*;
use super::fixtures::*;
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use crate::chain_eval::holo_propagate::upsert_cofactor_annotation_canonical;
use crate::chain_eval::{
    ChainBiologyClass, ChainTopologyClass, CladeEvalOutcome, ComplexStoichiometryKind,
    CropDecision, DsspChainBoundaryCtx, DsspSliceBoundarySpec, EvaluatedChainKind,
    EvaluatedHostCompatibility, FitnessEvalOutcome, LinkerEvalOutcome, PrecomputedChainSpine,
    ReferenceAccessionTier, RescueTrackOutcome, ResolvedSignalPeptide, SingleChainAuditInput,
    SliceKind, SurfaceCysEval, VaultDepthClass, has_post_snap_tertiary_packing,
};
use crate::diagnostics::{AuditIssueCode, AuditPassCode, AuditSkippedCode};
use crate::dto::{
    CofactorAnnotationDto, CofactorProvenance, ConstructAuditQuery, ConstructDomainSource,
};
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::{
    PrecomputedChainSpineCore, ProssRescueAbstention, SerpRescueAbstention,
};
use crate::terminal_arch::{SignalPeptideOrderStatus, TerminalArchitecture};
use crate::{AuditDetailLevel, AuditPolicyContext, ExactMemberMatchFrame};
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, BuiltInFusionTagHit, BuiltInFusionTagKind, CleavageEvalOptions,
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, DetectedTerminalTagDto,
    DsspTerminalCutEvidence, DsspTerminusCut, EffectiveExpressionHost, ExpressionHost,
    FusionTagTerminus, MembraneNTermTopology, PredictedSpClampPolicy, ProteinSolEvalOutcome,
    SignalPeptideOverride, SolubleCoreCropDto, TagTerminus, TerminalTagKind, TopologySpanKind,
    evaluate_cleavage_and_mature_profile_with_options, evaluate_isoelectric_buffer_audit,
    evaluate_protein_sol_with_seg_gate,
    evaluate_target_core_boundary_caps_with_reference_and_sp_clamp,
    evaluate_target_core_boundary_caps_with_sp_and_clamp, scan_terminal_engineering_cassettes,
};
use pvault_core::epistasis::{
    BatchRankingMode, MutationalEffectClass, parse_labeled_construct_sequence_tolerant,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorClass, CofactorCode, ConstructPos1, ConstructSpan1,
    DatasetProvenance, PolymerGapRun, PolypeptideSlice, ProvenancePreset, RawSeqBiophys, Residue,
    SecondaryStructure, SequenceTermini, StructureSource, TopologyMode, VaultEntityKind,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_query::service::VaultService;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::{CuratedSignalPeptideMode, VaultWriter};
use pvault_test_utils::parse_stockholm_stream;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

// =============================================================================
// DSSP Boundary & Post-Crop Cap Parity
// =============================================================================

fn make_polar_helix_backbone(len: usize) -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    const ALPHABET: &[u8] = b"STDNKERQ";
    let mut state: u32 = 0x5EED_CAFE;
    let seq: Vec<Residue> = (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            Residue::from_ascii(ALPHABET[((state >> 24) as usize) % ALPHABET.len()]).expect("aa")
        })
        .collect();
    let deg = PI / 180.0;
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &seq,
        &vec![(-57.0 * deg, -47.0 * deg, PI); len],
    );
    (seq, atoms)
}

fn make_p3d_with_quality_and_gaps(
    seq: &[Residue],
    atoms: Vec<BackboneResidueAtoms>,
    plddt: Vec<u8>,
    gap_runs: Vec<PolymerGapRun>,
) -> PrecomputedCluster3d {
    let span = CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap_or(u16::MAX));
    let mut p3d = build_synthetic_precomputed_3d(seq, atoms, span);
    p3d.resolved_3d.ensemble.state0.quality_q = plddt;
    p3d.resolved_3d.ensemble.state0.gap_runs = gap_runs;
    p3d.resolved_3d.states_3di = None;
    p3d.resolved_3d.mean_plddt = Some(90);
    p3d.resolved_3d.primary_accession = Some("AF-SYNTH-F1".to_owned());
    p3d.resolved_3d.secondary_accession = None;
    p3d
}

fn make_parsed_chain(residues: Vec<Residue>) -> ParsedFastaChain {
    ParsedFastaChain {
        chain_id: 1,
        header: "TEST".to_owned(),
        raw_header: "TEST".to_owned(),
        residues,
        termini: SequenceTermini::BOTH_INTACT,
    }
}

fn make_spine_with_p3d(
    p3d: PrecomputedCluster3d,
    cargo_residues: &[Residue],
) -> PrecomputedChainSpine {
    let proj = AtomConstructProjection::build(&p3d, cargo_residues);
    let mut spine = PrecomputedChainSpine::empty_short_circuit(cargo_residues.len());
    spine.pre_resolved_3d = Some(Arc::new(p3d));
    spine.core = PrecomputedChainSpineCore {
        projection: Some(proj),
        ..PrecomputedChainSpineCore::empty_short_circuit()
    };
    spine
}

fn build_two_helix_domains_with_coil_linker() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let (mut seq, _) = make_polar_helix_backbone(72);
    let deg = PI / 180.0;
    let mut angles = vec![(-57.0 * deg, -47.0 * deg, PI); 72];
    angles[32..40].fill((-140.0 * deg, 145.0 * deg, PI));
    seq[32..40].copy_from_slice(&parse_res("GSGSGSGS"));
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
    (seq, atoms)
}

fn make_monomer_audit_input<'a>(
    expressed_chain: &'a ParsedFastaChain,
    chain: &'a ParsedFastaChain,
    query: &'a ConstructAuditQuery<'a>,
    spine: &'a PrecomputedChainSpine,
) -> SingleChainAuditInput<'a> {
    SingleChainAuditInput {
        idx: 0,
        chain_kind: EvaluatedChainKind::FullProtein,
        stoichiometry: ComplexStoichiometryKind::Monomer,
        vault_depth: VaultDepthClass::CuratedReference,
        opt_out_collapse_mask: crate::chain_eval::ComplexOptOutCollapseMask::NONE,
        expressed_chain,
        chain,
        search_cargo_residues: &chain.residues,
        builtin_fusion: None,
        conserved_cterm_epea_cache: None,
        cluster_hits: &[],
        exact_member_anchor: None,
        pass1_reuse_provenance: crate::search_seed::Stage1Pass1ReuseProvenance::Ineligible,
        bundle_opt: None,
        query,
        cluster_pin: crate::ClusterPin::None,
        explicit_pin_mismatch: None,
        seeded_unique_member_sid: None,
        spine,
        is_multi_copy_expressed_class: false,
        explicit_parent: None,
        mpnn_status: &pvault_query::service::MpnnRuntimeStatus::NotRequiredNo3d,
    }
}

fn eval_monomer_dssp_cuts(
    p3d: PrecomputedCluster3d,
    seq: Vec<Residue>,
) -> Option<DsspTerminalCutEvidence> {
    let seq_len = seq.len();
    let spine = make_spine_with_p3d(p3d, &seq);
    let chain = make_parsed_chain(seq);
    let q = ConstructAuditQuery::new("");
    let input = make_monomer_audit_input(&chain, &chain, &q, &spine);
    let cp = evaluate_cleavage_and_mature_profile_with_options(
        chain.as_polypeptide_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let mut ctx = DsspChainBoundaryCtx::try_build(&input, (0, seq_len), None)?;
    Some(ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: chain.as_polypeptide_slice(),
        slice_offset0: 0,
        slice_len: seq_len,
        slice_cleavage: &cp,
    }))
}

fn make_mbp_fusion_hit(
    terminus: FusionTagTerminus,
    tag_span: ConstructSpan1,
    scissile_cut_0based: usize,
    motif_recognition_end_0based: usize,
    cargo_span: ConstructSpan1,
) -> BuiltInFusionTagHit {
    BuiltInFusionTagHit {
        kind: BuiltInFusionTagKind::Mbp,
        tag_label: if terminus == FusionTagTerminus::NTerm {
            "N-term MBP fusion"
        } else {
            "C-term MBP fusion"
        },
        protease_label: "TEV",
        terminus,
        tag_span_1based: tag_span,
        scissile_cut_0based,
        motif_recognition_end_0based,
        cargo_span_1based: cargo_span,
        identity_pct: 100,
    }
}

#[test]
fn wave3b_dssp_detects_polar_both_termini_cut_where_1d_heuristic_misses() {
    let (tpl_seq, tpl_atoms) = make_polar_helix_backbone(60);
    let trunc_seq = tpl_seq[10..50].to_vec();
    let trunc_chain = make_parsed_chain(trunc_seq.clone());
    let cp = evaluate_cleavage_and_mature_profile_with_options(
        trunc_chain.as_polypeptide_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let mut cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
        trunc_chain.as_polypeptide_slice(),
        &cp,
        Some(&tpl_seq),
        SignalPeptideOverride::Predicted,
        PredictedSpClampPolicy::Unclamped,
    );
    assert!(!cap.cuts_structured_element, "1D misses polar helix cut");
    let p3d = make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
    let ev = eval_monomer_dssp_cuts(p3d, trunc_seq).expect("valid DSSP boundary ctx");
    assert!(ev.n_cut.is_some() && ev.c_cut.is_some());
    assert_eq!(ev.n_cut.expect("n_cut").element, SecondaryStructure::Helix);
    assert_eq!(ev.n_cut.expect("n_cut").inward_loop_snap_1based, None);
    assert_eq!(ev.c_cut.expect("c_cut").inward_loop_snap_1based, None);
    cap.apply_dssp_3d_terminal_cuts(ev);
    assert!(cap.cuts_structured_element);
    assert!(!cap.has_actionable_snap(1, 40));
}

#[test]
fn wave3b_dssp_abstains_on_low_plddt_polymer_gaps_partial_bijection_and_remote_template() {
    let (tpl_seq, tpl_atoms) = make_polar_helix_backbone(60);
    let trunc_seq = tpl_seq[10..50].to_vec();

    let ev_low = eval_monomer_dssp_cuts(
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![55u8; 60], Vec::new()),
        trunc_seq.clone(),
    )
    .expect("low pLDDT ctx");
    assert!(ev_low.n_cut.is_none() && ev_low.c_cut.is_none());

    let ev_gap = eval_monomer_dssp_cuts(
        make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms.clone(),
            vec![92u8; 60],
            vec![PolymerGapRun::new(10, 2), PolymerGapRun::new(50, 2)],
        ),
        trunc_seq.clone(),
    )
    .expect("gap ctx");
    assert!(ev_gap.n_cut.is_none() && ev_gap.c_cut.is_none());

    let mut p3d_mismatch =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![92u8; 60], Vec::new());
    p3d_mismatch.resolved_3d.chain_residues.clear();
    p3d_mismatch.rep_residues.extend_from_slice(&tpl_seq[..15]);
    assert!(
        eval_monomer_dssp_cuts(p3d_mismatch, trunc_seq).is_none(),
        "len mismatch abstains"
    );

    let p3d_rel = make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
    assert!(
        eval_monomer_dssp_cuts(p3d_rel, vec![Residue::A; 40]).is_none(),
        "<40% id abstains"
    );
}

#[test]
fn wave3b_dssp_coil_crop_and_mbp_tev_n_and_c_fusion_tag_invariance() {
    let (mut tpl_seq, tpl_atoms) = build_two_helix_domains_with_coil_linker();
    let p3d =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![92u8; 72], Vec::new());
    let ev = eval_monomer_dssp_cuts(p3d, tpl_seq[..36].to_vec()).expect("coil crop ctx");
    assert!(ev.n_cut.is_none() && ev.c_cut.is_none());

    tpl_seq[10] = Residue::M;
    let q = ConstructAuditQuery::new("");
    let mk_anchor = |match_frame| {
        Some(crate::ExactMemberAnchor {
            seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
            match_frame,
            scope: crate::ExactAnchorClusterScope::InPrimaryCluster,
        })
    };

    // 1. N-term MBP-TEV-WT cropped core keeps untrimmed N-term exempt
    let mut cargo_wt = tpl_seq[10..50].to_vec();
    cargo_wt.extend_from_slice(&parse_res("GGGGGGGGGG"));
    let mut expressed_wt = parse_res("MGSSHHHHHHSSGENLYFQG");
    expressed_wt.extend_from_slice(&cargo_wt);
    let exp_len = u16::try_from(expressed_wt.len()).expect("len");
    let exp_chain = make_parsed_chain(expressed_wt.clone());
    let cargo_chain = make_parsed_chain(cargo_wt.clone());
    let p3d_wt =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![92u8; 72], Vec::new());
    let spine_wt = make_spine_with_p3d(p3d_wt, &cargo_wt);
    let mut input_wt = make_monomer_audit_input(&exp_chain, &cargo_chain, &q, &spine_wt);
    input_wt.builtin_fusion = Some(make_mbp_fusion_hit(
        FusionTagTerminus::NTerm,
        cspan(1, 20),
        20,
        20,
        cspan(21, exp_len),
    ));
    input_wt.exact_member_anchor = mk_anchor(ExactMemberMatchFrame::NTermCassetteShifted);
    let mut ctx_wt =
        DsspChainBoundaryCtx::try_build(&input_wt, (20, expressed_wt.len()), None).expect("wt ctx");
    let cropped_cp = CleavageMatureProfileDto {
        target_core_span: Some(cspan(1, 40)),
        ..CleavageMatureProfileDto::default()
    };
    let ev_cropped = ctx_wt.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: exp_chain.as_polypeptide_slice(),
        slice_offset0: 20,
        slice_len: 40,
        slice_cleavage: &cropped_cp,
    });
    assert!(ev_cropped.n_cut.is_none() && ev_cropped.c_cut.is_some());

    // 2. C-term WT-TEV-MBP cropped core keeps untrimmed C-term exempt
    let mut c_fused_exp = tpl_seq[10..50].to_vec();
    c_fused_exp.extend_from_slice(&parse_res("ENLYFQGGGGGGGGGG"));
    let c_exp_chain = make_parsed_chain(c_fused_exp);
    let c_cargo_chain = make_parsed_chain(tpl_seq[10..50].to_vec());
    let p3d_cf = make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 72], Vec::new());
    let spine_cf = make_spine_with_p3d(p3d_cf, &c_cargo_chain.residues);
    let mut input_cf = make_monomer_audit_input(&c_exp_chain, &c_cargo_chain, &q, &spine_cf);
    input_cf.builtin_fusion = Some(make_mbp_fusion_hit(
        FusionTagTerminus::CTerm,
        cspan(41, 56),
        40,
        46,
        cspan(1, 40),
    ));
    input_cf.exact_member_anchor = mk_anchor(ExactMemberMatchFrame::CTermCassetteStripped);
    let mut ctx_cf = DsspChainBoundaryCtx::try_build(&input_cf, (0, 40), None).expect("cf ctx");
    let cropped_cf_cp = CleavageMatureProfileDto {
        target_core_span: Some(cspan(1, 35)),
        ..CleavageMatureProfileDto::default()
    };
    let ev_cf = ctx_cf.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: c_exp_chain.as_polypeptide_slice(),
        slice_offset0: 5,
        slice_len: 35,
        slice_cleavage: &cropped_cf_cp,
    });
    assert!(ev_cf.c_cut.is_none() && ev_cf.n_cut.is_some());
}

#[test]
fn wave3b_post_snap_domak_partition_allows_adjacent_stub_and_blocks_packed_partial_crystal() {
    let (tpl_seq, mut tpl_atoms) = build_two_helix_domains_with_coil_linker();
    let dssp = compute_dssp_secondary_structure_with_gaps(&tpl_atoms, Some(&tpl_seq), &[]);
    let dom2_h_start = (32..68)
        .find(|&i| {
            dssp.states[i] == SecondaryStructure::Helix
                && dssp.states[i + 1] == SecondaryStructure::Helix
        })
        .expect("domain 2 helix start");
    assert!(!has_post_snap_tertiary_packing(
        &tpl_atoms,
        &[],
        dom2_h_start..tpl_atoms.len(),
        0..dom2_h_start
    ));

    let stub_seq = tpl_seq[..(dom2_h_start + 3)].to_vec();
    let p3d_stub =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![92u8; 72], Vec::new());
    let ev_stub = eval_monomer_dssp_cuts(p3d_stub, stub_seq.clone()).expect("stub ctx");
    assert_eq!(
        ev_stub.c_cut.expect("stub C-cut").inward_loop_snap_1based,
        Some(u16::try_from(dom2_h_start).expect("pos"))
    );

    for k in 0..16 {
        let src = tpl_atoms[4 + k].ca;
        let dst_idx = dom2_h_start + 5 + k;
        if dst_idx < tpl_atoms.len() {
            let shift = [
                src[0] + 5.0 - tpl_atoms[dst_idx].ca[0],
                src[1] - tpl_atoms[dst_idx].ca[1],
                src[2] - tpl_atoms[dst_idx].ca[2],
            ];
            let a = &mut tpl_atoms[dst_idx];
            for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
                pt[0] += shift[0];
                pt[1] += shift[1];
                pt[2] += shift[2];
            }
        }
    }
    assert!(has_post_snap_tertiary_packing(
        &tpl_atoms,
        &[],
        dom2_h_start..tpl_atoms.len(),
        0..dom2_h_start
    ));
    let mut partial_seq = parse_res("GGG");
    partial_seq.extend_from_slice(&stub_seq);
    let p3d_packed =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 72], Vec::new());
    let ev_packed = eval_monomer_dssp_cuts(p3d_packed, partial_seq).expect("packed ctx");
    assert_eq!(
        ev_packed
            .c_cut
            .expect("packed C-cut")
            .inward_loop_snap_1based,
        None
    );
}

#[test]
fn post_crop_cap_parity_matches_standalone_full_length_audit_on_gpx4_and_met1_crop() {
    let gpx4_full = parse_res(concat!(
        "MSLGRLCRLLKPALLCGALAAPGLAGTMCASRDDWRCARSMHEFSAKDIDGHMVNLDKYR",
        "GFVCIVTNVASQCGKTEVNYTQLVDLHARYAECGLRILAFPCNQFGKQEPGSNEEIKEFA",
        "AGYNVKFDMFSKICVNGDDAHPLWKWMKIQPKGKGILGNAIKWNFTKFLIDKNGCVVKRY",
        "GPMEEPLVIEKDLPHYF"
    ));
    assert_eq!(gpx4_full.len(), 197);
    let raw_slice = PolypeptideSlice::full_length(&gpx4_full);
    let cleavage_opts = CleavageEvalOptions {
        sp_override: SignalPeptideOverride::curated_with_end(true, 25),
        ..CleavageEvalOptions::default()
    };
    let check_parity = |start0: usize, ref_seq: &[Residue]| {
        let (_, post_cap) = evaluate_cropped_cleavage_and_dssp_cap(
            raw_slice,
            raw_slice.subslice(start0..197).expect("crop subslice"),
            (start0, 197),
            ConstructCompartmentIntent::Cytosolic,
            (cleavage_opts, None, Some(ref_seq)),
            0,
            None,
        );
        let standalone_poly = PolypeptideSlice::full_length(&gpx4_full[start0..197]);
        let standalone_cp = evaluate_cleavage_and_mature_profile_with_options(
            standalone_poly,
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let standalone_cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
            standalone_poly,
            &standalone_cp,
            Some(ref_seq),
            SignalPeptideOverride::Predicted,
            PredictedSpClampPolicy::Unclamped,
        );
        assert!(!post_cap.has_cap_defect() && !standalone_cap.has_cap_defect());
    };
    check_parity(25, &gpx4_full);
    let mut ext_ref = parse_res("LLLLLLLLLLLLLLLLLLLLLLLLLL");
    ext_ref.extend_from_slice(&gpx4_full[26..197]);
    check_parity(26, &ext_ref);
}

// =============================================================================
// Frames & Reviewed Reference Hints
// =============================================================================

fn open_custom_vault(
    path: &std::path::Path,
    mut writer: VaultWriter,
    sto: &str,
    mut on_cluster: impl FnMut(&mut pvault_storage::writer::IngestCluster),
) -> Arc<VaultReader<LocalMmapStorage>> {
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        on_cluster(&mut c);
        writer.add_cluster(c)
    })
    .expect("parse stockholm");
    writer.finish(path).expect("finish vault");
    Arc::new(VaultReader::open(LocalMmapStorage::open(path).expect("mmap")).expect("open vault"))
}

fn build_unreviewed_primary_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID UniRef30Fam\nUniRef100_UNK {INS_HUMAN_110}\n//\n");
    let w = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
        DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2026_01"),
    );
    open_custom_vault(&dir.join("uniref30_2601.pvault"), w, &sto, |_| {})
}

fn build_curated_sprot_reference_vault(
    dir: &std::path::Path,
) -> (
    Arc<VaultReader<LocalMmapStorage>>,
    Vec<Residue>,
    Vec<Residue>,
) {
    let centroid_res = parse_res(INS_HUMAN_110);
    let mut member_res = centroid_res.clone();
    member_res[50] = Residue::A;
    let member_str: String = member_res.iter().map(|r| r.to_char()).collect();
    let (mut cent_bio, cent_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        PolypeptideSlice::full_length(&centroid_res),
        SignalPeptideOverride::curated_with_end(true, 24),
    );
    let (mut mem_bio, mem_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        PolypeptideSlice::full_length(&member_res),
        SignalPeptideOverride::curated_with_end(true, 24),
    );
    cent_bio.topology_q = pvault_core::types::pack_topology_q(1, 0, true);
    mem_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, true);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SP_INS\n#=GF AC SP00001\n\
         #=GS sp|P01308|INS_HUMAN DE Insulin OS=Homo sapiens [SUBCELL=Secreted]\n\
         #=GS sp|P01309|INS_VAR DE Insulin variant OS=Homo sapiens [SUBCELL=Secreted]\n\
         sp|P01308|INS_HUMAN {INS_HUMAN_110}\nsp|P01309|INS_VAR {member_str}\n//\n"
    );
    let w = VaultWriter::new(TopologyMode::Monolithic)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::UniProtSwissProt,
            "2025_03",
        ))
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    let reader = open_custom_vault(&dir.join("sprot2503.pvault"), w, &sto, |c| {
        c.members[0].pre_biophys = Some(cent_bio);
        c.members[0].pre_biophys_overflow = cent_ovf;
        c.members[1].pre_biophys = Some(mem_bio);
        c.members[1].pre_biophys_overflow = mem_ovf;
    });
    assert!(reader.has_curated_signal_peptide());
    (reader, centroid_res, member_res)
}

fn build_companion_pdom_vault(dir: &std::path::Path) -> Arc<VaultReader<LocalMmapStorage>> {
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Insulin\n#=GF AC PF00049.1\nP01308.1/25-108 {}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID IsoformTail\n#=GF AC PF99999.1\nP01308.1/115-140 ACDEFGHIKLMNPQRSTVWYACDEFG\n//\n",
        &INS_HUMAN_110[24..108]
    );
    let w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::DomainSlice)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::PfamA,
            "37.0",
        ));
    let reader = open_custom_vault(&dir.join("pfam_a.pvault"), w, &sto, |_| {});
    assert!(reader.domain_sidecar().is_some());
    reader
}

#[test]
fn test_reviewed_reference_hint_full_length_tagged_and_abstention() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let primary = build_unreviewed_primary_vault(tmp.path());
    let (sprot, centroid_res, member_res) = build_curated_sprot_reference_vault(tmp.path());
    let pfam = build_companion_pdom_vault(tmp.path());

    let standalone = VaultService::new(Arc::clone(&primary)).with_domain_vault(Arc::clone(&pfam));
    assert!(
        crate::AuditSvc(&standalone)
            .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
            .is_none()
    );

    let bridged = standalone.with_reviewed_reference_vault(sprot);
    let audit = crate::AuditSvc(&bridged);

    // 1. Full-length centroid & non-centroid member (read-only metadata only; zero SP/TM overrides)
    let full = audit
        .lookup_reviewed_reference_hint(&centroid_res, &centroid_res)
        .expect("centroid hint");
    assert_eq!(full.matched_accession, "sp|P01308|INS_HUMAN");
    assert_eq!(full.match_frame, ExactMemberMatchFrame::FullLengthVerbatim);
    assert_eq!(full.cargo_offset0, 0);
    assert!(
        full.compartment_hints
            .iter()
            .any(|h| h.eq_ignore_ascii_case("Secreted"))
    );
    assert_eq!(full.domains.len(), 1, "out-of-bounds isoform span dropped");
    assert_eq!(full.domains[0].span, cspan(25, 108));
    assert_eq!(full.domains[0].source, ConstructDomainSource::PfamPdom);
    assert_eq!(full.domains[0].label, "PF00049");

    let member = audit
        .lookup_reviewed_reference_hint(&member_res, &member_res)
        .expect("member hint");
    assert_eq!(member.matched_accession, "sp|P01309|INS_VAR");

    // 2. N-tagged rebasing, C-tagged isoform bound, and unrelated abstention
    let mut n_tagged = parse_res("MGSSHHHHHHSSG");
    let tag_len = u16::try_from(n_tagged.len()).expect("tag len");
    n_tagged.extend_from_slice(&centroid_res);
    let n_hint = audit
        .lookup_reviewed_reference_hint(&n_tagged, &centroid_res)
        .expect("N-tagged");
    assert_eq!(
        n_hint.match_frame,
        ExactMemberMatchFrame::NTermCassetteShifted
    );
    assert_eq!(n_hint.cargo_offset0, tag_len);
    assert_eq!(n_hint.domains.len(), 1);
    assert_eq!(n_hint.domains[0].span, cspan(25 + tag_len, 108 + tag_len));

    let mut c_tagged = centroid_res.clone();
    c_tagged.extend_from_slice(&parse_res("GSGSGSGSGSGSGSGSGSGSGSGSGSGSGS"));
    let c_hint = audit
        .lookup_reviewed_reference_hint(&c_tagged, &centroid_res)
        .expect("C-tagged");
    assert_eq!(
        c_hint.match_frame,
        ExactMemberMatchFrame::CTermCassetteStripped
    );
    assert_eq!(c_hint.cargo_offset0, 0);
    assert_eq!(
        c_hint.domains.len(),
        1,
        "native 1..=110 bound drops isoform 115..=140"
    );
    assert_eq!(c_hint.domains[0].span.end_1based(), 108);

    let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    assert!(
        audit
            .lookup_reviewed_reference_hint(&unrelated, &unrelated)
            .is_none()
    );
    assert!(
        audit
            .lookup_reviewed_reference_hint(&unrelated, &centroid_res)
            .is_none()
    );
}

#[test]
fn test_reviewed_reference_hint_shifted_non_sp_cargo_preserves_exogenous_leader() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let unrelated = parse_res("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut no_sp_bio = RawSeqBiophys::from_polypeptide_with_sp_override(
        PolypeptideSlice::full_length(&unrelated),
        SignalPeptideOverride::curated_flag(false),
    );
    no_sp_bio.topology_q = pvault_core::types::pack_topology_q(0, 0, false);
    let no_sp_sto = "# STOCKHOLM 1.0\n#=GF ID SP_CYTO\nsp|P00918|CAH2_HUMAN ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n//\n";
    let w = VaultWriter::new(TopologyMode::Monolithic)
        .with_provenance(DatasetProvenance::from_preset(
            ProvenancePreset::UniProtSwissProt,
            "2025_03",
        ))
        .with_curated_signal_peptide_mode(CuratedSignalPeptideMode::SwissProtFtSignal);
    let no_sp_reader =
        open_custom_vault(&tmp.path().join("sprot_nosp.pvault"), w, no_sp_sto, |c| {
            c.members[0].pre_biophys = Some(no_sp_bio);
        });
    let bridged = VaultService::new(build_unreviewed_primary_vault(tmp.path()))
        .with_reviewed_reference_vault(no_sp_reader);
    let mut igk_tagged = parse_res("METDTLLLWVLLLWVPGSTGDHHHHHHENLYFQG");
    igk_tagged.extend_from_slice(&unrelated);
    let hint = crate::AuditSvc(&bridged)
        .lookup_reviewed_reference_hint(&igk_tagged, &unrelated)
        .expect("shifted non-SP cargo hint");
    assert_eq!(
        hint.match_frame,
        ExactMemberMatchFrame::NTermCassetteShifted
    );
    assert_eq!(hint.matched_accession, "sp|P00918|CAH2_HUMAN");
}

// =============================================================================
// Pass1 Engine SSOT
// =============================================================================

#[test]
fn pass1_p0_1_blocked_protease_search_cargo_strips_tag_and_marks_p1_prime_scar() {
    let tagged = format!("MGSSHHHHHHENLYFQP{CANONICAL_T4L}");
    let res = parse_res(&tagged);
    let bounds = scan_terminal_engineering_cassettes(&res, None).search_cargo_bounds(&res);
    assert!(bounds.blocked_n_p1_prime_scar);
    assert_eq!((bounds.start, bounds.end), (16, res.len()));
    assert_eq!(
        (res[bounds.start], res[bounds.start + 1]),
        (Residue::P, Residue::M)
    );

    let native_pm = parse_res(&format!("P{CANONICAL_T4L}"));
    assert!(
        !scan_terminal_engineering_cassettes(&native_pm, None)
            .search_cargo_bounds(&native_pm)
            .blocked_n_p1_prime_scar
    );

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("T4L_Fam", "P00720", CANONICAL_T4L)
        .build();
    let rep = audit_fasta(&svc, &format!(">blocked_t4l\n{tagged}"));
    assert_eq!(rep.chains[0].matched_accession.as_deref(), Some("P00720"));
    assert_has_code(
        &rep.all_diagnostics(),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "blocked TEV",
    );
}

#[test]
fn pass1_p0_5_insulin_secreted_sp_junction_preserves_sp_and_no_27_110_crop() {
    let res = parse_res(INS_HUMAN_110);
    let poly = PolypeptideSlice::full_length(&res);
    let sp = SignalPeptideOverride::curated_with_end(true, 24);
    let clv = evaluate_cleavage_and_mature_profile_with_options(
        poly,
        ConstructCompartmentIntent::Secreted,
        CleavageEvalOptions {
            sp_override: sp,
            ..CleavageEvalOptions::default()
        },
    );
    let cap = evaluate_target_core_boundary_caps_with_sp_and_clamp(
        poly,
        &clv,
        sp,
        PredictedSpClampPolicy::Unclamped,
    );
    assert!(!cap.hydrophobic_overhang);
    assert_eq!(cap.snapped_span.map(|s| s.start_1based()), Some(1));
}

#[test]
fn pass1_p0_7_reference_accession_tier_prefers_reviewed_swissprot_over_uniparc() {
    assert!(
        ReferenceAccessionTier::classify(Some("UniRef100_P00720"))
            < ReferenceAccessionTier::classify(Some("UniRef100_UPI000011231D"))
    );
    assert!(
        ReferenceAccessionTier::classify(Some("sp|P00720|LYS_BPT4"))
            < ReferenceAccessionTier::classify(Some("UniRef100_A0A2P2P943"))
    );
    assert!(
        ReferenceAccessionTier::classify(Some("UniRef100_A0A2P2P943"))
            < ReferenceAccessionTier::classify(Some("UniRef100_UPI000011231D"))
    );
}

#[test]
fn pass1_p1_1_affects_chain_rolls_complex_diagnostics_into_chain_status() {
    let diag = crate::AuditIssueDto::for_complex(
        crate::AuditIssueSeverity::Warning,
        AuditIssueCode::FeSClusterO2LabileWarn,
        "Fe-S cluster is O2-labile".to_owned(),
    )
    .with_chain_ids(vec![2]);
    assert!(!diag.affects_chain(1) && diag.affects_chain(2) && !diag.affects_chain(3));

    let single = crate::AuditIssueDto::for_chain(
        1,
        crate::AuditIssueSeverity::Error,
        None,
        AuditIssueCode::NucleotideLikeSequence,
        "DNA".to_owned(),
    );
    assert!(single.affects_chain(1) && !single.affects_chain(2));
}

#[test]
fn pass1_p1_2_pross_and_serp_share_membrane_and_non_globular_abstention() {
    let mut chain = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    chain.status = ConstructPreFlightStatus::NoIssuesFound;

    for (pross_abs, serp_abs, needle) in [
        (
            ProssRescueAbstention::MembraneIntent,
            SerpRescueAbstention::MembraneIntent,
            "Membrane expression intent",
        ),
        (
            ProssRescueAbstention::NonGlobularFold,
            SerpRescueAbstention::NonGlobularFold,
            "non-globular",
        ),
    ] {
        let diags = TestDiagFixtureSpec::new(&chain)
            .vault_name(Some("uniref30_2601"))
            .intent(ConstructCompartmentIntent::Membrane)
            .biology(ChainBiologyClass::default())
            .post_sp_cys(0)
            .clade(CladeEvalOutcome::NoCluster)
            .fitness(FitnessEvalOutcome::NotApplicable)
            .pross(RescueTrackOutcome::from_optional_abstention(
                Vec::new(),
                Some(pross_abs),
            ))
            .serp(RescueTrackOutcome::from_optional_abstention(
                Vec::new(),
                Some(serp_abs),
            ))
            .surface_cys(SurfaceCysEval::Skipped)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit();
        let pross_row =
            find_code(&diags, AuditSkippedCode::ProssRescueSkipped).expect("PROSS_RESCUE_SKIPPED");
        assert_eq!(pross_row.severity, ConstructDiagnosticSeverity::Skipped);
        assert!(pross_row.message.contains(needle));
        assert_has_code_sev(
            &diags,
            AuditSkippedCode::SerpRescueSkipped,
            ConstructDiagnosticSeverity::Skipped,
            needle,
        );
    }
}

#[test]
fn pass1_p1_5_cofactor_binding_span_disjoint_pockets_and_complex_clear() {
    let mut per_chain = Vec::new();
    let mg_kinase = CofactorAnnotationDto {
        binding_span: Some(cspan(720, 855)),
        ..CofactorAnnotationDto::new(
            "MG",
            CofactorClass::FoldingEssentialLigand,
            CofactorProvenance::PdbHolo,
            true,
        )
    };
    let mg_ecto = CofactorAnnotationDto {
        binding_span: Some(cspan(120, 180)),
        ..mg_kinase.clone()
    };
    upsert_cofactor_annotation_canonical(&mut per_chain, mg_kinase);
    upsert_cofactor_annotation_canonical(&mut per_chain, mg_ecto);
    assert_eq!(per_chain.len(), 2);

    let mut ch = make_minimal_chain_dto(&parse_res(CANONICAL_T4L));
    ch.cofactors = per_chain;
    let complex_cofs =
        crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors_aggregated(&[
            summary_from_test_chain(&ch),
        ]);
    assert_eq!(complex_cofs.len(), 1);
    assert_eq!(complex_cofs[0].binding_span, None);
    assert_eq!(complex_cofs[0].chain_ids, vec![1]);
}

#[test]
fn pass1_p1_8_tolerant_batch_empty_dna_unaligned_and_aligned_ranking() {
    let (_, empty_res) =
        parse_labeled_construct_sequence_tolerant(">empty\n", 0).expect("empty ok");
    assert!(empty_res.is_empty());

    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID T4L_Fam\nP00720 {CANONICAL_T4L}\n");
    for i in 1..=16u8 {
        let mut_s = mutate_ascii(
            CANONICAL_T4L,
            &[(30 + usize::from(i), b'S'), (60 + usize::from(i), b'T')],
        );
        let _ = writeln!(sto, "T4L_M{i:02} {mut_s}");
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    let dna_60 = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGATGGCCATTGTAATGGGCCGC";
    let dead_t4l = mutate_ascii(CANONICAL_T4L, &[(10, b'A')]);
    let batch_inputs = vec![
        ">empty_first\n".to_owned(),
        format!(">t4l_wt\n{CANONICAL_T4L}"),
        format!(">t4l_e11a\n{dead_t4l}"),
        format!(">gfp_unaligned\n{CANONICAL_EGFP}"),
        format!(">dna_seq\n{dna_60}"),
    ];
    let wt_fasta = format!(">t4l_wt\n{CANONICAL_T4L}");
    let mut q = ConstructAuditQuery::new(&wt_fasta);
    q.batch_construct_seqs = Some(&batch_inputs);
    let rep = svc.audit_construct(&q).expect("audit tolerant batch");
    assert_has_code(
        &rep.all_diagnostics(),
        AuditIssueCode::EmptySequence,
        "leading empty batch",
    );

    let batch = rep.batch_leaderboard.as_ref().expect("batch leaderboard");
    let labels: Vec<&str> = batch.iter().map(|e| e.construct_label.as_str()).collect();
    assert_eq!(labels.len(), 5);
    let pos = |name: &str| labels.iter().position(|&l| l == name).expect(name);
    let (gfp_idx, dna_idx, empty_idx) = (pos("gfp_unaligned"), pos("dna_seq"), pos("empty_first"));
    assert!(gfp_idx < dna_idx && dna_idx < empty_idx);
    assert_eq!(batch[dna_idx].mutated_sites, 0);
    assert!(batch[dna_idx].msa_delta_e.is_none());
    assert!(batch[dna_idx].composite_score.is_none());
    assert_eq!(batch[empty_idx].mutated_sites, 0);
    assert!(batch[empty_idx].composite_score.is_none());
}

#[test]
fn pass1_p1_9_bare_pet28a_tag_and_short_super_hydrophobic_peptide() {
    let bare_tag = "MGSSHHHHHHSSGLVPRGSH";
    let clv = evaluate_cleavage_and_mature_profile_with_options(
        PolypeptideSlice::full_length(&parse_res(bare_tag)),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    assert!(
        clv.bare_cassette_protease_site
            .as_deref()
            .is_some_and(|s| s.contains("Thrombin"))
    );
    assert_eq!(clv.cleavage_pos, None);

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("T4L_Fam", "P00720", CANONICAL_T4L)
        .build();
    let tag_rep = audit_fasta(&svc, &format!(">pet28a\n{bare_tag}"));
    assert!(
        !tag_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.message.contains("no enzymatic cleavage site"))
    );

    let hydro_rep = audit_fasta(&svc, ">hydro14\nMKKLLVVAAIIFFW");
    assert_no_code(
        &hydro_rep.all_diagnostics(),
        AuditPassCode::TerminalBoundaryCapPass,
        "hydro14",
    );
    assert!(hydro_rep.chains[0].gravy.unwrap_or(0.0) >= 1.0);
    assert_no_code(
        &hydro_rep.all_diagnostics(),
        AuditIssueCode::PositiveGravyHydrophobic,
        "hydro14 < 50 aa",
    );
    let hydro_long_rep = audit_fasta(&svc, &format!(">hydro56\n{}", "MKKLLVVAAIIFFW".repeat(4)));
    assert!(hydro_long_rep.all_diagnostics().iter().any(|d| {
        d.code == AuditIssueCode::PositiveGravyHydrophobic
            && d.message
                .contains("strongly hydrophobic / aggregation-prone")
    }));

    let junk_rep = audit_fasta(&svc, ">junk40\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    assert_eq!(
        (
            junk_rep.chains[0].cluster_id,
            junk_rep.chains[0].matched_accession.as_deref()
        ),
        (None, None)
    );

    assert_coherent(&tag_rep, "pet28a");
    assert_coherent(&hydro_rep, "hydro14");
    assert_coherent(&junk_rep, "junk40");
}

#[test]
fn pass1_p0_5_secreted_native_sp_junction_exempts_ref_truncation_and_clamps_crop_action() {
    use pvault_core::biophysics::{
        evaluate_cleavage_and_mature_profile_with_sp, is_native_secreted_sp_junction,
    };

    let sp24 = "MALWMRLLPLLALLALWGPDPALA";
    let sp_ov = SignalPeptideOverride::curated_with_end(true, 24);
    let eval_pair = |seq_str: &str| {
        let res = parse_res(seq_str);
        let poly = PolypeptideSlice::full_length(&res);
        let clv = evaluate_cleavage_and_mature_profile_with_sp(
            poly,
            ConstructCompartmentIntent::Secreted,
            sp_ov,
        );
        let cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
            poly,
            &clv,
            Some(&res),
            sp_ov,
            PredictedSpClampPolicy::Unclamped,
        );
        (res, clv, cap)
    };
    let (full_clean, clv_clean, cap_clean) = eval_pair(&format!(
        "{sp24}AVILFVDKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGDGS"
    ));
    assert!(is_native_secreted_sp_junction(&clv_clean, 24));
    assert!(
        !cap_clean.has_cap_defect(),
        "Unexpected N-cut: {cap_clean:?}"
    );
    assert_eq!(
        cap_clean
            .snapped_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((1, u16::try_from(full_clean.len()).expect("len")))
    );

    let emit_sec = |ch: &ChainViabilityDto| {
        TestDiagFixtureSpec::new(ch)
            .intent(ConstructCompartmentIntent::Secreted)
            .post_sp_cys(0)
            .clade(CladeEvalOutcome::NoCluster)
            .fitness(FitnessEvalOutcome::NotApplicable)
            .surface_cys(SurfaceCysEval::Skipped)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit()
    };

    let (full_bad_c, clv_bad_c, mut cap_bad_c) = eval_pair(&format!(
        "{sp24}AVILFVDKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRKSTQENPGRGSPPPPPP"
    ));
    assert!(cap_bad_c.has_cap_defect());
    cap_bad_c.snapped_span = Some(cspan(27, 76));
    let mut chain = make_minimal_chain_dto(&full_bad_c);
    chain.has_signal_peptide = true;
    chain.signal_peptide_cleavage_pos = Some(cpos(24));
    chain.cleavage_profile = Some(clv_bad_c);
    chain.boundary_cap_audit = Some(cap_bad_c);
    chain.soluble_core_crop.as_mut().expect("crop").crop_applied = false;

    let diags = emit_sec(&chain);
    let cap_diag = find_code(&diags, AuditIssueCode::TerminalBoundaryCap).expect("C-term cap");
    assert_eq!(cap_diag.action_kind, Some(DiagnosticActionKind::CropCore));
    assert_eq!(cap_diag.action_payload.as_deref(), Some("1:76"));

    let full_len_u16 = u16::try_from(full_bad_c.len()).expect("len");
    chain.boundary_cap_audit.as_mut().expect("cap").snapped_span = Some(cspan(27, full_len_u16));
    let diags_n = emit_sec(&chain);
    let cap_n = find_code(&diags_n, AuditIssueCode::TerminalBoundaryCap).expect("N-only cap");
    assert_eq!(
        (cap_n.action_kind, cap_n.action_payload.as_deref()),
        (None, None)
    );
}

// =============================================================================
// RM-144 Expression Host Matrix & Guidance
// =============================================================================

fn audit_with_host(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    intent: ConstructCompartmentIntent,
    host: ExpressionHost,
    detail: AuditDetailLevel,
) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = intent;
    q.host = host;
    q.detail = detail;
    svc.audit_construct(&q).expect("audit_construct")
}

fn homomer_buffer_diags(
    intent: ConstructCompartmentIntent,
    host: ExpressionHost,
) -> Vec<TestDiagnosticItem> {
    let acidic_res = parse_res(&"MDEEEEDDDDEEEEDDDDAAAALLLLIIIIVVVVKKK".repeat(2));
    let mut ch1 = make_minimal_chain_dto(&acidic_res);
    ch1.protein_sol_score = None;
    let mut ch2 = ch1.clone();
    ch2.chain_id = 2;
    ch2.header = "H2".to_owned();
    ch2.identical_to_chain_id = Some(1);
    let (mut raw_sink, mut post_sink) = (
        crate::diagnostics::DiagnosticSink::new(),
        crate::diagnostics::DiagnosticSink::new(),
    );
    crate::diagnostics::complex_buffer::emit_multimer_buffer_and_colysis_diagnostics(
        &[summary_from_test_chain(&ch1), summary_from_test_chain(&ch2)],
        ComplexStoichiometryKind::Homomer,
        AuditPolicyContext::new(intent, host, false, false),
        &mut raw_sink,
        &mut post_sink,
    );
    flatten_check_emissions(&raw_sink.into_emissions(), &[ch1, ch2])
}

#[test]
fn rm144_full_5x3_host_compartment_matrix_and_coherence_pass() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">target_a\nMDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA";
    for host in [
        ExpressionHost::Auto,
        ExpressionHost::EColi,
        ExpressionHost::Mammalian,
        ExpressionHost::Insect,
        ExpressionHost::Yeast,
    ] {
        for intent in [
            ConstructCompartmentIntent::Cytosolic,
            ConstructCompartmentIntent::Secreted,
            ConstructCompartmentIntent::Membrane,
        ] {
            let report = audit_with_host(&svc, fasta, intent, host, AuditDetailLevel::Full);
            assert_eq!((report.host, report.intent), (host, intent));
            let eff = host.resolve_effective(intent);
            assert_eq!(
                report.chains[0].protein_sol_score.is_some(),
                eff.runs_ecoli_protein_sol(intent),
                "protein_sol mismatch host={host:?} intent={intent:?}"
            );
            assert_coherent(&report, &format!("{host:?} x {intent:?}"));
        }
    }
}

#[test]
fn rm144_cytosolic_eukaryotic_hosts_skip_protein_sol_and_forbid_ecoli_remediation() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta = ">euk_cyto\nMVVVLLLIIIVVVLLLIIICVVVLLLIIIGQQQQQQQQQQQQQQQQQQQQQQQQQQQVVVLIIIVVV";
    for host in [
        ExpressionHost::Mammalian,
        ExpressionHost::Insect,
        ExpressionHost::Yeast,
    ] {
        let report = audit_with_host(
            &svc,
            fasta,
            ConstructCompartmentIntent::Cytosolic,
            host,
            AuditDetailLevel::Full,
        );
        assert_eq!(report.chains[0].protein_sol_score, None);
        if let Some(ref post_crop) = report.post_crop {
            assert!(
                !post_crop
                    .issues
                    .iter()
                    .any(|d| d.code == AuditIssueCode::CytosolicExpressionSolubilityLow)
            );
        }
        let all = report.all_diagnostics();
        assert_has_code_sev(
            &all,
            AuditSkippedCode::CytosolicExpressionSolubilitySkipped,
            ConstructDiagnosticSeverity::Skipped,
            "euk cyto",
        );
        for code in [
            TestDiagCode::Issue(AuditIssueCode::CytosolicExpressionSolubilityLow),
            TestDiagCode::Pass(AuditPassCode::CytosolicExpressionSolubilityPass),
        ] {
            assert_no_code(&all, code, "euk cyto");
        }
        for d in &all {
            let text = format!("{} {}", d.message, d.remediation.as_deref().unwrap_or(""));
            for forbidden in [
                "16-18",
                "16–18",
                "His6-MBP",
                "His6-SUMO",
                "SHuffle",
                "Origami",
                "ClpS",
            ] {
                assert!(
                    !text.contains(forbidden),
                    "{host:?} leaked {forbidden:?} in {}",
                    d.code.as_str()
                );
            }
        }
        assert_coherent(&report, "euk cyto");
    }
}

#[test]
fn rm144_secreted_and_membrane_host_guidance_across_ecoli_yeast_and_insect() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();

    // 1. EColi x Secreted periplasmic: keeps disulfide, skips eukaryotic N-glyc, PelB/OmpA/DsbA
    let vhh = ">vhh_periplasm\nMEVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAANITWGQGTQVTVSS";
    let rep_ec = audit_with_host(
        &svc,
        vhh,
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::EColi,
        AuditDetailLevel::Full,
    );
    assert_eq!(rep_ec.chains[0].protein_sol_score, None);
    let ec_all = rep_ec.all_diagnostics();
    let ec_skip = find_code(&ec_all, AuditSkippedCode::SecretedNglycSkipped).expect("nglyc skip");
    assert_eq!(ec_skip.severity, ConstructDiagnosticSeverity::Skipped);
    assert!(ec_skip.message.contains("E. coli"));
    assert_no_code(&ec_all, AuditIssueCode::SecretedNGlycosylation, "ecoli sec");
    let ec_rem = find_code(&ec_all, AuditIssueCode::MissingSignalPeptideInSecreted)
        .expect("missing SP")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(ec_rem.contains("PelB") && ec_rem.contains("OmpA") && ec_rem.contains("DsbA"));
    assert!(!ec_rem.contains("IgK") && !ec_rem.contains("CD33"));
    assert_coherent(&rep_ec, "ecoli sec");

    // 2. Yeast & Insect x Secreted
    let seq_sec = ">sec_glyc\nMDEKTAYIAKQRQISFVKSHFCRQLEERLGLIEVQAPILCRVGDGTQDQLSGAEKNITAA";
    for (host, sp_tokens, nglyc_token) in [
        (ExpressionHost::Yeast, &["α-factor"][..], "hyper-mannosylat"),
        (
            ExpressionHost::Insect,
            &["gp67", "melittin"][..],
            "paucimannose",
        ),
    ] {
        let rep = audit_with_host(
            &svc,
            seq_sec,
            ConstructCompartmentIntent::Secreted,
            host,
            AuditDetailLevel::Full,
        );
        let diags = rep.all_diagnostics();
        let sp_rem = find_code(&diags, AuditIssueCode::MissingSignalPeptideInSecreted)
            .expect("missing SP")
            .remediation
            .as_deref()
            .unwrap_or("");
        assert!(
            sp_tokens.iter().all(|t| sp_rem.contains(t)),
            "{host:?} SP rem: {sp_rem}"
        );
        let ng = find_code(&diags, AuditIssueCode::SecretedNGlycosylation).expect("N-glyc");
        assert!(
            ng.message.contains(nglyc_token)
                || ng
                    .remediation
                    .as_deref()
                    .is_some_and(|r| r.contains(nglyc_token)),
            "{host:?} N-glyc missing {nglyc_token}"
        );
        assert_coherent(&rep, "euk sec");
    }

    // 3. Insect x Membrane -> Sf9/High Five baculovirus context
    let seq_tm = ">tm_ins\nMDEKTAYIAKQRQISFVLLLLIIIIVVVVLLLLIIIIVVVVLLAAKKRRDEKTAYIAKQRQISFVK";
    let rep_tm = audit_with_host(
        &svc,
        seq_tm,
        ConstructCompartmentIntent::Membrane,
        ExpressionHost::Insect,
        AuditDetailLevel::Full,
    );
    assert_has_code(
        &rep_tm.all_diagnostics(),
        AuditPassCode::TmTopologyConfirmed,
        "insect mem",
    );
    assert_coherent(&rep_tm, "insect mem");
    let raw_tm = build_test_chain_diagnostics_with_motifs_and_host(
        &rep_tm.chains[0],
        ConstructCompartmentIntent::Membrane,
        ExpressionHost::Insect,
        false,
        &[],
        &[],
        &[],
    );
    let tm_ok = find_code(&raw_tm, AuditPassCode::TmTopologyConfirmed).expect("raw TM pass");
    assert_eq!(tm_ok.severity, ConstructDiagnosticSeverity::Pass);
}

#[test]
fn rm144_standard_wire_ndegron_homomer_buffer_cofactor_and_polyq_hygiene() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    // 1. Standard detail N-degron wire compaction on a cleaved neo-N-terminus (HRV-3C -> GP...):
    //    EColi compacts stable Gly -> G:stable; Mammalian keeps mature_n_degron DTO for P2'=Pro.
    let pro_fasta =
        ">hrv_gp\nMGSSHHHHHHSSGLEVLFQGPDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLSGAEKNITAA";
    let rep_ec = audit_with_host(
        &svc,
        pro_fasta,
        ConstructCompartmentIntent::Cytosolic,
        ExpressionHost::EColi,
        AuditDetailLevel::Standard,
    );
    let cp_ec = rep_ec.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cp e_coli");
    assert_eq!(cp_ec.n_degron_summary.as_deref(), Some("G:stable"));
    assert!(cp_ec.mature_n_degron.is_none());
    assert_coherent(&rep_ec, "std e_coli");

    let rep_mam = audit_with_host(
        &svc,
        pro_fasta,
        ConstructCompartmentIntent::Cytosolic,
        ExpressionHost::Mammalian,
        AuditDetailLevel::Standard,
    );
    let cp_mam = rep_mam.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cp mammalian");
    assert!(cp_mam.mature_n_degron.is_some() && cp_mam.n_degron_summary.is_none());
    assert_coherent(&rep_mam, "std mammalian");

    // 2. Homomer COMPLEX_BUFFER_PH_CONFLICT: Mammalian x Cytosolic & EColi x Secreted
    for d in homomer_buffer_diags(
        ConstructCompartmentIntent::Cytosolic,
        ExpressionHost::Mammalian,
    ) {
        let text = format!("{} {}", d.message, d.remediation.as_deref().unwrap_or(""));
        assert!(!text.contains("His6-SUMO") && !text.contains("His6-MBP"));
    }
    for d in homomer_buffer_diags(ConstructCompartmentIntent::Secreted, ExpressionHost::EColi) {
        let text = format!("{} {}", d.message, d.remediation.as_deref().unwrap_or(""));
        assert!(
            !text.contains("Fc/HSA") && !text.contains("His6-SUMO") && !text.contains("His6-MBP")
        );
        if d.code == AuditIssueCode::ComplexBufferPhConflict {
            assert!(
                text.contains("MBP/DsbC"),
                "Expected periplasmic MBP/DsbC hint: {text}"
            );
        }
    }

    // 3. Fe-S O2-labile cofactor warning omits isc/suf & SHuffle under Mammalian, keeps under EColi
    let mut fe_s_ann = CofactorAnnotationDto::new(
        "4Fe-4S",
        CofactorClass::ProstheticMetalOrRedox,
        CofactorProvenance::Motif1d,
        false,
    );
    fe_s_ann.chain_ids = vec![1];
    let fes_text = |eff: EffectiveExpressionHost| {
        let mut out = DiagnosticSink::new();
        crate::diagnostics::multimer::emit_classified_cofactor_diagnostics_with_host(
            std::slice::from_ref(&fe_s_ann),
            eff,
            &mut out,
        );
        flatten_check_emissions(&out.into_emissions(), &[])
            .iter()
            .map(|d| format!("{} {}", d.message, d.remediation.as_deref().unwrap_or("")))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mam_text = fes_text(EffectiveExpressionHost::Mammalian);
    assert!(!mam_text.contains("isc/suf") && !mam_text.contains("SHuffle"));
    assert!(fes_text(EffectiveExpressionHost::EColi).contains("isc/suf"));

    // 4. EColi x Secreted POLY_GLN_AMYLOID_RISK uses periplasmic MBP/DsbC, never cytosolic His6-SUMO
    let polyq_fasta = format!(">polyq_peri\nMDEKTAYIAK{}DEKTAYIAKQRQISFVK", "Q".repeat(40));
    let rep_pq = audit_with_host(
        &svc,
        &polyq_fasta,
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::EColi,
        AuditDetailLevel::Standard,
    );
    let pq_diags = rep_pq.all_diagnostics();
    let pq_rem = find_code(&pq_diags, AuditIssueCode::PolyGlnAmyloidRisk)
        .expect("POLY_GLN_AMYLOID_RISK")
        .remediation
        .as_deref()
        .unwrap_or("");
    assert!(pq_rem.contains("periplasmic") && pq_rem.contains("MBP / DsbC"));
    assert!(!pq_rem.contains("His6-SUMO") && !pq_rem.contains("His6-MBP"));
    assert_coherent(&rep_pq, "ecoli sec polyq");
}

// =============================================================================
// Tag Frame SSOT (RW-*)
// =============================================================================

/// Human p53 DNA-binding domain core (aa 94..293, 200 aa).
const P53_DBD_CORE: &str = concat!(
    "SSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVV",
    "RRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILT",
    "IITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKG"
);
const TERMINAL_IDR_OVERHANG_56: &str = "EPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGSEPGS";
/// Human CDK2 (`P24941`, 298 aa): canonical low-Protein-Sol (`~0.27 < 0.35`, 0 TM helices) cargo (`RW-8`).
const LOW_SOL_CARGO: &str = concat!(
    "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNHPNIVKLLDVIHTENKLYLVF",
    "EFLHQDLKKFMDASALTGIPLPLIKSYLFQLLQGLAFCHSHRVLHRDLKPQNLLINTEGAIKLADFGLARAFGVPVRTYT",
    "HEVVTLWYRAPEILLGCKYYSTAVDIWSLGCIFAEMVTRRALFPGDSEIDQLFRIFRTLGTPDEVVWPGVTSMPDYKPSF",
    "PKWARQDFSKVVPPLDEDGRSLLSQMLHYDPNKRISAKAALAHPFFQDVTKPVPHLRL"
);

#[test]
fn rw6_his6_tev_gfp_internal_enlyfqs_emits_endogenous_protease_site_not_cterm_tev() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_FAM", "GFP_WT", CANONICAL_EGFP)
        .build();
    let mut gfp_mod = CANONICAL_EGFP.to_owned();
    let splice_at = gfp_mod.len() - 14;
    gfp_mod.replace_range(splice_at..(splice_at + 7), "ENLYFQS");
    let report = audit_fasta(&svc, &format!("MGSSHHHHHHSSGENLYFQS{}", &gfp_mod[1..]));
    assert_coherent(&report, "rw6");
    let cp = report.chains[0]
        .cleavage_profile
        .as_ref()
        .expect("cleavage_profile");
    assert_eq!(cp.c_cleavage_pos, None);
    assert_eq!(cp.n_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_has_issue(
        &report,
        AuditIssueCode::EndogenousProteaseCleavageSite,
        "rw6",
    );
}

#[test]
fn rw8_his6_mbp_low_sol_cargo_demotes_protein_sol_to_info_with_post_cleavage_remediation() {
    fn find_sol(rep: &ConstructAuditReportDto) -> &AuditIssueDto {
        rep.issues
            .iter()
            .find(|i| i.code == AuditIssueCode::CytosolicExpressionSolubilityLow)
            .expect("CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW")
    }
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("LOWSOL_FAM", "LOWSOL_WT", LOW_SOL_CARGO)
        .build();
    let expected_psol = match evaluate_protein_sol_with_seg_gate(&parse_res(LOW_SOL_CARGO)) {
        ProteinSolEvalOutcome::Scored(s) => s,
        other => panic!("expected scored Protein-Sol, got {other:?}"),
    };
    assert!(
        expected_psol < 0.35,
        "fixture must be <0.35, got {expected_psol}"
    );

    let untagged_rep = audit_fasta(&svc, LOW_SOL_CARGO);
    let tagged_rep = audit_fasta(
        &svc,
        &format!("MGSSHHHHHHSSG{CANONICAL_MBP}ENLYFQS{}", &LOW_SOL_CARGO[1..]),
    );
    assert_coherent(&tagged_rep, "rw8");
    assert!(
        (tagged_rep.chains[0].protein_sol_score.expect("psol")
            - untagged_rep.chains[0].protein_sol_score.expect("psol"))
        .abs()
            < 0.02
    );
    assert_eq!(
        find_sol(&untagged_rep).severity,
        AuditIssueSeverity::Warning
    );
    let tagged_issue = find_sol(&tagged_rep);
    assert_eq!(tagged_issue.severity, AuditIssueSeverity::Info);
    let rem = tagged_issue.remediation.as_deref().unwrap_or("");
    assert!(
        !rem.contains("Fuse to an N-terminal solubility enhancer"),
        "{rem}"
    );
    assert!(
        rem.contains("post-cleavage") && rem.contains("MBP"),
        "{rem}"
    );
}

fn make_rw10_fusion_vault(
    p53_ctail: &str,
    ntail_p53: &str,
    nidr_lowsol: &str,
    tail24_len: usize,
) -> TestVaultHandle {
    let mk_p3d = |acc: &str, seq: &str, core: std::ops::RangeInclusive<usize>| {
        build_wave6_p3d_vault_chain(acc, seq, core, (0, u16::try_from(seq.len()).expect("len"))).1
    };
    TestVaultBuilder::new()
        .single_seq_cluster("P53_CTAIL", "P53_CT", p53_ctail)
        .single_seq_cluster("P53_NTAIL", "P53_NT", ntail_p53)
        .single_seq_cluster("LOWSOL_IDR", "LOWSOL_NT", nidr_lowsol)
        .p3d_chains(vec![
            mk_p3d("P53_CT", p53_ctail, 1..=P53_DBD_CORE.len()),
            mk_p3d("P53_NT", ntail_p53, (2 + tail24_len)..=ntail_p53.len()),
            mk_p3d(
                "LOWSOL_NT",
                nidr_lowsol,
                (TERMINAL_IDR_OVERHANG_56.len() + 1)..=nidr_lowsol.len(),
            ),
        ])
        .build()
}

#[test]
fn rw10_cloneable_fusion_crops_preserve_healthy_n_and_c_term_tags() {
    let tail24 = "EPGSEPGSEPGSEPGSEPGSEPGS";
    let p53_ctail = format!("{P53_DBD_CORE}{tail24}");
    let ntail_p53 = format!("M{tail24}{P53_DBD_CORE}");
    let nidr_lowsol = format!("{TERMINAL_IDR_OVERHANG_56}{LOW_SOL_CARGO}");
    let svc = make_rw10_fusion_vault(&p53_ctail, &ntail_p53, &nidr_lowsol, tail24.len());

    // 1. GST-HRV3C-p53DBD + 24-aa C-tail preserves GST-HRV3C in cloneable crop
    let gst_p53_ctail = format!("{CANONICAL_GST}LEVLFQGP{p53_ctail}");
    let mut q1 = ConstructAuditQuery::new(&gst_p53_ctail);
    q1.include_rescue = true;
    q1.detail = AuditDetailLevel::Full;
    let rep1 = svc.audit_construct(&q1).expect("gst-p53-ctail");
    assert_coherent(&rep1, "gst-p53-ctail");
    let ch1 = &rep1.chains[0];
    let crop1 = ch1.soluble_core_crop.as_ref().expect("crop1");
    assert!(crop1.crop_applied);
    let rec1 = crop1.recommended_span.expect("rec1");
    assert_eq!((rec1.start_1based(), crop1.trimmed_n_term_residues), (1, 0));
    assert!(crop1.trimmed_c_term_residues > 0);
    assert_eq!(
        rec1.len()
            + usize::from(crop1.trimmed_n_term_residues)
            + usize::from(crop1.trimmed_c_term_residues),
        gst_p53_ctail.len()
    );
    let wt_crop1 = ch1
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("wt_cropped_core");
    assert_eq!(wt_crop1.crop_span, rec1);
    assert!(
        wt_crop1
            .sequence
            .as_deref()
            .is_some_and(|s| s.starts_with(CANONICAL_GST))
    );
    let mat1 = wt_crop1.mature_span.expect("mature_span");
    assert!(
        usize::from(mat1.start_1based()) > CANONICAL_GST.len()
            && mat1.end_1based() == rec1.end_1based()
    );
    if let Some(ref pc) = rep1.post_crop {
        assert!(
            !pc.issues
                .iter()
                .any(|i| i.code == AuditIssueCode::MissingInitiatorMet),
            "post_crop no MISSING_INITIATOR_MET"
        );
    }

    // 2. C-term fusion (N-IDR + p53DBD + TEV + GST) preserves C-term TEV-GST
    let ntail_p53_gst = format!("{ntail_p53}ENLYFQS{CANONICAL_GST}");
    let rep2 = audit_fasta(&svc, &ntail_p53_gst);
    assert_coherent(&rep2, "c-term fusion crop");
    let crop2 = rep2.chains[0].soluble_core_crop.as_ref().expect("crop2");
    assert!(
        crop2.crop_applied
            && crop2.trimmed_c_term_residues == 0
            && crop2.trimmed_n_term_residues > 0
    );
    assert_eq!(
        usize::from(crop2.recommended_span.expect("rec2").end_1based()),
        ntail_p53_gst.len()
    );
}

#[test]
fn rw10_cloneable_fusion_crops_drop_excised_or_misordered_tags() {
    let tail24 = "EPGSEPGSEPGSEPGSEPGSEPGS";
    let sp20 = "MYRMQLLSCIALSLALVTNS";
    let p53_ctail = format!("{P53_DBD_CORE}{tail24}");
    let ntail_p53 = format!("M{tail24}{P53_DBD_CORE}");
    let nidr_lowsol = format!("{TERMINAL_IDR_OVERHANG_56}{LOW_SOL_CARGO}");
    let sp_p53_ctail = format!("{sp20}{P53_DBD_CORE}{TERMINAL_IDR_OVERHANG_56}");
    let svc = make_rw10_fusion_vault(&p53_ctail, &ntail_p53, &nidr_lowsol, tail24.len());

    // 1. Enhancer-excising N-overhang crop (GST-HRV3C + 56-aa N-IDR + LowSolCargo) drops GST cleanly
    let rep3 = audit_fasta(&svc, &format!("{CANONICAL_GST}LEVLFQGP{nidr_lowsol}"));
    assert_coherent(&rep3, "enhancer-excising crop");
    let crop3 = rep3.chains[0].soluble_core_crop.as_ref().expect("crop3");
    assert!(crop3.crop_applied);
    let rec3 = crop3.recommended_span.expect("rec3");
    assert!(usize::from(rec3.start_1based()) > CANONICAL_GST.len());
    assert_eq!(crop3.trimmed_n_term_residues, rec3.start_1based() - 1);

    // 2. Misordered MBP-TEV-SP-p53DBD under Secreted intent drops MBP-TEV
    let sp_p3d = build_wave6_p3d_vault_chain(
        "SP_P53_WT",
        &sp_p53_ctail,
        (sp20.len() + 1)..=(sp20.len() + P53_DBD_CORE.len()),
        (0, u16::try_from(sp_p53_ctail.len()).expect("len")),
    )
    .1;
    let svc_sp = TestVaultBuilder::new()
        .single_seq_cluster("SP_P53", "SP_P53_WT", &sp_p53_ctail)
        .p3d_chain(sp_p3d)
        .build();
    let rep4 = audit_with_intent(
        &svc_sp,
        &format!("M{CANONICAL_MBP}ENLYFQS{sp_p53_ctail}"),
        ConstructCompartmentIntent::Secreted,
    );
    assert_coherent(&rep4, "misordered MBP-SP");
    let crop4 = rep4.chains[0].soluble_core_crop.as_ref().expect("crop4");
    assert!(crop4.crop_applied);
    assert!(
        usize::from(crop4.recommended_span.expect("rec4").start_1based()) > CANONICAL_MBP.len()
    );
}

#[test]
fn rw3_audit_construct_batch_panel_with_tagged_primary_parent() {
    let kras_core =
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLC";
    let wt_str = format!("{kras_core}GSGPSSGPSSGPSSGPSSGS");
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID KRAS_TEST\nKRAS_WT {wt_str}\n");
    for i in 0..30 {
        let mut_s = mutate_ascii(&wt_str, &[(30 + (i % 15), b"AILV"[i % 4])]);
        let _ = writeln!(sto, "HOM_{i} {mut_s}");
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    let tagged_wt = format!("MGSSHHHHHHSSGENLYFQS{}", &wt_str[1..]);
    let g12d_str = mutate_ascii(&wt_str, &[(11, b'D')]);
    let batch = vec![
        format!(">wt\n{wt_str}"),
        format!(">his6_tev_wt\n{tagged_wt}"),
        format!(">idr_trunc\n{kras_core}"),
        format!(">g12d\n{g12d_str}"),
    ];
    let mut query = ConstructAuditQuery::new(&tagged_wt);
    query.batch_construct_seqs = Some(&batch);
    let report = svc.audit_construct(&query).expect("audit batch");
    assert_coherent(&report, "rw3 batch");

    let lb = report
        .batch_leaderboard
        .as_ref()
        .expect("batch leaderboard");
    let by = |name: &str| lb.iter().find(|e| e.construct_label == name).expect(name);
    let (r_wt, r_tag, r_idr, r_g12d) = (by("wt"), by("his6_tev_wt"), by("idr_trunc"), by("g12d"));
    assert_eq!(
        report
            .batch_leaderboard_meta
            .as_ref()
            .map(|m| m.ranking_mode),
        Some(BatchRankingMode::ParentAnchored)
    );
    assert!(
        (r_tag.composite_score.expect("tag score") - r_wt.composite_score.expect("wt score")).abs()
            < 1e-4,
        "tagged ties WT"
    );
    assert_eq!(r_tag.top_defect.as_deref(), Some("WT"));
    assert_eq!(
        r_idr.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert!(
        r_idr.composite_score > r_g12d.composite_score,
        "IDR trunc outranks G12D"
    );
}

#[test]
fn rw13_heterotagged_homodimer_permutation_invariance_and_true_paralog_separation() {
    let mut paralog = CANONICAL_EGFP.as_bytes().to_vec();
    for i in (10..200).step_by(8) {
        paralog[i] = if paralog[i] == b'A' { b'L' } else { b'A' };
    }
    let paralog_str = String::from_utf8(paralog).expect("utf8");
    let gfp_len_u16 = u16::try_from(CANONICAL_EGFP.len()).expect("len");
    let (_, mut p3d_chain) = build_wave6_p3d_vault_chain(
        "1GFL_A",
        CANONICAL_EGFP,
        1..=CANONICAL_EGFP.len(),
        (0, gfp_len_u16),
    );
    p3d_chain.source = StructureSource::WwPdb;
    let svc = TestVaultBuilder::new()
        .cluster_with_members(
            "GFP_FAM",
            &[("GFP_WT", CANONICAL_EGFP), ("GFP_PARALOG", &paralog_str)],
        )
        .p3d_chain(p3d_chain)
        .build();

    // 1. 1-aa Met1-delta heterotagged homodimer in both [A, B] and [B, A] orders
    let chain_a = format!("MGSSHHHHHHSSGENLYFQS{}", &CANONICAL_EGFP[1..]);
    let chain_b = format!("MWSHPQFEKGGGS{CANONICAL_EGFP}");
    let rep_ab = audit_fasta(
        &svc,
        &format!(">ChainA_His6TEV\n{chain_a}\n>ChainB_StrepII\n{chain_b}\n"),
    );
    let rep_ba = audit_fasta(
        &svc,
        &format!(">ChainB_StrepII\n{chain_b}\n>ChainA_His6TEV\n{chain_a}\n"),
    );
    for (label, rep) in [("AB", &rep_ab), ("BA", &rep_ba)] {
        assert_coherent(rep, label);
        assert_eq!(rep.chains.len(), 2);
        assert_eq!(
            (
                rep.chains[0].identical_to_chain_id,
                rep.chains[1].identical_to_chain_id
            ),
            (None, None)
        );
        assert_ne!(rep.chains[0].seq_len, rep.chains[1].seq_len);
        assert_no_issue(rep, AuditIssueCode::ParalogousSubunitCompetition, label);
        assert_eq!(
            rep.chains[0].primary_template, rep.chains[1].primary_template,
            "{label} symmetric"
        );
    }
    assert_eq!(rep_ab.novelty_status, rep_ba.novelty_status);

    // 2. Equal-offset distinct N-tags and C-tags
    for (label, fasta) in [
        (
            "eq_n",
            format!(">StrepGFP\nMWSHPQFEK{CANONICAL_EGFP}\n>FlagGFP\nMDYKDDDDK{CANONICAL_EGFP}\n"),
        ),
        (
            "ctag",
            format!(">GFPHis\n{CANONICAL_EGFP}HHHHHH\n>GFPStrep\n{CANONICAL_EGFP}WSHPQFEK\n"),
        ),
    ] {
        let rep = audit_fasta(&svc, &fasta);
        assert_coherent(&rep, label);
        assert_eq!(
            (
                rep.chains[0].identical_to_chain_id,
                rep.chains[1].identical_to_chain_id
            ),
            (None, None)
        );
        assert_no_issue(&rep, AuditIssueCode::ParalogousSubunitCompetition, label);
    }

    // 3. True competing paralogs on single-copy 1GFL_A still emit PARALOGOUS_SUBUNIT_COMPETITION
    let rep_paralog = audit_fasta(
        &svc,
        &format!(">GFP_WT\n{CANONICAL_EGFP}\n>GFP_PARALOG\n{paralog_str}\n"),
    );
    assert_has_issue(
        &rep_paralog,
        AuditIssueCode::ParalogousSubunitCompetition,
        "true paralogs",
    );
}

// =============================================================================
// Wave1A Hygiene & Batch Seeding
// =============================================================================

#[test]
fn wave1a_req3_iterative_n_terminal_cleavage_peel_his6_sumo_tev_gfp() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "P42212", CANONICAL_EGFP)
        .build();
    let his_sumo_prefix = format!("MGSSHHHHHHSSGLVPRGSH{CANONICAL_SUMO}");
    assert_eq!(his_sumo_prefix.len(), 118);
    let rep = audit_fasta(&svc, &format!("{his_sumo_prefix}ENLYFQG{CANONICAL_EGFP}"));
    assert_eq!(rep.chains.len(), 1);
    let ch = &rep.chains[0];
    let cp = ch.cp();
    assert_eq!(ch.matched_accession.as_deref(), Some("P42212"));
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term SUMO")
    );
    assert_eq!(
        cp.n_protease_site.as_deref(),
        Some("Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)")
    );
    assert_eq!(cp.cleavage_pos.map(ConstructPos1::get), Some(124));
    assert_eq!(cp.mature_span.map(|s| s.start_1based()), Some(125));
    assert_eq!(cp.target_core_span.map(|s| s.start_1based()), Some(126));
    assert_eq!((cp.neo_n_terminus, cp.nt_pyroglutamate_risk), ('G', false));
    let diags = rep.all_diagnostics();
    assert_no_code(&diags, AuditIssueCode::NeoNtermPyroglutamate, "peel");
    assert!(!has_code_sev(
        &diags,
        AuditIssueCode::NDegronHalfLifeRisk,
        ConstructDiagnosticSeverity::Warning
    ));
}

#[test]
fn wave1a_req4_conserved_cterm_ctag_guard_syua_wt_a53t_vs_engineered_gfp_epea() {
    let syua_ortholog_centroid = mutate_ascii(
        SYUA_HUMAN_WT,
        &[
            (10, b'R'),
            (20, b'S'),
            (35, b'A'),
            (50, b'Q'),
            (70, b'A'),
            (95, b'N'),
            (110, b'D'),
            (136, b'D'),
        ],
    );
    let syua_a53t = mutate_ascii(SYUA_HUMAN_WT, &[(52, b'T')]);
    let gfp_epea = format!("{CANONICAL_EGFP}EPEA");

    let mut gfp_sto = format!("# STOCKHOLM 1.0\n#=GF ID GFP_Fam\nP42212 {CANONICAL_EGFP}----\n");
    for i in 1..=8 {
        let mut_gfp = mutate_ascii(CANONICAL_EGFP, &[(10 + i * 5, b'A')]);
        let _ = writeln!(gfp_sto, "GFP_M{i} {mut_gfp}----");
    }
    let _ = writeln!(gfp_sto, "GFP_CONTAM {gfp_epea}\n//");

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("Synuclein_UniRef", "SYUA_ORTH", &syua_ortholog_centroid)
        .stockholm(gfp_sto)
        .build();
    let has_ctag = |rep: &ConstructAuditReportDto| {
        rep.chains[0]
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term C-tag")
    };
    assert!(
        !has_ctag(&audit_fasta(&svc, SYUA_HUMAN_WT)),
        "SYUA WT suppresses C-tag"
    );
    assert!(
        !has_ctag(&audit_fasta(&svc, &syua_a53t)),
        "SYUA A53T suppresses C-tag"
    );
    assert!(
        has_ctag(&audit_fasta(&svc, &gfp_epea)),
        "engineered GFP-EPEA detects C-tag"
    );

    let syua_ext = format!("{SYUA_HUMAN_WT}GGG");
    let m1 = format!("{}---", mutate_ascii(SYUA_HUMAN_WT, &[(15, b'A')]));
    let m2 = format!("{}---", mutate_ascii(SYUA_HUMAN_WT, &[(25, b'S')]));
    let svc_ext = TestVaultBuilder::new()
        .cluster_with_members(
            "Synuclein_Ext",
            &[("SYUA_EXT", &syua_ext), ("SYUA_M1", &m1), ("SYUA_M2", &m2)],
        )
        .build();
    assert!(
        !has_ctag(&audit_fasta(&svc_ext, &syua_a53t)),
        "majority EPEA suppresses C-tag"
    );
    // N-terminally His6-TEV tagged SYUA-A53T exercises the Stage-1 n_s0 > 0 cache-bypass path
    // and must still suppress native C-terminal EPEA identically in Stage 4 (`INV-L9-EPEA-CACHE-1`).
    let tagged_syua_a53t = format!("MGSSHHHHHHSSGENLYFQG{syua_a53t}");
    assert!(
        !has_ctag(&audit_fasta(&svc_ext, &tagged_syua_a53t)),
        "N-tagged SYUA A53T must still suppress native C-terminal EPEA via Stage-4 fallback"
    );
}

#[test]
fn wave1a_req5_modal_cluster_cold_batch_seeding_and_explicit_cluster_preservation() {
    let a1 = mutate_ascii(CANONICAL_EGFP, &[(20, b'A')]);
    let a2 = mutate_ascii(CANONICAL_EGFP, &[(40, b'A'), (60, b'A')]);
    let a3 = mutate_ascii(CANONICAL_EGFP, &[(80, b'A'), (100, b'A'), (120, b'A')]);
    let b1 = mutate_ascii(SYUA_HUMAN_WT, &[(12, b'A')]);
    let b2 = mutate_ascii(SYUA_HUMAN_WT, &[(24, b'A')]);

    let svc = TestVaultBuilder::new()
        .cluster_with_members(
            "FamA_GFP",
            &[
                ("A_WT", CANONICAL_EGFP),
                ("A_M1", &a1),
                ("A_M2", &a2),
                ("A_M3", &a3),
            ],
        )
        .cluster_with_members(
            "FamB_SYUA",
            &[("B_WT", SYUA_HUMAN_WT), ("B_M1", &b1), ("B_M2", &b2)],
        )
        .build();

    let batch = [
        format!(">denovo_outlier\n{}", "W".repeat(80)),
        format!(">famB_single\n{SYUA_HUMAN_WT}"),
        format!(">famA_triple_mut\n{a3}"),
        format!(">famA_best_wt\n{CANONICAL_EGFP}"),
        format!(">famA_single_mut\n{a1}"),
    ];
    let mut q_cold = ConstructAuditQuery::new("");
    q_cold.batch_construct_seqs = Some(&batch);
    let rep = svc
        .audit_construct(&q_cold)
        .expect("cold modal batch seeding");
    assert_eq!(rep.chains.len(), 1);
    assert_eq!(rep.chains[0].cluster_id, Some(0));
    assert_eq!(rep.chains[0].header, "famA_best_wt");
    assert_eq!(rep.chains[0].seq_len, CANONICAL_EGFP.len());
    assert_eq!(rep.batch_leaderboard.as_ref().expect("lb").len(), 5);

    let mut q_explicit = ConstructAuditQuery::new("");
    q_explicit.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(1).expect("cid 1")));
    let rep_exp = svc
        .audit_construct(&q_explicit)
        .expect("explicit cluster seed");
    assert_eq!(rep_exp.chains.len(), 1);
    assert_eq!(
        (
            rep_exp.chains[0].header.as_str(),
            rep_exp.chains[0].cluster_id
        ),
        ("cluster_1_centroid", Some(1))
    );
}

// =============================================================================
// Wave2A Fusion Cargo Bifurcation
// =============================================================================

const UNIPARC_DEMETHYLASE_TAIL: &str = concat!(
    "MRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMN",
    "PQWERTYASDFGHKLMNPQWERTYASDFGHKLMNPQWERTYASDFGHKLMNPQWERTYASDFGHKLMNP",
    "LKHGFDSAYTREWQPLKHGFDSAYTREWQPLKHGFDSAYTREWQPLKHGFDSAYTREWQP"
);
const SECRETORY_SP_20: &str = "MYRMQLLSCIALSLALVTNS";

fn build_deep_polymorphic_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n{centroid_acc} {centroid_seq}\n");
    let alts = b"DEKRNQSTAVIL";
    for row in 1..=14usize {
        let mut s = centroid_seq.as_bytes().to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if !protected_cols0.contains(&col) && (col + row) % 3 == 0 {
                let idx = (col + row * 5) % alts.len();
                *slot = if alts[idx] == *slot {
                    alts[(idx + 1) % alts.len()]
                } else {
                    alts[idx]
                };
            }
        }
        let _ = writeln!(
            sto,
            "{fam_id}_HOM_{row:02} {}",
            String::from_utf8(s).expect("ascii")
        );
    }
    sto.push_str("//\n");
    sto
}

fn parse_mutation_token_1based(tok: &str) -> Option<(u8, u16, u8)> {
    let bytes = tok.trim().as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    Some((
        bytes[0],
        tok.trim()[1..bytes.len() - 1].parse().ok()?,
        bytes[bytes.len() - 1],
    ))
}

fn assert_translated_rescue_surface_and_variants(
    ch: &ChainViabilityDto,
    expressed_str: &str,
    prefix: &str,
    cargo_offset0: u16,
) {
    let expressed = expressed_str.as_bytes();
    let surf = ch.surface_audit.as_ref().expect("GFP 3D surface audit");
    assert!(!surf.exposed_free_cysteines.is_empty());
    for cys in &surf.exposed_free_cysteines {
        let p = cys.residue_1based.get();
        assert!(p > cargo_offset0 && expressed[usize::from(p - 1)] == b'C');
    }
    if let Some(rescue) = ch.construct_rescue.as_ref() {
        for m in &rescue.pross_rescue_mutations {
            let p = m.position_1based.get();
            assert!(
                p > cargo_offset0
                    && expressed[usize::from(p - 1)] == u8::try_from(m.wt_aa).expect("ascii")
            );
        }
        for patch in &rescue.serp_patches {
            assert!(patch.span.start_1based() > cargo_offset0);
            for tok in &patch.suggested_substitutions {
                let (wt, p, _) = parse_mutation_token_1based(tok).expect("mut token");
                assert!(p > cargo_offset0 && expressed[usize::from(p - 1)] == wt);
            }
        }
    }
    for var in &ch.recommended_variants {
        if matches!(
            var.variant_id.as_str(),
            "cys_scrubbed" | "pross_conservative" | "serp_crystallography"
        ) {
            let var_seq = var.sequence.as_deref().expect("variant sequence");
            assert_eq!(var_seq.len(), expressed_str.len());
            assert_eq!(
                &var_seq.as_bytes()[..prefix.len()],
                prefix.as_bytes(),
                "tag untouched in {}",
                var.variant_id
            );
            for m in &var.mutations_applied {
                let p = m.expressed_pos.get();
                assert!(p > cargo_offset0);
                assert_eq!(expressed[usize::from(p - 1)], m.wt.to_ascii_upper());
                assert_eq!(
                    var_seq.as_bytes()[usize::from(p - 1)],
                    m.alt.to_ascii_upper()
                );
            }
        }
    }
}

#[test]
fn wave2a_his6_mbp_tev_gfp_bifurcates_without_pdom_and_translates_all_coords() {
    let gfp_wt = mutate_ascii(
        CANONICAL_EGFP,
        &[
            (119, b'N'),
            (120, b'L'),
            (121, b'T'),
            (140, b'K'),
            (141, b'E'),
            (142, b'E'),
            (143, b'K'),
            (144, b'E'),
        ],
    );
    let gfp_query = mutate_ascii(&gfp_wt, &[(29, b'W')]);
    let mbp_plasmid = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG{UNIPARC_DEMETHYLASE_TAIL}");
    let mbp_plasmid_2 = mutate_ascii(&mbp_plasmid, &[(40, b'V'), (80, b'I')]);
    let gfp_len_u16 = u16::try_from(gfp_wt.len()).expect("len");
    let (_, mut p3d_gfp) =
        build_wave6_p3d_vault_chain("P42212", &gfp_wt, 1..=gfp_wt.len(), (0, gfp_len_u16));
    p3d_gfp.source = StructureSource::WwPdb;

    let svc = TestVaultBuilder::new()
        .cluster_with_members(
            "UPI0023674191_MBP_Plasmid",
            &[
                ("UPI0023674191", &mbp_plasmid),
                ("UPI0023674192", &mbp_plasmid_2),
            ],
        )
        .stockholm(build_deep_polymorphic_stockholm_cluster(
            "GFP_Family",
            "P42212",
            &gfp_wt,
            &[29],
        ))
        .p3d_chain(p3d_gfp)
        .build();

    let prefix = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG");
    let expressed_str = format!("{prefix}{gfp_query}");
    let cargo_offset0 = u16::try_from(prefix.len()).expect("offset");
    let mut query = ConstructAuditQuery::new(&expressed_str);
    query.include_rescue = true;
    let report = svc.audit_construct(&query).expect("audit His6-MBP-TEV-GFP");
    let ch = &report.chains[0];

    assert_eq!(ch.seq_len, expressed_str.len());
    assert!(
        ch.cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        ch.cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term MBP")
    );
    assert_eq!(ch.cp().n_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert!(ch.cp().expressed_mw_da > 65_000.0 && ch.cp().mature_mw_da < 30_000.0);
    assert_eq!(
        (ch.matched_accession.as_deref(), ch.family_name.as_deref()),
        (Some("P42212"), Some("GFP_Family"))
    );
    assert!(ch.construct_fitness.is_none());

    let expected_viol_pos = cargo_offset0 + 30;
    assert!(
        ch.violations
            .iter()
            .any(|v| v.query_pos_1based.map(ConstructPos1::get) == Some(expected_viol_pos))
    );
    let wt_aa_30 = gfp_wt.as_bytes()[29] as char;
    assert!(ch.template_mutations.iter().any(|m| {
        m.pos_1based.get() == expected_viol_pos
            && m.hgvs_short == format!("{wt_aa_30}{expected_viol_pos}W")
    }));
    assert_translated_rescue_surface_and_variants(ch, &expressed_str, &prefix, cargo_offset0);
    // Item 22: putative_nglyc_positions is omitted under cytosolic intent.
    assert!(ch.putative_nglyc_positions.is_empty());
}

#[test]
fn wave2a_his6_sumo_ulp1_and_c_term_target_tev_mbp_bifurcate_cleanly() {
    let t4l_query = mutate_ascii(CANONICAL_T4L, &[(25, b'W')]);
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("MBP_Trap", "MBP_TRAP_01", CANONICAL_MBP)
        .stockholm(build_deep_polymorphic_stockholm_cluster(
            "T4L_Family",
            "P00720",
            CANONICAL_T4L,
            &[25],
        ))
        .build();

    // (a) N-terminal His6-SUMO-Ulp1-T4L
    let sumo_prefix = format!("MGSSHHHHHHSSG{CANONICAL_SUMO}");
    let sumo_offset0 = u16::try_from(sumo_prefix.len()).expect("offset");
    let sumo_rep = audit_fasta(&svc, &format!("{sumo_prefix}{t4l_query}"));
    let sumo_ch = &sumo_rep.chains[0];
    assert_eq!(sumo_ch.matched_accession.as_deref(), Some("P00720"));
    assert!(
        sumo_ch
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        sumo_ch
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term SUMO")
    );
    assert_eq!(
        sumo_ch.cp().n_protease_site.as_deref(),
        Some("Ulp1 (SUMO GG↓X)")
    );
    assert!(
        sumo_ch
            .violations
            .iter()
            .any(|v| v.query_pos_1based.map(ConstructPos1::get) == Some(sumo_offset0 + 26))
    );

    // (b) C-terminal Target-TEV-MBP (cargo_offset0 == 0)
    let cterm_expressed = format!("{t4l_query}GGGGSENLYFQG{CANONICAL_MBP}");
    let cterm_rep = audit_fasta(&svc, &cterm_expressed);
    let cterm_ch = &cterm_rep.chains[0];
    let cp = cterm_ch.cp();
    assert_eq!(cterm_ch.matched_accession.as_deref(), Some("P00720"));
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(cp.n_protease_site, None);
    assert_eq!(cp.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(
        cp.display_protease_sites().as_deref(),
        Some("C-term TEV (ENLYFQ↓X)")
    );
    let expected_c_cut = u16::try_from(t4l_query.len() + "GGGGSENLYFQ".len()).expect("cut");
    assert_eq!(
        cp.c_cleavage_pos.map(ConstructPos1::get),
        Some(expected_c_cut)
    );
    assert_eq!(
        cp.mature_span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, expected_c_cut))
    );
    assert_eq!(
        cp.target_core_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((
            1,
            u16::try_from(t4l_query.len() + "GGGGS".len()).expect("core")
        ))
    );
    assert!(cp.expressed_mw_da > 55_000.0 && cp.mature_mw_da < 25_000.0);
    let expected_buf = evaluate_isoelectric_buffer_audit(&parse_res(
        &cterm_expressed[..usize::from(expected_c_cut)],
    ));
    assert_eq!(
        (cp.mature_pi, cterm_ch.buf().active_pi),
        (expected_buf.active_pi, cp.mature_pi)
    );
    assert!(
        cterm_ch
            .violations
            .iter()
            .any(|v| v.query_pos_1based.map(ConstructPos1::get) == Some(26))
    );
}

#[test]
fn wave2a_non_fusion_controls_are_never_falsely_stripped() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("MBP_Native", "P0AEX9", CANONICAL_MBP)
        .single_seq_cluster("GFP_Native", "P42212", CANONICAL_EGFP)
        .single_seq_cluster("T4L_Native", "P00720", CANONICAL_T4L)
        .build();

    let mbp_rep = audit_fasta(&svc, CANONICAL_MBP);
    assert_eq!(
        mbp_rep.chains[0].matched_accession.as_deref(),
        Some("P0AEX9")
    );
    assert!(
        !mbp_rep.chains[0]
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string().contains("MBP"))
    );

    let unc_rep = audit_fasta(&svc, &format!("{CANONICAL_MBP}GGGGSGGGGS{CANONICAL_EGFP}"));
    assert!(
        !unc_rep.chains[0]
            .cp()
            .detected_tags
            .iter()
            .any(|t| t.display_string().contains("MBP"))
    );

    let gfp_rep = audit_fasta(
        &svc,
        &format!("{CANONICAL_EGFP}GGGGSENLYFQG{CANONICAL_T4L}"),
    );
    assert_eq!(
        gfp_rep.chains[0].matched_accession.as_deref(),
        Some("P42212")
    );
    assert!(!gfp_rep.chains[0].cp().has_any_protease_site());
}

#[test]
fn wave2a_exogenous_sp_guards_and_windowed_dms_expressed_frame_parity() {
    let sto = build_deep_polymorphic_stockholm_cluster("GFP_Cyto", "P42212", CANONICAL_EGFP, &[29])
        .replacen(
            "#=GF ID GFP_Cyto\n",
            "#=GF ID GFP_Cyto\n#=GS P42212 DE GFP [SUBCELL=cytoplasm]\n",
            1,
        );
    let svc = open_sto_vault(&sto);

    let sec_rep = audit_with_intent(
        &svc,
        &format!("MGSSHHHHHHSSGLVPRGS{SECRETORY_SP_20}{CANONICAL_MBP}GGGGSENLYFQG{CANONICAL_EGFP}"),
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        sec_rep.chains[0].has_signal_peptide
            && sec_rep.chains[0].signal_peptide_cleavage_pos.is_some()
    );
    assert_has_code(
        &sec_rep.all_diagnostics(),
        AuditIssueCode::MisorderedTagBeforeSignalPeptide,
        "his-sp-mbp-gfp",
    );

    let cyto_rep = audit_fasta(
        &svc,
        &format!("{SECRETORY_SP_20}{CANONICAL_MBP}GGGGSENLYFQG{CANONICAL_EGFP}"),
    );
    assert!(cyto_rep.chains[0].has_signal_peptide);
    let cyto_diags = cyto_rep.all_diagnostics();
    assert_has_code(
        &cyto_diags,
        AuditIssueCode::SignalPeptideInCytosolic,
        "sp-mbp-gfp",
    );

    let prefix = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG");
    let full_fusion = format!("{prefix}{CANONICAL_EGFP}");
    let offset0 = u16::try_from(prefix.len()).expect("offset");
    let mut dms_q = ConstructAuditQuery::new(&full_fusion);
    dms_q.dms_span = Some(cspan(offset0 + 10, offset0 + 25));
    let dms_rep = svc.audit_construct(&dms_q).expect("audit fusion with DMS");
    let dms = dms_rep.dms_window.as_ref().expect("expressed-frame DMS");
    assert!(dms.evaluated_single_mutants > 0);
    for m in &dms.top_single_mutants {
        let pos = m.construct_pos.expect("construct_pos").get();
        assert!(
            (offset0 + 10..=offset0 + 25).contains(&pos),
            "DMS pos {pos} out of expressed span"
        );
    }
}

#[test]
fn wave2a_short_cargo_c_term_fusions_recover_cleavage_from_n_cassette_collision() {
    let (cargo_40, cargo_35) = (&CANONICAL_T4L[..40], &CANONICAL_T4L[..35]);
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("MiniCargo", "MINI_01", cargo_40)
        .single_seq_cluster("MBP_Trap", "MBP_TRAP", CANONICAL_MBP)
        .build();

    // 1. Target(40)-TEV-MBP
    let rep1 = audit_fasta(&svc, &format!("{cargo_40}ENLYFQG{CANONICAL_MBP}"));
    let (ch1, cp1) = (&rep1.chains[0], rep1.chains[0].cp());
    assert_eq!(ch1.matched_accession.as_deref(), Some("MINI_01"));
    assert!(
        cp1.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(
        (cp1.cleavage_pos, cp1.c_cleavage_pos.map(ConstructPos1::get)),
        (None, Some(46))
    );
    assert_eq!(cp1.n_protease_site, None);
    assert_eq!(cp1.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(cp1.mature_span, Some(cspan(1, 46)));
    assert_eq!(cp1.target_core_span, Some(cspan(1, 40)));
    assert!(cp1.mature_mw_da < 10_000.0 && cp1.expressed_mw_da > 45_000.0);
    assert_eq!(ch1.buf().active_pi, cp1.mature_pi);

    // 2. His6(10)-Target(35)-TEV-MBP
    let rep2 = audit_fasta(&svc, &format!("MGSSHHHHHH{cargo_35}ENLYFQG{CANONICAL_MBP}"));
    let (ch2, cp2) = (&rep2.chains[0], rep2.chains[0].cp());
    assert!(
        cp2.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
    );
    assert!(
        cp2.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(
        (cp2.cleavage_pos, cp2.c_cleavage_pos.map(ConstructPos1::get)),
        (None, Some(51))
    );
    assert_eq!(cp2.n_protease_site, None);
    assert_eq!(cp2.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(cp2.mature_span, Some(cspan(1, 51)));
    assert!(cp2.mature_mw_da < 10_000.0 && (ch2.buf().active_pi - cp2.mature_pi).abs() < 1e-4);

    // 3. His6-3C-Target(35)-TEV-MBP (dual cleavage inside 64-aa window)
    let rep3 = audit_fasta(
        &svc,
        &format!("MGSSHHHHHHLEVLFQGP{cargo_35}ENLYFQG{CANONICAL_MBP}"),
    );
    let (ch3, cp3) = (&rep3.chains[0], rep3.chains[0].cp());
    assert_eq!(
        (
            cp3.cleavage_pos.map(ConstructPos1::get),
            cp3.c_cleavage_pos.map(ConstructPos1::get)
        ),
        (Some(16), Some(59))
    );
    assert_eq!(cp3.n_protease_site.as_deref(), Some("HRV-3C (LEVLFQ↓GP)"));
    assert_eq!(cp3.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(
        cp3.display_protease_sites().as_deref(),
        Some("HRV-3C (LEVLFQ↓GP) + C-term TEV (ENLYFQ↓X)")
    );
    assert!(
        cp3.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(cp3.mature_span, Some(cspan(17, 59)));
    assert!(cp3.mature_mw_da < 10_000.0 && (ch3.buf().active_pi - cp3.mature_pi).abs() < 1e-4);
}

// =============================================================================
// Wave3B Vault-Aware Retry Hints & DSSP Severed Fold
// =============================================================================

fn run_diag_input(
    chain: &ChainViabilityDto,
    vault_name: Option<&str>,
    clade_outcome: CladeEvalOutcome,
    pross_abstention: Option<ProssRescueAbstention>,
    include_rescue: bool,
) -> Vec<TestDiagnosticItem> {
    let (pross, serp) = if include_rescue {
        let p = pross_abstention.map_or_else(
            || {
                if chain.surface_audit.is_none() {
                    RescueTrackOutcome::Skipped(ProssRescueAbstention::NoLinked3d)
                } else {
                    RescueTrackOutcome::NoneNeeded
                }
            },
            RescueTrackOutcome::Skipped,
        );
        let s = if chain.surface_audit.is_none() {
            RescueTrackOutcome::Skipped(SerpRescueAbstention::NoLinked3d)
        } else {
            RescueTrackOutcome::NoneNeeded
        };
        (p, s)
    } else {
        (
            RescueTrackOutcome::NotRequested,
            RescueTrackOutcome::NotRequested,
        )
    };
    TestDiagFixtureSpec::new(chain)
        .vault_name(vault_name)
        .clade(clade_outcome)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .pross(pross)
        .serp(serp)
        .crop_decision(CropDecision::NotNeeded)
        .emit()
}

#[test]
fn wave3b_vault_aware_retry_hints_omit_uniref30_when_active_vault_is_uniref30() {
    let mut chain = make_minimal_chain_dto(&parse_res(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
    ));
    chain.surface_audit = Some(ChainSurfaceAuditDto::default());
    let shallow_status = CladeEvalOutcome::ShallowClade {
        cluster_homologs: 1,
        aligned_homologs: 1,
        neff: 1.0,
        aligned_pct_id: 95.0,
        reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
    };
    let shallow_pross = Some(ProssRescueAbstention::ShallowClade {
        clade_neff: 2.1,
        sampled_rows: 3,
    });

    for vault in [
        Some("uniref30_2601"),
        Some("UNIREF30_2601"),
        Some("/data/uniref30_2601.pvault"),
    ] {
        let d_shallow = run_diag_input(&chain, vault, shallow_status.clone(), shallow_pross, true);
        let clade_msg = &find_code(&d_shallow, AuditSkippedCode::CladeConservationSkipped)
            .expect("clade")
            .message;
        let pross_msg = &find_code(&d_shallow, AuditSkippedCode::ProssRescueSkipped)
            .expect("pross")
            .message;
        assert!(
            !clade_msg.contains("uniref30_2601"),
            "{vault:?}: {clade_msg}"
        );
        assert!(
            !pross_msg.contains("uniref30_2601"),
            "{vault:?}: {pross_msg}"
        );

        let d_orphan = run_diag_input(
            &chain,
            vault,
            CladeEvalOutcome::NoCluster,
            Some(ProssRescueAbstention::OrphanNoCluster),
            true,
        );
        let orphan_msg = &find_code(&d_orphan, AuditSkippedCode::ProssRescueSkipped)
            .expect("orphan")
            .message;
        assert!(
            !orphan_msg.contains("uniref30_2601"),
            "{vault:?}: {orphan_msg}"
        );
    }

    for vault in [Some("sprot2503"), None] {
        let diags = run_diag_input(&chain, vault, shallow_status.clone(), shallow_pross, true);
        assert!(
            find_code(&diags, AuditSkippedCode::CladeConservationSkipped)
                .is_some_and(|d| d.message.contains("uniref30_2601"))
        );
        assert!(
            find_code(&diags, AuditSkippedCode::ProssRescueSkipped)
                .is_some_and(|d| d.message.contains("uniref30_2601"))
        );
    }
}

#[test]
fn wave3b_dssp_severed_fold_emits_warning_with_outward_extension_remediation_and_no_crop_action() {
    let mut chain = make_minimal_chain_dto(&parse_res(
        "STDNKERQSTDNKERQSTDNKERQSTDNKERQSTDNKERQSTDNKERQ",
    ));
    chain
        .boundary_cap_audit
        .as_mut()
        .expect("cap")
        .apply_dssp_3d_terminal_cuts(DsspTerminalCutEvidence {
            n_cut: Some(DsspTerminusCut {
                element: SecondaryStructure::Sheet,
                construct_pos_1based: 1,
                inward_loop_snap_1based: None,
            }),
            c_cut: Some(DsspTerminusCut {
                element: SecondaryStructure::Sheet,
                construct_pos_1based: 48,
                inward_loop_snap_1based: None,
            }),
            eval_start_1based: 1,
            eval_end_1based: 48,
            full_seq_len: 48,
        });
    let diags = run_diag_input(
        &chain,
        Some("sprot2503"),
        CladeEvalOutcome::NoCluster,
        None,
        false,
    );
    let cap_diag =
        find_code(&diags, AuditIssueCode::TerminalBoundaryCap).expect("TERMINAL_BOUNDARY_CAP");
    assert_eq!(cap_diag.severity, ConstructDiagnosticSeverity::Warning);
    assert!(cap_diag.message.contains("β-strand") && cap_diag.action_kind.is_none());
    assert!(
        cap_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("Extend construct boundaries outward"))
    );
    assert_no_code(
        &diags,
        AuditPassCode::TerminalBoundaryCapPass,
        "severed fold",
    );

    let cropped_diags = TestDiagFixtureSpec::new(&chain)
        .vault_name(Some("sprot2503"))
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .slice_kind(SliceKind::CroppedCore {
            crop_span: cspan(1, u16::try_from(chain.seq_len.max(1)).expect("u16")),
            raw_has_native_leading_sp: false,
        })
        .emit();
    assert_no_code(
        &cropped_diags,
        AuditPassCode::TerminalBoundaryCapPass,
        "CroppedCore severed",
    );
}

// =============================================================================
// Wetlab Canaries
// =============================================================================

const LYSOZYME_SP: &str = "MRSLLILVLCFLPLAALG";
const MATURE_LYSOZYME: &str = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL";

fn egfp_core() -> &'static str {
    &CANONICAL_EGFP[2..]
}

fn builtin_mbp_prefix() -> String {
    format!("M{}GGGGSENLYFQG", &CANONICAL_MBP[..CANONICAL_MBP.len() - 4])
}

fn make_canary_p3d_chain(
    acc: &str,
    seq: &str,
    res_a: f32,
    offset: [f32; 3],
    cofactors: Vec<CofactorCode>,
    pocket_idx: Vec<u16>,
) -> P3dChainInput {
    let atoms = shift_atoms(
        &synthesize_compact_globular_backbone(&parse_res(seq)),
        offset,
    );
    let mut ch = TestP3dChainSpec::new(acc, seq)
        .description(acc)
        .tax_id(562)
        .resolution(res_a)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms))
        .build();
    ch.bound_cofactors = cofactors;
    ch.cofactor_contact_positions = pocket_idx;
    ch
}

#[test]
fn canary_p0_5_misordered_tags_and_fusions_before_signal_peptide_vs_valid_sp_before_tag() {
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("LYSC_Fam", "LYSC", MATURE_LYSOZYME)
        .build();
    let mbp_pre = builtin_mbp_prefix();

    for (label, prefix) in [
        ("MHHHHHH-SP", format!("MHHHHHH{LYSOZYME_SP}")),
        ("MGSSHHHHHHSSG-SP", format!("MGSSHHHHHHSSG{LYSOZYME_SP}")),
        ("MBP-TEV-SP", format!("{mbp_pre}{LYSOZYME_SP}")),
    ] {
        let rep = audit_with_intent(
            &svc,
            &format!(">{label}\n{prefix}{MATURE_LYSOZYME}\n"),
            ConstructCompartmentIntent::Secreted,
        );
        let diags = rep.all_diagnostics();
        assert_has_code_sev(
            &diags,
            AuditIssueCode::MisorderedTagBeforeSignalPeptide,
            ConstructDiagnosticSeverity::Warning,
            label,
        );
        assert_no_code(&diags, AuditPassCode::CleavableTagDetected, label);
        let tags = &rep.chains[0].cp().detected_tags;
        assert!(
            tags.iter()
                .any(|t| t.kind == TerminalTagKind::SignalPeptide),
            "{label} SP tag"
        );
        for i in 0..tags.len() {
            for j in (i + 1)..tags.len() {
                let (a, b) = (tags[i].span, tags[j].span);
                assert!(
                    a.end_1based() < b.start_1based() || b.end_1based() < a.start_1based(),
                    "{label} overlap"
                );
            }
        }
    }

    let rep_valid = audit_with_intent(
        &svc,
        &format!(">SP_HIS6_LYSC\n{LYSOZYME_SP}HHHHHH{MATURE_LYSOZYME}\n"),
        ConstructCompartmentIntent::Secreted,
    );
    let valid_diags = rep_valid.all_diagnostics();
    assert_has_code_sev(
        &valid_diags,
        AuditPassCode::SignalPeptideDetected,
        ConstructDiagnosticSeverity::Pass,
        "valid sp-tag",
    );
    assert_no_code(
        &valid_diags,
        AuditIssueCode::MisorderedTagBeforeSignalPeptide,
        "valid sp-tag",
    );
}

#[test]
fn canary_p1_4_blocked_protease_cleavage_site_p1_prime_pro_and_negative_controls() {
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();

    let rep_blocked = audit_fasta(
        &svc,
        &format!(">HIS_TEV_PRO_GFP\nMGSSHHHHHHSSGENLYFQP{gfp}\n"),
    );
    let cp = rep_blocked.chains[0].cp();
    assert!(!cp.has_any_protease_site());
    assert_eq!(cp.blocked_protease_sites.len(), 1);
    assert_eq!(
        (
            cp.blocked_protease_sites[0].p1_prime,
            cp.blocked_protease_sites[0].motif_span
        ),
        (Residue::P, cspan(14, 19))
    );
    let blocked_diags = rep_blocked.all_diagnostics();
    let diag =
        find_code(&blocked_diags, AuditIssueCode::BlockedProteaseCleavageSite).expect("blocked");
    assert_eq!(
        (diag.severity, diag.span),
        (ConstructDiagnosticSeverity::Warning, Some(cspan(14, 19)))
    );
    assert!(diag.message.contains("position 20"), "{}", diag.message);
    assert!(
        diag.remediation.as_deref().is_some_and(
            |r| r.contains("position 20") && (r.contains("P1'") || r.contains("spacer"))
        )
    );
    assert_no_code(
        &blocked_diags,
        AuditPassCode::RetainedAffinityTagDetected,
        "blocked",
    );

    let rep_clear = audit_fasta(
        &svc,
        &format!(">HIS_TEV_SER_GFP\nMGSSHHHHHHSSGENLYFQ{gfp}\n"),
    );
    assert!(
        rep_clear.chains[0].cp().has_any_protease_site()
            && rep_clear.chains[0].cp().blocked_protease_sites.is_empty()
    );
    assert_no_code(
        &rep_clear.all_diagnostics(),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "clear",
    );

    let internal_seq = format!("{}IEGRP{}ENLYFQP{}", &gfp[..80], &gfp[80..150], &gfp[150..]);
    let rep_internal = audit_fasta(&svc, &format!(">INTERNAL_CTRL\n{internal_seq}\n"));
    assert!(
        rep_internal.chains[0]
            .cp()
            .blocked_protease_sites
            .is_empty()
    );
    assert_no_code(
        &rep_internal.all_diagnostics(),
        AuditIssueCode::BlockedProteaseCleavageSite,
        "internal",
    );
}

#[test]
fn canary_p2_8_flag_tag_atomic_span_excludes_enterokinase_and_preserves_target_nterm_s() {
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();

    let rep = audit_fasta(&svc, &format!(">FLAG_GFP\nMDYKDDDDK{gfp}\n"));
    let cp = rep.chains[0].cp();
    assert!(cp.detected_tags.iter().any(|t| {
        t.kind == TerminalTagKind::Flag && t.terminus == TagTerminus::NTerm && t.span == cspan(2, 9)
    }));
    assert!(!cp.has_any_protease_site() && cp.blocked_protease_sites.is_empty());
    assert_eq!(
        cp.target_core_span
            .expect("target_core_span")
            .start_1based(),
        10
    );

    let rep_ek = audit_fasta(&svc, &format!(">EK_PRO_GFP\nMDDDDKP{gfp}\n"));
    assert_eq!(rep_ek.chains[0].cp().blocked_protease_sites.len(), 1);
    assert_eq!(
        rep_ek.chains[0].cp().blocked_protease_sites[0].motif_span,
        cspan(2, 6)
    );
    let ek_diags = rep_ek.all_diagnostics();
    let ek_diag =
        find_code(&ek_diags, AuditIssueCode::BlockedProteaseCleavageSite).expect("EK blocked");
    assert!(
        ek_diag.message.contains("position 7"),
        "{}",
        ek_diag.message
    );
}

#[test]
fn canary_p1_5_missing_signal_peptide_in_secreted_info_and_cropped_sp_suppression() {
    let scfv = format!("M{TRASTUZUMAB_VH}GGGGSGGGGSGGGGS{TRASTUZUMAB_VL}");
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("SCFV_Fam", "SCFV", &scfv)
        .build();
    let fasta = format!(">TRASTUZUMAB_SCFV\n{scfv}\n");

    let rep_sec = audit_with_intent(&svc, &fasta, ConstructCompartmentIntent::Secreted);
    let sec_diags = rep_sec.all_diagnostics();
    let missing_sp =
        find_code(&sec_diags, AuditIssueCode::MissingSignalPeptideInSecreted).expect("missing SP");
    assert_eq!(
        (missing_sp.severity, missing_sp.action_kind),
        (ConstructDiagnosticSeverity::Info, None)
    );
    assert_no_code(
        &audit_fasta(&svc, &fasta).all_diagnostics(),
        AuditIssueCode::MissingSignalPeptideInSecreted,
        "cyto",
    );

    let mut ecto = make_minimal_chain_dto(&parse_res(MATURE_LYSOZYME));
    ecto.has_signal_peptide = false;
    ecto.signal_peptide_cleavage_pos = None;
    let crop_span = ecto
        .soluble_core_crop
        .as_ref()
        .and_then(|c| c.recommended_span)
        .unwrap_or_else(|| cspan(1, u16::try_from(ecto.seq_len.max(1)).expect("u16")));
    let post_diags = TestDiagFixtureSpec::new(&ecto)
        .intent(ConstructCompartmentIntent::Secreted)
        .raw_membrane_topo(MembraneNTermTopology::LumenalOrPeriplasmicOutside)
        .clade(CladeEvalOutcome::NoCluster)
        .fitness(FitnessEvalOutcome::NotApplicable)
        .surface_cys(SurfaceCysEval::Skipped)
        .linker(LinkerEvalOutcome::Unannotated)
        .crop_decision(CropDecision::NotNeeded)
        .slice_kind(SliceKind::CroppedCore {
            crop_span,
            raw_has_native_leading_sp: true,
        })
        .emit();
    assert_no_code(
        &post_diags,
        AuditIssueCode::MissingSignalPeptideInSecreted,
        "cropped native SP",
    );
}

fn make_homomer_symmetry_fixture() -> (TestVaultHandle, &'static str, String) {
    let seq_a = concat!(
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLCEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWE"
    );
    let seq_b = String::from_utf8(
        seq_a
            .bytes()
            .enumerate()
            .map(|(i, b)| {
                if i % 3 == 0 {
                    if b == b'A' { b'E' } else { b'A' }
                } else {
                    b
                }
            })
            .collect(),
    )
    .expect("utf8");
    let (zn, amp) = (
        CofactorCode::from_ascii_const(b"ZN"),
        CofactorCode::from_ascii_const(b"AMP"),
    );
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("HomA", "HOMA_1", seq_a)
        .single_seq_cluster("HomB", "HOMB_1", &seq_b)
        .p3d_chains(vec![
            make_canary_p3d_chain(
                "11AS_A",
                seq_a,
                2.0,
                [0.0, 0.0, 0.0],
                vec![zn],
                vec![10, 12],
            ),
            make_canary_p3d_chain(
                "12AS_A",
                seq_a,
                1.5,
                [0.0, 5.2, 0.0],
                vec![zn, amp],
                vec![10, 12, 20],
            ),
            make_canary_p3d_chain("22BB_A", &seq_b, 1.8, [12.0, 0.0, 0.0], vec![zn], vec![15]),
        ])
        .build();
    (svc, seq_a, seq_b)
}

#[test]
fn canary_p0_6_homomer_symmetry_and_a2b2_hetero_fusion_separation() {
    let (svc, seq_a, seq_b) = make_homomer_symmetry_fixture();
    let audit_rescue = |fasta: &str| {
        let mut q = ConstructAuditQuery::new(fasta);
        q.include_rescue = true;
        svc.audit_construct(&q).expect("audit")
    };
    let rep_ab = audit_rescue(&format!(">11AS_A\n{seq_a}\n>12AS_A\n{seq_a}\n"));
    let rep_ba = audit_rescue(&format!(">12AS_A\n{seq_a}\n>11AS_A\n{seq_a}\n"));
    assert_eq!(
        (
            rep_ab.chains[0].identical_to_chain_id,
            rep_ab.chains[1].identical_to_chain_id
        ),
        (None, Some(1))
    );
    assert!(
        rep_ab.chains[1].surface_audit.is_none()
            && rep_ab.chains[1].recommended_variants.is_empty()
    );
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ab.resolve_chain(2).expect("#2").surface_audit
    );
    assert_eq!(
        rep_ab.chains[0].cofactors,
        rep_ab.resolve_chain(2).expect("#2").cofactors
    );
    assert_eq!(
        rep_ab.chains[0].surface_audit,
        rep_ba.chains[0].surface_audit
    );
    assert_eq!(rep_ab.chains[0].cofactors, rep_ba.chains[0].cofactors);
    assert_eq!(
        rep_ab.chains[0].recommended_variants.len(),
        rep_ba.chains[0].recommended_variants.len()
    );

    let rep_a2b2 = audit_fasta(
        &svc,
        &format!(">A1\n{seq_a}\n>B1\n{seq_b}\n>A2\n{seq_a}\n>B2\n{seq_b}\n"),
    );
    assert_eq!(
        (
            rep_a2b2.chains[2].identical_to_chain_id,
            rep_a2b2.chains[3].identical_to_chain_id
        ),
        (Some(1), Some(2))
    );
    assert_eq!(
        rep_a2b2.chains[0].surface_audit,
        rep_a2b2.resolve_chain(3).expect("#3").surface_audit
    );
    assert_eq!(
        rep_a2b2.chains[1].surface_audit,
        rep_a2b2.resolve_chain(4).expect("#4").surface_audit
    );

    let rep_hf = audit_fasta(
        &svc,
        &format!(
            ">MBP_A\n{}{seq_a}\n>BARE_A\n{seq_a}\n",
            builtin_mbp_prefix()
        ),
    );
    assert_eq!(
        (
            rep_hf.chains[0].identical_to_chain_id,
            rep_hf.chains[1].identical_to_chain_id
        ),
        (None, None)
    );
    assert_ne!(rep_hf.chains[0].seq_len, rep_hf.chains[1].seq_len);
}

#[test]
fn canary_p2_4_cropped_variant_mutations_strictly_full_expressed_1based() {
    let raw = parse_res(concat!(
        "MGSQEPGSQEPGSQEPGSQEPGSQE",
        "AKCDEFGHIDLMNPQESTVWYADCDEFGHIDLMNPQESTVWYEEKKDDGGSSVKLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGED"
    ));
    assert_eq!(raw.len(), 115);
    let mut crop =
        pvault_core::biophysics::compute_soluble_core_crop(PolypeptideSlice::full_length(&raw));
    crop.crop_applied = true;
    crop.recommended_span = Some(cspan(26, 115));
    crop.trimmed_n_term_residues = 25;
    crop.trimmed_c_term_residues = 0;

    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![pvault_3d::ExposedFreeCysDto {
            residue_1based: cpos(28),
            hse_up: 2,
            coord_8a: 2,
        }],
        exposed_free_cysteines_total_count: 1,
        ..ChainSurfaceAuditDto::default()
    };
    let rescue = pvault_query::service::ConstructRescueReportDto {
        pross_rescue_mutations: vec![pvault_3d::ProssRescueMutationDto {
            position_1based: cpos(31),
            wt_aa: 'F',
            target_aa: 'Y',
            wt_sap_8a: 1.4,
            predicted_delta_sap_8a: -0.6,
            pssm_log2_odds: Some(1.5),
            homolog_freq_pct: Some(55),
            shannon_entropy_bits: Some(1.5),
            mpnn_ddg_log_odds: None,
        }],
        serp_patches: vec![pvault_3d::SerpPatchDto {
            span: cspan(68, 71),
            motif: "EEKK".to_owned(),
            suggested_substitutions: vec!["E68A".to_owned(), "K70A".to_owned()],
            mean_hse_up: 2.0,
            mean_sap_8a: 0.2,
            mean_shannon_entropy_bits: 1.8,
            trevino_solubility_guarded: false,
        }],
        pross_rescue_source: None,
        rescue_note: None,
    };
    let (clade, aligned_cols) = make_unconserved_cys_clade(&raw);
    let crop_decision = crate::crop_3d::resolve_intent_crop_decision(
        &crop,
        ConstructCompartmentIntent::Cytosolic,
        None,
        None,
    );
    let panel =
        crate::variants::synthesize_variant_panel(&crate::variants::VariantSynthesisContext {
            raw_residues: &raw,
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
            protected_cys: crate::variants::VariantProtectedCys::NONE,
        });

    for vid in ["cys_scrubbed", "pross_conservative", "serp_crystallography"] {
        let var = panel
            .iter()
            .find(|v| v.variant_id == vid)
            .unwrap_or_else(|| panic!("missing {vid}"));
        assert_eq!(var.crop_span, cspan(26, 115));
        assert!(!var.mutations_applied.is_empty());
        let var_bytes = var.sequence.as_deref().expect("var seq").as_bytes();
        for m in &var.mutations_applied {
            let p = usize::from(m.expressed_pos.get());
            assert!((26..=115).contains(&p), "{vid}: {m}");
            assert_eq!(raw[p - 1], m.wt);
            assert_eq!(var_bytes[p - 26], m.alt.to_ascii_upper());
        }
    }
}

#[test]
fn canary_wire_adt_types_and_complex_chain_ids() {
    let diag = TestDiagnosticItem {
        severity: ConstructDiagnosticSeverity::Warning,
        category: ConstructDiagnosticCategory::BufferAndIsoelectric,
        chain_id: None,
        chain_ids: vec![1, 3],
        chain_header: None,
        span: Some(cspan(1, 50)),
        code: TestDiagCode::Issue(AuditIssueCode::ComplexBufferPhConflict),
        message: "Buffer conflict".to_owned(),
        remediation: Some("Use pH 8.5".to_owned()),
        action_kind: Some(DiagnosticActionKind::CropCore),
        action_payload: Some("1:50".to_owned()),
        posterior_probability: None,
        evidence_terms: Vec::new(),
    };
    assert_eq!(diag.code.as_str(), "COMPLEX_BUFFER_PH_CONFLICT");
    assert_eq!(
        diag.action_kind.map(DiagnosticActionKind::as_str),
        Some("crop_core")
    );
    assert_eq!(diag.chain_ids, vec![1, 3]);

    let mut_dto = VariantMutationDto {
        expressed_pos: cpos(42),
        wt: Residue::C,
        alt: Residue::S,
    };
    assert_eq!(
        (mut_dto.to_string(), mut_dto.to_hgvs_short()),
        ("C42S".to_owned(), "C42S".to_owned())
    );
}

fn make_test_template_hit(
    acc: &str,
    cov_q: u8,
    pct_id: u8,
    aln_len: u32,
    bit_score: f32,
    tm: f32,
    span_len: u16,
) -> pvault_storage::p3d::P3dStructuralSearchHitDto {
    let end_u16 = u16::try_from(aln_len.max(1)).expect("aln_len");
    pvault_storage::p3d::P3dStructuralSearchHitDto {
        secondary_accession: None,
        description: String::new(),
        tax_id: Some(9606),
        mean_b_factor: Some(20.0),
        license: "CC0-1.0".to_owned(),
        alignment_score: 50,
        bit_score,
        e_value: 1e-3,
        pct_id_1d: pct_id,
        pct_id_3di: 20,
        cov_query: cov_q,
        cov_target: 10,
        query_span: cspan(1, end_u16),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, end_u16)
            .expect("tspan"),
        aln_len,
        matches_1d: 10,
        mismatches_1d: 10,
        cigar: String::new(),
        tm_score: tm,
        superposed_rmsd_angstroms: Some(3.5),
        lddt: Some(0.5),
        fold_similarity_class: "homologous".to_owned(),
        ..make_pdb_hit(1, acc, span_len)
    }
}

#[test]
fn canary_p0_1_template_bit_score_floor_and_no_spurious_multimer_cocomplex() {
    use pvault_query::service::colabfold::{min_template_hit_bit_score, passes_template_hit_gate};

    let spurious_6xre = make_test_template_hit("6XRE_A", 25, 18, 35, 18.0, 0.22, 1467);
    assert!(
        min_template_hit_bit_score(&spurious_6xre) >= 30.0
            && !passes_template_hit_gate(&spurious_6xre)
    );
    assert!(passes_template_hit_gate(&make_test_template_hit(
        "1N8Z_A", 45, 22, 90, 52.0, 0.62, 214
    )));
    assert!(passes_template_hit_gate(&make_test_template_hit(
        "1INS_A", 90, 85, 18, 34.0, 0.70, 21
    )));

    let p53_like = concat!(
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP",
        "DEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAK"
    );
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();
    let mono_rep = audit_fasta(&svc, &format!(">P53\n{p53_like}\n"));
    let multi_rep = audit_fasta(
        &svc,
        &format!(">P53\n{p53_like}\n>GFP\n{gfp}\n>SYUA\n{SYUA_HUMAN_WT}\n"),
    );
    assert!(multi_rep.shared_pdb_assemblies.is_empty());

    let p53_warn_err =
        |rep: &ConstructAuditReportDto| -> std::collections::BTreeSet<AuditIssueCode> {
            rep.issues
                .iter()
                .filter(|i| {
                    (i.chain_id == Some(1) || i.chain_ids.as_slice() == [1])
                        && matches!(
                            i.severity,
                            AuditIssueSeverity::Warning | AuditIssueSeverity::Error
                        )
                })
                .map(|i| i.code)
                .collect()
        };
    let multi_codes = p53_warn_err(&multi_rep);
    for code in p53_warn_err(&mono_rep) {
        assert!(
            multi_codes.contains(&code),
            "unrelated chains suppressed P53 warning {code:?}"
        );
    }
}

#[test]
fn canary_p0_2_and_p1_2_fitness_lockstep_and_wt_conservative_demotion() {
    let wt_base = "MKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ";
    assert_eq!(
        (wt_base.as_bytes()[9], wt_base.as_bytes()[10]),
        (b'H', b'V')
    );
    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID Cah2Fam\n#=GF AC PF99018.1\nCAH2_00 {wt_base}\n");
    let alts = *b"AEKDSTQNRG";
    for i in 1..60 {
        let mut seq = wt_base.as_bytes().to_vec();
        for k in 0..18 {
            let pos = 18 + ((i * 11 + k * 5 + (i / 3) * 3) % (wt_base.len() - 18));
            seq[pos] = alts[(i * 3 + k * 7) % alts.len()];
        }
        let _ = writeln!(sto, "CAH2_{i:02} {}", String::from_utf8(seq).expect("utf8"));
    }
    sto.push_str("//\n");
    let svc = open_sto_vault(&sto);

    // 1. P0-2: Active-site knockout H10A with pinned cluster_id stays Destabilizing + "Parent-anchored"
    let h10a_fasta = format!(">CAH2_H10A\n{}\n", mutate_ascii(wt_base, &[(9, b'A')]));
    let mut q_anchored = ConstructAuditQuery::new(&h10a_fasta);
    q_anchored.cluster_selector = Some(ClusterSelector::ById(ClusterId::ZERO));
    let rep_anchored = svc.audit_construct(&q_anchored).expect("anchored H10A");
    assert_eq!(
        rep_anchored.chains[0]
            .construct_fitness
            .as_ref()
            .and_then(|f| f.effect_class),
        Some(MutationalEffectClass::EvolutionarilyIntolerant)
    );
    let anch_diags = rep_anchored.all_diagnostics();
    let fit_diag = find_code(
        &anch_diags,
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
    )
    .expect("fitness destab");
    assert!(
        fit_diag.message.contains("Parent-anchored"),
        "{}",
        fit_diag.message
    );

    // 2. P1-2: Unanchored conservative WT substitution V11M -> Info ConservedCladeDivergenceInfo
    let rep_cons = audit_fasta(
        &svc,
        &format!(">WT_V11M\n{}\n", mutate_ascii(wt_base, &[(10, b'M')])),
    );
    let cons_diags = rep_cons.all_diagnostics();
    assert_no_code(
        &cons_diags,
        AuditIssueCode::ConservedColumnViolation,
        "V11M",
    );
    assert_has_code_sev(
        &cons_diags,
        AuditIssueCode::ConservedCladeDivergenceInfo,
        ConstructDiagnosticSeverity::Info,
        "V11M",
    );
}

fn make_test_ultra_violation(
    pos1: u16,
    conserved: &str,
    actual: &str,
    h: f32,
    in_cofactor: bool,
) -> ConstructColumnViolationDto {
    ConstructColumnViolationDto {
        centroid_col_1based: pvault_core::types::CentroidCol1::new(pos1).expect("col1"),
        conserved_residue: Residue::from_ascii(conserved.as_bytes()[0]).expect("conserved"),
        shannon_entropy_bits: h,
        clade_occupancy: 0.98,
        in_cofactor_contact: in_cofactor,
        defect_kind: ConstructDefectKind::Substituted,
        query_pos_1based: Some(cpos(pos1)),
        actual_residue: Some(Residue::from_ascii(actual.as_bytes()[0]).expect("actual")),
        severity_tier: pvault_query::reader::ViolationSeverityTier::UltraconservedError,
        domain_attribution: None,
    }
}

#[test]
fn canary_p0_2_and_p2_1_entropy_sort_and_reference_anchor_prose() {
    use pvault_core::epistasis::ConstructFitnessSummary;

    let chain = make_minimal_chain_dto(&parse_res(
        "MKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ",
    ));
    let emit_clade = |clade: CladeEvalOutcome, fitness: FitnessEvalOutcome| {
        TestDiagFixtureSpec::new(&chain)
            .clade(clade)
            .fitness(fitness)
            .surface_cys(SurfaceCysEval::Skipped)
            .linker(LinkerEvalOutcome::Unannotated)
            .crop_decision(CropDecision::NotNeeded)
            .emit()
    };

    let clade = CladeEvalOutcome::Audited {
        violations: vec![
            make_test_ultra_violation(5, "V", "I", 0.81, false),
            make_test_ultra_violation(10, "H", "A", 0.0, true),
        ],
        cluster_homologs: 20,
        aligned_homologs: 20,
        neff: 12.0,
        aligned_pct_id: 95.0,
        aligned_cols: 60,
        aligned_span: None,
        unaudited_segments: Vec::new(),
    };
    let clade_fitness = FitnessEvalOutcome::AbstainedLowCoverage {
        aligned_cov_pct: 60.8,
        reference: crate::chain_eval::ReferenceAnchor::MatchedClusterMember {
            member_acc: Some("UniRef100_P04637".to_owned()),
            centroid_acc: Some("UniRef100_Q99999".to_owned()),
            explicit_cluster: false,
        },
    };
    let diags = emit_clade(clade, clade_fitness);
    let ultra = find_code(&diags, AuditIssueCode::UltraconservedViolation).expect("ultra");
    assert_eq!(ultra.span, Some(cspan(10, 10)));
    assert!(
        ultra.message.contains("A10 != consensus 'H'")
            && ultra.message.contains("H = 0.00 bits")
            && ultra.message.contains("(+1 more)"),
        "{}",
        ultra.message
    );
    let cov_diag = find_code(&diags, AuditSkippedCode::EpistasisFitnessSkipped).expect("low cov");
    assert!(
        cov_diag
            .message
            .contains("cluster centroid 'UniRef100_Q99999' (matched member 'UniRef100_P04637')")
            && !cov_diag
                .message
                .contains("cluster centroid 'UniRef100_P04637'"),
        "{}",
        cov_diag.message
    );

    let unanchored_clade = CladeEvalOutcome::Audited {
        violations: Vec::new(),
        cluster_homologs: 20,
        aligned_homologs: 20,
        neff: 12.0,
        aligned_pct_id: 98.0,
        aligned_cols: 60,
        aligned_span: None,
        unaudited_segments: Vec::new(),
    };
    let unanchored_fitness = FitnessEvalOutcome::scored_from_summary_with_anchor(
        ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_indep: -4.2,
            delta_e_total: -4.2,
            effect_class: Some(MutationalEffectClass::EvolutionarilyIntolerant),
            reference_accession: Some("CAH2_00".to_owned()),
            reference_pct_id: 98.0,
            ..ConstructFitnessSummary::default()
        },
        crate::chain_eval::ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: Some("CAH2_00".to_owned()),
        },
    );
    let unanchored_diags = emit_clade(unanchored_clade, unanchored_fitness);
    let unanch_fit = find_code(
        &unanchored_diags,
        AuditIssueCode::EvolutionaryFitnessDestabilizing,
    )
    .expect("unanch");
    assert!(
        !unanch_fit.message.contains("Parent-anchored"),
        "{}",
        unanch_fit.message
    );
}

fn build_chimeric_p3d_canary_service(
    dir: &std::path::Path,
    query_60: &str,
) -> VaultService<LocalMmapStorage> {
    use pvault_core::types::{REF_SEG_FLAG_PRIMARY_ACC, RawRefSeqSegment};

    let chimeric_100 = format!("{query_60}AEAAAKAEAAAKAEAAAKAEAAAKAEAAAKAEAAAKAEAA");
    let mut raw_chain = TestP3dChainSpec::new("6HUT_A", &chimeric_100)
        .secondary("P42212")
        .description("Chimeric GFP-cytochrome fusion")
        .tax_id(6100)
        .resolution(1.8)
        .geometry(TestBackboneGeometry::IdealHelix)
        .build();
    raw_chain.bound_cofactors = vec![CofactorCode::from_ascii_const(b"HEM")];
    raw_chain.cofactor_contact_positions = vec![72, 73, 74, 75, 76, 77];
    let mk_seg = |acc: &str, s: u16, e: u16, re: u16, flags: u8| RawRefSeqSegment {
        ref_accession: RawRefSeqSegment::encode_ref_accession(acc).expect(acc),
        chain_atom_start: s,
        chain_atom_end: e,
        ref_start_1based: 1,
        ref_end_1based: re,
        flags,
        reserved: [0; 7],
    };
    let prepared = StructureVaultWriter::prepare_chain_input(raw_chain)
        .expect("prepare chimeric")
        .with_ref_segments(vec![
            mk_seg("P42212", 0, 60, 60, REF_SEG_FLAG_PRIMARY_ACC),
            mk_seg("P99999", 60, 100, 40, 0),
        ]);
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GfpChim\nP42212 {query_60}\n//\n");
    let vr = open_custom_vault(
        &dir.join("chim.pvault"),
        VaultWriter::new(TopologyMode::Monolithic),
        &sto,
        |_| {},
    );
    let p3d_path = dir.join("chim.p3d");
    let mut pw = StructureVaultWriter::new();
    pw.add_prepared_chain(prepared).expect("add prepared");
    pw.finish(&p3d_path).expect("finish p3d");
    let pr = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(vr).with_structure_vault(pr)
}

#[test]
fn canary_p1_1_and_p1_3_chimeric_pv3dref1_cofactor_and_terminus_cap_isolation() {
    let query_60 = "MDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTGGEDGS";
    assert_eq!(query_60.len(), 60);
    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_chimeric_p3d_canary_service(tmp.path(), query_60);

    let rep_full = audit_fasta(&svc, &format!(">WT_GFP60\n{query_60}\n"));
    assert!(
        !rep_full.chains[0]
            .cofactors
            .iter()
            .any(|c| c.label.contains("HEM") || c.label.to_ascii_lowercase().contains("heme"))
    );
    assert_no_code(
        &rep_full.all_diagnostics(),
        AuditIssueCode::TerminalBoundaryCap,
        "chimeric full",
    );

    let rep_trunc = audit_fasta(&svc, &format!(">TRUNC_GFP45\n{}\n", &query_60[..45]));
    assert_has_code(
        &rep_trunc.all_diagnostics(),
        AuditIssueCode::TerminalBoundaryCap,
        "intra-domain trunc",
    );
}

#[test]
fn canary_p1_1_gtp_requires_pocket_localized_gtpase_motif_not_spcas9_like_pocket() {
    let gtp = CofactorCode::from_ascii_const(b"GTP");
    let non_gtpase = "MDKKYSIGLDIGTNSVGWAVITDEYKVPSKKFKVLGNTDRHSIKKNLIGALLFDSGETAEATRLKRTARRRYTRRKNRICYLQEIFSNEM";
    let gtpase = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSF";

    for (label, id, p3d_acc, seq, res_a, pocket, expect_gtp) in [
        (
            "SPCAS9_LIKE",
            "CAS9",
            "4OO8_A",
            non_gtpase,
            2.0,
            vec![15, 16, 17, 18, 19, 20],
            false,
        ),
        (
            "HRAS_WT",
            "HRAS",
            "5P21_A",
            gtpase,
            1.5,
            vec![10, 11, 12, 13, 14, 15, 16],
            true,
        ),
    ] {
        let svc = TestVaultBuilder::new()
            .single_seq_cluster(&format!("{id}_Fam"), id, seq)
            .p3d_chain(make_canary_p3d_chain(
                p3d_acc,
                seq,
                res_a,
                [0.0, 0.0, 0.0],
                vec![gtp],
                pocket,
            ))
            .build();
        let rep = audit_fasta(&svc, &format!(">{label}\n{seq}\n"));
        assert_eq!(
            rep.chains[0]
                .cofactors
                .iter()
                .any(|c| c.label.contains("GTP")),
            expect_gtp,
            "{label}"
        );
    }
}

// =============================================================================
// Terminal Architecture & Tag Cassette Outcome
// =============================================================================

fn term_arch_stub_chain(seq_len: usize) -> ChainViabilityDto {
    let mut ch = default_stub_chain("HIS_LYSC", seq_len);
    ch.has_signal_peptide = true;
    ch.signal_peptide_cleavage_pos = Some(cpos(25));
    ch
}

#[test]
fn misordered_sp_clamps_unclamped_topology_span_to_cleavage_pos() {
    fn build_arch(
        ch: &ChainViabilityDto,
        secreted: AuditPolicyContext,
        resolved_sp: ResolvedSignalPeptide,
    ) -> TerminalArchitecture<'_> {
        TerminalArchitecture::from_chain(
            ch,
            secreted,
            ChainTopologyClass::Globular,
            resolved_sp,
            SliceKind::FullConstruct,
        )
    }
    let mut chain = term_arch_stub_chain(154);
    chain.soluble_core_crop = Some(SolubleCoreCropDto {
        recommended_span: Some(cspan(26, 154)),
        crop_applied: true,
        trimmed_n_term_residues: 25,
        signal_peptide_cleavage_pos: Some(cpos(25)),
        topology_spans: vec![topo_span(TopologySpanKind::SignalPeptide, 8, 29, 2.1)],
        ..empty_crop_dto()
    });
    chain.cleavage_profile = Some(CleavageMatureProfileDto {
        detected_tags: vec![DetectedTerminalTagDto {
            kind: TerminalTagKind::SignalPeptide,
            terminus: TagTerminus::NTerm,
            span: cspan(8, 25),
        }],
        ..CleavageMatureProfileDto::default()
    });
    let resolved_sp = ResolvedSignalPeptide::Active {
        cleavage_pos: cpos(25),
    };
    let secreted = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted);
    let expected_misordered = SignalPeptideOrderStatus::MisorderedBehindTag {
        leading_tag_span: cspan(1, 7),
        sp_span: cspan(8, 25),
    };

    let arch = build_arch(&chain, secreted, resolved_sp);
    assert_eq!(arch.signal_peptide, expected_misordered);
    let mut diags = DiagnosticSink::new();
    crate::diagnostics::append_signal_peptide_diagnostics(
        &chain,
        &arch,
        &CropDecision::NotNeeded,
        EvaluatedHostCompatibility::default(),
        None,
        &mut diags,
    );
    let flat_diags = flatten_check_emissions(&diags.into_emissions(), std::slice::from_ref(&chain));
    let diag = find_code(
        &flat_diags,
        AuditIssueCode::MisorderedTagBeforeSignalPeptide,
    )
    .expect("misordered");
    assert_eq!(
        (diag.action_kind, diag.action_payload.as_deref()),
        (Some(DiagnosticActionKind::StripSignal), Some("26:154"))
    );

    chain.cleavage_profile = None;
    assert_eq!(
        build_arch(&chain, secreted, resolved_sp).signal_peptide,
        expected_misordered
    );

    chain
        .soluble_core_crop
        .as_mut()
        .expect("crop")
        .topology_spans[0]
        .span = cspan(28, 35);
    assert_eq!(
        build_arch(&chain, secreted, resolved_sp).signal_peptide,
        SignalPeptideOrderStatus::NativeLeading { span: cspan(1, 25) }
    );
}

#[test]
fn tag_cassette_outcome_filters_signal_peptides_and_classifies_all_states() {
    let mk_tag = |kind, terminus, s, e| DetectedTerminalTagDto {
        kind,
        terminus,
        span: cspan(s, e),
    };
    let sp_tag = mk_tag(TerminalTagKind::SignalPeptide, TagTerminus::NTerm, 1, 20);
    let his_n = mk_tag(TerminalTagKind::HisTag, TagTerminus::NTerm, 1, 8);
    let his_c = mk_tag(TerminalTagKind::HisTag, TagTerminus::CTerm, 120, 125);
    let mk_cp = |tags: Vec<DetectedTerminalTagDto>,
                 n_site: Option<&str>,
                 c_site: Option<&str>,
                 blocked: Vec<BlockedProteaseSiteDto>| {
        CleavageMatureProfileDto {
            detected_tags: tags,
            n_protease_site: n_site.map(str::to_owned),
            c_protease_site: c_site.map(str::to_owned),
            blocked_protease_sites: blocked,
            ..CleavageMatureProfileDto::default()
        }
    };

    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![sp_tag],
            Some("Signal peptidase I"),
            None,
            vec![]
        )),
        TagCassetteOutcome::NoSyntheticTags
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(vec![sp_tag], None, None, vec![])),
        TagCassetteOutcome::NoSyntheticTags
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![sp_tag, his_c],
            Some("Signal peptidase I"),
            None,
            vec![]
        )),
        TagCassetteOutcome::RetainedSyntheticTag {
            synthetic_tags: vec![his_c]
        }
    );
    // SP on N-term + synthetic protease on C-term must classify as CleavableSyntheticTag
    // (filtering "Signal peptidase I" strictly on n_protease_site, INV-AUDIT-PROTEASE-TERM-SPLIT-3).
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![sp_tag, his_c],
            Some("Signal peptidase I"),
            Some("TEV (ENLYFQ↓X)"),
            vec![]
        )),
        TagCassetteOutcome::CleavableSyntheticTag {
            synthetic_tags: vec![his_c],
            protease_site: "C-term TEV (ENLYFQ↓X)".to_owned()
        }
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(vec![his_n], None, None, vec![])),
        TagCassetteOutcome::RetainedSyntheticTag {
            synthetic_tags: vec![his_n]
        }
    );
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![his_n],
            Some("TEV (ENLYFQ↓X)"),
            None,
            vec![]
        )),
        TagCassetteOutcome::CleavableSyntheticTag {
            synthetic_tags: vec![his_n],
            protease_site: "TEV (ENLYFQ↓X)".to_owned()
        }
    );
    let blocked_site = BlockedProteaseSiteDto {
        label: "TEV (ENLYFQ↓X)".to_owned(),
        terminus: TagTerminus::NTerm,
        motif_span: cspan(9, 14),
        p1_prime: Residue::P,
    };
    assert_eq!(
        TagCassetteOutcome::from_cleavage_profile(&mk_cp(
            vec![his_n, sp_tag],
            None,
            Some("HRV-3C (LEVLFQ↓GP)"),
            vec![blocked_site.clone()]
        )),
        TagCassetteOutcome::BlockedCleavageTag {
            synthetic_tags: vec![his_n],
            blocked_sites: vec![blocked_site]
        }
    );
}

#[test]
fn factor_xa_p1_prime_arg_and_pro_block_cleanly_and_disambiguate_from_hrv3c_rp() {
    let gfp = egfp_core();
    let svc = TestVaultBuilder::new()
        .single_seq_cluster("GFP_Fam", "GFP", gfp)
        .build();

    // N-term IEGR|P, IDGR|P, IEGR|R, IDGR|R must all block (not cleave) with accurate prose
    for (tag, motif, p1, expected_substr) in [
        (
            "FXA_IEGR_P",
            "IEGR",
            Residue::P,
            "sterically blocked by 'P'",
        ),
        (
            "FXA_IDGR_P",
            "IDGR",
            Residue::P,
            "sterically blocked by 'P'",
        ),
        ("FXA_IEGR_R", "IEGR", Residue::R, "MEROPS S01.216"),
        ("FXA_IDGR_R", "IDGR", Residue::R, "MEROPS S01.216"),
    ] {
        let p1_ch = p1.to_char();
        let rep = audit_fasta(&svc, &format!(">{tag}\nMHHHHHHGGS{motif}{p1_ch}{gfp}\n"));
        let cp = rep.chains[0].cp();
        assert!(!cp.has_any_protease_site(), "{tag} must not cleave");
        assert_eq!(cp.blocked_protease_sites.len(), 1, "{tag} blocked site");
        assert_eq!(cp.blocked_protease_sites[0].p1_prime, p1, "{tag} p1'");
        assert_eq!(
            cp.blocked_protease_sites[0].label, "Factor Xa (IEGR↓X)",
            "{tag} label"
        );
        let diags = rep.all_diagnostics();
        let diag = find_code(&diags, AuditIssueCode::BlockedProteaseCleavageSite)
            .unwrap_or_else(|| panic!("{tag} must emit BLOCKED_PROTEASE_CLEAVAGE_SITE"));
        assert_eq!(diag.severity, ConstructDiagnosticSeverity::Warning);
        assert!(
            diag.message.contains(expected_substr),
            "{tag}: unexpected message '{}'",
            diag.message
        );
        assert!(
            !diag.message.contains("Cordingley"),
            "{tag}: must not emit HRV-3C prose: '{}'",
            diag.message
        );
    }

    // Factor Xa with non-blocking P1' (IEGR|A and IDGR|G) cleaves cleanly
    for (tag, motif, p1_ch) in [("FXA_IEGR_A", "IEGR", 'A'), ("FXA_IDGR_G", "IDGR", 'G')] {
        let rep = audit_fasta(&svc, &format!(">{tag}\nMHHHHHHGGS{motif}{p1_ch}{gfp}\n"));
        let cp = rep.chains[0].cp();
        assert_eq!(
            cp.n_protease_site.as_deref(),
            Some("Factor Xa (IEGR↓X)"),
            "{tag} must cleave"
        );
        assert!(cp.blocked_protease_sites.is_empty(), "{tag} not blocked");
    }

    // C-term IEGR|R followed by His6 also blocks
    let rep_c = audit_fasta(&svc, &format!(">C_FXA_R\n{gfp}GGSIEGRRHHHHHH\n"));
    let cp_c = rep_c.chains[0].cp();
    assert!(!cp_c.has_any_protease_site());
    assert_eq!(cp_c.blocked_protease_sites.len(), 1);
    assert_eq!(cp_c.blocked_protease_sites[0].p1_prime, Residue::R);
    assert_eq!(cp_c.blocked_protease_sites[0].terminus, TagTerminus::CTerm);

    // HRV-3C LEVLFQ|RP (p1_prime == R, p2_prime == P) must still emit Cordingley HRV-3C prose
    let rep_hrv_rp = audit_fasta(&svc, &format!(">HRV_RP\nMHHHHHHGGSLEVLFQRP{gfp}\n"));
    let hrv_diags = rep_hrv_rp.all_diagnostics();
    let hrv_diag = find_code(&hrv_diags, AuditIssueCode::BlockedProteaseCleavageSite)
        .expect("HRV-3C LEVLFQ|RP must block");
    assert!(
        hrv_diag.message.contains("Cordingley") && hrv_diag.message.contains("'RP'"),
        "unexpected HRV-3C RP message: {}",
        hrv_diag.message
    );
}

const CANONICAL_LEADER_MATRIX_CARGO: &str = concat!(
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "AEVKLKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAF"
);

const CANONICAL_LEADER_MATRIX: [(
    &str,
    &str,
    pvault_core::biophysics::ExpressionLeaderKind,
    u16,
); 7] = [
    (
        "pelB",
        "MKYLLPTAAAGLLLLAAQPAMA",
        pvault_core::biophysics::ExpressionLeaderKind::PelB,
        22,
    ),
    (
        "OmpA",
        "MKKTAIAIAVALAGFATVAQA",
        pvault_core::biophysics::ExpressionLeaderKind::OmpA,
        21,
    ),
    (
        "IgK",
        "METDTLLLWVLLLWVPGSTG",
        pvault_core::biophysics::ExpressionLeaderKind::IgK,
        20,
    ),
    (
        "gp67",
        "MLLVNQSHQGFNKEHTSKMVSAIVLYVLLAAAAHSAFA",
        pvault_core::biophysics::ExpressionLeaderKind::Gp67,
        38,
    ),
    (
        "melittin",
        "MKFLVNVALVFMVVYISYIYA",
        pvault_core::biophysics::ExpressionLeaderKind::HoneybeeMelittin,
        21,
    ),
    (
        "MFa_Kex2_85",
        "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKR",
        pvault_core::biophysics::ExpressionLeaderKind::YeastMfAlphaPrepro,
        85,
    ),
    (
        "MFa_Kex2_Ste13_89",
        "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA",
        pvault_core::biophysics::ExpressionLeaderKind::YeastMfAlphaPrepro,
        89,
    ),
];

#[test]
fn exhaustive_6_canonical_leaders_by_5_hosts_by_3_intents_matrix() {
    const HOSTS: [ExpressionHost; 5] = [
        ExpressionHost::Auto,
        ExpressionHost::EColi,
        ExpressionHost::Mammalian,
        ExpressionHost::Insect,
        ExpressionHost::Yeast,
    ];
    const INTENTS: [ConstructCompartmentIntent; 3] = [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ];

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("Clean_Fam", "CLN", CANONICAL_LEADER_MATRIX_CARGO)
        .build();

    for (name, leader_seq, expected_kind, expected_end) in CANONICAL_LEADER_MATRIX {
        let fasta = format!(">{name}_cargo\n{leader_seq}{CANONICAL_LEADER_MATRIX_CARGO}\n");
        for host in HOSTS {
            for intent in INTENTS {
                let mut q = ConstructAuditQuery::new(&fasta);
                q.intent = intent;
                q.host = host;
                let rep = svc
                    .audit_construct(&q)
                    .expect("audit leader x host x intent");
                let cp = rep.chains[0].cp();
                assert_eq!(
                    cp.canonical_leader,
                    Some(expected_kind),
                    "{name} ({host:?}, {intent:?}) canonical_leader"
                );
                let diags = rep.all_diagnostics();
                let expect_host_warn = intent != ConstructCompartmentIntent::Cytosolic
                    && host != ExpressionHost::Auto
                    && host != expected_kind.expected_host();

                if expect_host_warn {
                    let diag = find_code(&diags, AuditIssueCode::HostExpressionIncompatibility)
                        .unwrap_or_else(|| {
                            panic!(
                                "{name} under ({host:?}, {intent:?}) must emit HOST_EXPRESSION_INCOMPATIBILITY"
                            )
                        });
                    assert_eq!(diag.severity, ConstructDiagnosticSeverity::Warning);
                    assert_eq!(
                        diag.category,
                        ConstructDiagnosticCategory::TopologyAndIntent
                    );
                    assert_eq!(diag.span, Some(cspan(1, expected_end)));
                    assert_no_code(
                        &diags,
                        AuditPassCode::SignalPeptideDetected,
                        &format!("{name}/{host:?}/{intent:?}"),
                    );
                } else {
                    assert_no_code(
                        &diags,
                        AuditIssueCode::HostExpressionIncompatibility,
                        &format!("{name}/{host:?}/{intent:?}"),
                    );
                    if intent == ConstructCompartmentIntent::Cytosolic {
                        assert_has_code(
                            &diags,
                            AuditIssueCode::SignalPeptideInCytosolic,
                            &format!("{name}/{host:?}/cytosolic"),
                        );
                    } else {
                        assert_has_code(
                            &diags,
                            AuditPassCode::SignalPeptideDetected,
                            &format!("{name}/{host:?}/{intent:?}"),
                        );
                    }
                }

                // Yeast MFα prepro must report Kex2/Ste13 (never Signal peptidase I) and
                // must never falsely emit CleavableTagDetected on a tagless construct (INV-3)
                if intent != ConstructCompartmentIntent::Cytosolic {
                    assert_eq!(
                        cp.n_protease_site.as_deref(),
                        Some(expected_kind.cleavage_mechanism_label()),
                        "{name} ({host:?}, {intent:?}) cleavage mechanism label"
                    );
                    assert_no_code(
                        &diags,
                        AuditPassCode::CleavableTagDetected,
                        &format!("{name}/{host:?}/{intent:?} tagless"),
                    );
                }
            }
        }
    }
}

#[test]
fn misordered_and_native_mf_alpha_host_compatibility_and_kex2_label() {
    const CLEAN_CARGO: &str = concat!(
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        "AEVKLKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAF"
    );
    const MFA: &str =
        "MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYSDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLEKREAEA";

    let svc = TestVaultBuilder::new()
        .single_seq_cluster("Clean_Fam", "CLN", CLEAN_CARGO)
        .build();

    // Misordered His6-MFα under e_coli + Secreted emits BOTH misordered SP and host incompatibility
    let misordered_fasta = format!(">HIS6_MFA\nMGSSHHHHHHSSG{MFA}{CLEAN_CARGO}\n");
    let mut q_mis = ConstructAuditQuery::new(&misordered_fasta);
    q_mis.intent = ConstructCompartmentIntent::Secreted;
    q_mis.host = ExpressionHost::EColi;
    let rep_mis = svc.audit_construct(&q_mis).expect("misordered MFα");
    let mis_diags = rep_mis.all_diagnostics();
    assert_has_code(
        &mis_diags,
        AuditIssueCode::MisorderedTagBeforeSignalPeptide,
        "misordered_mfa",
    );
    assert_has_code(
        &mis_diags,
        AuditIssueCode::HostExpressionIncompatibility,
        "misordered_mfa_host",
    );

    // Native S. cerevisiae MFα1 (WHWLQLKPGQPMY): Compatible in Yeast/Auto, incompatible in EColi
    let native_mfa1 = format!("{MFA}WHWLQLKPGQPMYKR{CLEAN_CARGO}");
    for (host, expect_warn) in [
        (ExpressionHost::Yeast, false),
        (ExpressionHost::Auto, false),
        (ExpressionHost::EColi, true),
    ] {
        let fasta = format!(">NATIVE_MFA1\n{native_mfa1}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.intent = ConstructCompartmentIntent::Secreted;
        q.host = host;
        let rep = svc.audit_construct(&q).expect("native MFα1");
        assert_eq!(
            rep.chains[0].cp().n_protease_site.as_deref(),
            Some("Kex2 / Ste13 (trans-Golgi)")
        );
        assert_eq!(
            find_code(
                &rep.all_diagnostics(),
                AuditIssueCode::HostExpressionIncompatibility
            )
            .is_some(),
            expect_warn,
            "native MFα1 under {host:?}"
        );
    }
}

fn build_ki02_test_pvtax(dir: &std::path::Path) -> Arc<pvault_storage::taxonomy::TaxPvtaxView> {
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
    use std::fmt::Write as _;

    const NODES: &[(u32, u32, &str, &str)] = &[
        (1, 1, "no rank", "root"),
        (131_567, 1, "no rank", "cellular organisms"),
        (2, 131_567, "superkingdom", "Bacteria"),
        (562, 2, "species", "Escherichia coli"),
        (2157, 131_567, "superkingdom", "Archaea"),
        (2190, 2157, "species", "Methanocaldococcus jannaschii"),
        (2759, 131_567, "superkingdom", "Eukaryota"),
        (33208, 2759, "kingdom", "Metazoa"),
        (9606, 33208, "species", "Homo sapiens"),
        (4751, 2759, "kingdom", "Fungi"),
        (4932, 4751, "species", "Saccharomyces cerevisiae"),
        (10239, 1, "superkingdom", "Viruses"),
        (2_697_049, 10239, "species", "SARS-CoV-2"),
        (28384, 1, "no rank", "other sequences"),
        (32630, 28384, "species", "synthetic construct"),
    ];
    let (mut nodes, mut names) = (String::new(), String::new());
    for &(tid, parent, rank, name) in NODES {
        let _ = writeln!(nodes, "{tid}\t|\t{parent}\t|\t{rank}\t|");
        let _ = writeln!(names, "{tid}\t|\t{name}\t|\t\t|\tscientific name\t|");
    }
    let taxdump = dir.join("ki02_taxdump");
    std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes.dmp");
    std::fs::write(taxdump.join("names.dmp"), names).expect("names.dmp");
    let tax_path = dir.join("tax.pvtax");
    TaxPvtaxBuilder::build_to_file(
        &TaxonomyInputSource::detect(&taxdump).expect("detect"),
        &tax_path,
        "2026_12",
    )
    .expect("build pvtax");
    Arc::new(
        TaxPvtaxView::open(
            &tax_path,
            pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("open pvtax"),
    )
}

fn build_ki02_vault_service(
    dir: &std::path::Path,
    name: &str,
    sto: &str,
    pvtax: Option<Arc<pvault_storage::taxonomy::TaxPvtaxView>>,
) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join(format!("{name}.pvault"));
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(pvault_core::types::VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        writer.add_cluster(c)
    })
    .expect("parse ki02 sto");
    writer.finish(&vault_path).expect("finish ki02 vault");
    let mut reader =
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open reader");
    if let Some(tax) = pvtax {
        reader.set_taxonomy(tax);
    } else {
        reader = reader.without_taxonomy();
    }
    VaultService::new(Arc::new(reader))
}

fn count_host_incompat_issues(rep: &ConstructAuditReportDto) -> usize {
    rep.issues
        .iter()
        .filter(|d| {
            d.code == AuditIssueCode::HostExpressionIncompatibility
                && d.severity == AuditIssueSeverity::Warning
        })
        .count()
}

const KI02_BASE_CARGO: &str = concat!(
    "APPRLICDSRVLERYLLEAKEAEDVTTGCAAEHCSLDENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQA",
    "LLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGE"
);
const KI02_ZERO_SEQ_CARGO: &str = concat!(
    "APPRLICDSRVLERYLLEAKEAEDVTTGCAAEHCSLDEQITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQA",
    "LLVQSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGE"
);
const KI02_ONE_SEQ_CARGO: &str = concat!(
    "APPRLICDSRVLERYLLEAKEAEDVTTGCAAEHCSLDENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQA",
    "LLVQSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGE"
);
const KI02_NATIVE_EUK_SP: &str = "MALWMRLLPLLALLALWGPDPAAA";
const KI02_PELB_LEADER: &str = "MKYLLPTAAAGLLLLAAQPAMA";
const KI02_OMPA_LEADER: &str = "MKKTAIAIAVALAGFATVAQA";
const KI02_IGK_LEADER: &str = "METDTLLLWVLLLWVPGSTG";

fn ki02_euk_sto() -> String {
    format!(
        "# STOCKHOLM 1.0\n#=GF ID EUK_GLY\n#=GS EUK_1 DE Glycoprotein TaxID=9606\nEUK_1 {KI02_NATIVE_EUK_SP}{KI02_BASE_CARGO}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID EUK_SP0\n#=GS EUK_2 DE Secreted hormone TaxID=9606\nEUK_2 {KI02_NATIVE_EUK_SP}{KI02_ZERO_SEQ_CARGO}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID EUK_ONE\n#=GS EUK_3 DE Mature domain TaxID=9606\nEUK_3 M{KI02_ONE_SEQ_CARGO}\n//\n"
    )
}

#[test]
fn audit_ki02_cross_kingdom_positives_and_precedence() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_ki02_test_pvtax(tmp.path());
    let svc_euk =
        build_ki02_vault_service(tmp.path(), "ki02_euk_pos", &ki02_euk_sto(), Some(pvtax));

    let pos_cases: [(&str, String, bool, &str); 5] = [
        (
            "native_sp_and_2seq",
            format!(">q\n{KI02_NATIVE_EUK_SP}{KI02_BASE_CARGO}\n"),
            false,
            "CHO/HEK293",
        ),
        (
            "mature_only_2seq",
            format!(">q\nM{KI02_BASE_CARGO}\n"),
            false,
            "pelB/OmpA",
        ),
        (
            "pelb_plus_2seq",
            format!(">q\n{KI02_PELB_LEADER}{KI02_BASE_CARGO}\n"),
            true,
            "pelB/OmpA",
        ),
        (
            "igk_plus_2seq_precedence",
            format!(">q\n{KI02_IGK_LEADER}{KI02_BASE_CARGO}\n"),
            false,
            "mammalian",
        ),
        (
            "native_sp_only_0seq",
            format!(">q\n{KI02_NATIVE_EUK_SP}{KI02_ZERO_SEQ_CARGO}\n"),
            false,
            "pelB or OmpA",
        ),
    ];
    for (label, fasta, expect_sp_pass, rem_token) in &pos_cases {
        let rep = audit_with_host(
            &svc_euk,
            fasta,
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
            AuditDetailLevel::Full,
        );
        assert_coherent(&rep, label);
        assert_eq!(
            count_host_incompat_issues(&rep),
            1,
            "{label}: expected exactly 1 HOST_EXPRESSION_INCOMPATIBILITY, got {:?}",
            rep.issues
        );
        let issue = rep
            .issues
            .iter()
            .find(|d| d.code == AuditIssueCode::HostExpressionIncompatibility)
            .expect("host incompatibility issue");
        assert_eq!(
            issue.category,
            ConstructDiagnosticCategory::TopologyAndIntent
        );
        assert!(
            issue
                .remediation
                .as_deref()
                .is_some_and(|r| r.contains(rem_token)),
            "{label}: expected remediation containing {rem_token:?}, got {:?}",
            issue.remediation
        );
        let diags = rep.all_diagnostics();
        assert_eq!(
            has_code(&diags, AuditPassCode::SignalPeptideDetected),
            *expect_sp_pass,
            "{label}: SignalPeptideDetected pass mismatch"
        );
    }
}

#[test]
fn audit_ki02_cross_kingdom_exemptions_and_pvtax_abstention() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_ki02_test_pvtax(tmp.path());
    let sto_euk = ki02_euk_sto();
    let svc_euk = build_ki02_vault_service(
        tmp.path(),
        "ki02_euk_ex",
        &sto_euk,
        Some(Arc::clone(&pvtax)),
    );
    let no_tax_dir = tmp.path().join("no_pvtax");
    std::fs::create_dir_all(&no_tax_dir).expect("mkdir no_pvtax");
    let svc_no_pvtax = build_ki02_vault_service(&no_tax_dir, "ki02_euk_notax", &sto_euk, None);
    assert!(svc_no_pvtax.reader().metadata().taxonomy().is_none());

    let euk_full = format!("{KI02_NATIVE_EUK_SP}{KI02_BASE_CARGO}");
    for (host, intent) in [
        (ExpressionHost::Auto, ConstructCompartmentIntent::Secreted),
        (
            ExpressionHost::Mammalian,
            ConstructCompartmentIntent::Secreted,
        ),
        (ExpressionHost::Yeast, ConstructCompartmentIntent::Secreted),
        (ExpressionHost::Insect, ConstructCompartmentIntent::Secreted),
        (ExpressionHost::EColi, ConstructCompartmentIntent::Cytosolic),
        (ExpressionHost::EColi, ConstructCompartmentIntent::Membrane),
    ] {
        let rep = audit_with_host(
            &svc_euk,
            &format!(">q\n{euk_full}\n"),
            intent,
            host,
            AuditDetailLevel::Full,
        );
        assert_coherent(&rep, &format!("{host:?}/{intent:?}"));
        assert_eq!(count_host_incompat_issues(&rep), 0);
    }

    for (label, seq) in [
        (
            "pelb_1seq",
            format!("{KI02_PELB_LEADER}{KI02_ONE_SEQ_CARGO}"),
        ),
        (
            "ompa_0seq",
            format!("{KI02_OMPA_LEADER}{KI02_ZERO_SEQ_CARGO}"),
        ),
        ("bare_mature_1seq", format!("M{KI02_ONE_SEQ_CARGO}")),
    ] {
        let rep = audit_with_host(
            &svc_euk,
            &format!(">q\n{seq}\n"),
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
            AuditDetailLevel::Full,
        );
        assert_coherent(&rep, label);
        assert_eq!(count_host_incompat_issues(&rep), 0, "{label} exempt");
    }

    for (label, sto_name, tid) in [
        ("bacteria", "bact", 562u32),
        ("archaea", "arch", 2190u32),
        ("virus", "vir", 2_697_049u32),
    ] {
        let single_sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID FAM_{label}\n#=GS SEQ_1 DE Non-euk TaxID={tid}\nSEQ_1 {euk_full}\n//\n"
        );
        let svc_ne =
            build_ki02_vault_service(tmp.path(), sto_name, &single_sto, Some(Arc::clone(&pvtax)));
        let rep = audit_with_host(
            &svc_ne,
            &format!(">q\n{euk_full}\n"),
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
            AuditDetailLevel::Full,
        );
        assert_coherent(&rep, label);
        assert_eq!(count_host_incompat_issues(&rep), 0, "{label} exempt");
    }

    let rep_notax = audit_with_host(
        &svc_no_pvtax,
        &format!(">EPO_HUMAN\n{euk_full}\n"),
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::EColi,
        AuditDetailLevel::Full,
    );
    assert_coherent(&rep_notax, "no_pvtax_abstention");
    assert_eq!(
        count_host_incompat_issues(&rep_notax),
        0,
        "missing tax.pvtax MUST abstain (INV-SCI-EXTERNAL-ORACLE-1(c))"
    );
}

#[test]
fn audit_ki02_cluster_taxonomy_consensus_synthetic_centroid_vs_mixed_abstention() {
    const BASE_CARGO: &str = concat!(
        "APPRLICDSRVLERYLLEAKEAEDVTTGCAAEHCSLDENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQA",
        "LLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGE"
    );
    // Mutant query (2 substitutions so exact_member_anchor is None, anchoring to cluster centroid)
    let mut query_bytes = format!("M{BASE_CARGO}").into_bytes();
    query_bytes[10] = b'A';
    query_bytes[20] = b'A';
    let query_seq = String::from_utf8(query_bytes).expect("ascii");
    let centroid = format!("M{BASE_CARGO}");

    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_ki02_test_pvtax(tmp.path());

    // Consensus eukaryotic cluster: synthetic centroid (32630) + 4 human (9606) members => 100% Eukaryota
    let sto_euk_cons = format!(
        "# STOCKHOLM 1.0\n#=GF ID SYN_EUK\n\
         #=GS C0 DE Synthetic Fc TaxID=32630\n\
         #=GS M1 DE Human1 TaxID=9606\n\
         #=GS M2 DE Human2 TaxID=9606\n\
         #=GS M3 DE Human3 TaxID=9606\n\
         #=GS M4 DE Human4 TaxID=9606\n\
         C0 {centroid}\nM1 {centroid}\nM2 {centroid}\nM3 {centroid}\nM4 {centroid}\n//\n"
    );
    let svc_euk_cons = build_ki02_vault_service(
        tmp.path(),
        "syn_euk_cons",
        &sto_euk_cons,
        Some(Arc::clone(&pvtax)),
    );
    let rep_euk = audit_with_host(
        &svc_euk_cons,
        &format!(">q\n{query_seq}\n"),
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::EColi,
        AuditDetailLevel::Full,
    );
    assert_coherent(&rep_euk, "synthetic_centroid_euk_consensus");
    assert_eq!(
        count_host_incompat_issues(&rep_euk),
        1,
        "synthetic centroid with 100% eukaryotic cluster consensus must fire HOST_EXPRESSION_INCOMPATIBILITY"
    );

    // Mixed 50/50 cluster: synthetic centroid (32630) + 2 human (9606) + 2 E. coli (562) => Unknown (abstain)
    let sto_mixed = format!(
        "# STOCKHOLM 1.0\n#=GF ID SYN_MIX\n\
         #=GS C0 DE Synthetic TaxID=32630\n\
         #=GS M1 DE Human1 TaxID=9606\n\
         #=GS M2 DE Human2 TaxID=9606\n\
         #=GS M3 DE Ecoli1 TaxID=562\n\
         #=GS M4 DE Ecoli2 TaxID=562\n\
         C0 {centroid}\nM1 {centroid}\nM2 {centroid}\nM3 {centroid}\nM4 {centroid}\n//\n"
    );
    let svc_mixed = build_ki02_vault_service(tmp.path(), "syn_mixed", &sto_mixed, Some(pvtax));
    let rep_mix = audit_with_host(
        &svc_mixed,
        &format!(">q\n{query_seq}\n"),
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::EColi,
        AuditDetailLevel::Full,
    );
    assert_coherent(&rep_mix, "synthetic_centroid_mixed_abstention");
    assert_eq!(
        count_host_incompat_issues(&rep_mix),
        0,
        "50/50 mixed cluster consensus must abstain cleanly"
    );
}

#[test]
fn audit_ki02_post_crop_preserves_retained_leading_sp_host_incompatibility() {
    // Type-I single-pass C-terminal TM helix + basic cytosolic tail triggering a Secreted-intent
    // pre-TM1 ectodomain crop that physically retains the leading SP (`preserve_native_sp_in_variant = true`).
    const C_TERM_TM_TAIL: &str = "GGGGIIIILLLLVVVVLLLLIIIILLRRRRKKKKEEEEQQQQDDDDSSSS";

    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_ki02_test_pvtax(tmp.path());
    let sto_euk = ki02_euk_sto();
    let svc_euk = build_ki02_vault_service(tmp.path(), "ki02_post_crop", &sto_euk, Some(pvtax));

    let cases: [(&str, String); 3] = [
        (
            "native_sp_only_with_c_tm",
            format!(">q\n{KI02_NATIVE_EUK_SP}{KI02_ZERO_SEQ_CARGO}{C_TERM_TM_TAIL}\n"),
        ),
        (
            "native_sp_and_2seq_with_c_tm",
            format!(">q\n{KI02_NATIVE_EUK_SP}{KI02_BASE_CARGO}{C_TERM_TM_TAIL}\n"),
        ),
        (
            "igk_mismatch_with_c_tm",
            format!(">q\n{KI02_IGK_LEADER}{KI02_ZERO_SEQ_CARGO}{C_TERM_TM_TAIL}\n"),
        ),
    ];

    for (label, fasta) in &cases {
        let rep = audit_with_host(
            &svc_euk,
            fasta,
            ConstructCompartmentIntent::Secreted,
            ExpressionHost::EColi,
            AuditDetailLevel::Full,
        );
        assert_coherent(&rep, label);
        assert_eq!(
            count_host_incompat_issues(&rep),
            1,
            "{label}: raw slice must emit exactly 1 HOST_EXPRESSION_INCOMPATIBILITY"
        );
        assert!(
            rep.chains[0]
                .recommended_variants
                .iter()
                .any(|v| v.variant_id == "wt_cropped_core" && v.crop_span.start_1based() == 1),
            "{label}: wt_cropped_core must physically retain the leading SP starting at residue 1"
        );
        let pc = rep.post_crop.as_ref().unwrap_or_else(|| {
            panic!("{label}: C-terminal TM anchor must trigger post_crop delta")
        });
        let resolved_host_incompat = pc.resolved_codes.iter().any(|entry| {
            entry
                .codes
                .contains(&AuditIssueCode::HostExpressionIncompatibility)
        });
        assert!(
            !resolved_host_incompat,
            "{label}: C-tail crop retains leading SP and must NOT falsely resolve HOST_EXPRESSION_INCOMPATIBILITY: {:?}",
            pc.resolved_codes
        );
        let pc_host_issues: Vec<_> = pc
            .issues
            .iter()
            .filter(|d| d.code == AuditIssueCode::HostExpressionIncompatibility)
            .collect();
        assert!(
            pc_host_issues.is_empty(),
            "{label}: unchanged HOST_EXPRESSION_INCOMPATIBILITY must deduplicate cleanly out of post_crop.issues, got {pc_host_issues:?}"
        );
    }
}
