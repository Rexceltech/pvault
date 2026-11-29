//! Evicted unit tests for `chain_eval::diagnostics_view` DSSP 3D terminal boundary caps
//! and post-crop cap parity (Boy Scout eviction from `diagnostics_view.rs`).

use crate::chain_eval::{
    ChainAuditExecutionMode, ComplexStoichiometryKind, DsspChainBoundaryCtx, DsspSliceBoundarySpec,
    PrecomputedChainSpine, SingleChainAuditInput, evaluate_cropped_cleavage_and_dssp_cap,
    has_post_snap_tertiary_packing,
};
use crate::dto::ConstructAuditQuery;
use crate::projection::AtomConstructProjection;
use crate::surface_and_rescue::PrecomputedChainSpineCore;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{
    BuiltInFusionTagHit, BuiltInFusionTagKind, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent, FusionTagTerminus,
    evaluate_cleavage_and_mature_profile_with_options,
    evaluate_target_core_boundary_caps_with_reference_and_sp_clamp,
};
use pvault_core::types::{
    CanonicalSpan0, ConstructSpan1, P3dChainId, PolymerGapRun, PolypeptideSlice, Residue,
    SecondaryStructure, SequenceTermini,
};
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::service::discovery::PrecomputedCluster3d;
use std::f32::consts::PI;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn make_polar_helix_backbone(len: usize) -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    const ALPHABET: &[u8] = b"STDNKERQ";
    let mut state: u32 = 0x5EED_CAFE;
    let seq: Vec<Residue> = (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let idx = ((state >> 24) as usize) % ALPHABET.len();
            Residue::from_ascii(ALPHABET[idx]).expect("valid aa")
        })
        .collect();
    let deg = PI / 180.0;
    let angles = vec![(-57.0 * deg, -47.0 * deg, PI); len];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
    (seq, atoms)
}

fn make_p3d_with_quality_and_gaps(
    seq: &[Residue],
    atoms: Vec<BackboneResidueAtoms>,
    plddt: Vec<u8>,
    gap_runs: Vec<PolymerGapRun>,
) -> PrecomputedCluster3d {
    let mut frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(seq, &atoms, None)
        .expect("cartesian frame");
    frame0.quality_q = plddt;
    frame0.gap_runs = gap_runs;
    PrecomputedCluster3d {
        rep_residues: seq.to_vec(),
        resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
            license: None,
            chain_residues: seq.to_vec(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap_or(u16::MAX)),
            full_chain_len: u16::try_from(seq.len()).ok(),
            termini: SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(90),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("AF-SYNTH-F1".to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0: atoms,
    }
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
    for a in &mut angles[32..40] {
        *a = (-140.0 * deg, 145.0 * deg, PI);
    }
    for (idx, r) in [
        Residue::G,
        Residue::S,
        Residue::G,
        Residue::S,
        Residue::G,
        Residue::S,
        Residue::G,
        Residue::S,
    ]
    .into_iter()
    .enumerate()
    {
        seq[32 + idx] = r;
    }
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
        execution_mode: ChainAuditExecutionMode::FullProtein,
        stoichiometry: ComplexStoichiometryKind::Monomer,
        paired_tax_ids: &[],
        expressed_chain,
        chain,
        builtin_fusion: None,
        cluster_hits: &[],
        exact_member_anchor: None,
        bundle_opt: None,
        query,
        cluster_pin: crate::ClusterPin::None,
        seeded_unique_member_sid: None,
        spine,
        is_multi_copy_expressed_class: false,
        explicit_parent: None,
    }
}

#[test]
fn wave3b_dssp_detects_polar_both_termini_cut_where_1d_heuristic_misses() {
    let (tpl_seq, tpl_atoms) = make_polar_helix_backbone(60);
    let p3d = make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
    let trunc_seq = tpl_seq[10..50].to_vec();
    let trunc_chain = make_parsed_chain(trunc_seq.clone());
    let spine = make_spine_with_p3d(p3d, &trunc_seq);
    let q = ConstructAuditQuery::new("");
    let input = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine);
    let cp = evaluate_cleavage_and_mature_profile_with_options(
        trunc_chain.as_polypeptide_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let mut cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
        trunc_chain.as_polypeptide_slice(),
        &cp,
        Some(&tpl_seq),
        pvault_core::biophysics::SignalPeptideOverride::Predicted,
        pvault_core::biophysics::PredictedSpClampPolicy::Unclamped,
    );
    assert!(
        !cap.cuts_structured_element,
        "1D propensity heuristic misses polar helix cut"
    );
    let mut ctx = DsspChainBoundaryCtx::try_build(&input, (0, trunc_seq.len()), None)
        .expect("valid DSSP boundary ctx");
    let ev = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: trunc_chain.as_polypeptide_slice(),
        slice_offset0: 0,
        slice_len: trunc_seq.len(),
        slice_cleavage: &cp,
    });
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
    let trunc_chain = make_parsed_chain(trunc_seq.clone());
    let q = ConstructAuditQuery::new("");
    let cp = evaluate_cleavage_and_mature_profile_with_options(
        trunc_chain.as_polypeptide_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );

    let p3d_low =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![55u8; 60], Vec::new());
    let spine_low = make_spine_with_p3d(p3d_low, &trunc_seq);
    let input_low = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_low);
    let mut ctx_low =
        DsspChainBoundaryCtx::try_build(&input_low, (0, trunc_seq.len()), None).expect("ctx");
    let ev_low = ctx_low.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: trunc_chain.as_polypeptide_slice(),
        slice_offset0: 0,
        slice_len: trunc_seq.len(),
        slice_cleavage: &cp,
    });
    assert!(ev_low.n_cut.is_none() && ev_low.c_cut.is_none());

    let p3d_gap = make_p3d_with_quality_and_gaps(
        &tpl_seq,
        tpl_atoms.clone(),
        vec![92u8; 60],
        vec![PolymerGapRun::new(10, 2), PolymerGapRun::new(50, 2)],
    );
    let spine_gap = make_spine_with_p3d(p3d_gap, &trunc_seq);
    let input_gap = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_gap);
    let mut ctx_gap =
        DsspChainBoundaryCtx::try_build(&input_gap, (0, trunc_seq.len()), None).expect("ctx");
    let ev_gap = ctx_gap.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: trunc_chain.as_polypeptide_slice(),
        slice_offset0: 0,
        slice_len: trunc_seq.len(),
        slice_cleavage: &cp,
    });
    assert!(ev_gap.n_cut.is_none() && ev_gap.c_cut.is_none());

    let mut p3d_mismatch =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![92u8; 60], Vec::new());
    p3d_mismatch.resolved_3d.chain_residues.clear();
    p3d_mismatch.rep_residues.extend_from_slice(&tpl_seq[..15]);
    let spine_mm = make_spine_with_p3d(p3d_mismatch, &trunc_seq);
    let input_mm = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_mm);
    assert!(
        DsspChainBoundaryCtx::try_build(&input_mm, (0, trunc_seq.len()), None).is_none(),
        "active_3d_residues.len() != atoms0.len() must fail closed"
    );

    let unrelated_chain = make_parsed_chain(vec![Residue::A; 40]);
    let p3d_rel = make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
    let spine_rel = make_spine_with_p3d(p3d_rel, &unrelated_chain.residues);
    let input_rel = make_monomer_audit_input(&unrelated_chain, &unrelated_chain, &q, &spine_rel);
    assert!(
        DsspChainBoundaryCtx::try_build(&input_rel, (0, 40), None).is_none(),
        "< 40% identity template must abstain cleanly"
    );
}

#[test]
fn wave3b_dssp_coil_crop_and_mbp_tev_wt_cropped_core_tag_invariance() {
    let (tpl_seq, tpl_atoms) = build_two_helix_domains_with_coil_linker();
    let p3d = make_p3d_with_quality_and_gaps(
        &tpl_seq,
        tpl_atoms.clone(),
        vec![92u8; tpl_seq.len()],
        Vec::new(),
    );
    let dom1_crop = tpl_seq[..36].to_vec();
    let dom1_chain = make_parsed_chain(dom1_crop.clone());
    let spine = make_spine_with_p3d(p3d, &dom1_crop);
    let q = ConstructAuditQuery::new("");
    let input = make_monomer_audit_input(&dom1_chain, &dom1_chain, &q, &spine);
    let cp = evaluate_cleavage_and_mature_profile_with_options(
        dom1_chain.as_polypeptide_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let mut ctx = DsspChainBoundaryCtx::try_build(&input, (0, dom1_crop.len()), None).expect("ctx");
    let ev = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: dom1_chain.as_polypeptide_slice(),
        slice_offset0: 0,
        slice_len: dom1_crop.len(),
        slice_cleavage: &cp,
    });
    assert!(ev.n_cut.is_none() && ev.c_cut.is_none());

    let mut wt_tpl_seq = tpl_seq;
    wt_tpl_seq[10] = Residue::M;
    let p3d_wt = make_p3d_with_quality_and_gaps(
        &wt_tpl_seq,
        tpl_atoms,
        vec![92u8; wt_tpl_seq.len()],
        Vec::new(),
    );
    let mut cargo_wt = wt_tpl_seq[10..50].to_vec();
    cargo_wt.extend_from_slice(&parse_res("GGGGGGGGGG"));
    let mut expressed_wt = parse_res("MGSSHHHHHHSSGENLYFQG");
    expressed_wt.extend_from_slice(&cargo_wt);
    let exp_chain = make_parsed_chain(expressed_wt.clone());
    let cargo_chain = make_parsed_chain(cargo_wt.clone());
    let spine_wt = make_spine_with_p3d(p3d_wt, &cargo_wt);
    let mut input_wt = make_monomer_audit_input(&exp_chain, &cargo_chain, &q, &spine_wt);
    input_wt.builtin_fusion = Some(BuiltInFusionTagHit {
        kind: BuiltInFusionTagKind::Mbp,
        tag_label: "N-term MBP fusion",
        protease_label: "TEV",
        terminus: FusionTagTerminus::NTerm,
        tag_span_1based: ConstructSpan1::from_raw_1based(1, 20).expect("tag span"),
        scissile_cut_0based: 20,
        motif_recognition_end_0based: 20,
        cargo_span_1based: ConstructSpan1::from_raw_1based(
            21,
            u16::try_from(expressed_wt.len()).expect("len"),
        )
        .expect("span"),
        identity_pct: 100,
    });
    input_wt.exact_member_anchor = Some(crate::ExactMemberAnchor {
        seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
        match_frame: crate::ExactMemberMatchFrame::NTermCassetteShifted,
        scope: crate::ExactAnchorClusterScope::InPrimaryCluster,
    });
    let mut ctx_wt =
        DsspChainBoundaryCtx::try_build(&input_wt, (20, expressed_wt.len()), None).expect("wt ctx");
    let cropped_cp = CleavageMatureProfileDto {
        target_core_span: ConstructSpan1::from_raw_1based(1, 40),
        ..CleavageMatureProfileDto::default()
    };
    let ev_cropped = ctx_wt.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: exp_chain.as_polypeptide_slice(),
        slice_offset0: 20,
        slice_len: 40,
        slice_cleavage: &cropped_cp,
    });
    assert!(ev_cropped.n_cut.is_none());
    assert!(ev_cropped.c_cut.is_some());
}

#[test]
fn wave3b_dssp_wt_tev_mbp_c_fusion_cropped_core_keeps_untrimmed_c_term_exempt() {
    let (mut wt_tpl_seq, tpl_atoms) = build_two_helix_domains_with_coil_linker();
    wt_tpl_seq[10] = Residue::M;
    let mut c_fused_exp = wt_tpl_seq[10..50].to_vec();
    c_fused_exp.extend_from_slice(&parse_res("ENLYFQGGGGGGGGGG"));
    let c_exp_chain = make_parsed_chain(c_fused_exp);
    let c_cargo_chain = make_parsed_chain(wt_tpl_seq[10..50].to_vec());
    let p3d_cf = make_p3d_with_quality_and_gaps(
        &wt_tpl_seq,
        tpl_atoms,
        vec![92u8; wt_tpl_seq.len()],
        Vec::new(),
    );
    let spine_cf = make_spine_with_p3d(p3d_cf, &c_cargo_chain.residues);
    let q = ConstructAuditQuery::new("");
    let mut input_cf = make_monomer_audit_input(&c_exp_chain, &c_cargo_chain, &q, &spine_cf);
    input_cf.builtin_fusion = Some(BuiltInFusionTagHit {
        kind: BuiltInFusionTagKind::Mbp,
        tag_label: "C-term MBP fusion",
        protease_label: "TEV",
        terminus: FusionTagTerminus::CTerm,
        tag_span_1based: ConstructSpan1::from_raw_1based(41, 56).expect("tag span"),
        scissile_cut_0based: 40,
        motif_recognition_end_0based: 46,
        cargo_span_1based: ConstructSpan1::from_raw_1based(1, 40).expect("span"),
        identity_pct: 100,
    });
    input_cf.exact_member_anchor = Some(crate::ExactMemberAnchor {
        seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
        match_frame: crate::ExactMemberMatchFrame::CTermCassetteStripped,
        scope: crate::ExactAnchorClusterScope::InPrimaryCluster,
    });
    let mut ctx_cf = DsspChainBoundaryCtx::try_build(&input_cf, (0, 40), None).expect("cf ctx");
    let cropped_cf_cp = CleavageMatureProfileDto {
        target_core_span: ConstructSpan1::from_raw_1based(1, 35),
        ..CleavageMatureProfileDto::default()
    };
    let ev_cf = ctx_cf.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: c_exp_chain.as_polypeptide_slice(),
        slice_offset0: 5,
        slice_len: 35,
        slice_cleavage: &cropped_cf_cp,
    });
    assert!(ev_cf.c_cut.is_none());
    assert!(ev_cf.n_cut.is_some());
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
        0..dom2_h_start,
    ));
    let stub_seq = tpl_seq[..(dom2_h_start + 3)].to_vec();
    let p3d_stub = make_p3d_with_quality_and_gaps(
        &tpl_seq,
        tpl_atoms.clone(),
        vec![92u8; tpl_seq.len()],
        Vec::new(),
    );
    let stub_chain = make_parsed_chain(stub_seq.clone());
    let spine_stub = make_spine_with_p3d(p3d_stub, &stub_seq);
    let q = ConstructAuditQuery::new("");
    let input_stub = make_monomer_audit_input(&stub_chain, &stub_chain, &q, &spine_stub);
    let cp_stub = evaluate_cleavage_and_mature_profile_with_options(
        stub_chain.as_polypeptide_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let mut ctx_stub =
        DsspChainBoundaryCtx::try_build(&input_stub, (0, stub_seq.len()), None).expect("stub ctx");
    let ev_stub = ctx_stub.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: stub_chain.as_polypeptide_slice(),
        slice_offset0: 0,
        slice_len: stub_seq.len(),
        slice_cleavage: &cp_stub,
    });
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
        0..dom2_h_start,
    ));
    let mut partial_seq = parse_res("GGG");
    partial_seq.extend_from_slice(&stub_seq);
    let p3d_packed =
        make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; tpl_seq.len()], Vec::new());
    let partial_chain = make_parsed_chain(partial_seq.clone());
    let spine_packed = make_spine_with_p3d(p3d_packed, &partial_seq);
    let input_packed = make_monomer_audit_input(&partial_chain, &partial_chain, &q, &spine_packed);
    let cp_packed = evaluate_cleavage_and_mature_profile_with_options(
        partial_chain.as_polypeptide_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let mut ctx_packed =
        DsspChainBoundaryCtx::try_build(&input_packed, (0, partial_seq.len()), None).expect("ctx");
    let ev_packed = ctx_packed.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice: partial_chain.as_polypeptide_slice(),
        slice_offset0: 0,
        slice_len: partial_seq.len(),
        slice_cleavage: &cp_packed,
    });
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
        sp_override: pvault_core::biophysics::SignalPeptideOverride::curated_with_end(true, 25),
        ..CleavageEvalOptions::default()
    };
    let (_, post_crop_cap) = evaluate_cropped_cleavage_and_dssp_cap(
        raw_slice,
        raw_slice.subslice(25..197).expect("26..=197"),
        (25, 197),
        ConstructCompartmentIntent::Cytosolic,
        (cleavage_opts, None, Some(gpx4_full.as_slice())),
        0,
        None,
    );
    let standalone_poly = PolypeptideSlice::full_length(&gpx4_full[25..197]);
    let standalone_cp = evaluate_cleavage_and_mature_profile_with_options(
        standalone_poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let standalone_cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
        standalone_poly,
        &standalone_cp,
        Some(&gpx4_full),
        pvault_core::biophysics::SignalPeptideOverride::Predicted,
        pvault_core::biophysics::PredictedSpClampPolicy::Unclamped,
    );
    assert!(!post_crop_cap.has_cap_defect() && !standalone_cap.has_cap_defect());

    let mut ext_ref = parse_res("LLLLLLLLLLLLLLLLLLLLLLLLLL");
    ext_ref.extend_from_slice(&gpx4_full[26..197]);
    let (_, post_met_cap) = evaluate_cropped_cleavage_and_dssp_cap(
        raw_slice,
        raw_slice.subslice(26..197).expect("27..=197"),
        (26, 197),
        ConstructCompartmentIntent::Cytosolic,
        (cleavage_opts, None, Some(ext_ref.as_slice())),
        0,
        None,
    );
    let standalone_met_poly = PolypeptideSlice::full_length(&gpx4_full[26..197]);
    let standalone_met_cp = evaluate_cleavage_and_mature_profile_with_options(
        standalone_met_poly,
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let standalone_met_cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
        standalone_met_poly,
        &standalone_met_cp,
        Some(&ext_ref),
        pvault_core::biophysics::SignalPeptideOverride::Predicted,
        pvault_core::biophysics::PredictedSpClampPolicy::Unclamped,
    );
    assert!(!post_met_cap.has_cap_defect() && !standalone_met_cap.has_cap_defect());
}
