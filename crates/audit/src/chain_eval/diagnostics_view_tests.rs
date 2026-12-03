use super::*;
use crate::tests::fixtures::{
    make_backbone_atom as make_atom, make_dssp,
    make_synthetic_p3d_with_ref_segments as make_synthetic_p3d,
};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::types::{Construct, ModelAtom, Pos0, RawRefSeqSegment};

fn make_packed_hairpin_atoms(n_len: usize, core_len: usize) -> Vec<BackboneResidueAtoms> {
    let total = n_len + core_len;
    let mut atoms = Vec::with_capacity(total);
    // Build two closely packed antiparallel chains (5.0 Å apart, 3.8 Å step along x)
    // with a tight hairpin turn at the junction so N-part packs tightly against core.
    for i in 0..n_len {
        let x = (n_len - 1 - i) as f32 * 3.8;
        atoms.push(make_atom(
            [x + 1.3, 0.0, 0.0],
            [x, 0.0, 0.0],
            [x - 1.3, 0.0, 0.0],
            [x - 1.3, 1.2, 0.0],
        ));
    }
    for j in 0..core_len {
        let x = (j as f32) * 3.8;
        let y = 5.0;
        atoms.push(make_atom(
            [x - 1.3, y, 0.0],
            [x, y, 0.0],
            [x + 1.3, y, 0.0],
            [x + 1.3, y + 1.2, 0.0],
        ));
    }
    if n_len > 0 && core_len > 0 {
        let b = n_len - 1;
        atoms[b].c = [0.0, 2.0, 0.0];
        atoms[n_len].n = [0.0, 3.3, 0.0];
    }
    atoms
}

fn make_two_autonomous_globules_atoms(
    dom_a_len: usize,
    dom_b_len: usize,
) -> Vec<BackboneResidueAtoms> {
    let mut atoms = Vec::with_capacity(dom_a_len + dom_b_len);
    for i in 0..dom_a_len {
        let x = ((i % 4) as f32) * 3.5;
        let y = (((i / 4) % 4) as f32) * 3.5;
        let z = ((i / 16) as f32) * 3.5;
        atoms.push(make_atom(
            [x - 0.6, y, z],
            [x, y, z],
            [x + 0.6, y, z],
            [x + 0.6, y + 1.2, z],
        ));
    }
    for j in 0..dom_b_len {
        let x = 14.0 + ((j % 4) as f32) * 3.5;
        let y = (((j / 4) % 4) as f32) * 3.5;
        let z = ((j / 16) as f32) * 3.5;
        atoms.push(make_atom(
            [x - 0.6, y, z],
            [x, y, z],
            [x + 0.6, y, z],
            [x + 0.6, y + 1.2, z],
        ));
    }
    atoms
}

#[test]
fn inv3_chimeric_ref_segment_spillover_returns_heterologous_fusion() {
    let mut acc_mbp = [0u8; 16];
    acc_mbp[..6].copy_from_slice(b"P0AEX9");
    let mut acc_mcl1 = [0u8; 16];
    acc_mcl1[..6].copy_from_slice(b"Q07820");
    let segs = vec![
        RawRefSeqSegment {
            chain_atom_start: 0,
            chain_atom_end: 40,
            ref_start_1based: 1,
            ref_end_1based: 40,
            ref_accession: acc_mbp,
            flags: 0,
            reserved: [0; 7],
        },
        RawRefSeqSegment {
            chain_atom_start: 40,
            chain_atom_end: 80,
            ref_start_1based: 1,
            ref_end_1based: 40,
            ref_accession: acc_mcl1,
            flags: 0,
            reserved: [0; 7],
        },
    ];
    // Construct matches MBP (0..40) plus 4-aa C-terminal spillover into MCL1 (40..44)
    let active_res: Vec<Residue> = (0..80)
        .map(|i| if i < 40 { Residue::A } else { Residue::L })
        .collect();
    let cargo_res: Vec<Residue> = (0..44)
        .map(|i| if i < 40 { Residue::A } else { Residue::K })
        .collect();
    let mut a2c: Vec<Option<Pos0<Construct>>> = vec![None; 80];
    let mut c2a: Vec<Option<Pos0<ModelAtom>>> = vec![None; 44];
    for i in 0..44 {
        a2c[i] = Pos0::new(u16::try_from(i).expect("u16"));
        c2a[i] = Pos0::new(u16::try_from(i).expect("u16"));
    }
    let proj = crate::projection::AtomConstructProjection {
        atom_to_construct: a2c,
        construct_to_atom: c2a,
        is_identity: false,
    };
    assert_eq!(
        classify_chimeric_terminus_relation(&segs, &proj, &active_res, &cargo_res, 43, 44),
        Some(TemplateTerminusRelation::HeterologousFusionSegment),
        "4-aa fusion-chaperone spillover must NOT trigger IntraDomainTruncation"
    );
    assert_eq!(
        classify_chimeric_terminus_relation(&segs, &proj, &active_res, &cargo_res, 30, 31),
        Some(TemplateTerminusRelation::IntraDomainTruncation)
    );
}

#[test]
fn inv3_excised_packed_terminal_sse_fires_on_gfp_n20_and_abstains_on_coil() {
    let n_excised = 16usize;
    let core_len = 40usize;
    let total = n_excised + core_len;
    let res = vec![Residue::V; total];
    let atoms = make_packed_hairpin_atoms(n_excised, core_len);
    let p3d = make_synthetic_p3d(res.clone(), atoms, Vec::new());
    let mut a2c: Vec<Option<Pos0<Construct>>> = vec![None; total];
    let mut c2a: Vec<Option<Pos0<ModelAtom>>> = vec![None; core_len + 1];
    let mut cargo = vec![Residue::M];
    cargo.extend_from_slice(&res[n_excised..]);
    for j in 0..core_len {
        a2c[n_excised + j] = Pos0::new(u16::try_from(j + 1).expect("u16"));
        c2a[j + 1] = Pos0::new(u16::try_from(n_excised + j).expect("u16"));
    }
    let proj = crate::projection::AtomConstructProjection {
        atom_to_construct: a2c,
        construct_to_atom: c2a,
        is_identity: false,
    };
    let mut states = vec![SecondaryStructure::Loop; total];
    for s in &mut states[5..14] {
        *s = SecondaryStructure::Sheet;
    }
    for s in &mut states[n_excised + 2..total - 2] {
        *s = SecondaryStructure::Sheet;
    }
    let dssp = make_dssp(states);
    let ctx = DsspChainBoundaryCtx {
        p3d: &p3d,
        proj: &proj,
        afdb_ref: None,
        vault_ref: None,
        cargo_residues: &cargo,
        cargo_offset0: 0,
        is_exact_member: false,
        is_high_identity_template: true,
        raw_core_s0: 0,
        raw_core_e0: cargo.len() - 1,
        canon_gaps: Cow::Borrowed(&[]),
        quality: p3d.quality_track(),
        exp_z: None,
    };
    assert_eq!(
        ctx.resolve_n_boundary_anchor(0),
        Some((
            1,
            n_excised,
            TerminusAnchorKind::SyntheticInitiatorMetOffset,
        )),
        "synthetic initiator Met must step to cargo[1] -> ref_n0=16"
    );
    assert_eq!(
        ctx.detect_excised_packed_terminal_sse(&dssp, false, n_excised, (n_excised, total - 1),),
        Some(SecondaryStructure::Sheet),
        "excised packed β-strand with turn boundary must fire"
    );
    let dssp_coil = make_dssp(vec![SecondaryStructure::Loop; total]);
    assert_eq!(
        ctx.detect_excised_packed_terminal_sse(
            &dssp_coil,
            false,
            n_excised,
            (n_excised, total - 1),
        ),
        None
    );
}

#[test]
fn inv3_siddiqui_barton_guard_separates_autonomous_domain_from_excised_half_domain() {
    let dom_a_len = 48usize;
    let dom_b_len = 48usize;
    let two_atoms = make_two_autonomous_globules_atoms(dom_a_len, dom_b_len);
    let two_res = vec![Residue::A; dom_a_len + dom_b_len];
    let two_p3d = make_synthetic_p3d(two_res.clone(), two_atoms, Vec::new());
    let two_proj = crate::projection::AtomConstructProjection {
        atom_to_construct: vec![None; dom_a_len + dom_b_len],
        construct_to_atom: vec![None; dom_b_len],
        is_identity: false,
    };
    let two_ctx = DsspChainBoundaryCtx {
        p3d: &two_p3d,
        proj: &two_proj,
        afdb_ref: None,
        vault_ref: None,
        cargo_residues: &two_res[dom_a_len..],
        cargo_offset0: 0,
        is_exact_member: false,
        is_high_identity_template: true,
        raw_core_s0: 0,
        raw_core_e0: dom_b_len - 1,
        canon_gaps: Cow::Borrowed(&[]),
        quality: two_p3d.quality_track(),
        exp_z: None,
    };
    assert!(
        !two_ctx.excised_flank_passes_siddiqui_barton_guard(
            false,
            dom_a_len,
            None,
            dom_a_len..(dom_a_len + dom_b_len),
        ),
        "autonomous excised domain (>= 40 aa, N_AA >= N_AB) must be protected by Siddiqui-Barton guard"
    );

    let n_exc = 44usize;
    let n_core = 44usize;
    let atoms = make_packed_hairpin_atoms(n_exc, n_core);
    let res = vec![Residue::V; n_exc + n_core];
    let p3d = make_synthetic_p3d(res.clone(), atoms, Vec::new());
    let proj = crate::projection::AtomConstructProjection {
        atom_to_construct: vec![None; n_exc + n_core],
        construct_to_atom: vec![None; n_core],
        is_identity: false,
    };
    let ctx = DsspChainBoundaryCtx {
        p3d: &p3d,
        proj: &proj,
        afdb_ref: None,
        vault_ref: None,
        cargo_residues: &res[n_exc..],
        cargo_offset0: 0,
        is_exact_member: false,
        is_high_identity_template: true,
        raw_core_s0: 0,
        raw_core_e0: n_core - 1,
        canon_gaps: Cow::Borrowed(&[]),
        quality: p3d.quality_track(),
        exp_z: None,
    };
    assert!(
        ctx.excised_flank_passes_siddiqui_barton_guard(
            false,
            n_exc,
            None,
            n_exc..(n_exc + n_core),
        ),
        "genuinely excised half-domain (N_AB > N_AA) must trigger ExcisedPackedTerminalSse"
    );
}

fn eval_n_mid_element_snap_case(
    with_synthetic_met: bool,
    core_len: usize,
    delta_to_loop: usize,
) -> DsspTerminalCutEvidence {
    let ref_n0 = 4usize;
    let met_off = usize::from(with_synthetic_met);
    let mapped_len = core_len - met_off;
    let total = ref_n0 + mapped_len;
    let res = vec![Residue::A; total];
    let atoms: Vec<BackboneResidueAtoms> = (0..total)
        .map(|i| {
            let x = (i as f32) * 3.8;
            make_atom(
                [x - 1.3, 0.0, 0.0],
                [x, 0.0, 0.0],
                [x + 1.3, 0.0, 0.0],
                [x + 1.3, 1.2, 0.0],
            )
        })
        .collect();
    let p3d = make_synthetic_p3d(res.clone(), atoms, Vec::new());
    let mut cargo = Vec::with_capacity(core_len);
    if with_synthetic_met {
        cargo.push(Residue::M);
    }
    cargo.extend_from_slice(&res[ref_n0..total]);
    let mut a2c: Vec<Option<Pos0<Construct>>> = vec![None; total];
    let mut c2a: Vec<Option<Pos0<ModelAtom>>> = vec![None; core_len];
    for j in 0..mapped_len {
        let q = j + met_off;
        let a = ref_n0 + j;
        a2c[a] = Pos0::new(u16::try_from(q).expect("u16"));
        c2a[q] = Pos0::new(u16::try_from(a).expect("u16"));
    }
    let proj = crate::projection::AtomConstructProjection {
        atom_to_construct: a2c,
        construct_to_atom: c2a,
        is_identity: false,
    };
    let mut states = vec![SecondaryStructure::Loop; total];
    for s in &mut states[0..(ref_n0 + delta_to_loop)] {
        *s = SecondaryStructure::Helix;
    }
    let cleavage = CleavageMatureProfileDto::default();
    let mut ctx = DsspChainBoundaryCtx {
        p3d: &p3d,
        proj: &proj,
        afdb_ref: None,
        vault_ref: None,
        cargo_residues: &cargo,
        cargo_offset0: 0,
        is_exact_member: false,
        is_high_identity_template: true,
        raw_core_s0: 0,
        raw_core_e0: cargo.len(),
        canon_gaps: Cow::Borrowed(&[]),
        quality: p3d.quality_track(),
        exp_z: None,
    };
    let spec = DsspSliceBoundarySpec {
        raw_slice: PolypeptideSlice::full_length(&cargo),
        slice_offset0: 0,
        slice_len: cargo.len(),
        slice_cleavage: &cleavage,
    };
    let dssp = make_dssp(states);
    ctx.evaluate_slice_cuts_with_dssp(&spec, Some(&dssp))
}

#[test]
fn inv3_synthetic_met_mid_element_snap_accounts_for_met_offset_and_min_core_len() {
    let ev_d1 = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 10, 1);
    let n_d1 = ev_d1.n_cut.expect("MidElementCut must fire for delta=1");
    assert_eq!(n_d1.construct_pos_1based, 1);
    assert_eq!(
        n_d1.inward_loop_snap_1based,
        Some(3),
        "SyntheticInitiatorMetOffset delta=1 must snap to 1 + 1 + 1 = 3 (first Loop residue)"
    );

    let ev_d2 = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 10, 2);
    let n_d2 = ev_d2.n_cut.expect("MidElementCut must fire for delta=2");
    assert_eq!(
        n_d2.inward_loop_snap_1based,
        Some(4),
        "SyntheticInitiatorMetOffset delta=2 must snap to 1 + 1 + 2 = 4"
    );

    let ev_too_short = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 1, 1);
    assert_eq!(
        ev_too_short
            .n_cut
            .expect("cut fires")
            .inward_loop_snap_1based,
        None,
        "snapping Met + 1 severed SSE residue from MIN_MATURE_CORE_LEN + 1 violates MIN_MATURE_CORE_LEN"
    );

    let ev_exact_min = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 2, 1);
    assert_eq!(
        ev_exact_min
            .n_cut
            .expect("cut fires")
            .inward_loop_snap_1based,
        Some(3),
        "exact MIN_MATURE_CORE_LEN remaining after Met + 1 snap must succeed"
    );

    let ev_direct_ok = eval_n_mid_element_snap_case(false, MIN_MATURE_CORE_LEN + 1, 1);
    assert_eq!(
        ev_direct_ok
            .n_cut
            .expect("cut fires")
            .inward_loop_snap_1based,
        Some(2),
        "DirectBoundary delta=1 snaps to 1 + 0 + 1 = 2"
    );

    let ev_direct_short = eval_n_mid_element_snap_case(false, MIN_MATURE_CORE_LEN, 1);
    assert_eq!(
        ev_direct_short
            .n_cut
            .expect("cut fires")
            .inward_loop_snap_1based,
        None,
        "DirectBoundary delta=1 from MIN_MATURE_CORE_LEN must not snap below MIN_MATURE_CORE_LEN"
    );
}

#[test]
fn precomputed_cropped_buffer_audit_matches_fresh_recomputation() {
    let seq = crate::tests::fixtures::parse_res(concat!(
        "MGSSHHHHHHSSGLVPRGSHM",
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    ));
    let raw_poly = PolypeptideSlice::full_length(&seq);
    let crop_bounds = ConstructSpan1::from_raw_1based(22, 81).expect("crop bounds");
    let crop_poly = PolypeptideSlice::full_length(&seq[21..81]);
    let opts = CleavageEvalOptions::default();
    let mut crop_dto = pvault_core::biophysics::compute_soluble_core_crop(raw_poly);
    crop_dto.crop_applied = true;
    crop_dto.recommended_span = Some(crop_bounds);

    let (fresh_cp, fresh_cap) = evaluate_cropped_cleavage_and_dssp_cap_with_precomputed(
        (raw_poly, crop_poly, (21, 81)),
        ConstructCompartmentIntent::Cytosolic,
        (opts, None, None),
        0,
        None,
        None,
    );
    let precomputed = evaluate_cropped_core_buffer_audit(
        raw_poly,
        ConstructCompartmentIntent::Cytosolic,
        opts,
        None,
        &crop_dto,
        0,
    )
    .expect("precomputed cropped buffer audit");
    assert_eq!(precomputed.rec_span, crop_bounds);

    // Span match reuses `precomputed.cleavage_profile` directly.
    let matching_pre =
        (precomputed.rec_span == crop_bounds).then(|| precomputed.cleavage_profile.clone());
    let (reused_cp, reused_cap) = evaluate_cropped_cleavage_and_dssp_cap_with_precomputed(
        (raw_poly, crop_poly, (21, 81)),
        ConstructCompartmentIntent::Cytosolic,
        (opts, None, None),
        0,
        matching_pre,
        None,
    );
    assert_eq!(reused_cp, fresh_cp);
    assert_eq!(reused_cap, fresh_cap);

    // Span mismatch falls back to fresh computation with identical output.
    let mismatched_span = ConstructSpan1::from_raw_1based(22, 80).expect("mismatch span");
    let fallback_pre =
        (precomputed.rec_span == mismatched_span).then_some(precomputed.cleavage_profile);
    assert!(fallback_pre.is_none());
    let (fallback_cp, fallback_cap) = evaluate_cropped_cleavage_and_dssp_cap_with_precomputed(
        (raw_poly, crop_poly, (21, 81)),
        ConstructCompartmentIntent::Cytosolic,
        (opts, None, None),
        0,
        fallback_pre,
        None,
    );
    assert_eq!(fallback_cp, fresh_cp);
    assert_eq!(fallback_cap, fresh_cap);
}
