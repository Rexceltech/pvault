use super::*;
use core::f32::consts::PI;
use pvault_3d::{classify_3d_globular_fold_authority, compute_long_range_ca_contact_mask};

#[test]
fn test_globular_fold_authority_separates_extended_helix_from_compact_fold() {
    // 80-aa isolated extended alpha-helix (zero non-local contacts |i-j| >= 12, high Rg/N^(1/3))
    let seq = vec![Residue::A; 80];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 80];
    let ext_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
    let plddts = vec![90u8; 80];
    let q_plddt = PerResidue3dQuality::PredictedPlddt(&plddts);
    let lr_ext = compute_long_range_ca_contact_mask(&ext_atoms, &[], q_plddt, 12, 8.0);
    assert_eq!(
        classify_3d_globular_fold_authority(&ext_atoms, q_plddt, None, &lr_ext),
        GlobularFoldAuthority::NonGlobularExtended,
        "Isolated 80-aa AFDB high-pLDDT helix without non-local contacts must classify NonGlobularExtended"
    );
    let lr_unann = compute_long_range_ca_contact_mask(
        &ext_atoms,
        &[],
        PerResidue3dQuality::Unannotated,
        12,
        8.0,
    );
    assert_eq!(
        classify_3d_globular_fold_authority(
            &ext_atoms,
            PerResidue3dQuality::Unannotated,
            None,
            &lr_unann
        ),
        GlobularFoldAuthority::NonGlobularExtended,
        "Isolated 80-aa Unannotated NMR helix (1XQ8-like) must classify NonGlobularExtended"
    );

    // Compact 80-aa folded ball on a 4x4x5 lattice (4.5 A spacing -> dense |i-j|>=12 contacts, low Rg/N^(1/3))
    let mut compact_atoms = ext_atoms.clone();
    for (idx, atom) in compact_atoms.iter_mut().enumerate() {
        let x = ((idx % 4) as f32) * 4.5;
        let y = (((idx / 4) % 4) as f32) * 4.5;
        let z = ((idx / 16) as f32) * 4.5;
        atom.ca = [x, y, z];
    }
    let lr_comp = compute_long_range_ca_contact_mask(
        &compact_atoms,
        &[],
        PerResidue3dQuality::Unannotated,
        12,
        8.0,
    );
    assert_eq!(
        classify_3d_globular_fold_authority(
            &compact_atoms,
            PerResidue3dQuality::Unannotated,
            None,
            &lr_comp
        ),
        GlobularFoldAuthority::GlobularCompact,
        "Compact 80-aa tertiary fold must retain GlobularCompact authority"
    );
}

#[test]
fn test_planar_cross_beta_amyloid_fibril_classifies_non_globular_despite_in_plane_contacts() {
    // Synthetic 72-aa planar C-shaped cross-β amyloid protofilament rung (Tau PHF 5O3L-like):
    // Two anti-parallel arms separated by 6.0 Å in-plane (high |i-j| >= 12, d_Ca < 8.0 Å
    // contact density >= 0.20) tilted onto an off-axis 2D plane (`z' ~ +-0.6 Å`) to stress
    // both the planarity gate and PSD Jacobi roundoff clamping.
    let n = 72usize;
    let seq = vec![Residue::V; n];
    let angles = vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); n];
    let mut fibril_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
    // Orthogonal basis for a tilted plane in R^3.
    let u = [0.6_f32, 0.8_f32, 0.0_f32];
    let v = [-0.48_f32, 0.36_f32, 0.8_f32];
    let w = [0.64_f32, -0.48_f32, 0.6_f32];
    for (i, atom) in fibril_atoms.iter_mut().enumerate() {
        let (px, py) = if i < 36 {
            ((i as f32) * 3.2, 0.0_f32)
        } else {
            (((71 - i) as f32) * 3.2, 6.0_f32)
        };
        let pz = if i % 2 == 0 { 0.4_f32 } else { -0.4_f32 };
        atom.ca = [
            px * u[0] + py * v[0] + pz * w[0],
            px * u[1] + py * v[1] + pz * w[1],
            px * u[2] + py * v[2] + pz * w[2],
        ];
    }
    let plddts = vec![92u8; n];
    let q_plddt = PerResidue3dQuality::PredictedPlddt(&plddts);
    let lr = compute_long_range_ca_contact_mask(&fibril_atoms, &[], q_plddt, 12, 8.0);
    let lr_hits = lr.iter().filter(|&&b| b).count();
    assert!(
        lr_hits * 5 >= n,
        "fixture must have >= 20% in-plane |i-j|>=12 contacts to test bypass: hits={lr_hits}/{n}"
    );
    assert_eq!(
        classify_3d_globular_fold_authority(&fibril_atoms, q_plddt, None, &lr),
        GlobularFoldAuthority::NonGlobularExtended,
        "Planar 2D cross-β amyloid fibril rung must classify NonGlobularExtended even with high in-plane lr_frac"
    );

    // Exact 0-thickness off-axis plane must clamp Jacobi roundoff cleanly (never NaN fail-open).
    for (i, atom) in fibril_atoms.iter_mut().enumerate() {
        let (px, py) = if i < 36 {
            ((i as f32) * 3.2, 0.0_f32)
        } else {
            (((71 - i) as f32) * 3.2, 6.0_f32)
        };
        atom.ca = [
            px * u[0] + py * v[0],
            px * u[1] + py * v[1],
            px * u[2] + py * v[2],
        ];
    }
    assert_eq!(
        classify_3d_globular_fold_authority(&fibril_atoms, q_plddt, None, &lr),
        GlobularFoldAuthority::NonGlobularExtended,
        "Exact zero-thickness off-axis 2D plane must fail closed to NonGlobularExtended"
    );
}

#[test]
fn test_post_crop_all_idr_guard_and_domain_bisection_guard() {
    // 1. All-IDR post-crop guard abstains cleanly on Tau-like 100%-IDR chain.
    let mut crop = SolubleCoreCropDto {
        recommended_span: ConstructSpan1::from_raw_1based(244, 372),
        crop_applied: true,
        trimmed_n_term_residues: 243,
        trimmed_c_term_residues: 386,
        signal_peptide_cleavage_pos: None,
        topology_spans: vec![TopologySpanDto {
            kind: TopologySpanKind::LowComplexityIdr,
            span: ConstructSpan1::from_raw_1based(1, 758).expect("full span"),
            peak_score: 1.0,
            provenance: Some(DisorderSpanProvenance::Confirmed3d),
            oligomer_state: None,
            heptad_stutters: None,
        }],
        rationale: vec!["Trimmed 3D-disordered N-terminal overhang".to_owned()],
        removed_functional_motifs: Vec::new(),
    };
    let mut abs = None;
    enforce_post_crop_all_idr_abstention_guard(&mut crop, &mut abs, 758);
    assert!(!crop.crop_applied);
    assert_eq!(
        crop.recommended_span,
        ConstructSpan1::from_raw_1based(1, 758)
    );
    assert!(abs.is_some());

    // 2. Post-crop intact PfamPdom bisection guard abstains cleanly on CYP3A4-like 242..=503 crop.
    let mut cyp_crop = SolubleCoreCropDto {
        recommended_span: ConstructSpan1::from_raw_1based(242, 503),
        crop_applied: true,
        trimmed_n_term_residues: 241,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: vec!["Partitioned around internal TM".to_owned()],
        removed_functional_motifs: Vec::new(),
    };
    let mut cyp_abs = None;
    let anchors = [ProtectedCoreAnchor::pfam_pdom(38, 493, 503)];
    enforce_post_crop_domain_and_3d_completeness_guard(
        &mut cyp_crop,
        &mut cyp_abs,
        &anchors,
        None,
        &[],
        503,
        503,
    );
    assert!(!cyp_crop.crop_applied);
    assert_eq!(
        cyp_crop.recommended_span,
        ConstructSpan1::from_raw_1based(1, 503)
    );
    assert!(cyp_abs.is_some());
}

fn build_compact_lattice_cluster_3d(
    n: usize,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let seq = vec![Residue::A; n];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); n];
    let mut atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
    for (idx, atom) in atoms.iter_mut().enumerate() {
        atom.ca = [
            ((idx % 4) as f32) * 4.5,
            (((idx / 4) % 5) as f32) * 4.5,
            ((idx / 20) as f32) * 4.5,
        ];
    }
    let mut frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)
        .expect("valid frame");
    frame0.quality_q = vec![92u8; n];
    let n_u16 = u16::try_from(n).expect("len fits u16");
    pvault_query::service::discovery::PrecomputedCluster3d::new(
        seq.clone(),
        pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
            license: None,
            chain_residues: seq,
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: pvault_core::types::CanonicalSpan0::from_raw(0, n_u16),
            full_chain_len: Some(n_u16),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(92),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: None,
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms,
    )
}

#[test]
fn test_domak_3d_truncation_guard_rejects_half_domain_and_allows_sp_tm_excision() {
    let n = 160usize;
    let p3d_ctx = build_compact_lattice_cluster_3d(n);
    let proj = AtomConstructProjection::identity(n);
    let empty_crop = SolubleCoreCropDto {
        recommended_span: ConstructSpan1::from_raw_1based(81, 160),
        crop_applied: true,
        trimmed_n_term_residues: 80,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    assert!(
        template_crop_induces_domak_truncation(
            &p3d_ctx,
            &proj,
            None,
            ConstructSpan1::from_raw_1based(81, 160).expect("span"),
            &empty_crop,
            n,
        ),
        "Half-domain crop (81..=160) severing dense intra-domain 3D Cα contacts must be rejected by DOMAK guard"
    );

    let sp_tm_crop = SolubleCoreCropDto {
        recommended_span: ConstructSpan1::from_raw_1based(26, 137),
        crop_applied: true,
        trimmed_n_term_residues: 25,
        trimmed_c_term_residues: 23,
        signal_peptide_cleavage_pos: ConstructPos1::new(25),
        topology_spans: vec![
            TopologySpanDto {
                kind: TopologySpanKind::SignalPeptide,
                span: ConstructSpan1::from_raw_1based(1, 25).expect("sp"),
                peak_score: 0.9,
                provenance: None,
                oligomer_state: None,
                heptad_stutters: None,
            },
            TopologySpanDto {
                kind: TopologySpanKind::TransmembraneHelix,
                span: ConstructSpan1::from_raw_1based(138, 160).expect("tm"),
                peak_score: 2.5,
                provenance: None,
                oligomer_state: None,
                heptad_stutters: None,
            },
        ],
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    assert!(
        !template_crop_induces_domak_truncation(
            &p3d_ctx,
            &proj,
            None,
            ConstructSpan1::from_raw_1based(26, 137).expect("span"),
            &sp_tm_crop,
            n,
        ),
        "Intentional SignalPeptide + TransmembraneHelix excision (26..=137) must NOT trigger DOMAK globular-domain truncation"
    );
}

#[test]
fn test_domak_3d_truncation_guard_allows_excised_multi_tm_domain_for_disjoint_soluble_nbd() {
    // Two-domain ABC-transporter-like 3D architecture (280 aa):
    // - Domain 1 (1..=140, ABC_membrane): 2 TM helices (1..=25, 76..=100) packed with 90 aa
    //   of structured inter-TM coupling loops (26..=75, 101..=140) in a 4x5x7 lattice at x=0.
    // - Domain 2 (141..=280, ABC_tran NBD): disjoint compact soluble domain in a 4x5x7 lattice
    //   translated +80 Å along X (zero inter-domain Cα <= 8.0 Å contacts).
    let n = 280usize;
    let mut p3d_ctx = build_compact_lattice_cluster_3d(n);
    for (idx, atom) in p3d_ctx.atoms0.iter_mut().enumerate() {
        let (local_idx, x_offset) = if idx < 140 {
            (idx, 0.0_f32)
        } else {
            (idx - 140, 80.0_f32)
        };
        atom.ca = [
            x_offset + ((local_idx % 4) as f32) * 4.5,
            (((local_idx / 4) % 5) as f32) * 4.5,
            ((local_idx / 20) as f32) * 4.5,
        ];
    }
    let proj = AtomConstructProjection::identity(n);
    let nbd_crop = SolubleCoreCropDto {
        recommended_span: ConstructSpan1::from_raw_1based(141, 280),
        crop_applied: true,
        trimmed_n_term_residues: 140,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        topology_spans: vec![
            TopologySpanDto {
                kind: TopologySpanKind::TransmembraneHelix,
                span: ConstructSpan1::from_raw_1based(1, 25).expect("tm1"),
                peak_score: 2.6,
                provenance: None,
                oligomer_state: None,
                heptad_stutters: None,
            },
            TopologySpanDto {
                kind: TopologySpanKind::TransmembraneHelix,
                span: ConstructSpan1::from_raw_1based(76, 100).expect("tm2"),
                peak_score: 2.4,
                provenance: None,
                oligomer_state: None,
                heptad_stutters: None,
            },
        ],
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    assert!(
        !template_crop_induces_domak_truncation(
            &p3d_ctx,
            &proj,
            None,
            ConstructSpan1::from_raw_1based(141, 280).expect("nbd span"),
            &nbd_crop,
            n,
        ),
        "Isolating disjoint intact soluble domain (141..=280) while excising multi-TM domain + inter-TM loops must NOT fabricate DOMAK truncation"
    );
    assert!(
        template_crop_induces_domak_truncation(
            &p3d_ctx,
            &proj,
            None,
            ConstructSpan1::from_raw_1based(211, 280).expect("half nbd"),
            &nbd_crop,
            n,
        ),
        "Bisecting the retained soluble domain in half (211..=280) must still trigger DOMAK truncation"
    );
}

#[test]
fn test_lane2_precomputed_3d_dssp_and_disorder_cache_memoize_and_invalidate() {
    let mut p3d = build_compact_lattice_cluster_3d(80);
    let dssp_ptr_1 = std::ptr::from_ref(p3d.dssp());
    let dssp_ptr_2 = std::ptr::from_ref(p3d.dssp());
    assert_eq!(
        dssp_ptr_1, dssp_ptr_2,
        "PrecomputedCluster3d::dssp() must return the memoized OnceLock reference"
    );
    let contacts_ptr_1 = std::ptr::from_ref(p3d.disorder_contacts());
    let contacts_ptr_2 = std::ptr::from_ref(p3d.disorder_contacts());
    assert_eq!(
        contacts_ptr_1, contacts_ptr_2,
        "PrecomputedCluster3d::disorder_contacts() must return the memoized OnceLock reference"
    );
    assert_eq!(p3d.disorder_contacts().lr_atom_mask.len(), 80);
    assert_eq!(
        p3d.disorder_contacts().fold_authority,
        GlobularFoldAuthority::GlobularCompact
    );

    p3d.invalidate_derived_caches();
    p3d.atoms0.truncate(40);
    for (i, atom) in p3d.atoms0.iter_mut().enumerate() {
        let x = (i as f32) * 3.8;
        atom.ca = [x, 0.0, 0.0];
    }
    p3d.resolved_3d.chain_residues.truncate(40);
    p3d.rep_residues.truncate(40);
    p3d.resolved_3d.ensemble.state0.quality_q.truncate(40);
    assert_eq!(p3d.dssp().states.len(), 40);
    assert_eq!(p3d.disorder_contacts().lr_atom_mask.len(), 40);
    assert_eq!(
        p3d.disorder_contacts().fold_authority,
        GlobularFoldAuthority::NonGlobularExtended
    );
}

#[test]
fn test_lane2_single_pass_populate_flags_preserves_unannotated_folded_vs_structured_asymmetry() {
    // Compact 60-aa core (atoms 0..60) plus 20-aa isolated extended tail (atoms 60..80)
    // with zero long-range contacts on the tail.
    let mut p3d = build_compact_lattice_cluster_3d(80);
    for (offset, atom) in p3d.atoms0[60..80].iter_mut().enumerate() {
        atom.ca = [120.0 + (offset as f32) * 3.8, 0.0, 0.0];
    }
    let proj = AtomConstructProjection::identity(80);
    let track = DisorderTemplateTrack::single_track(&p3d, &proj);

    // 1. Annotated PredictedPlddt (quality_q = 92): both FOLDED_3D and STRUCTURED_3D set on tail.
    let ctx_ann = Prepared3dDisorderContext::build(&p3d);
    assert_eq!(
        ctx_ann.fold_authority,
        GlobularFoldAuthority::GlobularCompact
    );
    let (is_ann, flags_ann) = populate_single_track_flags(track, ctx_ann, 80);
    assert!(is_ann);
    assert!(flags_ann[70].has(Residue3dFlags::FOLDED_3D));
    assert!(flags_ann[70].has(Residue3dFlags::STRUCTURED_3D));

    // 2. Unannotated quality track: FOLDED_3D remains set on >=4-aa modeled runs,
    //    whereas STRUCTURED_3D is set strictly by lr_atom_mask (false on isolated tail).
    p3d.resolved_3d.ensemble.state0.quality_q.clear();
    p3d.invalidate_derived_caches();
    let track_unann = DisorderTemplateTrack::single_track(&p3d, &proj);
    let ctx_unann = Prepared3dDisorderContext::build(&p3d);
    assert_eq!(
        ctx_unann.fold_authority,
        GlobularFoldAuthority::GlobularCompact
    );
    assert!(
        !ctx_unann.lr_atom_mask[70],
        "isolated tail residue 70 must have no long-range Cα contacts"
    );
    let (is_ann2, flags_unann) = populate_single_track_flags(track_unann, ctx_unann, 80);
    assert!(!is_ann2);
    assert!(flags_unann[10].has(Residue3dFlags::FOLDED_3D));
    assert!(flags_unann[10].has(Residue3dFlags::STRUCTURED_3D));
    assert!(flags_unann[70].has(Residue3dFlags::FOLDED_3D));
    assert!(
        !flags_unann[70].has(Residue3dFlags::STRUCTURED_3D),
        "Unannotated modeled run without long-range Cα contact must NOT set STRUCTURED_3D"
    );
}

#[test]
fn test_build_3d_structured_mask_matches_populate_single_track_flags_and_overlay_bit_for_bit() {
    let mut p3d = build_compact_lattice_cluster_3d(80);
    for (offset, atom) in p3d.atoms0[60..80].iter_mut().enumerate() {
        atom.ca = [120.0 + (offset as f32) * 3.8, 0.0, 0.0];
    }
    let proj = AtomConstructProjection::identity(80);
    let mut interchain = vec![false; 80];
    interchain[75] = true;

    // 1. Annotated track: exact bit parity with populate_single_track_flags + overlay.
    let track_ann = DisorderTemplateTrack::single_track(&p3d, &proj);
    let ctx_ann = Prepared3dDisorderContext::build(&p3d);
    let mask_ann =
        build_3d_structured_mask_with_ctx(80, track_ann, ctx_ann, &[], Some(&interchain));
    let (_, mut flags_ann) = populate_single_track_flags(track_ann, ctx_ann, 80);
    visit_3d_structured_overlay_positions(80, track_ann, &[], Some(&interchain), |q0| {
        flags_ann[q0].set(Residue3dFlags::STRUCTURED_3D);
    });
    let expected_ann: Vec<bool> = flags_ann
        .iter()
        .map(|f| f.has(Residue3dFlags::STRUCTURED_3D))
        .collect();
    assert_eq!(mask_ann, expected_ann);

    // 2. Unannotated track: exact bit parity (tail remains unstructured except interchain[75]).
    p3d.resolved_3d.ensemble.state0.quality_q.clear();
    p3d.invalidate_derived_caches();
    let track_unann = DisorderTemplateTrack::single_track(&p3d, &proj);
    let ctx_unann = Prepared3dDisorderContext::build(&p3d);
    let mask_unann =
        build_3d_structured_mask_with_ctx(80, track_unann, ctx_unann, &[], Some(&interchain));
    let (_, mut flags_unann) = populate_single_track_flags(track_unann, ctx_unann, 80);
    visit_3d_structured_overlay_positions(80, track_unann, &[], Some(&interchain), |q0| {
        flags_unann[q0].set(Residue3dFlags::STRUCTURED_3D);
    });
    let expected_unann: Vec<bool> = flags_unann
        .iter()
        .map(|f| f.has(Residue3dFlags::STRUCTURED_3D))
        .collect();
    assert_eq!(mask_unann, expected_unann);
    assert!(!mask_unann[70]);
    assert!(mask_unann[75]);

    // 3. Zero-length track returns empty mask cleanly.
    assert!(build_3d_structured_mask_with_ctx(0, track_unann, ctx_unann, &[], None).is_empty());
}

#[test]
fn apply_confirmed_3d_idr_spans_preserves_non_overlapping_fallback_1d() {
    let seq = vec![Residue::A; 100];
    let mut crop =
        pvault_core::biophysics::compute_soluble_core_crop(PolypeptideSlice::full_length(&seq));
    let mut fallback = TopologySpanDto {
        kind: TopologySpanKind::LowComplexityIdr,
        span: ConstructSpan1::from_raw_1based(1, 55).expect("span"),
        peak_score: 0.7,
        provenance: Some(pvault_core::biophysics::DisorderSpanProvenance::Fallback1d),
        oligomer_state: None,
        heptad_stutters: None,
    };
    fallback.provenance = Some(pvault_core::biophysics::DisorderSpanProvenance::Fallback1d);
    crop.topology_spans = vec![fallback];
    let mut confirmed_mask = vec![false; 100];
    confirmed_mask[75..100].fill(true);
    let confirmed = apply_confirmed_3d_idr_spans(&mut crop, &confirmed_mask);
    assert_eq!(
        confirmed,
        vec![ConstructSpan1::from_raw_1based(76, 100).expect("76..=100")]
    );
    let idr_spans: Vec<ConstructSpan1> = crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
        .map(|s| s.span)
        .collect();
    assert_eq!(
        idr_spans,
        vec![
            ConstructSpan1::from_raw_1based(1, 55).expect("1..=55"),
            ConstructSpan1::from_raw_1based(76, 100).expect("76..=100"),
        ]
    );
}
