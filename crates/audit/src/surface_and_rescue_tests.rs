use super::*;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_core::types::{
    CanonicalSpan0, ExperimentalResolution, PolymerGapRun, StructureSource, TaxId,
};
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_test_utils::parse_res;
use std::sync::Arc;

fn build_p3d_with_chain(
    acc: &str,
    seq: &str,
    span_start: u16,
    source: StructureSource,
    gap_runs: Vec<PolymerGapRun>,
    seqres_n_lead: u16,
    seqres_c_tail: u16,
) -> (
    tempfile::TempDir,
    Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    PrecomputedCluster3d,
) {
    let res = parse_res(seq);
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); res.len()];
    let atoms = synthesize_ideal_backbone(&res, &angles);
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).expect("valid torsion frame");
    frame.quality_q = vec![20; res.len()];
    frame.gap_runs = gap_runs;
    let len_u16 = u16::try_from(res.len()).expect("len u16");
    let span = CanonicalSpan0::from_raw(span_start, len_u16).expect("span");
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let mut w = StructureVaultWriter::new();
    w.add_chain(P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: Some("P01308".to_owned()),
        description: "Mature processed experimental chain".to_owned(),
        tax_id: TaxId::new(9606),
        residues: res.clone(),
        span,
        resolution: ExperimentalResolution::from_angstroms(1.4),
        source,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di: states_3di.clone(),
        state0_frame: frame.clone(),
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add chain");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("mature.p3d");
    w.finish(&path).expect("finish p3d");
    let reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&path).expect("open mmap"))
            .expect("open reader"),
    );
    let resolved = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
        source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
            chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
        },
        structure_source: Some(source),
        license: None,
        chain_residues: res.clone(),
        ensemble: pvault_storage::p3d::StoredEnsemble3D {
            state0: frame,
            variant_deltas: Vec::new(),
        },
        states_3di: Some(states_3di),
        span: Some(span),
        full_chain_len: Some(len_u16),
        termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead,
        seqres_c_tail,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(1.4),
        primary_accession: Some(acc.to_owned()),
        secondary_accession: Some("P01308".to_owned()),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
        ligand_contacts: Vec::new(),
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
    };
    let p3d = PrecomputedCluster3d::new(res, resolved, atoms);
    (dir, reader, p3d)
}

#[test]
fn mature_pdb_exempts_unsliced_1ben_a_and_b_with_nonzero_sifts_span_start() {
    const INS_A: &str = "GIVEQCCTSICSLYQLENYCN";
    const INS_B: &str = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
    let trunc_pdom = DomainCompleteness::TruncatedPdom {
        mapped_aa: 20,
        family_p10_aa: 30,
        family_p50_aa: 63,
        near_exact: true,
    };
    for (acc, seq, sifts_start) in [("1BEN_A", INS_A, 89u16), ("1BEN_B", INS_B, 24u16)] {
        let (_dir, reader, p3d) = build_p3d_with_chain(
            acc,
            seq,
            sifts_start,
            StructureSource::WwPdb,
            Vec::new(),
            0,
            0,
        );
        let q = parse_res(seq);
        let proj = AtomConstructProjection::build(&p3d, &q);
        assert_eq!(
            evaluate_mature_experimental_pdb_pdom_exemption(
                Some(reader.as_ref()),
                &p3d,
                &proj,
                &q,
                trunc_pdom,
                DomainCompleteness::Complete,
            ),
            MaturePdbExemptionVerdict::ExemptPrecursorPfam,
            "{acc} (span.start={sifts_start}) must exempt precursor-Pfam TruncatedPdom"
        );
    }
}

#[test]
fn mature_pdb_rejects_subsliced_window_afdb_low_id_interior_del_and_long_polymer() {
    const INS_B: &str = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT";
    let trunc_pdom = DomainCompleteness::TruncatedPdom {
        mapped_aa: 27,
        family_p10_aa: 30,
        family_p50_aa: 63,
        near_exact: true,
    };
    let (_dir, reader, mut p3d) = build_p3d_with_chain(
        "1BEN_B",
        INS_B,
        24,
        StructureSource::WwPdb,
        Vec::new(),
        0,
        0,
    );
    let q = parse_res(INS_B);
    let proj = AtomConstructProjection::build(&p3d, &q);

    // 1. Sub-sliced .p3d window (atoms0.len() < chain_entry.span_len) MUST reject
    let sliced_q = &q[2..26];
    let mut sliced_p3d = Arc::try_unwrap(crate::tests::fixtures::clone_p3d_for_test(&p3d))
        .ok()
        .expect("unique test clone");
    sliced_p3d.atoms0.truncate(24);
    sliced_p3d.resolved_3d.chain_residues.truncate(24);
    sliced_p3d.rep_residues.truncate(24);
    let sliced_proj = AtomConstructProjection::build(&sliced_p3d, sliced_q);
    assert_eq!(
        evaluate_mature_experimental_pdb_pdom_exemption(
            Some(reader.as_ref()),
            &sliced_p3d,
            &sliced_proj,
            sliced_q,
            trunc_pdom,
            DomainCompleteness::Complete,
        ),
        MaturePdbExemptionVerdict::NotEligible,
        "sub-sliced .p3d window must NEVER qualify for mature PDB exemption"
    );

    // 2. AFDB source MUST reject
    let (_dir_af, reader_af, p3d_af) = build_p3d_with_chain(
        "AF-P01308-F1",
        INS_B,
        24,
        StructureSource::AfdbSwissProt,
        Vec::new(),
        0,
        0,
    );
    let proj_af = AtomConstructProjection::build(&p3d_af, &q);
    assert_eq!(
        evaluate_mature_experimental_pdb_pdom_exemption(
            Some(reader_af.as_ref()),
            &p3d_af,
            &proj_af,
            &q,
            trunc_pdom,
            DomainCompleteness::Complete,
        ),
        MaturePdbExemptionVerdict::NotEligible
    );

    // 3. Window InteriorSseDeletion MUST reject
    assert_eq!(
        evaluate_mature_experimental_pdb_pdom_exemption(
            Some(reader.as_ref()),
            &p3d,
            &proj,
            &q,
            trunc_pdom,
            DomainCompleteness::InteriorSseDeletion {
                deleted_ss_aa: 8,
                deleted_run_aa: 8,
            },
        ),
        MaturePdbExemptionVerdict::NotEligible
    );

    // 4. < 95% query identity (2 mismatches out of 30 = 93.3%) MUST reject
    let mut q_mut = q.clone();
    q_mut[5] = Residue::A;
    q_mut[10] = Residue::A;
    let proj_mut = AtomConstructProjection::build(&p3d, &q_mut);
    assert_eq!(
        evaluate_mature_experimental_pdb_pdom_exemption(
            Some(reader.as_ref()),
            &p3d,
            &proj_mut,
            &q_mut,
            trunc_pdom,
            DomainCompleteness::Complete,
        ),
        MaturePdbExemptionVerdict::NotEligible
    );

    // 5. Real truncation (`pdb_polymer_len >= family_p50_aa` via seqres tail) MUST reject
    p3d.resolved_3d.seqres_c_tail = 40;
    assert_eq!(
        evaluate_mature_experimental_pdb_pdom_exemption(
            Some(reader.as_ref()),
            &p3d,
            &proj,
            &q,
            trunc_pdom,
            DomainCompleteness::Complete,
        ),
        MaturePdbExemptionVerdict::NotEligible
    );
}

#[test]
fn test_lane2_single_pass_append_untruncated_3d_cys_separates_disulfide_and_metal() {
    let local_residues = [
        Residue::A,
        Residue::C,
        Residue::A,
        Residue::C,
        Residue::A,
        Residue::C,
    ];
    let proj = AtomConstructProjection::identity(local_residues.len());
    let base_spot = pvault_3d::ResidueSpatialHotspot {
        residue_idx: 0,
        shannon_entropy_bits: 1.0,
        hse_up: 4,
        hse_down: 4,
        coord_8a: 6,
        coord_10a: 8,
        contact_entropy_8a: 1.0,
        quadrant: pvault_3d::HotspotQuadrant::SurfaceMutable,
        sap_8a: 0.0,
        cys_redox_state: None,
    };
    let mut per_res = vec![base_spot; local_residues.len()];
    per_res[1].cys_redox_state = Some(pvault_3d::CysRedoxState::DisulfideBridged);
    per_res[3].cys_redox_state = Some(pvault_3d::CysRedoxState::MetalCoordinated);
    per_res[5].cys_redox_state = Some(pvault_3d::CysRedoxState::ExposedFreeThiol);

    let mut disulfides = Vec::new();
    let mut redox = Vec::new();
    append_untruncated_3d_cys_with_map(
        &local_residues,
        &proj,
        &per_res,
        None,
        &mut disulfides,
        &mut redox,
    );
    assert_eq!(disulfides, vec![ConstructPos1::new(2).expect("pos2")]);
    assert_eq!(
        redox,
        vec![
            ConstructPos1::new(2).expect("pos2"),
            ConstructPos1::new(4).expect("pos4"),
        ]
    );
}

#[test]
fn tm_burial_ca_block_aabb_matches_linear_scan_large_gaps_and_nonfinite() {
    let n = 440usize;
    let mut atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
        .map(|i| {
            // Compact 3D helix-bundle / globular cloud so residues have varying 10 Å densities
            // across 28 16-residue CaBlockAabb blocks, including exact 10.0 Å boundary pairs.
            let angle = (i as f32) * 0.41;
            let ring = ((i % 22) as f32) * 2.6;
            let z = ((i / 22) as f32) * 4.2;
            let ca = [ring * angle.cos(), ring * angle.sin(), z];
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [ca[0] - 1.0, ca[1], ca[2]],
                ca,
                c: [ca[0] + 1.0, ca[1], ca[2]],
                o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
                cb: [ca[0], ca[1] + 1.5, ca[2]],
            }
        })
        .collect();
    // Inject an exact 10.0 Å neighbor pair, a NaN neighbor inside a finite block,
    // an +inf neighbor, and a NaN query atom inside the TM span.
    atoms[200].ca = [atoms[60].ca[0] + 10.0, atoms[60].ca[1], atoms[60].ca[2]];
    atoms[123].ca = [f32::NAN, 0.0, 0.0];
    atoms[255].ca = [f32::INFINITY, 1.0, 2.0];
    atoms[65].ca = [f32::NAN, f32::NAN, 0.0];

    let gap_runs = vec![pvault_3d::PolymerGapRun {
        atom_idx: 62,
        missing_residues: 5,
    }];
    let mut atom_tm_owner = vec![NON_TM_ATOM_OWNER; n];
    for slot in &mut atom_tm_owner[55..74] {
        *slot = 0;
    }
    for slot in &mut atom_tm_owner[140..160] {
        *slot = 1;
    }
    let mapped: Vec<usize> = (55..74).collect();
    let span = pvault_core::biophysics::TopologySpanDto {
        kind: pvault_core::biophysics::TopologySpanKind::TransmembraneHelix,
        span: ConstructSpan1::from_raw_1based(56, 74).expect("span"),
        peak_score: 1.8,
        provenance: None,
        heptad_stutters: None,
    };
    let blocks = pvault_3d::state3di::CaBlockAabb::from_points_with(&atoms, |a| a.ca);

    let linear = is_internal_tm_span_buried_in_globular_3d(
        n,
        0,
        span,
        &mapped,
        &Tm3dBurialEnv {
            atoms: &atoms,
            gap_runs: &gap_runs,
            atom_tm_owner: &atom_tm_owner,
            ca_blocks: None,
        },
    );
    let pruned = is_internal_tm_span_buried_in_globular_3d(
        n,
        0,
        span,
        &mapped,
        &Tm3dBurialEnv {
            atoms: &atoms,
            gap_runs: &gap_runs,
            atom_tm_owner: &atom_tm_owner,
            ca_blocks: Some(&blocks),
        },
    );
    assert_eq!(
        pruned, linear,
        "CaBlockAabb TM burial check must match brute-force scan exactly"
    );
}

#[test]
fn tm_burial_ca_block_aabb_preserves_fma_boundary_neighbor_at_threshold() {
    // Threshold-sensitive FMA (dist_sq) vs. non-FMA (CaBlockAabb::min_dist_sq_to_point)
    // regression test: dropping a single 10.0 Å boundary neighbor flips the >= 14.0 verdict
    // from true (266 / 19 == 14.0) to false (265 / 19 < 14.0).
    let n = 440usize;
    let mapped: Vec<usize> = (55..74).collect();
    let span = pvault_core::biophysics::TopologySpanDto {
        kind: pvault_core::biophysics::TopologySpanKind::TransmembraneHelix,
        span: ConstructSpan1::from_raw_1based(56, 74).expect("span"),
        peak_score: 1.8,
        provenance: None,
        heptad_stutters: None,
    };
    let origin = [0.0_f32, 0.0, 0.0];
    let cluster_b = [-1000.0_f32, -1000.0, -1000.0];
    let far = [2000.0_f32, 2000.0, 2000.0];
    let fma_boundary = [
        f32::from_bits(0x40b8_c075),
        f32::from_bits(0x40b8_c089),
        f32::from_bits(0x40b8_c09d),
    ];
    assert!(dist_sq(fma_boundary, origin) <= TM_3D_BURIAL_CA_RADIUS_SQ);
    let mk = |ca: [f32; 3]| pvault_3d::nerf::BackboneResidueAtoms {
        n: ca,
        ca,
        c: ca,
        o: ca,
        cb: ca,
    };
    let mut fma_atoms = vec![mk(far); n];
    // Isolate atom 55 at origin with 13 close neighbors (atoms 0..13) + 1 FMA-boundary
    // neighbor at atom 400 (isolated in block 25 = atoms 400..416), and give each of the
    // other 18 span atoms (56..74) its own isolated site with 14 close neighbors (atoms
    // 100..352). Total = 13 + 1 + 18 * 14 = 266 (266 / 19 == 14.0); without atom 400,
    // total = 265 (265 / 19 < 14.0).
    fma_atoms[55] = mk(origin);
    for slot in &mut fma_atoms[0..13] {
        *slot = mk([1.0, 0.0, 0.0]);
    }
    fma_atoms[400] = mk(fma_boundary);
    let mut next_nb = 100usize;
    for (idx, a_i) in (56..74).enumerate() {
        let base = [-500.0 - (idx as f32) * 50.0, cluster_b[1], cluster_b[2]];
        fma_atoms[a_i] = mk(base);
        for _ in 0..14 {
            fma_atoms[next_nb] = mk([base[0] + 1.0, base[1], base[2]]);
            next_nb += 1;
        }
    }
    let mut fma_owner = vec![NON_TM_ATOM_OWNER; n];
    for slot in &mut fma_owner[55..74] {
        *slot = 0;
    }
    let fma_blocks = pvault_3d::state3di::CaBlockAabb::from_points_with(&fma_atoms, |a| a.ca);
    assert!(
        fma_blocks[25].min_dist_sq_to_point(origin) > TM_3D_BURIAL_CA_RADIUS_SQ,
        "block 25 non-FMA min_dist_sq_to_point must exceed 100.0 to exercise FMA prune margin"
    );
    let fma_linear = is_internal_tm_span_buried_in_globular_3d(
        n,
        0,
        span,
        &mapped,
        &Tm3dBurialEnv {
            atoms: &fma_atoms,
            gap_runs: &[],
            atom_tm_owner: &fma_owner,
            ca_blocks: None,
        },
    );
    let fma_pruned = is_internal_tm_span_buried_in_globular_3d(
        n,
        0,
        span,
        &mapped,
        &Tm3dBurialEnv {
            atoms: &fma_atoms,
            gap_runs: &[],
            atom_tm_owner: &fma_owner,
            ca_blocks: Some(&fma_blocks),
        },
    );
    assert!(fma_linear, "266 / 19 == 14.0 must evaluate as buried");
    assert_eq!(
        fma_pruned, fma_linear,
        "FMA/non-FMA 2-ULP rounding must not flip 14.0 TM burial threshold"
    );
    // Removing the single FMA-boundary neighbor must flip the verdict to false (265 / 19 < 14.0).
    fma_atoms[400] = mk(far);
    let fma_blocks_without =
        pvault_3d::state3di::CaBlockAabb::from_points_with(&fma_atoms, |a| a.ca);
    assert!(
        !is_internal_tm_span_buried_in_globular_3d(
            n,
            0,
            span,
            &mapped,
            &Tm3dBurialEnv {
                atoms: &fma_atoms,
                gap_runs: &[],
                atom_tm_owner: &fma_owner,
                ca_blocks: Some(&fma_blocks_without),
            },
        ),
        "265 / 19 < 14.0 must evaluate as non-buried, confirming 1-neighbor sensitivity"
    );
}

fn make_projected_domain_for_site_track(
    seq: &str,
    source: StructureSource,
    quality_q: Vec<u8>,
    c_to_a: &[Option<usize>],
) -> crate::structural_model::ProjectedDomain3d {
    use pvault_core::types::{ConstructPos0, ModelAtomIdx0};
    let res = parse_res(seq);
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); res.len()];
    let atoms = synthesize_ideal_backbone(&res, &angles);
    let len_u16 = u16::try_from(res.len()).expect("len u16");
    let mut tpl = crate::tests::fixtures::build_synthetic_precomputed_3d(
        &res,
        atoms,
        Some(CanonicalSpan0::from_raw(0, len_u16).expect("span")),
    );
    tpl.resolved_3d.structure_source = Some(source);
    tpl.resolved_3d.ensemble.state0.quality_q = quality_q;
    let a_to_c: Vec<Option<ConstructPos0>> = (0..res.len())
        .map(|a| {
            c_to_a
                .iter()
                .position(|&m| m == Some(a))
                .and_then(|c| u16::try_from(c).ok())
                .and_then(ConstructPos0::new)
        })
        .collect();
    let c_to_a_typed: Vec<Option<ModelAtomIdx0>> = c_to_a
        .iter()
        .map(|opt| {
            opt.and_then(|a| u16::try_from(a).ok())
                .and_then(ModelAtomIdx0::new)
        })
        .collect();
    let projection = crate::projection::AtomConstructProjection {
        atom_to_construct: a_to_c,
        construct_to_atom: c_to_a_typed,
        is_identity: false,
        template_gap_runs: Vec::new(),
    };
    let residue_map = crate::structural_model::DomainResidueMap::contiguous(0, res.len());
    let modality = crate::structural_model::Domain3dModality::classify_with_fold(
        tpl.resolved_3d.structure_source,
        tpl.resolved_3d.resolution_angstroms,
        false,
        pvault_3d::GlobularFoldAuthority::GlobularCompact,
    );
    crate::structural_model::ProjectedDomain3d {
        topology: crate::structural_model::DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(1, len_u16).expect("span"),
        ),
        residue_map,
        template: Arc::new(tpl),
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
fn wave2_req4_ordered_3d_clears_1d_idr_tag_while_low_plddt_and_unmodeled_retain_idr() {
    use pvault_core::biophysics::{TopologySpanDto, TopologySpanKind};
    use pvault_core::epistasis::Site1dFlags;

    let seq = "GGGGGGGGGGGGGGGGGGGG"; // 20-aa low-complexity span
    let res = parse_res(seq);
    let idr_spans = vec![TopologySpanDto {
        kind: TopologySpanKind::LowComplexityIdr,
        span: ConstructSpan1::from_raw_1based(1, 20).expect("span"),
        peak_score: 0.9,
        provenance: None,
        heptad_stutters: None,
    }];
    let mut vep_cache = crate::chain_eval::pvvep::ChainVepCache::default();

    // 1. No-3D fallback retains 1D IDR flag everywhere.
    let track_no3d = build_per_residue_3d_site_track::<LocalP3dMmapStorage>(
        None,
        &SiteTrackInputs {
            construct_residues: &res,
            topology_spans: &idr_spans,
            domains: &[],
            verified_3d_cofactors: &[],
            disulfide_bonded_cys_1based: &[],
            intrachain_disulfide_pairs: &[],
            metal_coordinated_residues_1based: &[],
            mode: SiteTrackBuildMode::FullBatch,
        },
        &mut vep_cache,
    );
    assert!(track_no3d.entries[5].flags.contains(Site1dFlags::IDR));

    // 2. Experimental ordered 3D clears IDR on mapped atoms, retains IDR on unmodeled pos 15..20.
    let c_to_a_exp: Vec<Option<usize>> = (0..20).map(|i| (i < 15).then_some(i)).collect();
    let dom_exp = make_projected_domain_for_site_track(
        seq,
        StructureSource::WwPdb,
        vec![20; 20],
        &c_to_a_exp,
    );
    let track_exp = build_per_residue_3d_site_track::<LocalP3dMmapStorage>(
        None,
        &SiteTrackInputs {
            construct_residues: &res,
            topology_spans: &idr_spans,
            domains: std::slice::from_ref(&dom_exp),
            verified_3d_cofactors: &[],
            disulfide_bonded_cys_1based: &[],
            intrachain_disulfide_pairs: &[],
            metal_coordinated_residues_1based: &[],
            mode: SiteTrackBuildMode::FullBatch,
        },
        &mut vep_cache,
    );
    assert!(
        !track_exp.entries[5].flags.contains(Site1dFlags::IDR),
        "ordered experimental 3D residue must NOT carry 1D idr tag"
    );
    assert!(
        track_exp.entries[17].flags.contains(Site1dFlags::IDR),
        "unmodeled residue outside experimental 3D projection must retain 1D idr tag"
    );

    // 3. Predicted AlphaFoldDB: pLDDT >= 70 clears IDR; pLDDT < 70 retains IDR.
    let mut q_af = vec![90u8; 20];
    for slot in &mut q_af[10..20] {
        *slot = 45;
    }
    let c_to_a_af: Vec<Option<usize>> = (0..20).map(Some).collect();
    let dom_af =
        make_projected_domain_for_site_track(seq, StructureSource::AfdbSwissProt, q_af, &c_to_a_af);
    let track_af = build_per_residue_3d_site_track::<LocalP3dMmapStorage>(
        None,
        &SiteTrackInputs {
            construct_residues: &res,
            topology_spans: &idr_spans,
            domains: std::slice::from_ref(&dom_af),
            verified_3d_cofactors: &[],
            disulfide_bonded_cys_1based: &[],
            intrachain_disulfide_pairs: &[],
            metal_coordinated_residues_1based: &[],
            mode: SiteTrackBuildMode::FullBatch,
        },
        &mut vep_cache,
    );
    assert!(
        !track_af.entries[4].flags.contains(Site1dFlags::IDR),
        "pLDDT >= 70 modeled residue must NOT carry 1D idr tag"
    );
    assert!(
        track_af.entries[14].flags.contains(Site1dFlags::IDR),
        "pLDDT < 70 disordered modeled residue must retain 1D idr tag"
    );
}

fn make_lane_f_afdb_p3d(
    seq_str: &str,
    source: StructureSource,
    mean_plddt: Option<u8>,
    span_start: u16,
    seqres_c_tail: u16,
) -> PrecomputedCluster3d {
    let (_dir, _reader, mut p3d) = build_p3d_with_chain(
        "AF-A0A1H8T0G2-F1",
        seq_str,
        span_start,
        source,
        Vec::new(),
        0,
        seqres_c_tail,
    );
    p3d.resolved_3d.mean_plddt = mean_plddt;
    p3d.resolved_3d.mean_b_factor = None;
    p3d
}

fn lane_f_seq_str(len: usize) -> String {
    const AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
    (0..len).map(|i| AA[(i * 7 + 3) % 20] as char).collect()
}

fn eval_lane_f_afdb_exemption(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    proj_cov: crate::projection::ProjectedIdentityCoverage,
    win_slice: &[Residue],
    is_composite_windows: bool,
    pdom_missing_vs_canon_aa: Option<u16>,
    current_completeness: DomainCompleteness,
) -> IntactAfdbPdomExemptionVerdict {
    evaluate_intact_curated_afdb_pdom_exemption(&IntactAfdbPdomExemptionInput {
        p3d,
        modality: Domain3dModality::PredictedApo {
            fold: GlobularFoldAuthority::GlobularCompact,
        },
        proj,
        proj_cov,
        win_slice,
        is_composite_windows,
        pdom_missing_vs_canon_aa,
        current_completeness,
        window_completeness: DomainCompleteness::Complete,
    })
}

#[test]
fn lane_f_inv_f1_intact_curated_afdb_pdom_exemption_and_negative_controls() {
    let full_str = lane_f_seq_str(355);
    let full_seq = parse_res(&full_str);
    let trunc_a0a1 = DomainCompleteness::TruncatedPdom {
        mapped_aa: 298,
        family_p50_aa: 417,
        family_p10_aa: 311,
        near_exact: true,
    };
    let proj_full = AtomConstructProjection::identity(355);
    let cov_full = crate::projection::ProjectedIdentityCoverage {
        aligned_pairs: 355,
        exact_matches: 355,
        pct_id_1d: 100,
        raw_cov_pct: 100,
        mature_cov_pct: 100,
    };

    // 1. Positive control: intact 355 aa A0A1H8T0G2 AfdbProteome (pLDDT 93, 298/417 = 71.5%)
    let p3d_intact = make_lane_f_afdb_p3d(&full_str, StructureSource::AfdbProteome, Some(93), 0, 0);
    assert_eq!(
        eval_lane_f_afdb_exemption(
            &p3d_intact,
            &proj_full,
            cov_full,
            &full_seq,
            false,
            Some(0),
            trunc_a0a1
        ),
        IntactAfdbPdomExemptionVerdict::ExemptIntactFullLengthPredicted
    );

    // 2. Negative controls: < 50% partial-ORF fragment (120/417) and missing >= 15 aa
    let trunc_half = DomainCompleteness::TruncatedPdom {
        mapped_aa: 120,
        family_p50_aa: 417,
        family_p10_aa: 311,
        near_exact: true,
    };
    assert_eq!(
        eval_lane_f_afdb_exemption(
            &p3d_intact,
            &proj_full,
            cov_full,
            &full_seq,
            false,
            Some(0),
            trunc_half
        ),
        IntactAfdbPdomExemptionVerdict::NotEligible
    );
    assert_eq!(
        eval_lane_f_afdb_exemption(
            &p3d_intact,
            &proj_full,
            cov_full,
            &full_seq,
            false,
            Some(20),
            trunc_a0a1
        ),
        IntactAfdbPdomExemptionVerdict::NotEligible
    );

    // 3. Negative controls: Custom / AlphaFold3 / low-pLDDT / sliced / seqres tail / composite
    for (src, plddt, span_start, seqres_tail, composite) in [
        (StructureSource::Custom, Some(93), 0, 0, false),
        (StructureSource::AlphaFold3, Some(93), 0, 0, false),
        (StructureSource::AfdbProteome, Some(65), 0, 0, false),
        (StructureSource::AfdbProteome, Some(93), 20, 0, false),
        (StructureSource::AfdbProteome, Some(93), 0, 30, false),
        (StructureSource::AfdbProteome, Some(93), 0, 0, true),
    ] {
        let p3d_bad = make_lane_f_afdb_p3d(&full_str, src, plddt, span_start, seqres_tail);
        assert_eq!(
            eval_lane_f_afdb_exemption(
                &p3d_bad,
                &proj_full,
                cov_full,
                &full_seq,
                composite,
                Some(0),
                trunc_a0a1
            ),
            IntactAfdbPdomExemptionVerdict::NotEligible
        );
    }
}

#[test]
fn lane_f_inv_f1_intact_curated_afdb_pdom_exemption_rejects_excised_gfp() {
    let trunc_a0a1 = DomainCompleteness::TruncatedPdom {
        mapped_aa: 298,
        family_p50_aa: 417,
        family_p10_aa: 311,
        near_exact: true,
    };
    let gfp_str = lane_f_seq_str(238);
    let gfp_full = parse_res(&gfp_str);
    let gfp_excised = &gfp_full[..120];
    let p3d_gfp = make_lane_f_afdb_p3d(&gfp_str, StructureSource::AfdbSwissProt, Some(95), 0, 0);
    let proj_gfp = AtomConstructProjection::build(&p3d_gfp, gfp_excised);
    let cov_gfp = crate::projection::ProjectedIdentityCoverage {
        aligned_pairs: 120,
        exact_matches: 120,
        pct_id_1d: 100,
        raw_cov_pct: 100,
        mature_cov_pct: 100,
    };
    assert_eq!(
        eval_lane_f_afdb_exemption(
            &p3d_gfp,
            &proj_gfp,
            cov_gfp,
            gfp_excised,
            false,
            Some(0),
            trunc_a0a1
        ),
        IntactAfdbPdomExemptionVerdict::NotEligible
    );
}

fn build_redox_switch_znf_afdb_p3d(seq: &[Residue]) -> Arc<PrecomputedCluster3d> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
    use pvault_3d::sidechain::try_reconstruct_cys_sg_from_frame;

    let n = seq.len();
    let mut atoms: Vec<BackboneResidueAtoms> = (0..n)
        .map(|i| {
            let x = 50.0 + (i as f32) * 3.8;
            BackboneResidueAtoms {
                n: [x - 1.2, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.2, 0.0, 0.0],
                o: [x + 1.2, 1.2, 0.0],
                cb: [x, 1.52, 0.0],
            }
        })
        .collect();
    let bb10 = BackboneResidueAtoms {
        n: [-1.2, 0.0, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [1.2, 0.0, 0.0],
        o: [1.2, 1.2, 0.0],
        cb: [0.0, 1.52, 0.0],
    };
    let cys_chi = [-1.05_f32, f32::NAN, f32::NAN, f32::NAN];
    let tf10 = AnchoredTorsionFrame::from_cartesian(&[Residue::C], &[bb10], Some(&[cys_chi]))
        .expect("tf10");
    let sg10 = try_reconstruct_cys_sg_from_frame(&bb10, &tf10, 1, 0).expect("sg10");
    let bb13_base = BackboneResidueAtoms {
        n: [1.2, 5.2, 0.0],
        ca: [0.0, 5.2, 0.0],
        c: [-1.2, 5.2, 0.0],
        o: [-1.2, 4.0, 0.0],
        cb: [0.0, 3.68, 0.0],
    };
    let tf13 = AnchoredTorsionFrame::from_cartesian(&[Residue::C], &[bb13_base], Some(&[cys_chi]))
        .expect("tf13");
    let sg13_raw = try_reconstruct_cys_sg_from_frame(&bb13_base, &tf13, 1, 0).expect("sg13");
    let shift = [
        sg10[0] - sg13_raw[0],
        sg10[1] + 2.03 - sg13_raw[1],
        sg10[2] - sg13_raw[2],
    ];
    let tr = |v: [f32; 3]| [v[0] + shift[0], v[1] + shift[1], v[2] + shift[2]];
    atoms[10] = bb10;
    atoms[13] = BackboneResidueAtoms {
        n: tr(bb13_base.n),
        ca: tr(bb13_base.ca),
        c: tr(bb13_base.c),
        o: tr(bb13_base.o),
        cb: tr(bb13_base.cb),
    };
    atoms[25] = BackboneResidueAtoms {
        n: [5.5, 1.0, 0.0],
        ca: [6.7, 1.0, 0.0],
        c: [7.9, 1.0, 0.0],
        o: [7.9, 2.2, 0.0],
        cb: [6.7, 2.52, 0.0],
    };
    atoms[28] = BackboneResidueAtoms {
        n: [-7.9, 1.0, 0.0],
        ca: [-6.7, 1.0, 0.0],
        c: [-5.5, 1.0, 0.0],
        o: [-5.5, 2.2, 0.0],
        cb: [-6.7, 2.52, 0.0],
    };

    let chis = vec![cys_chi; n];
    let frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, Some(&chis)).expect("frame");
    let mut p3d = crate::tests::fixtures::build_synthetic_precomputed_3d(seq, atoms, None);
    p3d.resolved_3d.structure_source = Some(StructureSource::AfdbSwissProt);
    p3d.resolved_3d.ensemble.state0 = frame;
    p3d.resolved_3d.ensemble.state0.quality_q = vec![95u8; n];
    Arc::new(p3d)
}

#[test]
fn d2_h2_redox_switch_znf_covalent_disulfide_never_overwritten_by_apo_znf_mask() {
    let n = 45usize;
    let n_u16 = u16::try_from(n).expect("n fits u16");
    let mut seq = vec![Residue::A; n];
    for &idx in &[10usize, 13, 25, 28] {
        seq[idx] = Residue::C;
    }
    let p3d_arc = build_redox_switch_znf_afdb_p3d(&seq);
    let dom = AdmittedDomainTemplate {
        topology: crate::structural_model::DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(1, n_u16).expect("dom span"),
        ),
        p3d: Arc::clone(&p3d_arc),
        proj: AtomConstructProjection::identity(n),
        residue_map: DomainResidueMap::identity(n),
        modality: Domain3dModality::classify(p3d_arc.as_ref(), false),
        from_primary_spine: true,
        surface_eligible: true,
        evo: None,
        holo: None,
        provenance_segments: Vec::new(),
    };
    assert_eq!(
        dom.modality.disulfide_authority(),
        DisulfideAuthority::ApoPredictedMaskZnfPfam
    );

    let spine = PrecomputedChainSpine::empty_short_circuit(n);
    let excised = vec![false; n];
    let membrane_tm = vec![false; n];
    let znf_domain = crate::linkers_orthologs::LabeledDomainSpan {
        span: ConstructSpan1::from_raw_1based(5, 35).expect("znf span"),
        family_name: Some("zf-C2H2 (PF00096)".to_owned()),
        canonical_len_bounds: Some((30, 30)),
    };
    let shared = UnifiedWindowEvalShared {
        construct_residues: &seq,
        spine: &spine,
        full_excised_mask: &excised,
        full_membrane_tm_mask: &membrane_tm,
        labeled_domains: &[znf_domain],
        pdom_bounds: PdomBoundsPresence::Absent,
        pdom_missing_vs_canon_aa: None,
        is_composite_windows: false,
        is_parent_anchored: false,
        explicit_parent_residues: None,
    };
    let mut znf_suppressed = Vec::new();
    let out = run_domain_window_hse_sap(&dom, &seq, &shared, None, &mut znf_suppressed);
    assert!(
        znf_suppressed.is_empty(),
        "covalent 2.03 A SG-SG disulfide Cys10/Cys13 must NOT be overwritten by apo ZnF mask: {znf_suppressed:?}"
    );
    assert_eq!(
        out.per_res[10].cys_redox_state,
        Some(pvault_3d::CysRedoxState::DisulfideBridged),
        "Cys10 must be classified as DisulfideBridged"
    );
    assert_eq!(
        out.per_res[13].cys_redox_state,
        Some(pvault_3d::CysRedoxState::DisulfideBridged),
        "Cys13 must be classified as DisulfideBridged"
    );
}
