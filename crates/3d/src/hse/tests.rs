use super::exposure::{
    ResidueHseFrame, accumulate_entropy_8a_pair, accumulate_hse_and_coord_8a_mapped,
    accumulate_hse_and_coord_8a_unmapped, accumulate_hse_span_with_hook, init_entropy_mapping,
};
use super::*;
use crate::nerf::{BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_core::types::Residue;
use std::f32::consts::PI;

#[test]
fn test_hotspot_quadrant_uses_3d_pooled_8a_with_isolated_1d_fallback() {
    let len = 24usize;
    let seq = vec![Residue::A; len];
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); len];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);

    let last = &mut atoms[len - 1];
    for pt in [
        &mut last.n,
        &mut last.ca,
        &mut last.c,
        &mut last.o,
        &mut last.cb,
    ] {
        pt[0] += 100.0;
        pt[1] += 100.0;
        pt[2] += 100.0;
    }

    let mut entropies = vec![0.20f32; len];
    entropies[5] = 1.65;
    entropies[len - 1] = 0.40;

    let (hotspots, _) = compute_spatial_conservation_and_hse(&atoms, Some(&entropies));
    let res5 = &hotspots[5];
    assert!(res5.coord_8a > 0);
    assert!(res5.shannon_entropy_bits > HOTSPOT_ENTROPY_THRESHOLD_BITS);
    assert!(res5.contact_entropy_8a <= HOTSPOT_ENTROPY_THRESHOLD_BITS);
    assert_eq!(res5.quadrant, HotspotQuadrant::SurfaceHotspot);

    let isolated = &hotspots[len - 1];
    assert_eq!(isolated.coord_8a, 0);
    assert_eq!(isolated.quadrant, HotspotQuadrant::SurfaceHotspot);
}

#[test]
fn test_disulfide_vs_exposed_free_cys_and_sap8a_patches() {
    let mut seq = vec![Residue::I; 18];
    seq[1] = Residue::C;
    seq[6] = Residue::C;
    seq[10] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    // Pack the second 9-residue helical half parallel to the first (`+6.5 A` in Y) so globular `up + down >= 10`
    for j in 9..18 {
        let r = atoms[j - 9];
        atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 6.5, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 6.5, r.ca[2]],
            c: [r.c[0], r.c[1] + 6.5, r.c[2]],
            o: [r.o[0], r.o[1] + 6.5, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 6.5, r.cb[2]],
        };
    }
    // Bring Cys 2 (idx 1) and Cys 7 (idx 6) within 3.8 A C_beta distance to form a disulfide bridge
    atoms[6].cb = [atoms[1].cb[0] + 3.6, atoms[1].cb[1], atoms[1].cb[2]];
    atoms[6].ca = [atoms[1].ca[0] + 5.2, atoms[1].ca[1], atoms[1].ca[2]];

    let (hotspots, summary) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert_eq!(summary.disulfide_pairs.len(), 1);
    assert_eq!(summary.disulfide_pairs[0].res_i_1based.get(), 2);
    assert_eq!(summary.disulfide_pairs[0].res_j_1based.get(), 7);
    assert_eq!(
        hotspots[1].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[6].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(summary.exposed_free_cysteines.len(), 1);
    assert_eq!(summary.exposed_free_cysteines[0].residue_1based.get(), 11);
    assert_eq!(
        hotspots[10].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol)
    );
    assert!(summary.max_sap_8a > SAP_8A_PATCH_THRESHOLD);
    assert!(!summary.surface_aggregation_patches.is_empty());
}

#[test]
fn test_hse_block_aabb_bit_exact_equivalence_across_lengths() {
    for len in [0usize, 1, 15, 16, 17, 47, 48, 49, 128, 393] {
        let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
        let angles: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "test length <= 393 fits in f32")]
                let fi = i as f32;
                (
                    -1.05 + (fi * 0.03).sin() * 0.25,
                    -0.78 + (fi * 0.03).cos() * 0.25,
                    PI,
                )
            })
            .collect();
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let entropies: Vec<f32> = (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "test length <= 393 fits in f32")]
                let fi = i as f32;
                0.35 + (fi * 0.17).sin().abs() * 2.2
            })
            .collect();

        // Unmapped path equivalence against full-span reference
        let mut frames_pruned: Vec<ResidueHseFrame> = (0..len)
            .map(|i| ResidueHseFrame {
                ca: atoms[i].ca,
                unit_dir: compute_outward_sidechain_unit_vector(&atoms, i),
                up: 0,
                down: 0,
                c8: 0,
            })
            .collect();
        let mut frames_ref = frames_pruned.clone();
        accumulate_hse_and_coord_8a_unmapped(&mut frames_pruned);
        for i in 0..len {
            let (head, tail) = frames_ref.split_at_mut(i + 1);
            accumulate_hse_span_with_hook(i, i + 1, &mut head[i], tail, &mut |_, _, _, _, _| {});
        }
        for i in 0..len {
            assert_eq!(frames_pruned[i].up, frames_ref[i].up);
            assert_eq!(frames_pruned[i].down, frames_ref[i].down);
            assert_eq!(frames_pruned[i].c8, frames_ref[i].c8);
        }

        // Mapped path bit-for-bit IEEE-754 equivalence
        let mut frames_mapped_pruned: Vec<ResidueHseFrame> = (0..len)
            .map(|i| ResidueHseFrame {
                ca: atoms[i].ca,
                unit_dir: compute_outward_sidechain_unit_vector(&atoms, i),
                up: 0,
                down: 0,
                c8: 0,
            })
            .collect();
        let mut frames_mapped_ref = frames_mapped_pruned.clone();
        let mut map_pruned = init_entropy_mapping(len, Some(&entropies));
        let mut map_ref = init_entropy_mapping(len, Some(&entropies));
        let (m_num_p, m_w_p) =
            accumulate_hse_and_coord_8a_mapped(&mut frames_mapped_pruned, &mut map_pruned);
        let mut moran_ref = (0.0f32, 0.0f32);
        for i in 0..len {
            let (head, tail) = frames_mapped_ref.split_at_mut(i + 1);
            accumulate_hse_span_with_hook(
                i,
                i + 1,
                &mut head[i],
                tail,
                &mut |idx_i, idx_j, d_sq, _, _| {
                    accumulate_entropy_8a_pair(idx_i, idx_j, d_sq, &mut map_ref, &mut moran_ref);
                },
            );
        }
        assert_eq!(m_num_p.to_bits(), moran_ref.0.to_bits());
        assert_eq!(m_w_p.to_bits(), moran_ref.1.to_bits());
        for i in 0..len {
            assert_eq!(frames_mapped_pruned[i].up, frames_mapped_ref[i].up);
            assert_eq!(frames_mapped_pruned[i].down, frames_mapped_ref[i].down);
            assert_eq!(frames_mapped_pruned[i].c8, frames_mapped_ref[i].c8);
            assert_eq!(
                map_pruned.weighted_h_sum[i].to_bits(),
                map_ref.weighted_h_sum[i].to_bits()
            );
            assert_eq!(
                map_pruned.weight_sum[i].to_bits(),
                map_ref.weight_sum[i].to_bits()
            );
        }
    }
}

#[test]
fn test_e16_pross_surface_rescue_guards() {
    // E16 PROSS surface solubilization: packed 16-aa Ile two-helix bundle (`up + down >= 10`) with polar homolog tolerance
    let seq_pross = vec![Residue::I; 16];
    let angles_pross = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq_pross.len()];
    let mut atoms_pross = synthesize_ideal_backbone(&seq_pross, &angles_pross);
    for j in 8..16 {
        let r = atoms_pross[j - 8];
        atoms_pross[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 6.5, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 6.5, r.ca[2]],
            c: [r.c[0], r.c[1] + 6.5, r.ca[2]],
            o: [r.o[0], r.o[1] + 6.5, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 6.5, r.cb[2]],
        };
    }
    let (hotspots, _) =
        compute_spatial_conservation_hse_and_sap(&atoms_pross, Some(&seq_pross), None);

    let mut priors: Vec<ResidueEvolutionaryPrior> = (0..16)
        .map(|i| {
            let mut aa_log2_odds = [-2.0f32; 20];
            let mut aa_freq_pct = [0u8; 20];
            aa_log2_odds[Residue::E.as_usize()] = 1.45;
            aa_freq_pct[Residue::E.as_usize()] = 28;
            aa_log2_odds[Residue::K.as_usize()] = 0.85;
            aa_freq_pct[Residue::K.as_usize()] = 14;
            ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
                wt_residue: Residue::I,
                aa_log2_odds,
                aa_freq_pct,
                shannon_entropy_bits: 1.65,
                occupancy: 0.92,
                is_protected_site: false,
                has_msa_coverage: true,
            }
        })
        .collect();
    priors[0].is_protected_site = true;
    priors[1].occupancy = 0.50;

    let mutations = propose_pross_surface_rescue(&hotspots, &priors);
    assert!(!mutations.is_empty());
    assert!(mutations.len() <= MAX_REPORTED_PROSS_MUTATIONS);
    for m in &mutations {
        assert!(
            m.position_1based.get() >= 3,
            "protected or low-occupancy sites must be excluded"
        );
        assert_eq!(m.wt_aa, 'I');
        assert_eq!(m.target_aa, 'E');
        assert!(m.predicted_delta_sap_8a <= -0.15);
        assert!(m.pssm_log2_odds >= 0.0);
        assert!(m.homolog_freq_pct >= 5);
    }
}

#[test]
fn test_e18_serp_crystallization_patches_guards() {
    // E18 SERP surface-entropy reduction: extended coil with K/E/Q motif at surface-exposed loop
    let seq_serp = vec![
        Residue::G,
        Residue::K,
        Residue::E,
        Residue::K,
        Residue::Q,
        Residue::G,
        Residue::A,
        Residue::G,
    ];
    // Extended coil angles (phi = -120 deg, psi = +120 deg) so C_alpha(i)..C_alpha(i+3) > 8 A (not an alpha-helix)
    let angles_serp = vec![(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); seq_serp.len()];
    let atoms_serp = synthesize_ideal_backbone(&seq_serp, &angles_serp);
    let (hotspots_serp, _) =
        compute_spatial_conservation_hse_and_sap(&atoms_serp, Some(&seq_serp), None);
    let priors_serp: Vec<ResidueEvolutionaryPrior> = seq_serp
        .iter()
        .enumerate()
        .map(|(i, &wt)| ResidueEvolutionaryPrior {
            construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
            wt_residue: wt,
            aa_log2_odds: [0.5; 20],
            aa_freq_pct: [12; 20],
            shannon_entropy_bits: 1.85,
            occupancy: 0.90,
            is_protected_site: false,
            has_msa_coverage: true,
        })
        .collect();

    let patches = detect_serp_crystallization_patches(
        &atoms_serp,
        &hotspots_serp,
        &priors_serp,
        PerResidue3dQuality::Unannotated,
    );
    assert_eq!(patches.len(), 1);
    assert!(!patches[0].trevino_solubility_guarded);
    assert!(
        patches[0]
            .suggested_substitutions
            .iter()
            .all(|s| s.ends_with('A'))
    );

    // Now test Trevino-Derewenda solubility guard when local SAP-8A is elevated (>= 0.80):
    // Glu (E) is preserved and Lys/Gln (K/Q) are mutated to polar Ser/Thr instead of Ala
    let mut hotspots_hydro = hotspots_serp.clone();
    for h in &mut hotspots_hydro {
        h.sap_8a = 0.95;
    }
    let guarded_patches = detect_serp_crystallization_patches(
        &atoms_serp,
        &hotspots_hydro,
        &priors_serp,
        PerResidue3dQuality::Unannotated,
    );
    assert_eq!(guarded_patches.len(), 1);
    assert!(guarded_patches[0].trevino_solubility_guarded);
    for mut_code in &guarded_patches[0].suggested_substitutions {
        assert!(
            !mut_code.starts_with('E'),
            "Solubilizing Glu must be preserved when trevino_solubility_guarded is true: {mut_code}"
        );
        assert!(
            mut_code.ends_with('S') || mut_code.ends_with('T'),
            "Guarded K/Q substitutions must use polar S/T instead of A: {mut_code}"
        );
    }
}

#[test]
fn test_rm116_electrostatic_patches_dipole_propka_3d_and_interface_masking() {
    assert_eq!(std::mem::size_of::<ElectrostaticPatchPolarity>(), 1);
    assert_eq!(std::mem::size_of::<Option<ElectrostaticPatchPolarity>>(), 1);

    // Build a 34-residue alpha-helix with 5-aa flanking caps so the N-side basic cluster (KKKKK,
    // indices 5..10), central hydrophobic core (I*14, indices 10..24), and C-side acidic cluster
    // (EEEEE, indices 24..29) all sit in folded globular coordination (`coord_10a >= 10`).
    let mut seq = vec![Residue::A; 34];
    for r in &mut seq[5..10] {
        *r = Residue::K;
    }
    for r in &mut seq[10..24] {
        *r = Residue::I;
    }
    for r in &mut seq[24..29] {
        *r = Residue::E;
    }
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);

    let (_, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    });
    assert!(
        !summary.electrostatic_patches.is_empty(),
        "Clustered K/E ends should produce electrostatic surface patches"
    );
    assert!(
        summary
            .electrostatic_patches
            .iter()
            .any(|p| p.polarity == ElectrostaticPatchPolarity::Positive)
    );
    assert!(
        summary
            .electrostatic_patches
            .iter()
            .any(|p| p.polarity == ElectrostaticPatchPolarity::Negative)
    );
    assert!(
        summary.dipole_moment_debye > 100.0,
        "Opposite charge clusters at helix termini must produce a large 3D dipole: {}",
        summary.dipole_moment_debye
    );
    assert!(summary.high_viscosity_dipole_risk);
    assert!(summary.isoelectric_point_3d.is_some());

    // Verify quaternary interface mask suppresses SAP-8A patches on masked residues
    let mut mask = vec![false; seq.len()];
    for m in &mut mask[10..24] {
        *m = true;
    }
    let (_, masked_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quaternary_interface_mask: Some(&mask),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(masked_summary.protected_interface_residues_count, 14);
    assert!(
        masked_summary.surface_aggregation_patches.is_empty(),
        "All hydrophobic Ile residues were masked as quaternary interface, so 0 SAP patches should be emitted"
    );

    // Verify mark_interchain_3d_interface_pair marks close inter-chain contacts
    let mut mask_a = vec![false; atoms.len()];
    let mut mask_b = vec![false; atoms.len()];
    let mut atoms_b = atoms.clone();
    for a in &mut atoms_b {
        a.ca[0] += 6.0;
        a.cb[0] += 6.0;
    }
    mark_interchain_3d_interface_pair(&atoms, &mut mask_a, &atoms_b, &mut mask_b);
    assert!(mask_a.iter().any(|&b| b));
    assert!(mask_b.iter().any(|&b| b));
}

#[test]
fn test_nerf_orientation_gated_disulfide_vs_diverging_strands_cxxc_and_tm_mask() {
    let mut seq = vec![Residue::A; 16];
    seq[1] = Residue::C;
    seq[8] = Residue::C;
    seq[11] = Residue::C;
    seq[14] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);

    // Case 1: Convergent NeRF-reconstructed disulfide at |i - j| = 7 (idx 1 & 8),
    // d(CA) = 5.60 A, d(CB) = 5.19 A (< d(CA) + 0.30 A), with C_alpha->C_beta vectors pointing toward each other
    atoms[1].ca = [0.0, 0.0, 0.0];
    atoms[1].cb = [0.205, 1.50, 0.0];
    atoms[8].ca = [5.60, 0.0, 0.0];
    atoms[8].cb = [5.395, 1.50, 0.0];

    // Case 2: CXXC metal motif (|11 - 14| = 3) with d(CB) = 4.45 A (> 4.20 A short-sep cutoff) must NOT pair
    atoms[11].ca = [20.0, 0.0, 0.0];
    atoms[11].cb = [20.2, 1.50, 0.0];
    atoms[14].ca = [24.85, 0.0, 0.0];
    atoms[14].cb = [24.65, 1.50, 0.0];

    let mut interface_mask = vec![false; seq.len()];
    interface_mask[14] = true; // Mask Cys15 as quaternary interface residue

    let (hotspots, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quaternary_interface_mask: Some(&interface_mask),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(summary.disulfide_pairs.len(), 1);
    assert_eq!(summary.disulfide_pairs[0].res_i_1based.get(), 2);
    assert_eq!(summary.disulfide_pairs[0].res_j_1based.get(), 9);
    assert_eq!(
        hotspots[1].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[8].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[14].cys_redox_state,
        Some(CysRedoxState::BuriedFreeThiol),
        "Quaternary-interface-masked cysteine must be classified as BuriedFreeThiol, not ExposedFreeThiol"
    );
    assert!(
        !summary
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 15)
    );

    // Case 2b: topology_exclude_mask excludes Cys BEFORE pairing, leaves cys_redox_state = None,
    // does not increment buried_free_cysteines_count or protected_interface_residues_count
    let mut topo_mask = vec![false; seq.len()];
    topo_mask[8] = true; // Exclude partner Cys9 into excised compartment/TM
    topo_mask[14] = true; // Exclude Cys15 into excised compartment/TM
    let (topo_hotspots, topo_summary) =
        compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
            residues: Some(&seq),
            topology_exclude_mask: Some(&topo_mask),
            ..HseSapInput::new(&atoms)
        });
    assert_eq!(topo_summary.protected_interface_residues_count, 0);
    assert!(
        topo_summary.disulfide_pairs.is_empty(),
        "Excluded Cys9 must not pair across compartments with active Cys2"
    );
    assert_eq!(topo_hotspots[8].cys_redox_state, None);
    assert_eq!(topo_hotspots[14].cys_redox_state, None);
    assert!(
        !topo_summary
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 9 || c.residue_1based.get() == 15)
    );

    // Case 3: Diverging antiparallel beta-strand cysteines at d(CA) = 4.70 A, d(CB) = 5.10 A must be rejected
    atoms[1].ca = [0.0, 0.0, 0.0];
    atoms[1].cb = [-0.20, 1.50, 0.0];
    atoms[8].ca = [4.70, 0.0, 0.0];
    atoms[8].cb = [4.90, 1.50, 0.0];
    let (_, summary_diverging) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert!(
        summary_diverging.disulfide_pairs.is_empty(),
        "Diverging beta-strand cysteines with d(CB) > d(CA) + 0.30 A must not pair as a disulfide"
    );

    // Verify is_alpha_helical_i_i4_segment accepts alpha-helix and rejects extended beta-strand
    let helix_atoms = synthesize_ideal_backbone(
        &[Residue::A; 8],
        &[(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 8],
    );
    let sheet_atoms = synthesize_ideal_backbone(
        &[Residue::A; 8],
        &[(-120.0 * PI / 180.0, 120.0 * PI / 180.0, PI); 8],
    );
    assert!(is_alpha_helical_i_i4_segment(&helix_atoms, 0));
    assert!(!is_alpha_helical_i_i4_segment(&sheet_atoms, 0));
}

#[test]
fn test_per_domain_dipole_linker_partition_sparse_guard_and_propka_domain_identity() {
    let mut seq = vec![Residue::A; 85];
    seq[10] = Residue::K;
    seq[11] = Residue::K;
    seq[12] = Residue::K;
    seq[70] = Residue::E;
    seq[71] = Residue::E;
    seq[72] = Residue::E;

    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    for atom in &mut atoms[60..85] {
        atom.n[0] += 200.0;
        atom.ca[0] += 200.0;
        atom.c[0] += 200.0;
        atom.cb[0] += 200.0;
    }

    let (_, unsplit_summary) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert!(
        unsplit_summary.dipole_per_100aa > 1000.0,
        "Without linker mask, cross-domain lever arm inflates dipole_per_100aa: {}",
        unsplit_summary.dipole_per_100aa
    );

    let mut linker_mask = vec![false; seq.len()];
    for m in &mut linker_mask[25..60] {
        *m = true;
    }
    let (_, split_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        dipole_exclude_mask: Some(&linker_mask),
        ..HseSapInput::new(&atoms)
    });
    assert!(
        split_summary.dipole_per_100aa < 150.0,
        "35-aa dipole_exclude_mask linker must split rigid-body domains independently: {}",
        split_summary.dipole_per_100aa
    );
    assert!(!split_summary.high_viscosity_dipole_risk);

    // Sparse < 20-aa domain guard -> (0.0, 0.0, false)
    let short_seq = vec![Residue::K; 19];
    let short_angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 19];
    let short_atoms = synthesize_ideal_backbone(&short_seq, &short_angles);
    let (_, short_summary) =
        compute_spatial_conservation_hse_and_sap(&short_atoms, Some(&short_seq), None);
    assert_eq!(short_summary.dipole_moment_debye, 0.0);
    assert_eq!(short_summary.dipole_per_100aa, 0.0);
    assert!(!short_summary.high_viscosity_dipole_risk);
}

#[test]
fn test_propka_domain_spec_insufficient_coverage_and_zero_perturbation_identity() {
    let short_seq = vec![Residue::K; 19];
    let short_angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 19];
    let short_atoms = synthesize_ideal_backbone(&short_seq, &short_angles);
    // PropkaDomainSpec InsufficientCoverage -> None
    let (_, insuff_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&short_seq),
        propka_domain: PropkaDomainSpec::InsufficientCoverage,
        ..HseSapInput::new(&short_atoms)
    });
    assert_eq!(insuff_summary.isoelectric_point_3d, None);

    // Zero-perturbation PropkaDomainSpec::MatureConstructSlice bit-exact identity vs AaComposition::isoelectric_point
    let sp_and_core = [
        Residue::M,
        Residue::K,
        Residue::R, // 0..3 cleaved SP (excluded from mature_slice)
        Residue::A,
        Residue::G,
        Residue::K,
        Residue::G,
        Residue::A,
        Residue::H,
        Residue::G,
        Residue::A,
        Residue::Y,
        Residue::G,
    ];
    let unmodeled_tail = [Residue::D, Residue::E, Residue::K];
    let mut full_mature = sp_and_core[3..].to_vec();
    full_mature.extend_from_slice(&unmodeled_tail);
    let expected_pi_1d = (pvault_core::biophysics::AaComposition::from_residues(&full_mature)
        .isoelectric_point()
        * 100.0)
        .round()
        / 100.0;

    // Space CA/CB 20 A apart so HSE_up = 0 (zero burial shift) and zero salt bridges
    let mut spaced_atoms = Vec::with_capacity(sp_and_core.len());
    for idx in 0..sp_and_core.len() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "test index <= 13 fits exactly in f32"
        )]
        let x = (idx as f32) * 20.0;
        spaced_atoms.push(BackboneResidueAtoms {
            n: [x - 1.0, 0.0, 0.0],
            ca: [x, 0.0, 0.0],
            c: [x + 1.0, 0.0, 0.0],
            o: [x + 1.5, 1.0, 0.0],
            cb: [x, 1.5, 0.0],
        });
    }
    let mut atom_in_mature = vec![true; sp_and_core.len()];
    atom_in_mature[0] = false;
    atom_in_mature[1] = false;
    atom_in_mature[2] = false;
    let mut topo_sp = vec![false; sp_and_core.len()];
    topo_sp[0] = true;
    topo_sp[1] = true;
    topo_sp[2] = true;

    let (_, mature_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&sp_and_core),
        topology_exclude_mask: Some(&topo_sp),
        propka_domain: PropkaDomainSpec::MatureConstructSlice {
            atom_in_mature_mask: &atom_in_mature,
            unmodeled_mature_residues: &unmodeled_tail,
        },
        ..HseSapInput::new(&spaced_atoms)
    });
    assert_eq!(
        mature_summary.isoelectric_point_3d,
        Some(expected_pi_1d),
        "Zero-perturbation PropkaDomainSpec::MatureConstructSlice must match 1D active_pi bit-for-bit"
    );
}

#[test]
fn test_hse_submodule_export_totality_degenerate_boundaries_and_line_budgets() {
    // 1. Verify production submodule line budgets (strictly <= 900 lines each)
    let prod_files: [(&str, &str); 10] = [
        ("mod.rs", include_str!("mod.rs")),
        ("contacts.rs", include_str!("contacts.rs")),
        ("dto.rs", include_str!("dto.rs")),
        ("exposure.rs", include_str!("exposure.rs")),
        ("holo_metal.rs", include_str!("holo_metal.rs")),
        (
            "sap_electrostatics.rs",
            include_str!("sap_electrostatics.rs"),
        ),
        ("propka_pi.rs", include_str!("propka_pi.rs")),
        ("cys_metal.rs", include_str!("cys_metal.rs")),
        ("rescue.rs", include_str!("rescue.rs")),
        ("workbench_profile.rs", include_str!("workbench_profile.rs")),
    ];
    for (name, src) in prod_files {
        let lines = src.lines().count();
        assert!(
            lines <= 900,
            "hse/{name} has {lines} lines, exceeding the 900-line modularization ceiling"
        );
    }

    // 2. Verify all public constants & re-exports resolve via crate::hse::*
    assert_eq!(crate::hse::MAX_REPORTED_HOTSPOTS, 8);
    assert_eq!(crate::hse::MAX_REPORTED_CYS_AUDIT_ENTRIES, 16);
    assert_eq!(crate::hse::MAX_REPORTED_PROSS_MUTATIONS, 6);
    assert_eq!(crate::hse::MAX_REPORTED_SERP_PATCHES, 4);
    assert!((crate::hse::HOTSPOT_ENTROPY_THRESHOLD_BITS - 1.20).abs() < 1e-6);
    assert_eq!(crate::hse::HOTSPOT_HSE_UP_THRESHOLD, 10);
    assert_eq!(crate::hse::SURFACE_LIABILITY_HSE_UP_MAX, 12);
    assert!((crate::hse::SAP_8A_PATCH_THRESHOLD - 0.85).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CB_CUTOFF_A - 4.50).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CB_NERF_MAX_A - 5.30).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CB_SHORT_SEP_MAX_A - 4.20).abs() < 1e-6);
    assert!((crate::hse::DISULFIDE_CA_CUTOFF_A - 6.50).abs() < 1e-6);
    assert!((crate::hse::ELECTROSTATIC_PATCH_PHI_THRESHOLD - 1.50).abs() < 1e-6);

    // 3. Verify degenerate n = 0, n = 1, NaN/Inf entropies, short B-factors, and u16 saturation
    let (empty_spots, empty_sum) = compute_spatial_conservation_and_hse(&[], None);
    assert!(empty_spots.is_empty());
    assert_eq!(
        empty_sum.spatial_tier,
        SpatialConservationTier::InsufficientData
    );
    assert_eq!(empty_sum.morans_i_8a, None);
    assert_eq!(empty_sum.isoelectric_point_3d, None);
    assert_eq!(
        compute_outward_sidechain_unit_vector(&[], 0),
        [0.0, 1.0, 0.0]
    );
    assert!(!is_residue_in_alpha_helix_3d(&[], 0));
    assert!(!is_helical_or_sheet_core(&[], 0));
    assert!(!has_3d_third_metal_ligand_near_hx3h(&[], &[], 0));
    assert_eq!(
        detect_3d_metal_and_disulfide_anchor_spans(&[], &[], None),
        (Vec::new(), Vec::new())
    );

    let degen_atom = BackboneResidueAtoms {
        n: [0.0, 0.0, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [0.0, 0.0, 0.0],
        o: [0.0, 0.0, 0.0],
        cb: [0.0, 0.0, 0.0],
    };
    assert_eq!(
        compute_outward_sidechain_unit_vector(&[degen_atom], 0),
        [0.0, 1.0, 0.0]
    );
    let (nan_spots, nan_sum) =
        compute_spatial_conservation_and_hse(&[degen_atom], Some(&[f32::NAN, f32::INFINITY]));
    assert_eq!(nan_spots.len(), 1);
    assert!(nan_spots[0].shannon_entropy_bits.is_finite());
    assert_eq!(nan_sum.morans_i_8a, None);

    assert_eq!(
        compute_experimental_bfactor_z_scores(&[40; 5], 5),
        vec![0.0; 5]
    );
    assert_eq!(
        compute_experimental_bfactor_z_scores(&[40; 12], 12),
        vec![0.0; 12]
    );
    assert_eq!(saturating_1based_u16(0), 1);
    assert_eq!(saturating_1based_u16(65_534), 65_535);
    assert_eq!(saturating_1based_u16(100_000), u16::MAX);
}

#[test]
fn test_workbench_spatial_profile_block_aabb_parity_and_masked_flanks() {
    // Compare 80-aa chain (CaBlockAabb active at len >= 64) against 60-aa threshold behavior
    let len = 80usize;
    let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
    let angles: Vec<(f32, f32, f32)> = (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let fi = i as f32;
            (
                -1.05 + (fi * 0.05).sin() * 0.20,
                -0.78 + (fi * 0.05).cos() * 0.20,
                PI,
            )
        })
        .collect();
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let entropies: Vec<f32> = (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let fi = i as f32;
            0.25 + (fi * 0.13).sin().abs() * 2.1
        })
        .collect();
    let dms: Vec<f32> = (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let fi = i as f32;
            -3.5 + (fi * 0.11).cos() * 2.5
        })
        .collect();
    let mut mapped_mask = vec![true; len];
    for flag in &mut mapped_mask[0..6] {
        *flag = false;
    }

    let report = compute_workbench_spatial_profile(&WorkbenchSpatialProfileInput {
        atoms: &atoms,
        active_residues: &seq,
        shannon_entropies: Some(&entropies),
        mapped_mask: Some(&mapped_mask),
        residue_to_msa_col: None,
        dms_scores: Some(&dms),
    });

    assert_eq!(report.contact_entropy_8a.len(), len);
    assert_eq!(report.dms_delta_e_8a.len(), len);
    assert_eq!(report.sphere_kd_8a.len(), len);
    assert_eq!(report.outward_kd_8a.len(), len);
    assert_eq!(report.surface_sap_8a.len(), len);
    assert_eq!(report.surface_sap_1d.len(), len);
    assert_eq!(report.electrostatic_phi_15a.len(), len);
    assert_eq!(report.hse_up.len(), len);
    assert_eq!(report.hse_down.len(), len);
    assert_eq!(report.coord_8a.len(), len);
    assert_eq!(report.coord_10a.len(), len);
    assert_eq!(report.quadrant.len(), len);
    assert_eq!(report.quadrant_1d.len(), len);
    assert!(report.morans_i_8a.is_some());
    assert!(report.electrostatic_phi_15a.iter().all(|v| v.is_finite()));
    assert!(report.surface_sap_8a.iter().all(|v| v.is_finite()));
    assert!(report.sphere_kd_8a.iter().all(|v| v.is_finite()));
    assert!(report.dms_delta_e_8a.iter().all(|v| v.is_finite()));
    // Flanking unmapped residues must never appear in top_surface_hotspots
    for item in &report.top_surface_hotspots {
        assert!(item.res_idx0 >= 6);
    }
}

#[test]
fn test_gapped_cys80_cys95_disulfide_and_broken_helix_contiguity_guards() {
    use pvault_core::types::PolymerGapRun;

    let mut seq = vec![Residue::A; 8];
    seq[3] = Residue::C;
    seq[4] = Residue::C;
    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 8];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    assert!(is_alpha_helical_i_i4_segment(&atoms, 1));
    assert!(is_helical_or_sheet_core(&atoms, 3));

    // Separate 4-residue segments 0..4 and 4..8 across a 14-residue missing loop (81..=94),
    // bringing Cys80 (idx 3) and Cys95 (idx 4) into canonical disulfide geometry (d_CB = 3.9 A, d_CA = 5.6 A).
    let base_ca = atoms[3].ca;
    let base_cb = atoms[3].cb;
    let shift = [
        (base_ca[0] + 5.6) - atoms[4].ca[0],
        base_ca[1] - atoms[4].ca[1],
        base_ca[2] - atoms[4].ca[2],
    ];
    for at in &mut atoms[4..] {
        for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
            pt[0] += shift[0];
            pt[1] += shift[1];
            pt[2] += shift[2];
        }
    }
    atoms[4].cb = [base_cb[0] + 3.9, base_cb[1], base_cb[2]];

    let gaps = [PolymerGapRun {
        atom_idx: 4,
        missing_residues: 14,
    }];
    // Window 1..=5 straddles the break between 3 and 4 -> neither 4-aa half forms a 5-aa helix core
    assert!(!is_alpha_helical_i_i4_segment_with_gaps(&atoms, 1, &gaps));
    assert!(!is_alpha_helical_i_i4_segment(&atoms, 1));
    assert!(!is_helical_or_sheet_core_with_gaps(&atoms, 3, &gaps));

    let (hotspots, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        polymer_gap_runs: &gaps,
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(summary.disulfide_pairs.len(), 1);
    // DTO indices remain strictly in Domain 3 (ModelAtomPos1: 4 and 5)
    assert_eq!(summary.disulfide_pairs[0].res_i_1based.get(), 4);
    assert_eq!(summary.disulfide_pairs[0].res_j_1based.get(), 5);
    assert_eq!(summary.exposed_free_cysteines_total_count, 0);
    assert_eq!(
        hotspots[3].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    assert_eq!(
        hotspots[4].cys_redox_state,
        Some(CysRedoxState::DisulfideBridged)
    );
    let (_, ss_spans) =
        detect_3d_metal_and_disulfide_anchor_spans_with_gaps(&atoms, &seq, None, None, &gaps);
    assert_eq!(ss_spans, vec![[4, 5]]);
}

fn make_gapped_antiparallel_sheet() -> Vec<BackboneResidueAtoms> {
    let deg = PI / 180.0;
    let strand_seq = vec![Residue::V; 3];
    let strand_angles = vec![(-135.0 * deg, 135.0 * deg, PI); 3];
    let strand_a = synthesize_ideal_backbone(&strand_seq, &strand_angles);
    let mut strand_b = strand_a.clone();
    strand_b.reverse();
    for at in &mut strand_b {
        for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
            pt[1] += 4.8;
        }
    }
    let mut gapped_sheet = strand_a;
    gapped_sheet.extend(strand_b);
    gapped_sheet
}

#[test]
fn test_nicked_helix_and_gapped_beta_hairpin_core_guards() {
    use pvault_core::types::PolymerGapRun;

    let seq_hx = vec![Residue::A; 8];
    let deg = PI / 180.0;
    let angles_hx = vec![(-57.0 * deg, -47.0 * deg, PI); 8];
    let mut nicked_hx = synthesize_ideal_backbone(&seq_hx, &angles_hx);
    assert!(is_alpha_helical_i_i4_segment(&nicked_hx, 1));
    assert!(is_helical_or_sheet_core(&nicked_hx, 3));
    nicked_hx[3].c = [
        nicked_hx[4].n[0] + 3.1,
        nicked_hx[4].n[1],
        nicked_hx[4].n[2],
    ];
    assert!(
        crate::nerf::dist(nicked_hx[3].ca, nicked_hx[4].ca) <= 4.5,
        "CA-CA remains <= 4.5 A while C-N is nicked (> 2.5 A)"
    );
    assert!(!is_alpha_helical_i_i4_segment(&nicked_hx, 1));
    assert!(!is_helical_or_sheet_core(&nicked_hx, 3));

    let gapped_sheet = make_gapped_antiparallel_sheet();
    let sheet_gap = [PolymerGapRun::new(3, 3)];
    assert!(
        is_helical_or_sheet_core_with_gaps(&gapped_sheet, 2, &sheet_gap),
        "beta-strand residue adjacent to unmodeled turn must pair across gap via polymer_sep >= 3"
    );
}

#[test]
fn test_serp_break_isolation_and_uncanonicalized_gap_runs() {
    use crate::constellation::ConstellationSpec;
    use crate::state3di::extract_3di_sequence_with_gaps;
    use pvault_core::types::PolymerGapRun;

    let deg = PI / 180.0;
    let loop_seq = [
        Residue::G,
        Residue::K,
        Residue::E,
        Residue::Q,
        Residue::K,
        Residue::G,
    ];
    let loop_angles = vec![(-75.0 * deg, 145.0 * deg, PI); 6];
    let loop_atoms = synthesize_ideal_backbone(&loop_seq, &loop_angles);
    let (loop_hotspots, _) =
        compute_spatial_conservation_hse_and_sap(&loop_atoms, Some(&loop_seq), None);
    let priors: Vec<ResidueEvolutionaryPrior> = loop_seq
        .iter()
        .enumerate()
        .map(|(i, &wt)| ResidueEvolutionaryPrior {
            construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
            wt_residue: wt,
            aa_log2_odds: [0.5; 20],
            aa_freq_pct: [12; 20],
            shannon_entropy_bits: 1.85,
            occupancy: 0.90,
            is_protected_site: false,
            has_msa_coverage: true,
        })
        .collect();
    assert!(
        !detect_serp_crystallization_patches(
            &loop_atoms,
            &loop_hotspots,
            &priors,
            PerResidue3dQuality::Unannotated,
        )
        .is_empty()
    );
    let mid_break = [PolymerGapRun::new(3, 4)];
    let gapped_patches = detect_serp_crystallization_patches_with_gaps(
        &loop_atoms,
        &loop_hotspots,
        &priors,
        PerResidue3dQuality::Unannotated,
        &mid_break,
    );
    assert!(
        gapped_patches
            .iter()
            .all(|p| p.span.end_1based() <= 3 || p.span.start_1based() >= 4),
        "SERp patches must never span across PolymerGapRun at atom_idx = 3: {gapped_patches:?}"
    );

    let gapped_sheet = make_gapped_antiparallel_sheet();
    let messy_gaps = [
        PolymerGapRun::new(0, 9),
        PolymerGapRun::new(99, 5),
        PolymerGapRun::new(3, 1),
        PolymerGapRun::new(1, 0),
        PolymerGapRun::new(3, 2),
    ];
    let canon_gaps = [PolymerGapRun::new(1, 0), PolymerGapRun::new(3, 3)];
    assert_eq!(
        extract_3di_sequence_with_gaps(&gapped_sheet, &messy_gaps),
        extract_3di_sequence_with_gaps(&gapped_sheet, &canon_gaps)
    );
    assert_eq!(
        is_helical_or_sheet_core_with_gaps(&gapped_sheet, 2, &messy_gaps),
        is_helical_or_sheet_core_with_gaps(&gapped_sheet, 2, &canon_gaps)
    );
    let spec = ConstellationSpec::parse("1V-7V:3.0..12.0").unwrap();
    let val_seq = [Residue::V; 6];
    assert_eq!(
        spec.matches_stage1_residues_with_gaps(&val_seq, 0, &messy_gaps),
        spec.matches_stage1_residues_with_gaps(&val_seq, 0, &canon_gaps)
    );
    assert_eq!(
        spec.evaluate_stage2_match_with_gaps(&val_seq, &gapped_sheet, 0, &messy_gaps),
        spec.evaluate_stage2_match_with_gaps(&val_seq, &gapped_sheet, 0, &canon_gaps)
    );
}

#[test]
fn test_wave6_long_range_ca_contact_mask_and_dual_cropped_propka_domain() {
    let n = 80usize;
    let mut seq = vec![Residue::A; n];
    // Acidic N-tail (0..20) + basic folded core (20..80) so MatureRaw vs CroppedCore pI_3D diverge cleanly.
    for r in &mut seq[0..20] {
        *r = Residue::E;
    }
    for r in &mut seq[25..35] {
        *r = Residue::K;
    }
    let mut atoms: Vec<BackboneResidueAtoms> = (0..n)
        .map(|idx| {
            #[expect(clippy::cast_precision_loss, reason = "test index <= 80 fits in f32")]
            let x = (idx as f32) * 15.0;
            BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    // Bring core atom 22 and atom 60 within 5.5 A (|60 - 22| = 38 >= 12 -> anchored!).
    atoms[60].ca = [atoms[22].ca[0], 5.5, 0.0];
    // Bring spaghetti N-tail atom 2 (pLDDT = 35 < 50) within 5.0 A of core atom 40 -> must NOT anchor either!
    atoms[2].ca = [atoms[40].ca[0], -5.0, 0.0];
    // Bring short-range neighbor atom 52 within 4.5 A of isolated core atom 48 (|52 - 48| = 4 < 12) -> must NOT anchor either!
    atoms[52].ca = [atoms[48].ca[0] + 4.5, 0.0, 0.0];

    let mut plddt = vec![88u8; n];
    for q in &mut plddt[0..20] {
        *q = 35;
    }
    let mask_aabb = compute_long_range_ca_contact_mask(
        &atoms,
        &[],
        PerResidue3dQuality::PredictedPlddt(&plddt),
        12,
        8.0,
    );
    assert!(mask_aabb[22] && mask_aabb[60]);
    assert!(
        !mask_aabb[2] && !mask_aabb[40],
        "pLDDT < 50 spaghetti tail atom 2 must neither self-anchor nor anchor core atom 40"
    );
    assert!(
        !mask_aabb[48] && !mask_aabb[52],
        "Short-range |i - j| = 4 < 12 contact must not anchor"
    );

    // Also verify < 64 direct scan path agrees identically on a 48-atom slice (atoms 20..68).
    let mask_short = compute_long_range_ca_contact_mask(
        &atoms[20..68],
        &[],
        PerResidue3dQuality::PredictedPlddt(&plddt[20..68]),
        12,
        8.0,
    );
    assert!(mask_short[2] && mask_short[40]);
    assert!(!mask_short[28] && !mask_short[32]);

    // Single-pass dual PROPKA-lite pI_3D: full 0..80 (acidic tail + basic core) vs cropped 20..80 (basic core only).
    let full_mask = vec![true; n];
    let mut cropped_mask = vec![false; n];
    cropped_mask[20..n].fill(true);
    let (_, dual_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quality_track: PerResidue3dQuality::PredictedPlddt(&plddt),
        propka_domain: PropkaDomainSpec::MatureConstructSlice {
            atom_in_mature_mask: &full_mask,
            unmodeled_mature_residues: &[],
        },
        cropped_propka_domain: PropkaDomainSpec::MatureConstructSlice {
            atom_in_mature_mask: &cropped_mask,
            unmodeled_mature_residues: &[],
        },
        ..HseSapInput::new(&atoms)
    });
    let raw_pi_3d = dual_summary
        .isoelectric_point_3d
        .expect("MatureRaw pI_3D present");
    let crop_pi_3d = dual_summary
        .cropped_isoelectric_point_3d
        .expect("CroppedCore pI_3D present");
    assert!(
        raw_pi_3d < 5.5 && crop_pi_3d > 9.5,
        "Removing 20 Glu N-tail must shift cropped_isoelectric_point_3d BASIC ({raw_pi_3d} -> {crop_pi_3d})"
    );
}

#[test]
fn test_wave6_variable_spacer_tetrahedral_zn_cage_retains_bystander_thiol() {
    // Same-start variable-spacer C-knuckle `C1-A-A-C4-A(15)-C20-A-A-C23-A-A-C26`:
    // when `(Cys1, Cys4, Cys20, Cys23)` form a 3D tetrahedral Zn2+ cage and `Cys26` is an exposed
    // bystander thiol 18 Å away, `{1, 4, 20, 23}` are MetalCoordinated (4) and `Cys26` is ExposedFreeThiol (1).
    let zn_seq: Vec<Residue> = "CAACAAAAAAAAAAAAAAACAACAAC"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut zn_atoms: Vec<BackboneResidueAtoms> = (0..zn_seq.len())
        .map(|idx| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test index <= 26 fits exactly in f32"
            )]
            let x = 30.0 + (idx as f32) * 15.0;
            BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let s = 1.0_f32 / 3.0_f32.sqrt();
    let tet_dirs = [[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]];
    for (&res_idx, &u) in [0_usize, 3, 19, 22].iter().zip(&tet_dirs) {
        let cb = [3.40 * u[0], 3.40 * u[1], 3.40 * u[2]];
        let ca = [4.93 * u[0], 4.93 * u[1], 4.93 * u[2]];
        zn_atoms[res_idx] = BackboneResidueAtoms {
            n: [ca[0] - 0.8, ca[1], ca[2]],
            ca,
            c: [ca[0] + 0.8, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
            cb,
        };
    }
    // Place 5th bystander Cys26 (idx 25) adjacent to the Zn2+ cage (r_cb = 3.60 Å, HSE_up <= 12):
    // disjoint tetrahedral 4-clique selection commits {1, 4, 20, 23} and leaves Cys26 as ExposedFreeThiol.
    zn_atoms[25] = BackboneResidueAtoms {
        n: [-0.8, 0.0, 5.13],
        ca: [0.0, 0.0, 5.13],
        c: [0.8, 0.0, 5.13],
        o: [1.2, 0.8, 5.13],
        cb: [0.0, 0.0, 3.60],
    };
    let (zn_hotspots, zn_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&zn_seq),
        ..HseSapInput::new(&zn_atoms)
    });
    assert_eq!(zn_summary.metal_coordinated_cysteines_count, 4);
    assert_eq!(zn_summary.exposed_free_cysteines_total_count, 1);
    for idx in [0_usize, 3, 19, 22] {
        assert_eq!(
            zn_hotspots[idx].cys_redox_state,
            Some(CysRedoxState::MetalCoordinated)
        );
    }
    assert_eq!(
        zn_hotspots[25].cys_redox_state,
        Some(CysRedoxState::ExposedFreeThiol)
    );
    assert!(
        zn_summary
            .exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 26),
        "Bystander Cys26 must remain ExposedFreeThiol while Cys20 is MetalCoordinated"
    );
}

fn build_hse_coord_mode_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>, Vec<bool>) {
    let mut seq = vec![Residue::I; 32];
    seq[1] = Residue::C;
    seq[6] = Residue::C;
    seq[13] = Residue::C;
    seq[18..=24].fill(Residue::E);
    seq[28] = Residue::H;
    seq[29] = Residue::H;

    let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); seq.len()];
    let mut atoms = synthesize_ideal_backbone(&seq, &angles);
    for j in 16..32 {
        let r = atoms[j - 16];
        atoms[j] = BackboneResidueAtoms {
            n: [r.n[0], r.n[1] + 6.5, r.n[2]],
            ca: [r.ca[0], r.ca[1] + 6.5, r.ca[2]],
            c: [r.c[0], r.c[1] + 6.5, r.c[2]],
            o: [r.o[0], r.o[1] + 6.5, r.o[2]],
            cb: [r.cb[0], r.cb[1] + 6.5, r.cb[2]],
        };
    }
    atoms[6].cb = [atoms[1].cb[0] + 3.6, atoms[1].cb[1], atoms[1].cb[2]];
    atoms[6].ca = [atoms[1].ca[0] + 5.2, atoms[1].ca[1], atoms[1].ca[2]];

    let mut metal_mask = vec![false; 32];
    metal_mask[28] = true;
    metal_mask[29] = true;
    (seq, atoms, metal_mask)
}

#[test]
fn test_hse_coordinate_mode_polymer_rebased_shifts_all_six_1based_lists_and_keeps_0based_idx() {
    use super::dto::HseCoordinateMode;
    use crate::nerf::PolymerGapRun;

    let (seq, atoms, metal_mask) = build_hse_coord_mode_fixture();

    let mut entropies = vec![0.20f32; 32];
    entropies[5] = 1.65;
    entropies[19] = 1.65;
    let gaps = [PolymerGapRun::new(10, 10)];
    let origin = 40u16;
    let map_expected =
        |dense_pos: pvault_core::types::ConstructPos1| -> pvault_core::types::ConstructPos1 {
            let idx0 = dense_pos.get() - 1;
            let gap_add = if idx0 >= 10 { 10 } else { 0 };
            pvault_core::types::ConstructPos1::new(origin + idx0 + gap_add + 1).unwrap()
        };

    let (_, dense_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        col_entropies: Some(&entropies),
        polymer_gap_runs: &gaps,
        motif_metal_ligand_mask: Some(&metal_mask),
        coord_mode: HseCoordinateMode::DenseModelAtom1Based,
        ..HseSapInput::new(&atoms)
    });
    let (_, reb_sum) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        col_entropies: Some(&entropies),
        polymer_gap_runs: &gaps,
        motif_metal_ligand_mask: Some(&metal_mask),
        coord_mode: HseCoordinateMode::PolymerRebased {
            origin_0based: origin,
        },
        ..HseSapInput::new(&atoms)
    });

    assert!(!dense_sum.top_surface_hotspots.is_empty());
    assert!(!dense_sum.surface_aggregation_patches.is_empty());
    assert!(!dense_sum.disulfide_pairs.is_empty());
    assert!(!dense_sum.exposed_free_cysteines.is_empty());
    assert!(!dense_sum.metal_coordinated_residues.is_empty());
    assert!(!dense_sum.electrostatic_patches.is_empty());

    for (d, r) in dense_sum
        .top_surface_hotspots
        .iter()
        .zip(&reb_sum.top_surface_hotspots)
    {
        assert_eq!(r.residue_num, map_expected(d.residue_num));
    }
    for (d, r) in dense_sum
        .surface_aggregation_patches
        .iter()
        .zip(&reb_sum.surface_aggregation_patches)
    {
        assert_eq!(r.residue_1based, map_expected(d.residue_1based));
    }
    for (d, r) in dense_sum
        .disulfide_pairs
        .iter()
        .zip(&reb_sum.disulfide_pairs)
    {
        assert_eq!(r.res_i_1based, map_expected(d.res_i_1based));
        assert_eq!(r.res_j_1based, map_expected(d.res_j_1based));
    }
    for (d, r) in dense_sum
        .exposed_free_cysteines
        .iter()
        .zip(&reb_sum.exposed_free_cysteines)
    {
        assert_eq!(r.residue_1based, map_expected(d.residue_1based));
    }
    let expected_metals: Vec<pvault_core::types::ConstructPos1> = dense_sum
        .metal_coordinated_residues
        .iter()
        .map(|&m| map_expected(m))
        .collect();
    assert_eq!(reb_sum.metal_coordinated_residues, expected_metals);
    for (d, r) in dense_sum
        .electrostatic_patches
        .iter()
        .zip(&reb_sum.electrostatic_patches)
    {
        assert_eq!(r.residue_1based, map_expected(d.residue_1based));
    }
}

#[test]
fn test_workbench_profile_canonical_cb_debye_sidechain_charge_non_globular_sap_and_dms_proxy() {
    // 1. Non-globular extended 4-aa peptide (A-K-K-A) has coord_10a < 10 -> surface_sap_8a must be 0.0;
    //    neutral termini A[0], A[3] use sidechain-only formal_charge_ph74 (0.0 self charge), while
    //    K[1] and K[2] use Cbeta-Cbeta distance for Debye-Huckel phi_15a.
    let seq = [Residue::A, Residue::K, Residue::K, Residue::A];
    let mut atoms = vec![
        BackboneResidueAtoms {
            n: [-1.0, 0.0, 0.0],
            ca: [0.0, 0.0, 0.0],
            c: [1.0, 0.0, 0.0],
            o: [1.0, 1.0, 0.0],
            cb: [0.0, -1.5, 0.0],
        },
        BackboneResidueAtoms {
            n: [4.0, 0.0, 0.0],
            ca: [5.0, 0.0, 0.0],
            c: [6.0, 0.0, 0.0],
            o: [6.0, 1.0, 0.0],
            cb: [5.0, -1.5, 0.0],
        },
        BackboneResidueAtoms {
            n: [9.0, 0.0, 0.0],
            ca: [10.0, 0.0, 0.0],
            c: [11.0, 0.0, 0.0],
            o: [11.0, 1.0, 0.0],
            cb: [10.0, 1.5, 0.0],
        },
        BackboneResidueAtoms {
            n: [14.0, 0.0, 0.0],
            ca: [15.0, 0.0, 0.0],
            c: [16.0, 0.0, 0.0],
            o: [16.0, 1.0, 0.0],
            cb: [15.0, -1.5, 0.0],
        },
    ];
    let dms_only = [-2.0_f32, -1.0, -0.5, -3.0];
    let rep = compute_workbench_spatial_profile(
        &WorkbenchSpatialProfileInput::new(&atoms, &seq).with_dms_scores(&dms_only),
    );
    assert!(
        rep.surface_sap_8a.iter().all(|&s| s == 0.0),
        "Non-globular peptide (coord_10a < 10) must zero surface_sap_8a: {:?}",
        rep.surface_sap_8a
    );
    // d(CB[1], CB[2]) = sqrt(5^2 + 3^2) = sqrt(34) ≈ 5.831 Å, whereas d(CA[1], CA[2]) = 5.0 Å
    let d_cb = (25.0_f32 + 9.0_f32).sqrt();
    let expected_phi_k = 0.60 + 4.50 * (-d_cb / 7.80).exp() / d_cb;
    assert!(
        (rep.electrostatic_phi_15a[1] - expected_phi_k).abs() < 1e-5,
        "Expected Cb-Cb Debye phi {expected_phi_k}, got {}",
        rep.electrostatic_phi_15a[1]
    );
    // Terminal A[0], A[3] have formal_charge_ph74 = 0.0 (no N/C-terminal +/-1.0 offset)
    // and only receive screened potential from K[1], K[2].
    let d_a0_k1 = (25.0_f32).sqrt();
    let d_a0_k2 = (100.0_f32 + 9.0_f32).sqrt();
    let expected_phi_a0 =
        4.50 * (-d_a0_k1 / 7.80).exp() / d_a0_k1 + 4.50 * (-d_a0_k2 / 7.80).exp() / d_a0_k2;
    assert!(
        (rep.electrostatic_phi_15a[0] - expected_phi_a0).abs() < 1e-5,
        "Expected sidechain-only phi at N-term Ala {expected_phi_a0}, got {}",
        rep.electrostatic_phi_15a[0]
    );
    // dms_scores must be pooled even when shannon_entropies is None
    let w_01 = (-25.0_f32 / 36.0).exp();
    let expected_dms_0 = (-2.0 - w_01) / (1.0 + w_01);
    assert!(
        (rep.dms_delta_e_8a[0] - expected_dms_0).abs() < 1e-5,
        "Expected pooled dms_delta_e_8a {expected_dms_0} without shannon_entropies, got {}",
        rep.dms_delta_e_8a[0]
    );

    // 2. Canonical conservation_dms_proxy checks clamping & scaling
    assert!((conservation_dms_proxy(0.0, 1.0) - (-4.321_928 * 1.4)).abs() < 1e-5);
    assert!((conservation_dms_proxy(1.0, 0.5) - (-(4.321_928 - 1.0) * 1.4 * 0.5)).abs() < 1e-5);
    assert_eq!(conservation_dms_proxy(f32::NAN, 1.0), 0.0);

    // Keep atoms alive check for mutation test (shifting CB changes phi_15a while CA stays fixed)
    atoms[2].cb = [10.0, -1.5, 0.0];
    let rep_cb_aligned =
        compute_workbench_spatial_profile(&WorkbenchSpatialProfileInput::new(&atoms, &seq));
    assert!(
        rep_cb_aligned.electrostatic_phi_15a[1] > rep.electrostatic_phi_15a[1],
        "Closer Cb-Cb distance must increase phi_15a even with identical CA coordinates"
    );
}

#[test]
fn test_max_sap_8a_matches_eligible_surface_aggregation_patch_predicate() {
    // Construct a 15-residue globular slab (all coord_10a >= 10, outward sidechains along +Z):
    // Pro[0] sits at (0, 0, 0) flanked by exposed Ile[1] at (-6.0, 0, 0) and Trp[2] at (+6.0, 0, 0)
    // (d(Ile[1], Trp[2]) = 12.0 A > 8.0 A), with 12 buried Asp neighbors below (z = -4.0..-6.0 A)
    // providing globular coord_10a >= 10 while keeping hse_up <= 4 for all three surface residues.
    // Pro[0] accumulates SAP from both Ile[1] and Trp[2] (raw sap_8a > 0.90), while neither
    // Ile[1] nor Trp[2] sees the other (> 8.0 A) so both stay < 0.85.
    let mut seq = vec![Residue::G; 15];
    seq[0] = Residue::P;
    seq[1] = Residue::I;
    seq[2] = Residue::W;
    let mk_atom = |ca: [f32; 3], cb_dz: f32| BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2] - 0.8],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2] - 0.8],
        o: [ca[0] + 1.5, ca[1] + 0.5, ca[2] - 1.2],
        cb: [ca[0], ca[1], ca[2] + cb_dz],
    };
    let mut atoms = vec![
        mk_atom([0.0, 0.0, 0.0], 1.5),
        mk_atom([-4.8, 0.0, 0.0], 1.5),
        mk_atom([4.8, 0.0, 0.0], 1.5),
    ];
    // 12 globular-core Gly residues tightly beneath the surface plane (`z = -3.8 A`) so
    // Pro[0], Ile[1], and Trp[2] all achieve coord_10a >= 12 (`sap_globular == true`)
    // while keeping their hse_up <= 4.
    let base_xy = [
        [-3.5_f32, -2.0],
        [-3.5, 2.0],
        [-2.0, -2.0],
        [-2.0, 2.0],
        [-0.8, -1.5],
        [-0.8, 1.5],
        [0.8, -1.5],
        [0.8, 1.5],
        [2.0, -2.0],
        [2.0, 2.0],
        [3.5, -2.0],
        [3.5, 2.0],
    ];
    for [x, y] in base_xy {
        atoms.push(mk_atom([x, y, -3.8], -1.5));
    }

    let (hotspots, summary) = compute_spatial_conservation_hse_and_sap(&atoms, Some(&seq), None);
    assert!(
        hotspots[0].sap_8a >= SAP_8A_PATCH_THRESHOLD,
        "Test precondition: exposed Pro[0] must achieve raw sap_8a >= 0.85, got {} (up={}, down={})",
        hotspots[0].sap_8a,
        hotspots[0].hse_up,
        hotspots[0].hse_down
    );
    assert!(
        hotspots[1].sap_8a < SAP_8A_PATCH_THRESHOLD && hotspots[2].sap_8a < SAP_8A_PATCH_THRESHOLD,
        "Test precondition: flanking Ile[1] ({}) and Trp[2] ({}) must stay < 0.85",
        hotspots[1].sap_8a,
        hotspots[2].sap_8a
    );
    assert!(
        summary.surface_aggregation_patches.is_empty(),
        "Pro[0] is not a hydrophobic patch center; patches must be empty"
    );
    assert!(
        summary.max_sap_8a < SAP_8A_PATCH_THRESHOLD,
        "INV-SAP-MAX-PATCH-PARITY-1: max_sap_8a ({}) must exclude non-patch-center Pro[0] ({}) and stay < 0.85",
        summary.max_sap_8a,
        hotspots[0].sap_8a
    );
    let expected_eligible_max = hotspots[1].sap_8a.max(hotspots[2].sap_8a);
    assert_eq!(summary.max_sap_8a, expected_eligible_max);
}

fn test_hse_frame(up: u8, down: u8, c8: u8) -> ResidueHseFrame {
    ResidueHseFrame {
        ca: [0.0, 0.0, 0.0],
        unit_dir: [0.0, 0.0, 1.0],
        up,
        down,
        c8,
    }
}

#[test]
fn test_propka_3d_exact_titration_curve_reference_oracle_and_root_consistency() {
    use super::propka_pi::compute_propka_lite_3d_titration;

    let seq = [
        Residue::D,
        Residue::E,
        Residue::H,
        Residue::K,
        Residue::R,
        Residue::C,
        Residue::Y,
        Residue::A,
        Residue::D,
        Residue::K,
    ];
    let atoms =
        synthesize_ideal_backbone(&seq, &[(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 10]);
    let frames = vec![
        test_hse_frame(18, 10, 6), // D: burial_excess=6, salt=1
        test_hse_frame(15, 10, 5), // E: burial_excess=3, salt=0
        test_hse_frame(16, 8, 5),  // H: burial_excess=4, salt=0
        test_hse_frame(17, 9, 6),  // K: burial_excess=5, salt=2
        test_hse_frame(10, 6, 4),  // R: unshifted
        test_hse_frame(14, 8, 4),  // C: burial_excess=2, salt=0
        test_hse_frame(10, 6, 4),  // Y: unshifted
        test_hse_frame(10, 6, 4),  // A
        test_hse_frame(10, 6, 4),  // D: unshifted
        test_hse_frame(10, 6, 4),  // K: unshifted
    ];
    let input = HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    };
    let titr = compute_propka_lite_3d_titration(
        &input,
        PropkaDomainSpec::FullAtomChain,
        &frames,
        &[true; 10],
        &[1, 0, 0, 2, 0, 0, 0, 0, 0, 0],
        &[None; 10],
    )
    .expect("propka titration");

    let oracle_pkas_acid = [
        4.05_f64 + 0.08 * 6.0 - 0.40 * 1.0,
        4.45_f64 + 0.08 * 3.0,
        9.00_f64 + 0.08 * 2.0,
        10.00_f64,
        4.05_f64,
        3.55_f64,
    ];
    let oracle_pkas_base = [
        5.98_f64 - 0.08 * 4.0,
        10.00_f64 - 0.08 * 5.0 + 0.40 * 2.0,
        12.00_f64,
        10.00_f64,
        7.50_f64,
    ];
    for (k, &got) in titr.charge_curve_ph55_95.iter().enumerate() {
        #[expect(clippy::cast_precision_loss, reason = "k in 0..17")]
        let ph = 5.50_f64 + 0.25 * (k as f64);
        let pos: f64 = oracle_pkas_base
            .iter()
            .map(|&pka| 1.0 / (1.0 + 10.0_f64.powf(ph - pka)))
            .sum();
        let neg: f64 = oracle_pkas_acid
            .iter()
            .map(|&pka| 1.0 / (1.0 + 10.0_f64.powf(pka - ph)))
            .sum();
        assert!(
            (f64::from(got) - (pos - neg)).abs() < 1e-5,
            "Knot k={k} (pH {ph}): got {got}, expected {}",
            pos - neg
        );
        if k > 0 {
            assert!(
                got <= titr.charge_curve_ph55_95[k - 1],
                "3D titration curve must be monotonically non-increasing"
            );
        }
    }
    assert!(titr.pi_3d >= 5.50 && titr.pi_3d <= 9.50);
    let idx_below = (0usize..16)
        .rfind(|&k| {
            #[expect(clippy::cast_precision_loss, reason = "k in 0..16")]
            let ph_k = 5.50_f32 + 0.25_f32 * (k as f32);
            ph_k <= titr.pi_3d
        })
        .unwrap_or(0);
    assert!(titr.charge_curve_ph55_95[idx_below] >= -0.05);
    assert!(titr.charge_curve_ph55_95[idx_below + 1] <= 0.05);
}

#[test]
fn test_propka_3d_exact_titration_curve_zn_finger_zero_perturbation_and_all_shifted() {
    use super::propka_pi::compute_propka_lite_3d_titration;
    use pvault_core::biophysics::AaComposition;

    let zn_seq = [
        Residue::C,
        Residue::C,
        Residue::C,
        Residue::C,
        Residue::K,
        Residue::K,
        Residue::K,
        Residue::K,
        Residue::D,
        Residue::D,
        Residue::D,
    ];
    let zn_atoms =
        synthesize_ideal_backbone(&zn_seq, &[(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 11]);
    let surface_frames = vec![test_hse_frame(8, 6, 3); zn_seq.len()];
    let mut zn_cys_states = [None; 11];
    zn_cys_states[0..4].fill(Some(CysRedoxState::MetalCoordinated));
    let zn_input = HseSapInput {
        residues: Some(&zn_seq),
        ..HseSapInput::new(&zn_atoms)
    };
    let zn_titr = compute_propka_lite_3d_titration(
        &zn_input,
        PropkaDomainSpec::FullAtomChain,
        &surface_frames,
        &[true; 11],
        &[0u8; 11],
        &zn_cys_states,
    )
    .expect("zn titration");
    let zn_comp = AaComposition::from_residues(&zn_seq);
    let zn_pi_1d = zn_comp.isoelectric_point();
    let zn_shifted_1d = zn_comp.compute_shifted_charge_curve_ph55_95(zn_pi_1d, zn_titr.pi_3d);
    assert!(zn_titr.pi_3d > zn_pi_1d);
    assert!(
        zn_titr.charge_curve_ph55_95[16] > zn_shifted_1d[16] + 1.0,
        "At pH 9.50, exact 3D curve ({}) must stay strictly above rigid-shifted 1D curve ({})",
        zn_titr.charge_curve_ph55_95[16],
        zn_shifted_1d[16]
    );

    // Zero-perturbation parity: all surface/unshifted residues, 0 disulfide/metal Cys -> bit-exact
    let plain_titr = compute_propka_lite_3d_titration(
        &zn_input,
        PropkaDomainSpec::FullAtomChain,
        &surface_frames,
        &[false; 11],
        &[0u8; 11],
        &[None; 11],
    )
    .expect("plain titration");
    assert_eq!(
        plain_titr.charge_curve_ph55_95,
        zn_comp.compute_charge_curve_ph55_95(),
        "Zero-perturbation 3D titration curve must be bit-exact with 1D curve"
    );

    // All-shifted-residues edge case (`unshifted_comp.total_len() == 0`): free N/C-termini preserved
    let all_shifted_seq = [Residue::D, Residue::K];
    let all_shifted_atoms = synthesize_ideal_backbone(
        &all_shifted_seq,
        &[(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 2],
    );
    let buried_frames = [test_hse_frame(16, 10, 6); 2];
    let all_shifted_input = HseSapInput {
        residues: Some(&all_shifted_seq),
        ..HseSapInput::new(&all_shifted_atoms)
    };
    let all_shifted_titr = compute_propka_lite_3d_titration(
        &all_shifted_input,
        PropkaDomainSpec::FullAtomChain,
        &buried_frames,
        &[true, true],
        &[0, 0],
        &[None, None],
    )
    .expect("all-shifted titration");
    let ph55_expected = 1.0 / (1.0 + 10.0_f64.powf(5.50 - 7.50))
        + 1.0 / (1.0 + 10.0_f64.powf(5.50 - (10.00 - 0.32)))
        - 1.0 / (1.0 + 10.0_f64.powf(3.55 - 5.50))
        - 1.0 / (1.0 + 10.0_f64.powf((4.05 + 0.32) - 5.50));
    assert!(
        (f64::from(all_shifted_titr.charge_curve_ph55_95[0]) - ph55_expected).abs() < 1e-5,
        "Free N/C-termini must be preserved when unshifted_comp is empty: got {}, expected {ph55_expected}",
        all_shifted_titr.charge_curve_ph55_95[0]
    );
}

fn build_convex_protrusion_and_idr_fixture() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
    let mut seq = vec![Residue::A; 26];
    for r in &mut seq[0..6] {
        *r = Residue::E;
    }
    for r in &mut seq[18..26] {
        *r = Residue::K;
    }
    let make_atom = |ca: [f32; 3], cb: [f32; 3]| BackboneResidueAtoms {
        n: [ca[0] - 1.0, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.0, ca[1], ca[2]],
        o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
        cb,
    };
    let mut atoms = Vec::with_capacity(seq.len());
    atoms.push(make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]));
    let lower_pts: [[f32; 3]; 17] = [
        [2.5, -3.5, 0.0],
        [-2.5, -3.5, 0.0],
        [0.0, -3.5, 2.5],
        [0.0, -3.5, -2.5],
        [3.0, -4.5, 3.0],
        [-3.0, -4.5, 3.0],
        [3.0, -4.5, -3.0],
        [-3.0, -4.5, -3.0],
        [4.5, -5.0, 0.0],
        [-4.5, -5.0, 0.0],
        [0.0, -5.0, 4.5],
        [0.0, -5.0, -4.5],
        [2.0, -6.5, 2.0],
        [-2.0, -6.5, 2.0],
        [2.0, -6.5, -2.0],
        [-2.0, -6.5, -2.0],
        [0.0, -7.5, 0.0],
    ];
    for pt in lower_pts {
        atoms.push(make_atom(pt, [pt[0], pt[1] - 1.5, pt[2]]));
    }
    for k in 0u8..8 {
        let x = 40.0 + f32::from(k) * 3.8;
        atoms.push(make_atom([x, 0.0, 0.0], [x, 1.5, 0.0]));
    }
    (seq, atoms)
}

#[test]
fn test_electrostatic_patches_retains_convex_folded_protrusion_and_excludes_idr_tail() {
    let (seq, atoms) = build_convex_protrusion_and_idr_fixture();
    let mut plddt = vec![96u8; seq.len()];
    for q in &mut plddt[18..26] {
        *q = 60;
    }

    let (hotspots, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quality_track: PerResidue3dQuality::PredictedPlddt(&plddt),
        ..HseSapInput::new(&atoms)
    });

    assert_eq!(
        hotspots[0].hse_up, 0,
        "Convex protrusion E1 must have hse_up == 0"
    );
    assert!(
        hotspots[0].hse_down >= 13,
        "Convex protrusion E1 must have hse_down >= 13, got {}",
        hotspots[0].hse_down
    );
    assert!(
        summary
            .electrostatic_patches
            .iter()
            .any(|p| p.residue_1based.get() == 1 && p.hse_up == 0),
        "Maximally exposed convex folded residue E1 (hse_up=0, coord_10a>=13, pLDDT=96) must be retained: {:?}",
        summary.electrostatic_patches
    );
    assert!(
        hotspots[21].hse_up + hotspots[21].hse_down < 10,
        "Extended IDR tail K22 must have coord_10a < 10"
    );
    assert!(
        !summary
            .electrostatic_patches
            .iter()
            .any(|p| p.residue_1based.get() >= 19),
        "Extended moderate-pLDDT IDR tail must be excluded: {:?}",
        summary.electrostatic_patches
    );

    let high_plddt = vec![95u8; seq.len()];
    let (_, high_q_summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        quality_track: PerResidue3dQuality::PredictedPlddt(&high_plddt),
        ..HseSapInput::new(&atoms)
    });
    assert!(
        !high_q_summary
            .electrostatic_patches
            .iter()
            .any(|p| p.residue_1based.get() >= 19),
        "Extended tail with coord_10a < 10 must be excluded even at pLDDT=95: {:?}",
        high_q_summary.electrostatic_patches
    );
    assert!(
        high_q_summary
            .electrostatic_patches
            .iter()
            .any(|p| p.residue_1based.get() == 1 && p.hse_up == 0),
        "Convex folded residue E1 must remain included at pLDDT=95"
    );
}

#[test]
fn rca2_disulfide_pairs_total_count_exceeds_inline_cap_of_16() {
    // 18 well-separated disulfide pairs (C-C at 4.0 A CB-CB; pairs separated by 30 A in X,
    // sequence separation >= 5 via 4 inert Alanines between paired Cysteines).
    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    for pair_idx in 0..18usize {
        #[expect(
            clippy::cast_precision_loss,
            reason = "pair_idx < 18 fits exactly in f32"
        )]
        let base_x = (pair_idx as f32) * 30.0;
        // First Cys of pair
        seq.push(Residue::C);
        atoms.push(BackboneResidueAtoms {
            n: [base_x - 1.0, 0.0, 0.0],
            ca: [base_x, 0.0, 0.0],
            c: [base_x + 1.0, 0.0, 0.0],
            o: [base_x + 1.5, 0.5, 0.0],
            cb: [base_x, 1.5, 0.0],
        });
        // 4 spacer Alanines far away in Y so |i - j| == 5 >= MIN_DISULFIDE_SEQ_SEP
        for sp in 0..4usize {
            #[expect(clippy::cast_precision_loss, reason = "sp < 4 fits exactly in f32")]
            let y = 50.0 + (sp as f32) * 5.0;
            seq.push(Residue::A);
            atoms.push(BackboneResidueAtoms {
                n: [base_x - 1.0, y, 0.0],
                ca: [base_x, y, 0.0],
                c: [base_x + 1.0, y, 0.0],
                o: [base_x + 1.5, y + 0.5, 0.0],
                cb: [base_x, y + 1.5, 0.0],
            });
        }
        // Second Cys of pair: CB at [base_x, 5.5, 0.0] -> 4.0 A CB-CB, CA at [base_x, 5.2, 0.0] -> 5.2 A CA-CA
        seq.push(Residue::C);
        atoms.push(BackboneResidueAtoms {
            n: [base_x - 1.0, 5.2, 0.0],
            ca: [base_x, 5.2, 0.0],
            c: [base_x + 1.0, 5.2, 0.0],
            o: [base_x + 1.5, 5.7, 0.0],
            cb: [base_x, 5.5, 0.0],
        });
    }
    let (_, summary) = compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    });
    assert_eq!(
        summary.disulfide_pairs.len(),
        16,
        "Inline disulfide_pairs must cap at MAX_REPORTED_CYS_AUDIT_ENTRIES (16)"
    );
    assert_eq!(
        summary.disulfide_pairs_total_count, 18,
        "disulfide_pairs_total_count must report the full 18 detected disulfide pairs"
    );
}

#[test]
fn test_surface_sap_phi_and_propka_lite_per_residue_pkas_parity() {
    // 10 strong negative patches (Asp) + 2 positive patches (Arg) so MAX_REPORTED_HOTSPOTS=8
    // truncates positive patches in summary.electrostatic_patches while SurfaceSapPhiProfile retains them.
    let mut atoms = Vec::new();
    let mut seq = Vec::new();
    for i in 0..24usize {
        let base_x = (i as f32) * 1.4;
        let base_y = if i < 12 { 0.0 } else { 18.0 };
        let res = if i < 10 {
            Residue::D
        } else if i == 10 || i == 11 {
            Residue::A
        } else if i < 16 {
            Residue::R
        } else {
            Residue::V
        };
        seq.push(res);
        atoms.push(BackboneResidueAtoms {
            n: [base_x - 0.5, base_y, 0.0],
            ca: [base_x, base_y, 0.0],
            c: [base_x + 0.5, base_y, 0.0],
            o: [base_x + 0.5, base_y + 0.8, 0.0],
            cb: [base_x, base_y + 1.5, 0.0],
        });
    }
    let input = HseSapInput {
        residues: Some(&seq),
        ..HseSapInput::new(&atoms)
    };
    let (hotspots, _summary) = compute_spatial_conservation_hse_sap_with_input(&input);
    let prof = compute_surface_sap_and_phi_profile(&input);
    assert_eq!(prof.sap_scores.len(), seq.len());
    assert_eq!(prof.phi_15a.len(), seq.len());
    assert_eq!(prof.propka_lite_pkas.len(), seq.len());
    for (i, h) in hotspots.iter().enumerate() {
        assert_eq!(prof.hse_up[i], h.hse_up);
        let rounded_sap = (prof.sap_scores[i] * 1000.0).round() / 1000.0;
        assert!((rounded_sap - h.sap_8a).abs() < 1e-4);
    }
    assert!(
        prof.phi_15a[12..16].iter().any(|&p| p > 0.5),
        "Untruncated phi_15a must preserve positive Arg patch signal"
    );
    assert!(prof.propka_lite_pkas[0].is_some());
    assert!(prof.propka_lite_pkas[10].is_none()); // Ala non-ionizable
    assert_eq!(bjellqvist_model_pka(Residue::D), Some((4.05, true)));
    assert_eq!(bjellqvist_model_pka(Residue::A), None);
}
