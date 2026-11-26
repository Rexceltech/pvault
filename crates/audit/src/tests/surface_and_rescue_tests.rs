//! Unit tests evicted from `surface_and_rescue.rs` covering MSA `{Cys, His}` conservation
//! monotonicity, covalent `SG-SG` disulfide guards, and camelid VHH FR2 hallmark protection.

use crate::projection::AtomConstructProjection;
use crate::rescue::protect_camelid_vhh_fr2_hallmark_priors;
use crate::surface_and_rescue::{
    MsaAtomConservationCtx, any_atom_is_covalent_sg_disulfide, project_msa_cys_his_freq_to_atoms,
};
use pvault_core::types::{CentroidCol0, ClusterId, Residue};
use pvault_query::reader::{CladeConservationProfile, ColumnConservationStats, FoldabilityTier};

fn make_col(
    col_idx: u16,
    non_gap_count: u32,
    occupancy: f32,
    p_c: f32,
    p_h: f32,
) -> ColumnConservationStats {
    let mut aa_frequencies = [0.0f32; 20];
    aa_frequencies[Residue::C.as_usize()] = p_c;
    aa_frequencies[Residue::H.as_usize()] = p_h;
    let rem = (1.0 - p_c - p_h).max(0.0);
    aa_frequencies[Residue::A.as_usize()] = rem;
    ColumnConservationStats {
        col_idx: CentroidCol0::new(col_idx).expect("col_idx"),
        dominant_residue: if p_c >= p_h { Residue::C } else { Residue::H },
        non_gap_count,
        occupancy,
        shannon_entropy_bits: 0.0,
        smoothed_entropy_bits: 0.0,
        info_content_bits: 4.0,
        top_residues: [pvault_core::types::LogoResidueCount {
            residue: Residue::A,
            count: 0,
        }; 4],
        aa_frequencies,
        dms_delta_e: [0.0; 20],
    }
}

#[test]
fn test_msa_cys_his_conservation_monotonicity_and_multidomain_coverage() {
    let seq = [Residue::C, Residue::C, Residue::H, Residue::A];
    let proj = AtomConstructProjection::<pvault_core::types::Construct>::identity(4);
    let aligned: Vec<Option<CentroidCol0>> = (0..4).map(CentroidCol0::new).collect();

    for (ng, occ) in [
        (4u32, 0.02f32),
        (5, 0.025),
        (10, 0.45),
        (20, 0.55),
        (60, 0.60),
    ] {
        let profile = CladeConservationProfile {
            cluster_id: ClusterId::new(1).expect("cid"),
            matched_seq_count: 200,
            total_cluster_seqs: 200,
            neff: 30.0,
            neff_per_sqrt_len: 15.0,
            foldability_tier: FoldabilityTier::ModerateConfidence,
            centroid_residues: seq.to_vec(),
            columns: vec![
                make_col(0, ng, occ, 1.0, 0.0),
                make_col(1, ng, occ, 1.0, 0.0),
                make_col(2, ng, occ, 0.0, 1.0),
                make_col(3, 100, 0.9, 0.0, 0.0),
            ],
        };
        let freqs = project_msa_cys_his_freq_to_atoms(
            MsaAtomConservationCtx {
                clade_profile: &profile,
                aligned_query_cols: &aligned,
            },
            &proj,
            &seq,
            4,
        )
        .expect("neff >= 20 with Cys");
        let cons = pvault_3d::hse::MsaMetalLigandConservation {
            neff: profile.neff,
            cys_his_freq_per_atom: &freqs,
        };
        assert!(
            cons.accepts_geometry3d_ligand(0)
                && cons.accepts_geometry3d_ligand(1)
                && cons.accepts_geometry3d_ligand(2),
            "Monotonicity violated for ng={ng}, occ={occ}: freqs={freqs:?}"
        );
        if occ < 0.50 {
            assert!(freqs[0].is_nan());
        } else {
            assert!((freqs[0] - 1.0).abs() < 1e-6);
        }
    }

    let unconserved = CladeConservationProfile {
        cluster_id: ClusterId::new(1).expect("cid"),
        matched_seq_count: 200,
        total_cluster_seqs: 200,
        neff: 40.0,
        neff_per_sqrt_len: 20.0,
        foldability_tier: FoldabilityTier::ModerateConfidence,
        centroid_residues: seq.to_vec(),
        columns: vec![
            make_col(0, 160, 0.80, 0.20, 0.05),
            make_col(1, 160, 0.80, 0.95, 0.0),
            make_col(2, 160, 0.80, 0.0, 0.95),
            make_col(3, 160, 0.80, 0.0, 0.0),
        ],
    };
    let freqs = project_msa_cys_his_freq_to_atoms(
        MsaAtomConservationCtx {
            clade_profile: &unconserved,
            aligned_query_cols: &aligned,
        },
        &proj,
        &seq,
        4,
    )
    .expect("freqs");
    let cons = pvault_3d::hse::MsaMetalLigandConservation {
        neff: unconserved.neff,
        cys_his_freq_per_atom: &freqs,
    };
    assert!(!cons.accepts_geometry3d_ligand(0));
    assert!(cons.accepts_geometry3d_ligand(1));
    assert!(cons.accepts_geometry3d_ligand(2));
}

#[test]
fn test_whole_chain_sg_disulfide_guard_refutes_interleaved_apo_metal_motif() {
    let mut sg_mask = vec![false; 20];
    sg_mask[2] = true;
    sg_mask[10] = true;
    sg_mask[5] = true;
    sg_mask[14] = true;
    assert!(any_atom_is_covalent_sg_disulfide(&[2, 5, 16, 19], &sg_mask));
    assert!(!any_atom_is_covalent_sg_disulfide(
        &[16, 17, 18, 19],
        &sg_mask
    ));
}

#[test]
fn protect_camelid_vhh_fr2_hallmark_priors_marks_tetrad_without_touching_human_vh() {
    let vhh: Vec<Residue> = "AASGFWFRQAPGKEREFVAAIS"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut priors: Vec<pvault_3d::ResidueEvolutionaryPrior> = vhh
        .iter()
        .enumerate()
        .map(|(i, &r)| pvault_3d::ResidueEvolutionaryPrior {
            construct_pos: pvault_core::types::ConstructPos1::new(
                u16::try_from(i + 1).expect("pos"),
            ),
            wt_residue: r,
            shannon_entropy_bits: 1.5,
            ..pvault_3d::ResidueEvolutionaryPrior::default()
        })
        .collect();
    protect_camelid_vhh_fr2_hallmark_priors(&vhh, &mut priors);
    for &idx in &[6usize, 13, 14, 16] {
        assert!(
            priors[idx].is_protected_site,
            "VHH FR2 hallmark prior at idx {idx} must be protected"
        );
    }
    assert!(!priors[12].is_protected_site);

    let human_vh: Vec<Residue> = "AASGFWVRQAPGKGLEWVAAIS"
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let mut hpriors: Vec<pvault_3d::ResidueEvolutionaryPrior> = human_vh
        .iter()
        .enumerate()
        .map(|(i, &r)| pvault_3d::ResidueEvolutionaryPrior {
            construct_pos: pvault_core::types::ConstructPos1::new(
                u16::try_from(i + 1).expect("pos"),
            ),
            wt_residue: r,
            shannon_entropy_bits: 1.5,
            ..pvault_3d::ResidueEvolutionaryPrior::default()
        })
        .collect();
    protect_camelid_vhh_fr2_hallmark_priors(&human_vh, &mut hpriors);
    assert!(hpriors.iter().all(|p| !p.is_protected_site));
}
