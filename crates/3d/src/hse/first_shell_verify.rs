//! Harding (2004/2006) 3D First-Shell Metal Donor Narrowing Verification
//! (`pvault_3d::hse::first_shell_verify`, `INV-W12-EXCISION-PROSTHETIC-DONORS-2`).
//!
//! Verifies whether a 3- or 4-donor `{Cys, His}` transition-metal pocket forms a valid first-shell
//! coordination center whose `<= 2.80 Å` shell strictly excludes every modeled `{Asp, Glu}`
//! carboxylate oxygen (`OD1`/`OD2`, `OE1`/`OE2`), failing closed whenever any donor or terminal
//! carboxylate oxygen lacks authentic modeled sidechain dihedrals.

use super::cys_metal_solver::{
    DonorShell, LigandDonorAtoms, MetalLigandNode, center_clique_nodes_at_origin,
    project_onto_donor_shells, resolve_donor_sphere, sphere_centroid, trilaterate_three_spheres,
    validate_metal_center,
};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq, dot, sub};
use crate::sidechain::{
    frame_has_authentic_sidechain_chis, reconstruct_modeled_residue_heavy_atoms,
    try_reconstruct_cys_sg_from_frame, try_reconstruct_his_nd1_ne2_from_frame,
};
use crate::state3di::resolve_residue_cb;
use pvault_core::types::Residue;

/// First-shell Harding (2004/2006) $M\text{–}O_{\text{carboxyl}}$ exclusion radius (`2.80 Å`) for
/// verifying that pocket `{Asp, Glu}` residues lie strictly outside the first coordination sphere
/// of a `{Cys, His}` transition-metal center (`INV-W12-EXCISION-PROSTHETIC-DONORS-2`).
pub const METAL_FIRST_SHELL_CARBOXYLATE_MAX_A: f32 = 2.80;

fn collect_modeled_carboxylate_oxygens(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    chi_frame: &AnchoredTorsionFrame,
    carboxylate_atoms: &[usize],
) -> Option<Vec<[f32; 3]>> {
    let mut oxygens = Vec::with_capacity(carboxylate_atoms.len().saturating_mul(2));
    for &idx in carboxylate_atoms {
        let res = *residues.get(idx)?;
        if !matches!(res, Residue::D | Residue::E) {
            return None;
        }
        let bb = atoms.get(idx)?;
        let built =
            reconstruct_modeled_residue_heavy_atoms(res, 0, bb, chi_frame, atoms.len(), idx);
        let mut found_for_res = 0u8;
        for a in built.atom_slice() {
            if matches!(a.cif_name, "OD1" | "OD2" | "OE1" | "OE2")
                && a.pos[0].is_finite()
                && a.pos[1].is_finite()
                && a.pos[2].is_finite()
            {
                oxygens.push(a.pos);
                found_for_res = found_for_res.saturating_add(1);
            }
        }
        // Fail closed when any candidate carboxylate lacks both modeled terminal oxygens.
        if found_for_res < 2 {
            return None;
        }
    }
    Some(oxygens)
}

fn build_heavy_ch_metal_nodes(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    chi_frame: &AnchoredTorsionFrame,
    soft_ch_atoms: &[usize],
) -> Option<([MetalLigandNode; 4], usize)> {
    let k = soft_ch_atoms.len();
    if !(3..=4).contains(&k) {
        return None;
    }
    let dummy = MetalLigandNode {
        seq_idx: 0,
        is_cys: true,
        ca: [0.0; 3],
        cb: [0.0; 3],
        unit_dir: [1.0, 0.0, 0.0],
        donors: LigandDonorAtoms::CysBackboneOnly,
    };
    let mut out = [dummy; 4];
    for (slot, &idx) in out.iter_mut().take(k).zip(soft_ch_atoms.iter()) {
        let res = *residues.get(idx)?;
        let bb = atoms.get(idx)?;
        let cb = resolve_residue_cb(bb);
        let ca_to_cb = sub(cb, bb.ca);
        let sq = dot(ca_to_cb, ca_to_cb);
        if !sq.is_finite() || sq <= 1e-6 {
            return None;
        }
        let inv = 1.0 / sq.sqrt();
        let unit_dir = [ca_to_cb[0] * inv, ca_to_cb[1] * inv, ca_to_cb[2] * inv];
        let (is_cys, donors) = match res {
            Residue::C => {
                let sg = try_reconstruct_cys_sg_from_frame(bb, chi_frame, atoms.len(), idx)?;
                let sg_to_cb = sub(cb, sg);
                let s_sq = dot(sg_to_cb, sg_to_cb);
                if !s_sq.is_finite() || s_sq <= 1e-6 {
                    return None;
                }
                let s_inv = 1.0 / s_sq.sqrt();
                (
                    true,
                    LigandDonorAtoms::CysWithSg {
                        sg,
                        sg_to_cb_unit: [
                            sg_to_cb[0] * s_inv,
                            sg_to_cb[1] * s_inv,
                            sg_to_cb[2] * s_inv,
                        ],
                    },
                )
            }
            Residue::H => {
                let his = try_reconstruct_his_nd1_ne2_from_frame(bb, chi_frame, atoms.len(), idx)?;
                (false, LigandDonorAtoms::HisWithImidazole(his))
            }
            _ => return None,
        };
        *slot = MetalLigandNode {
            seq_idx: idx,
            is_cys,
            ca: bb.ca,
            cb,
            unit_dir,
            donors,
        };
    }
    Some((out, k))
}

/// Verifies via authentic Harding (2004/2006) 3D heavy-atom donor-shell trilateration that
/// `soft_ch_atoms` (`3..=4` `{Cys, His}` donors) form at least one valid first-shell transition
/// metal coordination center `z` AND every `{Asp, Glu}` residue in `carboxylate_atoms` has both
/// modeled terminal carboxylate oxygens (`OD1`/`OD2`, `OE1`/`OE2`) lying strictly outside the
/// `2.80 Å` first coordination shell of **every** valid center `z`
/// (`INV-W12-EXCISION-PROSTHETIC-DONORS-2`).
///
/// Fails closed (`false`) whenever authentic sidechain torsions are absent, any `{Cys, His}` donor
/// or `{Asp, Glu}` carboxylate oxygen is unmodeled, or any valid `{Cys, His}` metal center places
/// a carboxylate oxygen within `<= 2.80 Å`.
#[must_use]
pub fn verify_soft_ch_first_shell_excludes_carboxylates(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    chi_frame: &AnchoredTorsionFrame,
    soft_ch_atoms: &[usize],
    carboxylate_atoms: &[usize],
) -> bool {
    if carboxylate_atoms.is_empty() || !frame_has_authentic_sidechain_chis(chi_frame, atoms.len()) {
        return false;
    }
    let Some(oxygens) =
        collect_modeled_carboxylate_oxygens(atoms, residues, chi_frame, carboxylate_atoms)
    else {
        return false;
    };
    let Some((nodes_buf, k)) =
        build_heavy_ch_metal_nodes(atoms, residues, chi_frame, soft_ch_atoms)
    else {
        return false;
    };
    let origin = nodes_buf[0].cb;
    let node_refs: Vec<&MetalLigandNode> = nodes_buf[..k].iter().collect();
    let local_buf = center_clique_nodes_at_origin(&node_refs);
    let local_nodes = &local_buf[..k];

    let mut radices = [1usize; 4];
    let mut combos = 1usize;
    for (slot, node) in radices.iter_mut().zip(local_nodes.iter()) {
        *slot = if node.is_cys { 1 } else { 4 };
        combos *= *slot;
    }
    let excl_sq = METAL_FIRST_SHELL_CARBOXYLATE_MAX_A * METAL_FIRST_SHELL_CARBOXYLATE_MAX_A;
    let mut spheres_buf = [resolve_donor_sphere(&local_nodes[0], DonorShell::Cys); 4];
    let mut seeds = [[0.0f32; 3]; 5];
    let mut valid_centers = 0usize;

    for mut combo in 0..combos {
        for ((slot, node), &radix) in spheres_buf
            .iter_mut()
            .zip(local_nodes.iter())
            .zip(radices.iter())
        {
            let state = combo % radix;
            combo /= radix;
            let shell = if node.is_cys {
                DonorShell::Cys
            } else {
                match state {
                    0 => DonorShell::HisNd1,
                    1 => DonorShell::HisNe2,
                    2 => DonorShell::HisNd1Flip,
                    _ => DonorShell::HisNe2Flip,
                }
            };
            *slot = resolve_donor_sphere(node, shell);
        }
        let active_spheres = &spheres_buf[..k];
        seeds[0] = sphere_centroid(active_spheres);
        let mut seed_count = 1usize;
        trilaterate_three_spheres(
            [active_spheres[0], active_spheres[1], active_spheres[2]],
            &mut seeds,
            &mut seed_count,
        );
        if k == 4 {
            trilaterate_three_spheres(
                [active_spheres[0], active_spheres[1], active_spheres[3]],
                &mut seeds,
                &mut seed_count,
            );
        }
        for &seed in &seeds[..seed_count] {
            for z_local in [
                seed,
                project_onto_donor_shells(local_nodes, active_spheres, seed),
            ] {
                if validate_metal_center(local_nodes, active_spheres, z_local).is_some() {
                    valid_centers += 1;
                    let z_world = [
                        z_local[0] + origin[0],
                        z_local[1] + origin[1],
                        z_local[2] + origin[2],
                    ];
                    if oxygens.iter().any(|&o| dist_sq(o, z_world) <= excl_sq) {
                        return false;
                    }
                }
            }
        }
    }
    valid_centers > 0
}
