//! Single-Source-of-Truth $O(L)$ 3D Indel Geometry Hoisting (`pvault_3d::indel_3d`,
//! `INV-INDEL-3D-PHYSICS-1`).
//!
//! Splits template-invariant 3D geometry ([`BaseIndel3dAtomGeom`]: $C_\alpha$ coordinates,
//! `u32` unbroken polymer `chain_seg_id`, and break-aware Kabsch–Sander DSSP interior/cap/turn/loop
//! [`IndelSsClass`]) from reference- and conditioning-sequence-dependent overlays
//! ([`SiteFusionReliability`] membrane/patch metadata and optional `ProteinMPNN` Shannon
//! structural constraint `I_MPNN(a) = log2(20) - H_2(p_MPNN,a)`),
//! preventing cross-reference cache poisoning between single-construct (`P_overlaid`) and batch
//! (`Q_overlaid`) scoring while reusing precomputed `HSE-up`/`CV_i` without extra `CaBlockAabb` passes.

use crate::dssp::{DsspHBondCounts, compute_dssp_with_hbonds_and_gaps};
use crate::math::dist_sq;
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX};
use pvault_core::epistasis::{
    Indel3dAtomSite, IndelSsClass, LOG2_20_BITS, OptionalUnitQ8, SiteFusionReliability,
};
use pvault_core::types::{
    PolymerGapRun, Residue, SecondaryStructure, canonicalize_polymer_gap_runs, has_gap_run_at_slice,
};

/// Template-invariant per-atom 3D indel geometry (`20 B`, `Copy`, `INV-INDEL-3D-PHYSICS-1`).
///
/// Safe to cache strictly by `PrecomputedCluster3d` pointer across single-construct and batch
/// evaluations because it contains zero reference-sequence or MPNN-conditioning state.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaseIndel3dAtomGeom {
    /// Template $C_\alpha$ coordinates in Ångströms (`[f32::NAN; 3]` when non-finite).
    pub ca_xyz: [f32; 3],
    /// Monotonic unbroken-polymer segment identifier (`u32`, zero saturation aliasing across `MAX_SEQ_LEN`).
    pub chain_seg_id: u32,
    /// Break-aware Kabsch–Sander DSSP secondary-structure indel tolerance class.
    pub ss_class: IndelSsClass,
}

const _: () = assert!(core::mem::size_of::<BaseIndel3dAtomGeom>() == 20);

/// Cohesive borrowed input descriptor for [`build_indel_3d_atom_sites`] (`INV-INDEL-3D-PHYSICS-1`).
#[derive(Copy, Clone, Debug)]
pub struct Indel3dProfileInput<'a> {
    /// Template backbone coordinates (`len == n_atoms`).
    pub atoms: &'a [BackboneResidueAtoms],
    /// **Native 3D template sequence** (never query-overlaid MPNN conditioning residues) for exact
    /// physical Kabsch–Sander DSSP Proline amide-H exclusion (`INV-3D-ESCOTT-PATCH-CV-1`).
    pub native_residues: Option<&'a [Residue]>,
    /// Canonical or raw polymer gap runs splitting backbone segments and DSSP cap boundaries.
    pub gap_runs: &'a [PolymerGapRun],
    /// Precomputed per-atom [`SiteFusionReliability`] (`len == atoms.len()`), reusing `HSE-up`/`CV_i`.
    pub reliability: &'a [SiteFusionReliability],
    /// Optional Dutton (2024) `ProteinMPNN` tied-ddG tensor `[n_atoms][20]` in nats.
    pub mpnn_ddg_nats: Option<&'a [[f32; 20]]>,
}

use crate::math::is_finite_xyz;

/// Computes monotonic `u32` unbroken polymer segment IDs (`len == atoms.len()`), incrementing
/// across every `PolymerGapRun`, physical peptide break (`dist_sq(C_{i-1}, N_i) > 6.25 Å²`), and
/// entry/exit across non-finite backbone frames.
fn compute_chain_segment_ids(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
) -> Vec<u32> {
    let n = atoms.len();
    let mut seg_ids = Vec::with_capacity(n);
    if n == 0 {
        return seg_ids;
    }
    let mut cur_seg = 0u32;
    let mut prev_valid = is_finite_xyz(atoms[0].ca) && is_finite_xyz(atoms[0].c);
    seg_ids.push(cur_seg);
    for i in 1..n {
        let curr = &atoms[i];
        let curr_ca_ok = is_finite_xyz(curr.ca);
        let curr_n_ok = is_finite_xyz(curr.n);
        let curr_c_ok = is_finite_xyz(curr.c);
        let broken = !prev_valid
            || !curr_ca_ok
            || !curr_n_ok
            || has_gap_run_at_slice(canon_gaps, i)
            || dist_sq(atoms[i - 1].c, curr.n) > PEPTIDE_BREAK_C_N_DIST_SQ_MAX;
        if broken {
            cur_seg = cur_seg.saturating_add(1);
        }
        seg_ids.push(cur_seg);
        prev_valid = curr_ca_ok && curr_c_ok;
    }
    seg_ids
}

/// Classifies Kabsch–Sander DSSP states into break-aware [`IndelSsClass`] interior vs. natural cap
/// vs. turn/loop (`INV-INDEL-3D-PHYSICS-1`).
///
/// An edge of a `Helix` or `Sheet` run that abuts an internal `chain_seg_id` break (missing-density
/// `PolymerGapRun` or physical break) is NEVER granted `HelixCap`/`SheetCap` status; only natural
/// transitions to `Turn`/`Loop` or chain termini qualify as caps.
fn classify_dssp_indel_ss_classes(
    states: &[SecondaryStructure],
    seg_ids: &[u32],
) -> Vec<IndelSsClass> {
    let n = states.len().min(seg_ids.len());
    let mut out = vec![IndelSsClass::CoilLoop; n];
    let mut i = 0usize;
    while i < n {
        match states[i] {
            SecondaryStructure::Loop => {
                out[i] = IndelSsClass::CoilLoop;
                i += 1;
            }
            SecondaryStructure::Turn => {
                out[i] = IndelSsClass::Turn;
                i += 1;
            }
            SecondaryStructure::Helix | SecondaryStructure::Sheet => {
                let kind = states[i];
                let seg = seg_ids[i];
                let start = i;
                let mut end = i + 1;
                while end < n && states[end] == kind && seg_ids[end] == seg {
                    end += 1;
                }
                let run_len = end - start;
                let n_edge_broken = start > 0 && seg_ids[start - 1] != seg;
                let c_edge_broken = end < n && seg_ids[end] != seg;
                let cap_depth = match kind {
                    SecondaryStructure::Helix => {
                        if run_len >= 6 {
                            2
                        } else {
                            1
                        }
                    }
                    SecondaryStructure::Sheet => 1,
                    SecondaryStructure::Turn | SecondaryStructure::Loop => 0,
                };
                let (cap_cls, int_cls) = if kind == SecondaryStructure::Helix {
                    (IndelSsClass::HelixCap, IndelSsClass::HelixInterior)
                } else {
                    (IndelSsClass::SheetCap, IndelSsClass::SheetInterior)
                };
                for (local_k, slot) in out[start..end].iter_mut().enumerate() {
                    let near_n_cap = !n_edge_broken && local_k < cap_depth;
                    let near_c_cap = !c_edge_broken && (run_len - 1 - local_k) < cap_depth;
                    *slot = if near_n_cap || near_c_cap {
                        cap_cls
                    } else {
                        int_cls
                    };
                }
                i = end;
            }
        }
    }
    out
}

/// Computes normalized uniform-reference `ProteinMPNN` Shannon information content
/// `u_MPNN = (log2(20) - H_2(p)) / log2(20) in [0.0, 1.0]` from a single-mutant `ddg_log_odds`
/// row in nats (`OptionalUnitQ8::NONE` if any entry is non-finite).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Normalized Shannon information ratio in [0.0, 1.0] fits cleanly in f32"
)]
pub fn compute_mpnn_site_info_unit(row: &[f32; 20]) -> OptionalUnitQ8 {
    let mut max_g = f64::NEG_INFINITY;
    for &g in row {
        if !g.is_finite() {
            return OptionalUnitQ8::NONE;
        }
        let gf = f64::from(g);
        if gf > max_g {
            max_g = gf;
        }
    }
    let mut weights = [0.0_f64; 20];
    let mut z = 0.0_f64;
    for (w, &g) in weights.iter_mut().zip(row.iter()) {
        let e = (f64::from(g) - max_g).exp();
        *w = e;
        z += e;
    }
    if !z.is_finite() || z <= 0.0 {
        return OptionalUnitQ8::NONE;
    }
    let inv_z = 1.0 / z;
    let mut entropy_bits = 0.0_f64;
    for &w in &weights {
        let p = w * inv_z;
        if p > 1e-15 {
            entropy_bits -= p * p.log2();
        }
    }
    let max_bits = f64::from(LOG2_20_BITS);
    let info_unit = ((max_bits - entropy_bits) / max_bits).clamp(0.0, 1.0);
    OptionalUnitQ8::from_unit_f32(info_unit as f32)
}

/// Hoists template-invariant [`BaseIndel3dAtomGeom`] (`ca_xyz`, `u32` `chain_seg_id`, break-aware
/// Kabsch–Sander DSSP `IndelSsClass`) together with per-residue Kabsch–Sander backbone H-bond
/// donor/acceptor counts (`0..=2` each) in a single $O(L)$ pass (`SE(3)`-invariant).
///
/// Passing `native_residues = None` executes strictly sequence-free backbone-only Kabsch–Sander
/// assignment (invariant to wild-type Proline identity).
#[must_use]
pub fn build_base_indel_3d_geom_with_hbonds(
    atoms: &[BackboneResidueAtoms],
    native_residues: Option<&[Residue]>,
    gap_runs: &[PolymerGapRun],
) -> (Vec<BaseIndel3dAtomGeom>, Vec<DsspHBondCounts>) {
    let n = atoms.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
    let seg_ids = compute_chain_segment_ids(atoms, canon_gaps.as_ref());
    let dssp_hb = compute_dssp_with_hbonds_and_gaps(atoms, native_residues, canon_gaps.as_ref());
    let ss_classes = classify_dssp_indel_ss_classes(&dssp_hb.dssp.states, &seg_ids);

    let geom = (0..n)
        .map(|idx| BaseIndel3dAtomGeom {
            ca_xyz: if is_finite_xyz(atoms[idx].ca) {
                atoms[idx].ca
            } else {
                [f32::NAN; 3]
            },
            chain_seg_id: seg_ids[idx],
            ss_class: ss_classes[idx],
        })
        .collect();
    (geom, dssp_hb.hbond_counts)
}

/// Hoists template-invariant [`BaseIndel3dAtomGeom`] (`ca_xyz`, `u32` `chain_seg_id`, break-aware
/// Kabsch–Sander DSSP `IndelSsClass`) in a single $O(L)$ pass (`~15 µs`, `SE(3)`-invariant).
#[must_use]
pub fn build_base_indel_3d_geom(
    atoms: &[BackboneResidueAtoms],
    native_residues: Option<&[Residue]>,
    gap_runs: &[PolymerGapRun],
) -> Vec<BaseIndel3dAtomGeom> {
    build_base_indel_3d_geom_with_hbonds(atoms, native_residues, gap_runs).0
}

/// Overlays per-reference [`SiteFusionReliability`] and optional `ProteinMPNN` `ddg_log_odds`
/// onto cached template-invariant [`BaseIndel3dAtomGeom`] in a single $O(L)$ pass (`~1–5 µs`).
#[must_use]
pub fn finalize_indel_3d_atom_sites(
    base_geom: &[BaseIndel3dAtomGeom],
    reliability: &[SiteFusionReliability],
    mpnn_ddg_nats: Option<&[[f32; 20]]>,
) -> Vec<Indel3dAtomSite> {
    let n = base_geom.len();
    let mut out = Vec::with_capacity(n);
    for (idx, &geom) in base_geom.iter().enumerate() {
        let rel = reliability
            .get(idx)
            .copied()
            .unwrap_or(SiteFusionReliability::NEUTRAL);
        let mpnn_info_unit = mpnn_ddg_nats
            .and_then(|rows| rows.get(idx))
            .map_or(OptionalUnitQ8::NONE, compute_mpnn_site_info_unit);
        out.push(Indel3dAtomSite {
            ca_xyz: geom.ca_xyz,
            chain_seg_id: geom.chain_seg_id,
            reliability: rel,
            ss_class: geom.ss_class,
            mpnn_info_unit,
        });
    }
    out
}

/// Convenience Single Source of Truth hoisting complete [`Indel3dAtomSite`] profiles from
/// [`Indel3dProfileInput`] in $O(L)$ (`INV-INDEL-3D-PHYSICS-1`).
#[must_use]
pub fn build_indel_3d_atom_sites(inp: &Indel3dProfileInput<'_>) -> Vec<Indel3dAtomSite> {
    let base = build_base_indel_3d_geom(inp.atoms, inp.native_residues, inp.gap_runs);
    finalize_indel_3d_atom_sites(&base, inp.reliability, inp.mpnn_ddg_nats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hse::{
        PerResidue3dQuality, SiteFusionTrackInput, build_site_fusion_reliability_track,
    };
    use crate::nerf::synthesize_ideal_backbone;

    fn make_ideal_helix_atoms(n: usize) -> Vec<BackboneResidueAtoms> {
        let seq = vec![Residue::A; n];
        let angles = vec![
            (
                -57.0_f32.to_radians(),
                -47.0_f32.to_radians(),
                core::f32::consts::PI,
            );
            n
        ];
        synthesize_ideal_backbone(&seq, &angles)
    }

    fn rotate_translate_atoms(atoms: &[BackboneResidueAtoms]) -> Vec<BackboneResidueAtoms> {
        // Proper SO(3) rotation (0.6 rad around X, then 1.1 rad around Z) + translation.
        let (sx, cx) = 0.6_f32.sin_cos();
        let (sz, cz) = 1.1_f32.sin_cos();
        let xform = |p: [f32; 3]| -> [f32; 3] {
            let y1 = cx * p[1] - sx * p[2];
            let z1 = sx * p[1] + cx * p[2];
            let x2 = cz * p[0] - sz * y1;
            let y2 = sz * p[0] + cz * y1;
            [x2 + 42.5, y2 - 17.25, z1 + 9.75]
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

    #[test]
    fn indel_3d_profile_se3_invariance_and_helix_cap_classification() {
        let atoms = make_ideal_helix_atoms(16);
        let seq = vec![Residue::A; 16];
        let rel = build_site_fusion_reliability_track(&SiteFusionTrackInput {
            atoms: &atoms,
            residues: Some(&seq),
            gap_runs: &[],
            quality: PerResidue3dQuality::Unannotated,
            tm_atom_mask: None,
            atom_conservation: None,
        });
        let sites = build_indel_3d_atom_sites(&Indel3dProfileInput {
            atoms: &atoms,
            native_residues: Some(&seq),
            gap_runs: &[],
            reliability: &rel,
            mpnn_ddg_nats: None,
        });
        assert_eq!(sites.len(), 16);
        assert!(sites.iter().all(|s| s.chain_seg_id == 0));
        // Middle of a 16-aa ideal alpha helix must be classified HelixInterior, ends HelixCap or CoilLoop.
        assert_eq!(sites[8].ss_class, IndelSsClass::HelixInterior);
        assert!(sites.iter().any(|s| s.ss_class == IndelSsClass::HelixCap));

        // Rigid SE(3) rotation + translation must produce bit-identical discrete fields and <1e-4 A distances.
        let atoms_rot = rotate_translate_atoms(&atoms);
        let rel_rot = build_site_fusion_reliability_track(&SiteFusionTrackInput {
            atoms: &atoms_rot,
            residues: Some(&seq),
            gap_runs: &[],
            quality: PerResidue3dQuality::Unannotated,
            tm_atom_mask: None,
            atom_conservation: None,
        });
        let sites_rot = build_indel_3d_atom_sites(&Indel3dProfileInput {
            atoms: &atoms_rot,
            native_residues: Some(&seq),
            gap_runs: &[],
            reliability: &rel_rot,
            mpnn_ddg_nats: None,
        });
        for i in 0..16 {
            assert_eq!(sites[i].chain_seg_id, sites_rot[i].chain_seg_id);
            assert_eq!(sites[i].ss_class, sites_rot[i].ss_class);
            assert_eq!(sites[i].reliability, sites_rot[i].reliability);
            assert_eq!(sites[i].mpnn_info_unit, sites_rot[i].mpnn_info_unit);
        }
        let d_orig = dist_sq(sites[5].ca_xyz, sites[7].ca_xyz).sqrt();
        let d_rot = dist_sq(sites_rot[5].ca_xyz, sites_rot[7].ca_xyz).sqrt();
        assert!((d_orig - d_rot).abs() < 1e-4);
    }

    #[test]
    fn polymer_gap_run_splits_chain_seg_id_and_suppresses_fake_caps() {
        let atoms = make_ideal_helix_atoms(16);
        let seq = vec![Residue::A; 16];
        let gaps = [PolymerGapRun::new(8, 5)];
        let base = build_base_indel_3d_geom(&atoms, Some(&seq), &gaps);
        assert_eq!(base[7].chain_seg_id, 0);
        assert_eq!(base[8].chain_seg_id, 1);

        // Directly test break-edge cap suppression on a contiguous helix split at idx 8.
        let states = vec![SecondaryStructure::Helix; 16];
        let mut segs = vec![0u32; 16];
        segs[8..].fill(1);
        let classes = classify_dssp_indel_ss_classes(&states, &segs);
        // Natural outer termini are HelixCap, while internal break-abutting edges (7 and 8) stay HelixInterior.
        assert_eq!(classes[0], IndelSsClass::HelixCap);
        assert_eq!(classes[7], IndelSsClass::HelixInterior);
        assert_eq!(classes[8], IndelSsClass::HelixInterior);
        assert_eq!(classes[15], IndelSsClass::HelixCap);
    }

    #[test]
    fn mpnn_shannon_info_is_unsaturated_for_locked_trp_and_zero_for_uniform() {
        let uniform = [0.0_f32; 20];
        let u_unit = compute_mpnn_site_info_unit(&uniform);
        assert!(u_unit.get().expect("finite uniform") < 1e-3);

        // 100%-locked Trp (idx 18 = 0.0, all others -30.0 nats): uniform-reference Shannon I_MPNN = log2(20).
        let mut locked_trp = [-30.0_f32; 20];
        locked_trp[18] = 0.0;
        let t_unit = compute_mpnn_site_info_unit(&locked_trp);
        let bits = t_unit.get().expect("finite locked trp") * LOG2_20_BITS;
        assert!((bits - LOG2_20_BITS).abs() < 0.02);

        // Non-finite logit fails closed to NONE.
        let mut nan_row = [0.0_f32; 20];
        nan_row[3] = f32::NAN;
        assert!(compute_mpnn_site_info_unit(&nan_row).is_none());
    }

    #[test]
    fn non_finite_coordinates_increment_chain_seg_id_without_aliasing() {
        let mut atoms = make_ideal_helix_atoms(10);
        atoms[4].ca = [f32::NAN; 3];
        let base = build_base_indel_3d_geom(&atoms, None, &[]);
        assert_eq!(base[3].chain_seg_id, 0);
        assert_ne!(base[4].chain_seg_id, base[3].chain_seg_id);
        assert_ne!(base[5].chain_seg_id, base[4].chain_seg_id);
        assert!(!base[4].ca_xyz[0].is_finite());
    }
}
