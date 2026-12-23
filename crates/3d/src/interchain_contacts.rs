//! Inter-Chain All-Heavy-Atom Contact Kernel, Katz & Kossiakoff (1986) 5-Dihedral Disulfide
//! Strain Energy (`DSE`), and Canonical 1-Based Unresolved Polymer Span Projection
//! (`pvault_3d::interchain_contacts`, `RM-196`, `INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`,
//! `INV-GEOM-DISULFIDE-DSE-3`).
//!
//! Architecture & Guarantees:
//! - Strictly uses [`crate::sidechain::reconstruct_modeled_residue_heavy_atoms`] (zero Dunbrack
//!   modal rotamer hallucination).
//! - Uses [`crate::state3di::CaBlockAabb`] with the mathematically conservative triangle-inequality
//!   envelope (`cutoff + MAX_TWO_RESIDUE_CA_REACH_A = cutoff + 15.5 Å`, strictly exceeding
//!   `2 × 7.31 Å` for head-to-head all-trans Arg–Arg sidechains), refined per candidate pair by
//!   exact `cutoff + max_ca_reach_a(res_i) + max_ca_reach_a(res_j)` for zero false negatives.
//! - Stores lazily reconstructed [`ResidueAllAtoms`] inside a contiguous `Vec<ResidueAllAtoms>`
//!   arena indexed by flat `u32` slots (`u32::MAX` = unbuilt; `4 B` per non-interface residue,
//!   zero jagged `Vec<Vec<T>>`).

use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq};
use crate::sidechain::{
    ResidueAllAtoms, reconstruct_modeled_residue_heavy_atoms, try_reconstruct_cys_sg_from_frame,
};
use crate::state3di::{CA_BLOCK_LEN, CaBlockAabb};
use core::f64::consts::PI;
use pvault_core::types::{
    CanonicalPos1, PolymerGapRun, RawRefSeqSegment, RefSegmentTarget, Residue,
    canonical_pos_1based_for_atom_with_segments, resolve_target_ref_accession,
};
use serde::{Deserialize, Serialize};

/// Canonical default inter-chain heavy-atom contact cutoff (`4.5 Å`).
pub const DEFAULT_INTERCHAIN_HEAVY_ATOM_CUTOFF_A: f32 = 4.5;
/// Minimum allowed user-supplied inter-chain heavy-atom contact cutoff (`0.5 Å`).
pub const MIN_INTERCHAIN_HEAVY_ATOM_CUTOFF_A: f32 = 0.5;
/// Maximum allowed user-supplied inter-chain heavy-atom contact cutoff (`12.0 Å`).
pub const MAX_INTERCHAIN_HEAVY_ATOM_CUTOFF_A: f32 = 12.0;

/// Conservative global upper bound (`15.5 Å`) on the sum of `CA`-to-farthest-heavy-atom distances
/// across any two canonical amino acids (`2 × 7.55 Å = 15.10 Å < 15.5 Å` for head-to-head
/// all-trans Arg–Arg), guaranteeing zero false negatives under `CaBlockAabb` pruning.
pub const MAX_TWO_RESIDUE_CA_REACH_A: f32 = 15.5;

/// Minimum $S_\gamma\text{–}S_\gamma$ distance (`0.50 Å`) admitting 5-dihedral disulfide DSE
/// evaluation (rejecting self-pairs and coincident-atom singularities).
pub const DISULFIDE_DSE_MIN_SG_DIST_A: f32 = 0.50;
/// Maximum $S_\gamma\text{–}S_\gamma$ distance (`3.50 Å`) admitting 5-dihedral disulfide DSE
/// evaluation (covering Petersen et al. 1999 ideal `2.033 Å`, `.p3d` `NeRF` `chi1` quantization up
/// to `2.95 Å`, and moderately strained bridges while returning `None` for non-bonded reduced Cys).
pub const DISULFIDE_DSE_MAX_SG_DIST_A: f32 = 3.50;

/// FMA ULP safety margin applied to `CaBlockAabb` and residue reach pruning thresholds.
const AABB_FMA_SLACK_A: f32 = 1e-2;
/// Minimum squared cross-product / bond-vector norm (`1e-6 Å^4` / `1e-6 Å^2`) required for
/// non-collinear 4-atom dihedral calculation.
const MIN_DIHEDRAL_NORM_SQ_F64: f64 = 1e-6;
/// Sentinel indicating an unbuilt lazy heavy-atom slot.
const UNBUILT_SLOT: u32 = u32::MAX;

/// Validated heavy-atom inter-chain contact cutoff distance strictly in `0.5..=12.0 Å`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct InterfaceCutoffA(f32);

impl Default for InterfaceCutoffA {
    #[inline]
    fn default() -> Self {
        Self(DEFAULT_INTERCHAIN_HEAVY_ATOM_CUTOFF_A)
    }
}

impl InterfaceCutoffA {
    /// Canonical `4.5 Å` heavy-atom interface cutoff.
    pub const DEFAULT: Self = Self(DEFAULT_INTERCHAIN_HEAVY_ATOM_CUTOFF_A);

    /// Validates `raw` is finite and within `0.5..=12.0 Å`.
    #[inline]
    pub fn try_new(raw: f32) -> Result<Self, f32> {
        if raw.is_finite()
            && (MIN_INTERCHAIN_HEAVY_ATOM_CUTOFF_A..=MAX_INTERCHAIN_HEAVY_ATOM_CUTOFF_A)
                .contains(&raw)
        {
            Ok(Self(raw))
        } else {
            Err(raw)
        }
    }

    /// Returns the validated cutoff distance in Angstroms.
    #[inline]
    #[must_use]
    pub const fn angstroms(self) -> f32 {
        self.0
    }
}

/// Exact per-residue upper bound (Å) from `CA` to the farthest canonical modeled heavy atom
/// (`N, CA, C, O, CB` + Engh & Huber 1991 sidechain geometry with generous `>= 0.20 Å` margin),
/// ensuring triangle-inequality-exact pre-filtering with zero false negatives.
#[inline]
#[must_use]
pub const fn max_ca_reach_a(res: Residue) -> f32 {
    match res {
        Residue::G | Residue::A | Residue::X => 2.80,
        Residue::S | Residue::C | Residue::U | Residue::V | Residue::T | Residue::P => 3.40,
        Residue::I | Residue::L | Residue::D | Residue::N | Residue::B => 4.40,
        Residue::M | Residue::E | Residue::Q | Residue::Z | Residue::J | Residue::H => 5.60,
        Residue::F => 5.70,
        Residue::K | Residue::O | Residue::Y | Residue::W => 6.80,
        Residue::R => 7.60,
    }
}

/// Exact heavy-atom inter-chain contact between a residue on the query chain and a residue on a
/// biological-assembly or same-frame partner chain (`INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct InterchainHeavyAtomContactDto {
    pub partner_chain: String,
    pub r_self_1based: CanonicalPos1,
    pub self_res: char,
    pub r_partner_1based: CanonicalPos1,
    pub partner_res: char,
    pub min_heavy_atom_dist_a: f32,
    pub self_atom: String,
    pub partner_atom: String,
    pub ca_dist_a: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cb_dist_a: Option<f32>,
}

/// Canonical 5-dihedral disulfide geometry and Katz & Kossiakoff (1986) empirical disulfide
/// dihedral strain energy (`DSE`, kJ/mol) on an explicit modeled `Cys–Cys` pair
/// (`INV-GEOM-DISULFIDE-DSE-3`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DisulfideStrainEnergyDto {
    pub sg_sg_dist_a: f32,
    pub chi1_i: f32,
    pub chi2_i: f32,
    pub chi3: f32,
    pub chi2_j: f32,
    pub chi1_j: f32,
    pub dse_kj_mol: f32,
}

/// Compact 1-based canonical unresolved residue interval derived from `polymer_gap_runs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct UnresolvedPolymerSpanDto {
    pub start_1based: CanonicalPos1,
    pub end_1based: CanonicalPos1,
    pub missing_len: u16,
}

/// Cohesive borrowed chain descriptor for exact all-heavy-atom inter-chain contact scanning
/// and single-pair heavy-atom / DSE measurement (`INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`).
#[derive(Copy, Clone)]
pub struct HeavyAtomChainView<'a> {
    pub chain_label: &'a str,
    pub residues: &'a [Residue],
    pub atoms: &'a [BackboneResidueAtoms],
    pub frame: &'a AnchoredTorsionFrame,
    /// Per-atom 1-based canonical coordinate (`len == atoms.len()`); `None` omits unmapped atoms
    /// (e.g. foreign chimeric segments on `PV3DREF1` chains).
    pub pos1_map: &'a [Option<CanonicalPos1>],
}

/// Exact heavy-atom + optional 5-dihedral `Cys–Cys` DSE measurement for a single residue pair.
#[derive(Clone, Debug, PartialEq)]
pub struct ResiduePairHeavyAtomMeasurement {
    pub ca_dist_a: f32,
    pub cb_dist_a: Option<f32>,
    pub min_heavy_atom_dist_a: f32,
    pub self_atom: &'static str,
    pub partner_atom: &'static str,
    pub disulfide_dse: Option<DisulfideStrainEnergyDto>,
}

#[inline]
const fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn round_milli(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn round_centi_f64(v: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Disulfide dihedral angles [-180, 180] deg and DSE [0, 85] kJ/mol fit losslessly in f32"
    )]
    let out = ((v * 100.0).round() / 100.0) as f32;
    out
}

#[inline]
fn resolve_real_cb(res: Residue, bb: &BackboneResidueAtoms) -> Option<[f32; 3]> {
    if res == Residue::G || !is_finite_xyz(bb.ca) || !is_finite_xyz(bb.cb) {
        return None;
    }
    (dist_sq(bb.cb, bb.ca) >= 0.25).then_some(bb.cb)
}

#[inline]
fn sub_f64(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    ]
}

#[inline]
fn dot_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Fail-closed right-handed IUPAC dihedral angle in radians (`[-pi, pi]`) evaluated in `f64`,
/// matching [`crate::nerf::dihedral_angle`] while returning `None` on non-finite or collinear
/// 4-atom geometries.
#[inline]
fn safe_dihedral_rad_f64(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> Option<f64> {
    if !(is_finite_xyz(p0) && is_finite_xyz(p1) && is_finite_xyz(p2) && is_finite_xyz(p3)) {
        return None;
    }
    let bond1 = sub_f64(p1, p0);
    let bond2 = sub_f64(p2, p1);
    let bond3 = sub_f64(p3, p2);
    let b2_sq = dot_f64(bond2, bond2);
    if !b2_sq.is_finite() || b2_sq <= MIN_DIHEDRAL_NORM_SQ_F64 {
        return None;
    }
    let norm1 = cross_f64(bond1, bond2);
    let norm2 = cross_f64(bond2, bond3);
    let n1_sq = dot_f64(norm1, norm1);
    let n2_sq = dot_f64(norm2, norm2);
    if !(n1_sq.is_finite()
        && n2_sq.is_finite()
        && n1_sq > MIN_DIHEDRAL_NORM_SQ_F64
        && n2_sq > MIN_DIHEDRAL_NORM_SQ_F64)
    {
        return None;
    }
    let b2_len = b2_sq.sqrt();
    let x_comp = dot_f64(norm1, norm2);
    let y_comp = b2_len * dot_f64(bond1, norm2);
    let rad = y_comp.atan2(x_comp);
    rad.is_finite().then_some(rad)
}

#[inline]
fn resolve_cys_cb_for_dse(bb: &BackboneResidueAtoms) -> Option<[f32; 3]> {
    if !is_finite_xyz(bb.n) || !is_finite_xyz(bb.ca) || dist_sq(bb.n, bb.ca) <= 1e-6 {
        return None;
    }
    if is_finite_xyz(bb.cb) && dist_sq(bb.cb, bb.ca) >= 0.25 {
        return Some(bb.cb);
    }
    None
}

/// Cohesive borrowed residue reference for [`compute_disulfide_strain_energy`].
#[derive(Copy, Clone)]
pub struct CysFrameResidueRef<'a> {
    pub residue: Residue,
    pub backbone: &'a BackboneResidueAtoms,
    pub frame: &'a AnchoredTorsionFrame,
    pub chain_len: usize,
    pub idx: usize,
}

/// Evaluates the 5 canonical disulfide torsions (`chi1_i`, `chi2_i`, `chi3`, `chi2_j`, `chi1_j`)
/// and Katz & Kossiakoff (1986) empirical dihedral strain energy (`dse_kj_mol`, kJ/mol) from two
/// modeled Cysteine sidechain frames (`INV-GEOM-DISULFIDE-DSE-3`).
///
/// Fails closed (`None`) whenever either residue is not `Residue::C`, either lacks authentically
/// modeled `chi_1` (`try_reconstruct_cys_sg_from_frame`), $S_\gamma\text{–}S_\gamma$ lies outside
/// `[0.50, 3.50] Å`, or any 4-atom dihedral triad is non-finite or collinear.
#[must_use]
pub fn compute_disulfide_strain_energy(
    cys_i: CysFrameResidueRef<'_>,
    cys_j: CysFrameResidueRef<'_>,
) -> Option<DisulfideStrainEnergyDto> {
    if cys_i.residue != Residue::C || cys_j.residue != Residue::C {
        return None;
    }
    let sg_i =
        try_reconstruct_cys_sg_from_frame(cys_i.backbone, cys_i.frame, cys_i.chain_len, cys_i.idx)?;
    let sg_j =
        try_reconstruct_cys_sg_from_frame(cys_j.backbone, cys_j.frame, cys_j.chain_len, cys_j.idx)?;
    let cb_i = resolve_cys_cb_for_dse(cys_i.backbone)?;
    let cb_j = resolve_cys_cb_for_dse(cys_j.backbone)?;
    compute_disulfide_strain_energy_from_atoms(
        CysDisulfideAtoms {
            n: cys_i.backbone.n,
            ca: cys_i.backbone.ca,
            cb: cb_i,
            sg: sg_i,
        },
        CysDisulfideAtoms {
            n: cys_j.backbone.n,
            ca: cys_j.backbone.ca,
            cb: cb_j,
            sg: sg_j,
        },
    )
}

/// Four Cartesian heavy atoms `(N, CA, CB, SG)` of one modeled Cysteine residue for
/// [`compute_disulfide_strain_energy_from_atoms`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CysDisulfideAtoms {
    pub n: [f32; 3],
    pub ca: [f32; 3],
    pub cb: [f32; 3],
    pub sg: [f32; 3],
}

/// Evaluates Katz & Kossiakoff (1986) 5-dihedral disulfide strain energy (`kJ/mol`) directly from
/// two validated [`CysDisulfideAtoms`] frames (`INV-GEOM-DISULFIDE-DSE-3`).
///
/// Equation (Katz & Kossiakoff 1986 *J. Biol. Chem.* 261:15480; Schmidt, Ho & Hogg 2006
/// *Biochemistry* 45:7429):
/// `DSE = 8.37*(1 + cos(3*chi1_i)) + 8.37*(1 + cos(3*chi1_j))`
/// `    + 4.18*(1 + cos(3*chi2_i)) + 4.18*(1 + cos(3*chi2_j))`
/// `    + 14.64*(1 + cos(2*chi3))  + 2.51*(1 + cos(3*chi3))`
#[must_use]
pub fn compute_disulfide_strain_energy_from_atoms(
    cys_i: CysDisulfideAtoms,
    cys_j: CysDisulfideAtoms,
) -> Option<DisulfideStrainEnergyDto> {
    let sg_sq = dist_sq(cys_i.sg, cys_j.sg);
    if !sg_sq.is_finite() {
        return None;
    }
    let sg_dist = sg_sq.sqrt();
    if !(DISULFIDE_DSE_MIN_SG_DIST_A..=DISULFIDE_DSE_MAX_SG_DIST_A).contains(&sg_dist) {
        return None;
    }

    let chi1_i = safe_dihedral_rad_f64(cys_i.n, cys_i.ca, cys_i.cb, cys_i.sg)?;
    let chi2_i = safe_dihedral_rad_f64(cys_i.ca, cys_i.cb, cys_i.sg, cys_j.sg)?;
    let chi3 = safe_dihedral_rad_f64(cys_i.cb, cys_i.sg, cys_j.sg, cys_j.cb)?;
    let chi2_j = safe_dihedral_rad_f64(cys_j.ca, cys_j.cb, cys_j.sg, cys_i.sg)?;
    let chi1_j = safe_dihedral_rad_f64(cys_j.n, cys_j.ca, cys_j.cb, cys_j.sg)?;

    let term_chi1 =
        8.37_f64 * (1.0 + (3.0 * chi1_i).cos()) + 8.37_f64 * (1.0 + (3.0 * chi1_j).cos());
    let term_chi2 =
        4.18_f64 * (1.0 + (3.0 * chi2_i).cos()) + 4.18_f64 * (1.0 + (3.0 * chi2_j).cos());
    let term_chi3 = 14.64_f64 * (1.0 + (2.0 * chi3).cos()) + 2.51_f64 * (1.0 + (3.0 * chi3).cos());
    let dse_kj_mol = (term_chi1 + term_chi2 + term_chi3).max(0.0);
    if !dse_kj_mol.is_finite() {
        return None;
    }

    let rad_to_deg = 180.0 / PI;
    Some(DisulfideStrainEnergyDto {
        sg_sg_dist_a: round_milli(sg_dist),
        chi1_i: round_centi_f64(chi1_i * rad_to_deg),
        chi2_i: round_centi_f64(chi2_i * rad_to_deg),
        chi3: round_centi_f64(chi3 * rad_to_deg),
        chi2_j: round_centi_f64(chi2_j * rad_to_deg),
        chi1_j: round_centi_f64(chi1_j * rad_to_deg),
        dse_kj_mol: round_centi_f64(dse_kj_mol),
    })
}

#[inline]
fn find_min_heavy_atom_pair(
    a_atoms: &ResidueAllAtoms,
    b_atoms: &ResidueAllAtoms,
) -> Option<(f32, &'static str, &'static str)> {
    let mut best_d2 = f32::INFINITY;
    let mut best_names: (&'static str, &'static str) = ("", "");
    let mut found = false;
    for a in a_atoms.atom_slice() {
        if !is_finite_xyz(a.pos) {
            continue;
        }
        for b in b_atoms.atom_slice() {
            if !is_finite_xyz(b.pos) {
                continue;
            }
            let d2 = dist_sq(a.pos, b.pos);
            if !d2.is_finite() {
                continue;
            }
            let better = !found
                || match d2.total_cmp(&best_d2) {
                    core::cmp::Ordering::Less => true,
                    core::cmp::Ordering::Equal => (a.cif_name, b.cif_name) < best_names,
                    core::cmp::Ordering::Greater => false,
                };
            if better {
                best_d2 = d2;
                best_names = (a.cif_name, b.cif_name);
                found = true;
            }
        }
    }
    found.then_some((best_d2, best_names.0, best_names.1))
}

/// Evaluates exact heavy-atom minimum distance, closest atom pair names, $C_\alpha$/$C_\beta$
/// distances, and optional Katz & Kossiakoff (1986) 5-dihedral disulfide strain energy for a
/// single explicit residue pair `(idx_a, idx_b)` across either the same chain or two paired chains.
#[must_use]
pub fn measure_residue_pair_heavy_atoms(
    chain_a: &HeavyAtomChainView<'_>,
    idx_a: usize,
    chain_b: &HeavyAtomChainView<'_>,
    idx_b: usize,
) -> Option<ResiduePairHeavyAtomMeasurement> {
    let &res_a = chain_a.residues.get(idx_a)?;
    let bb_a = chain_a.atoms.get(idx_a)?;
    let &res_b = chain_b.residues.get(idx_b)?;
    let bb_b = chain_b.atoms.get(idx_b)?;
    if !is_finite_xyz(bb_a.ca) || !is_finite_xyz(bb_b.ca) {
        return None;
    }
    let heavy_a = reconstruct_modeled_residue_heavy_atoms(
        res_a,
        0,
        bb_a,
        chain_a.frame,
        chain_a.atoms.len(),
        idx_a,
    );
    let heavy_b = reconstruct_modeled_residue_heavy_atoms(
        res_b,
        0,
        bb_b,
        chain_b.frame,
        chain_b.atoms.len(),
        idx_b,
    );
    let (best_d2, self_atom, partner_atom) = find_min_heavy_atom_pair(&heavy_a, &heavy_b)?;
    let ca_dist_a = round_milli(dist_sq(bb_a.ca, bb_b.ca).sqrt());
    let cb_dist_a = match (resolve_real_cb(res_a, bb_a), resolve_real_cb(res_b, bb_b)) {
        (Some(cb_a), Some(cb_b)) => Some(round_milli(dist_sq(cb_a, cb_b).sqrt())),
        _ => None,
    };
    let disulfide_dse = compute_disulfide_strain_energy(
        CysFrameResidueRef {
            residue: res_a,
            backbone: bb_a,
            frame: chain_a.frame,
            chain_len: chain_a.atoms.len(),
            idx: idx_a,
        },
        CysFrameResidueRef {
            residue: res_b,
            backbone: bb_b,
            frame: chain_b.frame,
            chain_len: chain_b.atoms.len(),
            idx: idx_b,
        },
    );
    Some(ResiduePairHeavyAtomMeasurement {
        ca_dist_a,
        cb_dist_a,
        min_heavy_atom_dist_a: round_milli(best_d2.sqrt()),
        self_atom,
        partner_atom,
        disulfide_dse,
    })
}

/// Flat `u32`-indexed lazy [`ResidueAllAtoms`] cache (`4 B` per untouched residue; zero jagged
/// allocations).
struct LazyHeavyAtomArena {
    slots: Vec<u32>,
    arena: Vec<ResidueAllAtoms>,
}

impl LazyHeavyAtomArena {
    fn new(chain_len: usize) -> Self {
        Self {
            slots: vec![UNBUILT_SLOT; chain_len],
            arena: Vec::new(),
        }
    }

    #[inline]
    fn get_or_build(&mut self, chain: &HeavyAtomChainView<'_>, idx: usize) -> &ResidueAllAtoms {
        let slot = self.slots[idx];
        if slot != UNBUILT_SLOT {
            return &self.arena[slot as usize];
        }
        let built = reconstruct_modeled_residue_heavy_atoms(
            chain.residues[idx],
            0,
            &chain.atoms[idx],
            chain.frame,
            chain.atoms.len(),
            idx,
        );
        let new_slot = u32::try_from(self.arena.len()).unwrap_or(u32::MAX - 1);
        self.arena.push(built);
        self.slots[idx] = new_slot;
        &self.arena[new_slot as usize]
    }
}

fn scan_single_partner_contacts(
    self_chain: &HeavyAtomChainView<'_>,
    self_arena: &mut LazyHeavyAtomArena,
    partner: &HeavyAtomChainView<'_>,
    cutoff: InterfaceCutoffA,
    out: &mut Vec<InterchainHeavyAtomContactDto>,
) {
    let n_self = self_chain
        .atoms
        .len()
        .min(self_chain.residues.len())
        .min(self_chain.pos1_map.len());
    let n_partner = partner
        .atoms
        .len()
        .min(partner.residues.len())
        .min(partner.pos1_map.len());
    if n_self == 0 || n_partner == 0 {
        return;
    }

    let cutoff_a = cutoff.angstroms();
    let cutoff_sq = cutoff_a * cutoff_a;
    let block_thresh = cutoff_a + MAX_TWO_RESIDUE_CA_REACH_A + AABB_FMA_SLACK_A;
    let block_thresh_sq = block_thresh * block_thresh;
    let partner_blocks = CaBlockAabb::from_points_with(&partner.atoms[..n_partner], |a| a.ca);
    let mut partner_arena = LazyHeavyAtomArena::new(n_partner);

    for i in 0..n_self {
        let Some(r_self_1based) = self_chain.pos1_map[i] else {
            continue;
        };
        let bb_i = &self_chain.atoms[i];
        if !is_finite_xyz(bb_i.ca) {
            continue;
        }
        let res_i = self_chain.residues[i];
        let reach_i = max_ca_reach_a(res_i);
        let cb_i_opt = resolve_real_cb(res_i, bb_i);

        for (blk_idx, blk) in partner_blocks.iter().enumerate() {
            if blk.min_dist_sq_to_point(bb_i.ca) > block_thresh_sq {
                continue;
            }
            let j_start = blk_idx * CA_BLOCK_LEN;
            let j_end = (j_start + CA_BLOCK_LEN).min(n_partner);
            for j in j_start..j_end {
                let Some(r_partner_1based) = partner.pos1_map[j] else {
                    continue;
                };
                let bb_j = &partner.atoms[j];
                if !is_finite_xyz(bb_j.ca) {
                    continue;
                }
                let res_j = partner.residues[j];
                let pair_ca_limit = cutoff_a + reach_i + max_ca_reach_a(res_j) + AABB_FMA_SLACK_A;
                let ca_d2 = dist_sq(bb_i.ca, bb_j.ca);
                if !ca_d2.is_finite() || ca_d2 > pair_ca_limit * pair_ca_limit {
                    continue;
                }

                let heavy_i = self_arena.get_or_build(self_chain, i);
                let heavy_j = partner_arena.get_or_build(partner, j);
                let Some((best_d2, self_atom, partner_atom)) =
                    find_min_heavy_atom_pair(heavy_i, heavy_j)
                else {
                    continue;
                };
                if best_d2 > cutoff_sq {
                    continue;
                }
                let cb_dist_a = match (cb_i_opt, resolve_real_cb(res_j, bb_j)) {
                    (Some(cb_i), Some(cb_j)) => Some(round_milli(dist_sq(cb_i, cb_j).sqrt())),
                    _ => None,
                };
                out.push(InterchainHeavyAtomContactDto {
                    partner_chain: partner.chain_label.to_owned(),
                    r_self_1based,
                    self_res: char::from(res_i.to_ascii_upper()),
                    r_partner_1based,
                    partner_res: char::from(res_j.to_ascii_upper()),
                    min_heavy_atom_dist_a: round_milli(best_d2.sqrt()),
                    self_atom: self_atom.to_owned(),
                    partner_atom: partner_atom.to_owned(),
                    ca_dist_a: round_milli(ca_d2.sqrt()),
                    cb_dist_a,
                });
            }
        }
    }
}

/// Computes the minimum squared $C_\alpha\text{–}C_\alpha$ distance between `a_atoms` and
/// `b_atoms`, pruning `CaBlockAabb` pairs whose exact AABB lower bound strictly exceeds
/// `prune_cap + 1e-3` (initialized from `upper_bound_d2` and tightened dynamically).
///
/// Exact for every pair with `d2 <= upper_bound_d2` (including exact ties for deterministic
/// `SE(3)` pose tie-breaking); returns `f32::INFINITY` when all pairs lie above `upper_bound_d2`.
#[must_use]
pub fn min_ca_distance_sq_pruned(
    a_atoms: &[BackboneResidueAtoms],
    a_blocks: &[CaBlockAabb],
    b_atoms: &[BackboneResidueAtoms],
    upper_bound_d2: f32,
) -> f32 {
    if a_atoms.is_empty() || b_atoms.is_empty() {
        return f32::INFINITY;
    }
    let b_blocks = CaBlockAabb::from_points_with(b_atoms, |a| a.ca);
    let mut local_best = f32::INFINITY;
    let mut prune_cap = upper_bound_d2;
    for (bi, blk_a) in a_blocks.iter().enumerate() {
        let i_start = bi * CA_BLOCK_LEN;
        let i_end = (i_start + CA_BLOCK_LEN).min(a_atoms.len());
        for (bj, blk_b) in b_blocks.iter().enumerate() {
            if prune_cap.is_finite() && blk_a.min_dist_sq_to_aabb(blk_b) > prune_cap + 1e-3 {
                continue;
            }
            let j_start = bj * CA_BLOCK_LEN;
            let j_end = (j_start + CA_BLOCK_LEN).min(b_atoms.len());
            for a in &a_atoms[i_start..i_end] {
                if !is_finite_xyz(a.ca) {
                    continue;
                }
                if prune_cap.is_finite() && blk_b.min_dist_sq_to_point(a.ca) > prune_cap + 1e-3 {
                    continue;
                }
                for b in &b_atoms[j_start..j_end] {
                    if !is_finite_xyz(b.ca) {
                        continue;
                    }
                    let d2 = dist_sq(a.ca, b.ca);
                    if d2.is_finite() && d2 < local_best {
                        local_best = d2;
                        if d2 < prune_cap {
                            prune_cap = d2;
                        }
                    }
                }
            }
        }
    }
    local_best
}

/// Scans exact all-heavy-atom inter-chain contacts between `self_chain` and one or more partner
/// chains already transformed into `self_chain`'s coordinate frame
/// (`INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`).
///
/// Output is deterministically sorted by
/// `(min_heavy_atom_dist_a asc, partner_chain, r_self_1based, r_partner_1based)`.
#[must_use]
pub fn scan_interchain_heavy_atom_contacts(
    self_chain: &HeavyAtomChainView<'_>,
    partners: &[HeavyAtomChainView<'_>],
    cutoff: InterfaceCutoffA,
) -> Vec<InterchainHeavyAtomContactDto> {
    let n_self = self_chain
        .atoms
        .len()
        .min(self_chain.residues.len())
        .min(self_chain.pos1_map.len());
    if n_self == 0 || partners.is_empty() {
        return Vec::new();
    }
    let mut self_arena = LazyHeavyAtomArena::new(n_self);
    let mut contacts = Vec::new();
    for partner in partners {
        scan_single_partner_contacts(self_chain, &mut self_arena, partner, cutoff, &mut contacts);
    }
    contacts.sort_unstable_by(|a, b| {
        a.min_heavy_atom_dist_a
            .total_cmp(&b.min_heavy_atom_dist_a)
            .then_with(|| a.partner_chain.cmp(&b.partner_chain))
            .then_with(|| a.r_self_1based.cmp(&b.r_self_1based))
            .then_with(|| a.r_partner_1based.cmp(&b.r_partner_1based))
    });
    contacts
}

/// Builds a per-atom canonical 1-based position map (`len == seq_len`) for a chain in either
/// linear (`origin_0based`) or piecewise-affine `PV3DREF1` chimeric coordinates.
#[must_use]
pub fn build_canonical_pos1_map(
    origin_0based: u16,
    seq_len: usize,
    canon_gap_runs: &[PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    ref_segment_target: RefSegmentTarget<'_>,
) -> Vec<Option<CanonicalPos1>> {
    let mut out = Vec::with_capacity(seq_len);
    for idx0 in 0..seq_len {
        let pos1 = canonical_pos_1based_for_atom_with_segments(
            origin_0based,
            seq_len,
            canon_gap_runs,
            ref_segments,
            ref_segment_target,
            idx0,
        )
        .and_then(|p| u16::try_from(p).ok())
        .and_then(CanonicalPos1::new);
        out.push(pos1);
    }
    out
}

/// Derives compact 1-based canonical unresolved residue spans `[start_1based, end_1based]` /
/// `missing_len` from already-canonicalized `polymer_gap_runs` (skipping physical-only breaks
/// with `missing_residues == 0`, and emitting only intra-target gaps on `PV3DREF1` chimeras).
#[must_use]
pub fn derive_unresolved_polymer_spans(
    origin_0based: u16,
    seq_len: usize,
    canon_gap_runs: &[PolymerGapRun],
    ref_segments: &[RawRefSeqSegment],
    ref_segment_target: RefSegmentTarget<'_>,
) -> Vec<UnresolvedPolymerSpanDto> {
    if canon_gap_runs.is_empty() || seq_len < 2 {
        return Vec::new();
    }
    let has_chimera_target = !ref_segments.is_empty()
        && resolve_target_ref_accession(ref_segments, ref_segment_target).is_some();

    let mut out = Vec::with_capacity(canon_gap_runs.len());
    for g in canon_gap_runs {
        if g.missing_residues == 0 || g.atom_idx == 0 || usize::from(g.atom_idx) >= seq_len {
            continue;
        }
        let after_idx = usize::from(g.atom_idx);
        let before_idx = after_idx - 1;
        if has_chimera_target {
            let Some(prev_pos) = canonical_pos_1based_for_atom_with_segments(
                origin_0based,
                seq_len,
                canon_gap_runs,
                ref_segments,
                ref_segment_target,
                before_idx,
            ) else {
                continue;
            };
            let Some(next_pos) = canonical_pos_1based_for_atom_with_segments(
                origin_0based,
                seq_len,
                canon_gap_runs,
                ref_segments,
                ref_segment_target,
                after_idx,
            ) else {
                continue;
            };
            if next_pos <= prev_pos.saturating_add(1) {
                continue;
            }
            let start_u = prev_pos + 1;
            let end_u = next_pos - 1;
            let missing_u = end_u - start_u + 1;
            if let (Ok(s16), Ok(e16), Ok(m16)) = (
                u16::try_from(start_u),
                u16::try_from(end_u),
                u16::try_from(missing_u),
            ) && let (Some(start_1based), Some(end_1based)) =
                (CanonicalPos1::new(s16), CanonicalPos1::new(e16))
            {
                out.push(UnresolvedPolymerSpanDto {
                    start_1based,
                    end_1based,
                    missing_len: m16,
                });
            }
        } else if ref_segments.is_empty() {
            let Some(prev_pos) = canonical_pos_1based_for_atom_with_segments(
                origin_0based,
                seq_len,
                canon_gap_runs,
                &[],
                RefSegmentTarget::PrimaryAccession,
                before_idx,
            ) else {
                continue;
            };
            let start_u = prev_pos + 1;
            let end_u = prev_pos + usize::from(g.missing_residues);
            if let (Ok(s16), Ok(e16)) = (u16::try_from(start_u), u16::try_from(end_u))
                && let (Some(start_1based), Some(end_1based)) =
                    (CanonicalPos1::new(s16), CanonicalPos1::new(e16))
            {
                out.push(UnresolvedPolymerSpanDto {
                    start_1based,
                    end_1based,
                    missing_len: g.missing_residues,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::{
        NerfBondGeometry, QuantizedAngle, nerf_place_atom_with_sincos, synthesize_ideal_backbone,
    };
    use core::f32::consts::PI as PI_F32;

    fn apply_se3_f32(rot_3x3: &[f32; 9], trans: [f32; 3], p: [f32; 3]) -> [f32; 3] {
        [
            rot_3x3[0] * p[0] + rot_3x3[1] * p[1] + rot_3x3[2] * p[2] + trans[0],
            rot_3x3[3] * p[0] + rot_3x3[4] * p[1] + rot_3x3[5] * p[2] + trans[1],
            rot_3x3[6] * p[0] + rot_3x3[7] * p[1] + rot_3x3[8] * p[2] + trans[2],
        ]
    }

    fn make_frame_with_chis(
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        chi_map: &[(usize, &[f32])],
    ) -> AnchoredTorsionFrame {
        let mut frame =
            AnchoredTorsionFrame::from_cartesian(residues, atoms, None).expect("encode frame");
        let mut chi_offsets = Vec::with_capacity(residues.len());
        let mut chi_slab = Vec::new();
        for (idx, &res) in residues.iter().enumerate() {
            let mask = frame.torsions[idx].chi_mask();
            let _ = res;
            chi_offsets.push(u32::try_from(chi_slab.len()).expect("chi offset"));
            let custom = chi_map
                .iter()
                .find_map(|&(i, vals)| (i == idx).then_some(vals));
            for k in 0..mask.count() {
                if let Some(vals) = custom
                    && let Some(&rad) = vals.get(k)
                {
                    chi_slab.push(QuantizedAngle::from_radians(rad));
                } else {
                    chi_slab.push(QuantizedAngle::UNMODELED);
                }
            }
        }
        frame.chi_offsets = chi_offsets;
        frame.chi_slab = chi_slab;
        frame
    }

    fn place_f32(
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        len: f32,
        angle_deg: f32,
        dihedral_deg: f32,
    ) -> [f32; 3] {
        let theta = angle_deg * (PI_F32 / 180.0);
        let chi = dihedral_deg * (PI_F32 / 180.0);
        let (sin_c, cos_c) = chi.sin_cos();
        nerf_place_atom_with_sincos(
            a,
            b,
            c,
            NerfBondGeometry::from_bond(len, theta),
            sin_c,
            cos_c,
        )
    }

    fn build_synthetic_disulfide_pair(
        chi1_i_deg: f32,
        chi2_i_deg: f32,
        chi3_deg: f32,
        chi2_j_deg: f32,
        chi1_j_deg: f32,
        sg_sg_len: f32,
    ) -> (CysDisulfideAtoms, CysDisulfideAtoms) {
        let n_i = [0.0, 0.0, 0.0];
        let ca_i = [1.458, 0.0, 0.0];
        let cb_i = place_f32([-1.0, 1.0, 0.0], n_i, ca_i, 1.521, 110.5, 0.0);
        let sg_i = place_f32(n_i, ca_i, cb_i, 1.808, 114.1, chi1_i_deg);
        let sg_j = place_f32(ca_i, cb_i, sg_i, sg_sg_len, 104.2, chi2_i_deg);
        let cb_j = place_f32(cb_i, sg_i, sg_j, 1.808, 104.2, chi3_deg);
        let ca_j = place_f32(sg_i, sg_j, cb_j, 1.521, 114.1, chi2_j_deg);
        let n_j = place_f32(sg_j, cb_j, ca_j, 1.458, 110.5, chi1_j_deg);
        (
            CysDisulfideAtoms {
                n: n_i,
                ca: ca_i,
                cb: cb_i,
                sg: sg_i,
            },
            CysDisulfideAtoms {
                n: n_j,
                ca: ca_j,
                cb: cb_j,
                sg: sg_j,
            },
        )
    }

    #[test]
    fn interface_cutoff_validation_bounds() {
        assert!(InterfaceCutoffA::try_new(0.5).is_ok());
        assert!(InterfaceCutoffA::try_new(4.5).is_ok());
        assert!(InterfaceCutoffA::try_new(12.0).is_ok());
        assert!(InterfaceCutoffA::try_new(0.49).is_err());
        assert!(InterfaceCutoffA::try_new(12.01).is_err());
        assert!(InterfaceCutoffA::try_new(f32::NAN).is_err());
        assert!(InterfaceCutoffA::try_new(f32::INFINITY).is_err());
        assert!(InterfaceCutoffA::try_new(-1.0).is_err());
    }

    #[test]
    fn katz_kossiakoff_1986_analytical_oracles_symmetry_and_se3_invariance() {
        let (ci_min, cj_min) =
            build_synthetic_disulfide_pair(-60.0, -60.0, -90.0, -60.0, -60.0, 2.033);
        let dse_min = compute_disulfide_strain_energy_from_atoms(ci_min, cj_min)
            .expect("valid staggered disulfide");
        assert!((dse_min.sg_sg_dist_a - 2.033).abs() < 0.01);
        assert!((dse_min.dse_kj_mol - 2.51).abs() < 0.05, "got {dse_min:?}");

        let (ci_max, cj_max) = build_synthetic_disulfide_pair(0.0, 0.0, 0.0, 0.0, 0.0, 2.033);
        let dse_max = compute_disulfide_strain_energy_from_atoms(ci_max, cj_max)
            .expect("valid eclipsed disulfide");
        assert!((dse_max.dse_kj_mol - 84.50).abs() < 0.05, "got {dse_max:?}");

        let (ci_asym, cj_asym) =
            build_synthetic_disulfide_pair(-55.0, 72.0, 102.0, -140.0, 165.0, 2.04);
        let d_ij = compute_disulfide_strain_energy_from_atoms(ci_asym, cj_asym).expect("asym i->j");
        let d_ji = compute_disulfide_strain_energy_from_atoms(cj_asym, ci_asym).expect("asym j->i");
        assert!(
            (d_ij.dse_kj_mol - d_ji.dse_kj_mol).abs() < 1e-6,
            "DSE(i,j) must equal DSE(j,i): {} vs {}",
            d_ij.dse_kj_mol,
            d_ji.dse_kj_mol
        );
        assert!((d_ij.chi3 - d_ji.chi3).abs() <= 0.02);
        assert!((d_ij.chi1_i - d_ji.chi1_j).abs() <= 0.02);
        assert!((d_ij.chi2_i - d_ji.chi2_j).abs() <= 0.02);

        let rot_z = [0.36_f32, -0.48, 0.80, 0.80, 0.60, 0.00, -0.48, 0.64, 0.60];
        let trans = [17.25_f32, -42.5, 9.125];
        let rot_atoms = |c: CysDisulfideAtoms| CysDisulfideAtoms {
            n: apply_se3_f32(&rot_z, trans, c.n),
            ca: apply_se3_f32(&rot_z, trans, c.ca),
            cb: apply_se3_f32(&rot_z, trans, c.cb),
            sg: apply_se3_f32(&rot_z, trans, c.sg),
        };
        let d_rot =
            compute_disulfide_strain_energy_from_atoms(rot_atoms(ci_asym), rot_atoms(cj_asym))
                .expect("rotated DSE");
        assert!((d_rot.dse_kj_mol - d_ij.dse_kj_mol).abs() < 0.05);
        assert!((d_rot.chi3 - d_ij.chi3).abs() < 0.05);

        let (ci_far, cj_far) =
            build_synthetic_disulfide_pair(-60.0, -60.0, -90.0, -60.0, -60.0, 4.2);
        assert!(compute_disulfide_strain_energy_from_atoms(ci_far, cj_far).is_none());
        assert!(compute_disulfide_strain_energy_from_atoms(ci_min, ci_min).is_none());
        let collinear = CysDisulfideAtoms {
            n: [0.0, 0.0, 0.0],
            ca: [1.0, 0.0, 0.0],
            cb: [2.0, 0.0, 0.0],
            sg: [3.0, 0.0, 0.0],
        };
        assert!(compute_disulfide_strain_energy_from_atoms(collinear, cj_min).is_none());
    }

    #[test]
    fn disulfide_dse_fails_closed_on_backbone_only_unmodeled_chi1() {
        let residues = [Residue::C, Residue::C];
        let angles = [(-1.0_f32, -0.7_f32, PI_F32); 2];
        let bb = synthesize_ideal_backbone(&residues, &angles);
        let unmodeled_frame = make_frame_with_chis(&residues, &bb, &[]);
        assert!(
            compute_disulfide_strain_energy(
                CysFrameResidueRef {
                    residue: Residue::C,
                    backbone: &bb[0],
                    frame: &unmodeled_frame,
                    chain_len: 2,
                    idx: 0,
                },
                CysFrameResidueRef {
                    residue: Residue::C,
                    backbone: &bb[1],
                    frame: &unmodeled_frame,
                    chain_len: 2,
                    idx: 1,
                },
            )
            .is_none(),
            "Backbone-only / AFDB Cys lacking authentic chi1 must fail closed to None"
        );
    }

    fn build_head_to_head_arg_partner(
        bb_a: &BackboneResidueAtoms,
        tip_pos: [f32; 3],
    ) -> BackboneResidueAtoms {
        let dir = [
            tip_pos[0] - bb_a.ca[0],
            tip_pos[1] - bb_a.ca[1],
            tip_pos[2] - bb_a.ca[2],
        ];
        let tip_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        assert!(
            tip_len > 6.5,
            "all-trans Arg reach should exceed 6.5 A, got {tip_len}"
        );
        let u = [dir[0] / tip_len, dir[1] / tip_len, dir[2] / tip_len];
        let perp = if u[0].abs() < 0.9 {
            let (cy, cz) = (-u[2], u[1]);
            let l = (cy * cy + cz * cz).sqrt();
            [0.0, cy / l, cz / l]
        } else {
            let (cx, cz) = (-u[2], u[0]);
            let l = (cx * cx + cz * cz).sqrt();
            [cx / l, 0.0, cz / l]
        };
        let r_mat = [
            2.0 * perp[0] * perp[0] - 1.0,
            2.0 * perp[0] * perp[1],
            2.0 * perp[0] * perp[2],
            2.0 * perp[1] * perp[0],
            2.0 * perp[1] * perp[1] - 1.0,
            2.0 * perp[1] * perp[2],
            2.0 * perp[2] * perp[0],
            2.0 * perp[2] * perp[1],
            2.0 * perp[2] * perp[2] - 1.0,
        ];
        let target_ca_b = [
            bb_a.ca[0] + u[0] * (2.0 * tip_len + 3.0),
            bb_a.ca[1] + u[1] * (2.0 * tip_len + 3.0),
            bb_a.ca[2] + u[2] * (2.0 * tip_len + 3.0),
        ];
        let rot_ca = apply_se3_f32(&r_mat, [0.0; 3], bb_a.ca);
        let tr = [
            target_ca_b[0] - rot_ca[0],
            target_ca_b[1] - rot_ca[1],
            target_ca_b[2] - rot_ca[2],
        ];
        BackboneResidueAtoms {
            n: apply_se3_f32(&r_mat, tr, bb_a.n),
            ca: apply_se3_f32(&r_mat, tr, bb_a.ca),
            c: apply_se3_f32(&r_mat, tr, bb_a.c),
            o: apply_se3_f32(&r_mat, tr, bb_a.o),
            cb: apply_se3_f32(&r_mat, tr, bb_a.cb),
        }
    }

    #[test]
    fn interchain_scan_zero_dunbrack_hallucination_and_head_to_head_arg_zero_miss() {
        let r_a = [Residue::R];
        let ang_a = [(-2.0_f32, 2.0_f32, PI_F32)];
        let bb_a = synthesize_ideal_backbone(&r_a, &ang_a);
        let trans_chis = [PI_F32, PI_F32, PI_F32, PI_F32];
        let frame_a = make_frame_with_chis(&r_a, &bb_a, &[(0, &trans_chis)]);
        let heavy_a =
            reconstruct_modeled_residue_heavy_atoms(Residue::R, 0, &bb_a[0], &frame_a, 1, 0);
        let tip_a = heavy_a
            .atom_slice()
            .iter()
            .max_by(|u, v| dist_sq(u.pos, bb_a[0].ca).total_cmp(&dist_sq(v.pos, bb_a[0].ca)))
            .expect("tip atom");
        let bb_b = [build_head_to_head_arg_partner(&bb_a[0], tip_a.pos)];
        let frame_b_modeled = make_frame_with_chis(&r_a, &bb_b, &[(0, &trans_chis)]);
        let frame_b_unmodeled = make_frame_with_chis(&r_a, &bb_b, &[]);
        let pos1 = [CanonicalPos1::new(1)];

        let self_view = HeavyAtomChainView {
            chain_label: "A",
            residues: &r_a,
            atoms: &bb_a,
            frame: &frame_a,
            pos1_map: &pos1,
        };
        let partner_modeled = HeavyAtomChainView {
            chain_label: "B",
            residues: &r_a,
            atoms: &bb_b,
            frame: &frame_b_modeled,
            pos1_map: &pos1,
        };
        let hits = scan_interchain_heavy_atom_contacts(
            &self_view,
            &[partner_modeled],
            InterfaceCutoffA::DEFAULT,
        );
        assert_eq!(
            hits.len(),
            1,
            "Head-to-head Arg-Arg at CA..CA > 16.5 A must NOT be pruned"
        );
        assert!(hits[0].ca_dist_a > 16.5, "ca_dist_a={}", hits[0].ca_dist_a);
        assert!(hits[0].min_heavy_atom_dist_a <= 3.5);

        let partner_unmodeled = HeavyAtomChainView {
            chain_label: "B",
            residues: &r_a,
            atoms: &bb_b,
            frame: &frame_b_unmodeled,
            pos1_map: &pos1,
        };
        let hits_unmodeled = scan_interchain_heavy_atom_contacts(
            &self_view,
            &[partner_unmodeled],
            InterfaceCutoffA::DEFAULT,
        );
        assert!(
            hits_unmodeled.is_empty(),
            "Unmodeled chi_slab must NOT synthesize Dunbrack Arg rotamers: {hits_unmodeled:?}"
        );
    }

    #[test]
    fn interchain_scan_glycine_cb_none_and_deterministic_ordering() {
        let res_a = [Residue::G, Residue::A];
        let ang_a = [(-1.0_f32, -0.7_f32, PI_F32); 2];
        let bb_a = synthesize_ideal_backbone(&res_a, &ang_a);
        let frame_a = make_frame_with_chis(&res_a, &bb_a, &[]);
        let bb_b: Vec<BackboneResidueAtoms> = bb_a
            .iter()
            .map(|a| BackboneResidueAtoms {
                n: [a.n[0] + 3.5, a.n[1], a.n[2]],
                ca: [a.ca[0] + 3.5, a.ca[1], a.ca[2]],
                c: [a.c[0] + 3.5, a.c[1], a.c[2]],
                o: [a.o[0] + 3.5, a.o[1], a.o[2]],
                cb: [a.cb[0] + 3.5, a.cb[1], a.cb[2]],
            })
            .collect();
        let frame_b = make_frame_with_chis(&res_a, &bb_b, &[]);
        let pos1 = [CanonicalPos1::new(10), CanonicalPos1::new(11)];
        let view_a = HeavyAtomChainView {
            chain_label: "A",
            residues: &res_a,
            atoms: &bb_a,
            frame: &frame_a,
            pos1_map: &pos1,
        };
        let view_b = HeavyAtomChainView {
            chain_label: "B",
            residues: &res_a,
            atoms: &bb_b,
            frame: &frame_b,
            pos1_map: &pos1,
        };
        let contacts =
            scan_interchain_heavy_atom_contacts(&view_a, &[view_b], InterfaceCutoffA::DEFAULT);
        assert!(!contacts.is_empty());
        for c in &contacts {
            if c.self_res == 'G' || c.partner_res == 'G' {
                assert!(
                    c.cb_dist_a.is_none(),
                    "Glycine contact must have cb_dist_a == None"
                );
            } else {
                assert!(
                    c.cb_dist_a.is_some(),
                    "Non-Gly contact must have cb_dist_a == Some"
                );
            }
        }
        for w in contacts.windows(2) {
            let k0 = (
                w[0].min_heavy_atom_dist_a.to_bits(),
                &w[0].partner_chain,
                w[0].r_self_1based,
                w[0].r_partner_1based,
            );
            let k1 = (
                w[1].min_heavy_atom_dist_a.to_bits(),
                &w[1].partner_chain,
                w[1].r_self_1based,
                w[1].r_partner_1based,
            );
            assert!(
                w[0].min_heavy_atom_dist_a < w[1].min_heavy_atom_dist_a
                    || (w[0].min_heavy_atom_dist_a.to_bits()
                        == w[1].min_heavy_atom_dist_a.to_bits()
                        && k0 <= k1)
            );
        }
    }

    #[test]
    fn derive_unresolved_polymer_spans_linear_and_physical_break() {
        let gaps = [
            PolymerGapRun::new(56, 14),
            PolymerGapRun::new(65, 0),
            PolymerGapRun::new(70, 3),
        ];
        let spans =
            derive_unresolved_polymer_spans(24, 82, &gaps, &[], RefSegmentTarget::PrimaryAccession);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].start_1based.get(), 81);
        assert_eq!(spans[0].end_1based.get(), 94);
        assert_eq!(spans[0].missing_len, 14);
        assert_eq!(spans[1].start_1based.get(), 109);
        assert_eq!(spans[1].end_1based.get(), 111);
        assert_eq!(spans[1].missing_len, 3);
    }

    #[test]
    fn min_ca_distance_sq_pruned_matches_brute_force_and_preserves_ties() {
        let mk_atom = |ca: [f32; 3]| BackboneResidueAtoms {
            n: [ca[0] - 1.45, ca[1], ca[2]],
            ca,
            c: [ca[0] + 1.52, ca[1], ca[2]],
            o: [ca[0] + 1.52, ca[1] + 1.23, ca[2]],
            cb: [ca[0], ca[1] - 1.52, ca[2]],
        };
        let a_atoms: Vec<BackboneResidueAtoms> = (0_u16..70)
            .map(|i| mk_atom([0.0, 0.0, f32::from(i) * 3.8]))
            .collect();
        let mut b_atoms: Vec<BackboneResidueAtoms> = (0_u16..70)
            .map(|i| mk_atom([4.0, 0.0, f32::from(i) * 3.8 + 1.5]))
            .collect();
        b_atoms[50] = mk_atom([f32::NAN, 0.0, 0.0]);
        let a_blocks = CaBlockAabb::from_points_with(&a_atoms, |a| a.ca);

        let mut brute = f32::INFINITY;
        for a in &a_atoms {
            for b in &b_atoms {
                if is_finite_xyz(a.ca) && is_finite_xyz(b.ca) {
                    brute = brute.min(dist_sq(a.ca, b.ca));
                }
            }
        }
        let exact = min_ca_distance_sq_pruned(&a_atoms, &a_blocks, &b_atoms, f32::INFINITY);
        assert!((exact - brute).abs() < 1e-5, "exact={exact}, brute={brute}");
        // Exact tie preservation (upper_bound_d2 == brute)
        let tied = min_ca_distance_sq_pruned(&a_atoms, &a_blocks, &b_atoms, brute);
        assert!((tied - brute).abs() < 1e-5, "tied={tied}, brute={brute}");
        // Tight upper bound below true minimum never under-reports (even with a NaN sentinel block)
        let pruned_with_nan =
            min_ca_distance_sq_pruned(&a_atoms, &a_blocks, &b_atoms, brute * 0.25);
        assert!(pruned_with_nan >= brute - 1e-5);
        // On clean finite coordinates, a tight upper bound below true minimum prunes all blocks
        let b_clean: Vec<BackboneResidueAtoms> = (0_u16..70)
            .map(|i| mk_atom([4.0, 0.0, f32::from(i) * 3.8 + 1.5]))
            .collect();
        let pruned_clean = min_ca_distance_sq_pruned(&a_atoms, &a_blocks, &b_clean, brute * 0.25);
        assert!(pruned_clean.is_infinite());
    }
}
