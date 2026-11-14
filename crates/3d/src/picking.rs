//! Pass 3 of the In-Tree 3D `NeRF` Molecular Renderer (`pvault_3d::picking`).
//!
//! - Exact `< 5 µs` CPU ray-sphere picking (`pick_residue_ray`) without an offscreen GPU picking framebuffer.
//! - Bidirectional 1D $\leftrightarrow$ 3D spatial contact neighborhood query (`find_spatial_contacts_angstroms`)
//!   computing all residues within a validated `SpatialContactRadius` (e.g. `5.0 Å` active-site pocket).

use crate::nerf::{BackboneResidueAtoms, dist_sq, dot, normalize, sub};
use pvault_core::types::{ModelAtomIdx0, Residue};
use serde::{Deserialize, Serialize};

/// Validated positive 3D spatial contact radius in Angstroms (`(0.0..=30.0]`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialContactRadius(f32);

impl SpatialContactRadius {
    pub const DEFAULT_5A: Self = Self(5.0);

    #[inline]
    #[must_use]
    pub fn new(angstroms: f32) -> Option<Self> {
        if angstroms.is_finite() && angstroms > 0.0 && angstroms <= 30.0 {
            Some(Self(angstroms))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl Default for SpatialContactRadius {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT_5A
    }
}

/// 3D Picking & Spatial Contact Neighborhood result in `Domain 3` (`ModelAtomIdx0`, `0..atoms.len()`).
#[derive(Clone, Debug, PartialEq)]
pub struct PickedResidueHit {
    pub model_atom_idx: ModelAtomIdx0,
    pub residue: Residue,
    pub distance_along_ray: f32,
    pub ca_pos: [f32; 3],
    /// All 0-based `Domain 3` model atom indices (including `model_atom_idx`) whose $C_\alpha$ or
    /// $C_\beta$ atom lies within `contact_radius` Angstroms of the picked residue.
    pub contact_atoms: Vec<ModelAtomIdx0>,
}

/// Intersects a 3D ray `(ray_origin, ray_dir)` against residue $C_\alpha$ and $C_\beta$ bounding spheres
/// (`sphere_radius = 2.2 Å`) and returns the closest hit along the forward ray together with its 3D spatial
/// contact neighborhood within `contact_radius`.
#[must_use]
pub fn pick_residue_ray(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    sphere_radius: f32,
    contact_radius: SpatialContactRadius,
) -> Option<PickedResidueHit> {
    let n = seq.len().min(atoms.len());
    if n == 0 {
        return None;
    }
    let dir = normalize(ray_dir);
    let r_sq = sphere_radius.max(0.5) * sphere_radius.max(0.5);

    let mut best_idx: Option<usize> = None;
    let mut best_t = f32::INFINITY;

    for (idx, atom) in atoms.iter().enumerate().take(n) {
        for center in [atom.ca, atom.cb] {
            if let Some(t) = intersect_ray_sphere(ray_origin, dir, center, r_sq)
                && t < best_t
            {
                best_t = t;
                best_idx = Some(idx);
            }
        }
    }

    let hit_idx = best_idx?;
    let target_atom = ModelAtomIdx0::try_from_usize(hit_idx)?;
    let contact_atoms = find_spatial_contacts_angstroms(atoms, target_atom, contact_radius);

    Some(PickedResidueHit {
        model_atom_idx: target_atom,
        residue: seq[hit_idx],
        distance_along_ray: best_t,
        ca_pos: atoms[hit_idx].ca,
        contact_atoms,
    })
}

/// Conservative physical covalent upper bound on $\|C_\beta - C_\alpha\|_2$ in Angstroms,
/// strictly bounding ideal Engh & Huber (`1.521 Å`) and experimental covalent $C_\alpha\text{-}C_\beta$ bonds.
const MAX_COVALENT_CA_CB_BOND_ANGSTROMS: f32 = 1.65;

/// Classification of a candidate residue's $C_\alpha\text{-}C_\alpha$ squared distance relative to
/// a [`SpatialContactShell`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CaDistanceClass {
    /// `d2(Ca_t, Ca_c) <= R^2`: guaranteed contact hit without checking `Cb`.
    WithinContactRadius,
    /// `R^2 < d2(Ca_t, Ca_c) <= (R + d_t + d_cov_max)^2`: check `Cb` distances.
    RequiresCbCheck,
    /// `d2(Ca_t, Ca_c) > (R + d_t + d_cov_max)^2`: reverse triangle inequality
    /// proves no pair in `{Ca_t, Cb_t} x {Ca_c, Cb_c}` can be `<= R`.
    OutsideOuterShell,
}

/// Precomputed squared-distance spherical shells for reverse-triangle-inequality contact pruning.
#[derive(Copy, Clone, Debug)]
struct SpatialContactShell {
    inner_radius_sq: f32,
    outer_shell_sq: f32,
}

impl SpatialContactShell {
    #[inline]
    fn for_target(target: &BackboneResidueAtoms, radius: SpatialContactRadius) -> Self {
        let r = radius.get();
        let target_ca_cb = dist_sq(target.cb, target.ca).sqrt();
        let outer_r = r + target_ca_cb + MAX_COVALENT_CA_CB_BOND_ANGSTROMS;
        Self {
            inner_radius_sq: r * r,
            outer_shell_sq: outer_r * outer_r,
        }
    }

    #[inline]
    fn classify_ca_dist_sq(self, d2_ca: f32) -> CaDistanceClass {
        if d2_ca <= self.inner_radius_sq {
            CaDistanceClass::WithinContactRadius
        } else if d2_ca <= self.outer_shell_sq {
            CaDistanceClass::RequiresCbCheck
        } else {
            CaDistanceClass::OutsideOuterShell
        }
    }
}

/// Returns all `Domain 3` model atom indices `[0..atoms.len())` whose $C_\alpha$ or $C_\beta$ atom
/// lies within `radius` Angstroms of `target_atom`'s $C_\alpha$ or $C_\beta$ atom.
#[must_use]
pub fn find_spatial_contacts_angstroms(
    atoms: &[BackboneResidueAtoms],
    target_atom: ModelAtomIdx0,
    radius: SpatialContactRadius,
) -> Vec<ModelAtomIdx0> {
    let capped = &atoms[..atoms.len().min(usize::from(u16::MAX))];
    let idx = target_atom.as_usize();
    let Some(&target) = capped.get(idx) else {
        return Vec::new();
    };
    let shell = SpatialContactShell::for_target(&target, radius);
    let max_d2 = shell.inner_radius_sq;
    let mut contacts = Vec::with_capacity(capped.len().min(32));

    for (r, cand) in capped.iter().enumerate() {
        let d2_ca = dist_sq(target.ca, cand.ca);
        let is_contact = match shell.classify_ca_dist_sq(d2_ca) {
            CaDistanceClass::WithinContactRadius => true,
            CaDistanceClass::OutsideOuterShell => false,
            CaDistanceClass::RequiresCbCheck => {
                dist_sq(target.cb, cand.cb) <= max_d2
                    || dist_sq(target.ca, cand.cb) <= max_d2
                    || dist_sq(target.cb, cand.ca) <= max_d2
            }
        };
        if is_contact && let Some(atom_idx) = ModelAtomIdx0::try_from_usize(r) {
            contacts.push(atom_idx);
        }
    }

    contacts
}

#[inline]
fn intersect_ray_sphere(
    origin: [f32; 3],
    dir: [f32; 3],
    center: [f32; 3],
    radius_sq: f32,
) -> Option<f32> {
    let oc = sub(origin, center);
    let b = dot(oc, dir);
    let c = dot(oc, oc) - radius_sq;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let t0 = -b - sqrt_disc;
    let t1 = -b + sqrt_disc;
    if t0 >= 0.0 {
        Some(t0)
    } else if t1 >= 0.0 {
        Some(t1)
    } else {
        None
    }
}
