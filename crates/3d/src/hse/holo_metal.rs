//! Chelation-Verified Crystallographic Metal-Cofactor Masking, Mixed-Cofactor 3D Coordination-Shell
//! Gating, `<= 25 aa` Knuckle Anchor Partitioning, & Motif/Holo Metal Mask Application
//! (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`, `INV-WAVE4-APO-METAL-CYS-MASK-2`).

use super::cys_metal::effective_cys_metal_sep;
use super::dto::{CysRedoxState, HseSapInput};
use super::is_mask_set;
use crate::nerf::{BackboneResidueAtoms, dist_sq, dot, sub};
use crate::state3di::resolve_residue_cb;
use pvault_core::types::{CofactorCode, PolymerGapRun, Residue, canonicalize_polymer_gap_runs};

/// Maximum pairwise $d(\mathbf{C}_\beta, \mathbf{C}_\beta)$ (`10.50 Å`) connecting crystallographic
/// `{Cys, His, Asp, Glu}` holo-metal contact components (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
const HOLO_METAL_COMPONENT_MAX_CB_SQ: f32 = 10.50 * 10.50;

/// Maximum radius (`6.80 Å`) from a holo-metal component's $\mathbf{C}_\beta$ centroid $\bar{\mathbf{c}}$
/// permitted under the mixed-cofactor 3D coordination-shell gate (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
const HOLO_MIXED_SHELL_MAX_CENTROID_DIST_SQ: f32 = 6.80 * 6.80;

/// Maximum sequence span (`25 aa`, `end_1based - start_1based <= 25`) for a local metal knuckle
/// `ProtectedCoreAnchor` sub-span (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
pub const MAX_METAL_KNUCKLE_ANCHOR_SPAN_AA: u16 = 25;

/// Cohesive borrowed input for [`build_holo_cofactor_metal_masks`] (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
#[derive(Copy, Clone)]
pub struct HoloCofactorMetalMaskInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub template_residues: &'a [Residue],
    pub construct_atom_residues: Option<&'a [Residue]>,
    pub unmapped_atom_exclude_mask: Option<&'a [bool]>,
    pub polymer_gap_runs: &'a [PolymerGapRun],
    pub bound_cofactors: &'a [CofactorCode],
    pub raw_cofactor_contacts_0based: &'a [u16],
}

/// Chelation-verified crystallographic metal-ligand masks and intact 0-based atom indices
/// produced by [`build_holo_cofactor_metal_masks`] (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
#[derive(Clone, Debug, Default)]
pub struct HoloCofactorMetalMasks {
    pub motif_metal_ligand_mask: Vec<bool>,
    pub motif_binuclear_ligand_mask: Vec<bool>,
    pub verified_atom_indices: Vec<usize>,
}

impl HoloCofactorMetalMasks {
    #[inline]
    #[must_use]
    pub fn metal_mask_slice(&self) -> Option<&[bool]> {
        (!self.motif_metal_ligand_mask.is_empty())
            .then_some(self.motif_metal_ligand_mask.as_slice())
    }

    #[inline]
    #[must_use]
    pub fn binuclear_mask_slice(&self) -> Option<&[bool]> {
        (!self.motif_binuclear_ligand_mask.is_empty())
            .then_some(self.motif_binuclear_ligand_mask.as_slice())
    }
}

#[inline]
const fn is_chelating_holo_residue(r: Residue) -> bool {
    matches!(r, Residue::C | Residue::H | Residue::D | Residue::E)
}

#[inline]
fn sidechains_mutually_converge(atoms: &[BackboneResidueAtoms], lo: usize, hi: usize) -> bool {
    let d_ca = sub(atoms[hi].ca, atoms[lo].ca);
    let cb_vec_lo = sub(resolve_residue_cb(&atoms[lo]), atoms[lo].ca);
    let cb_vec_hi = sub(resolve_residue_cb(&atoms[hi]), atoms[hi].ca);
    dot(d_ca, cb_vec_lo) > 0.0 && dot(d_ca, cb_vec_hi) < 0.0
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Component ligand count k <= 65_535 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
fn passes_mixed_cofactor_coordination_shell_gate(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    comp: &[usize],
) -> bool {
    let k = comp.len();
    if k < 2 {
        return false;
    }
    let inv_k = 1.0 / (k as f32);
    let mut centroid = [0.0f32; 3];
    for &idx in comp {
        let cb = resolve_residue_cb(&atoms[idx]);
        centroid[0] += cb[0] * inv_k;
        centroid[1] += cb[1] * inv_k;
        centroid[2] += cb[2] * inv_k;
    }
    for &idx in comp {
        if dist_sq(resolve_residue_cb(&atoms[idx]), centroid)
            > HOLO_MIXED_SHELL_MAX_CENTROID_DIST_SQ
        {
            return false;
        }
    }
    if k == 2 {
        let (lo, hi) = (comp[0].min(comp[1]), comp[0].max(comp[1]));
        let sep = effective_cys_metal_sep(atoms, canon_gaps, lo, hi);
        return (1..=6).contains(&sep) && sidechains_mutually_converge(atoms, lo, hi);
    }
    for (pos_a, &a) in comp.iter().enumerate() {
        for &b in comp.iter().skip(pos_a + 1) {
            let (lo, hi) = (a.min(b), a.max(b));
            if (1..=6).contains(&effective_cys_metal_sep(atoms, canon_gaps, lo, hi)) {
                return true;
            }
        }
    }
    false
}

fn partition_holo_contact_components(
    atoms: &[BackboneResidueAtoms],
    candidates: &[usize],
) -> Vec<Vec<usize>> {
    let m = candidates.len();
    let mut visited = vec![false; m];
    let mut components = Vec::new();
    let mut queue = Vec::new();
    for start in 0..m {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut comp = Vec::new();
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let idx_u = candidates[u];
            comp.push(idx_u);
            let cb_u = resolve_residue_cb(&atoms[idx_u]);
            for (v, &idx_v) in candidates.iter().enumerate() {
                if !visited[v]
                    && dist_sq(cb_u, resolve_residue_cb(&atoms[idx_v]))
                        <= HOLO_METAL_COMPONENT_MAX_CB_SQ
                {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }
    components
}

/// Partitions arbitrary 0-based `PV3DCOF1` cofactor contact atom indices into 3D spatially
/// coherent connected components ($d(\mathbf{C}_\beta, \mathbf{C}_\beta) \le 10.50\text{ \AA}$)
/// so multi-ligand chains can be evaluated per binding pocket without distant pockets cross-rescuing
/// crystal-packing metals or pseudoenzyme sites (`INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`).
#[must_use]
pub fn partition_cofactor_contact_clusters(
    atoms: &[BackboneResidueAtoms],
    raw_contacts_0based: &[u16],
) -> Vec<Vec<usize>> {
    let len = atoms.len();
    if len == 0 || raw_contacts_0based.is_empty() {
        return Vec::new();
    }
    let mut candidates: Vec<usize> = raw_contacts_0based
        .iter()
        .map(|&p| usize::from(p))
        .filter(|&idx| idx < len)
        .collect();
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.is_empty() {
        return Vec::new();
    }
    partition_holo_contact_components(atoms, &candidates)
}

/// Partitions sorted 1-based metal-coordinating residue positions into sequence-local `<= 25 aa`
/// knuckle sub-spans (`[start_1based, end_1based]` with `end - start <= 25`,
/// `INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
#[must_use]
pub fn partition_metal_positions_into_knuckle_spans(positions_1based: &[u16]) -> Vec<[u16; 2]> {
    if positions_1based.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<u16> = positions_1based
        .iter()
        .copied()
        .filter(|&p| p > 0)
        .collect();
    sorted.sort_unstable();
    sorted.dedup();
    let Some(&first) = sorted.first() else {
        return Vec::new();
    };
    let mut spans = Vec::new();
    let mut cur_start = first;
    let mut cur_end = first;
    for &p in sorted.iter().skip(1) {
        if p.saturating_sub(cur_start) <= MAX_METAL_KNUCKLE_ANCHOR_SPAN_AA {
            cur_end = p;
        } else {
            spans.push([cur_start, cur_end]);
            cur_start = p;
            cur_end = p;
        }
    }
    spans.push([cur_start, cur_end]);
    spans
}

/// Shared chelation-verified crystallographic metal-cofactor mask builder wired across
/// `evaluate_3d_geometry_report_rebased`, `PrecomputedChainSpineCore::build`, and
/// `VaultService::inspect_cluster` (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
#[must_use]
pub fn build_holo_cofactor_metal_masks(
    input: &HoloCofactorMetalMaskInput<'_>,
) -> HoloCofactorMetalMasks {
    let has_porphyrin = input
        .bound_cofactors
        .iter()
        .any(CofactorCode::is_porphyrin_heme);
    let has_non_porphyrin_metal = input
        .bound_cofactors
        .iter()
        .any(CofactorCode::is_non_porphyrin_metal_or_cluster);
    if (!has_porphyrin && !has_non_porphyrin_metal) || input.raw_cofactor_contacts_0based.is_empty()
    {
        return HoloCofactorMetalMasks::default();
    }
    let len = input.atoms.len().min(input.template_residues.len());
    if len == 0 {
        return HoloCofactorMetalMasks::default();
    }
    let mut candidates: Vec<usize> = input
        .raw_cofactor_contacts_0based
        .iter()
        .map(|&p| usize::from(p))
        .filter(|&a| a < len && is_chelating_holo_residue(input.template_residues[a]))
        .collect();
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.is_empty() {
        return HoloCofactorMetalMasks::default();
    }

    let pure_porphyrin_only = has_porphyrin
        && input
            .bound_cofactors
            .iter()
            .all(CofactorCode::is_porphyrin_heme);
    let min_k_template = if pure_porphyrin_only { 1 } else { 2 };
    let has_organic_ligand = input
        .bound_cofactors
        .iter()
        .any(|c| !c.is_coordinating_metal_or_cluster());
    let requires_mixed_shell_gate = has_non_porphyrin_metal && has_organic_ligand;
    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, len);
    let construct_seq = input
        .construct_atom_residues
        .unwrap_or(input.template_residues);

    let mut verified_atom_indices = Vec::new();
    for comp in partition_holo_contact_components(input.atoms, &candidates) {
        let k_template = comp.len();
        if k_template < min_k_template {
            continue;
        }
        if requires_mixed_shell_gate
            && !passes_mixed_cofactor_coordination_shell_gate(
                input.atoms,
                canon_gaps.as_ref(),
                &comp,
            )
        {
            continue;
        }
        let intact: Vec<usize> = comp
            .into_iter()
            .filter(|&a| {
                a < construct_seq.len()
                    && !is_mask_set(input.unmapped_atom_exclude_mask, a)
                    && is_chelating_holo_residue(construct_seq[a])
            })
            .collect();
        if intact.len() >= k_template.min(3) {
            verified_atom_indices.extend(intact);
        }
    }
    if verified_atom_indices.is_empty() {
        return HoloCofactorMetalMasks::default();
    }
    verified_atom_indices.sort_unstable();
    verified_atom_indices.dedup();

    let mut motif_metal_ligand_mask = vec![false; input.atoms.len()];
    let mut motif_binuclear_ligand_mask = vec![false; input.atoms.len()];
    for &a in &verified_atom_indices {
        motif_metal_ligand_mask[a] = true;
        motif_binuclear_ligand_mask[a] = true;
    }
    HoloCofactorMetalMasks {
        motif_metal_ligand_mask,
        motif_binuclear_ligand_mask,
        verified_atom_indices,
    }
}

pub(super) fn apply_motif_metal_ligand_mask(
    input: &HseSapInput<'_>,
    seq: &[Residue],
    per_residue_state: &mut [Option<CysRedoxState>],
    metal_cys_count: &mut u16,
    metal_coordinated_atoms: &mut Vec<usize>,
) {
    let Some(mask) = input.motif_metal_ligand_mask else {
        return;
    };
    let len = per_residue_state.len().min(seq.len());
    metal_coordinated_atoms.sort_unstable();
    metal_coordinated_atoms.dedup();
    for i in 0..len.min(mask.len()) {
        if !mask[i]
            || is_mask_set(input.topology_exclude_mask, i)
            || !matches!(seq[i], Residue::C | Residue::H)
        {
            continue;
        }
        if !is_mask_set(input.motif_binuclear_ligand_mask, i)
            && !metal_coordinated_atoms.contains(&i)
        {
            let cb_i = resolve_residue_cb(&input.atoms[i]);
            let saturated = metal_coordinated_atoms
                .iter()
                .filter(|&&d| {
                    d < len && d != i && dist_sq(resolve_residue_cb(&input.atoms[d]), cb_i) <= 64.0
                })
                .count()
                >= 4;
            if saturated {
                continue;
            }
        }
        if !metal_coordinated_atoms.contains(&i) {
            metal_coordinated_atoms.push(i);
        }
        if seq[i] == Residue::C && per_residue_state[i].is_none() {
            per_residue_state[i] = Some(CysRedoxState::MetalCoordinated);
            *metal_cys_count = metal_cys_count.saturating_add(1);
        }
    }
    metal_coordinated_atoms.sort_unstable();
}
