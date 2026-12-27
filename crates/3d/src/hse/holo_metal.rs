//! Chelation-Verified Crystallographic Metal-Cofactor Masking, Mixed-Cofactor 3D Coordination-Shell
//! Gating, `<= 25 aa` Knuckle Anchor Partitioning, & Motif/Holo Metal Mask Application
//! (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`, `INV-WAVE4-APO-METAL-CYS-MASK-2`).

use super::cys_metal::effective_cys_metal_sep;
use super::dto::{CysRedoxState, HseSapInput};
use super::holo_metal_sg::prune_holo_metal_component_by_sg_geometry;
use super::is_mask_set;
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq, dot, sub};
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
    /// Optional trusted authentic sidechain torsion frame (`None` on backbone-only or `> 3.50 Å` guarded models).
    pub chi_frame: Option<&'a AnchoredTorsionFrame>,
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
    super::cmm::MetalClass::TransitionThiolateImidazole.accepts_donor(r)
}

/// Canonical axial protein ligands coordinating heme/porphyrin iron (`Cys` [P450/NOS], `His`,
/// `Tyr` [catalase], `Met` [cytochrome *c* `Met80`], and `Glu` [cytochrome *bd* heme *d* `Glu99`,
/// e.g. *E. coli* AppB/CydB; Bowman & Bren 2008; Poulos 2014; Safarian et al. 2019]).
#[inline]
const fn is_heme_axial_holo_residue(r: Residue) -> bool {
    matches!(
        r,
        Residue::C | Residue::H | Residue::Y | Residue::M | Residue::E
    )
}

#[inline]
pub(super) fn sidechains_mutually_converge(
    atoms: &[BackboneResidueAtoms],
    lo: usize,
    hi: usize,
) -> bool {
    let d_ca = sub(atoms[hi].ca, atoms[lo].ca);
    let cb_vec_lo = sub(resolve_residue_cb(&atoms[lo]), atoms[lo].ca);
    let cb_vec_hi = sub(resolve_residue_cb(&atoms[hi]), atoms[hi].ca);
    dot(d_ca, cb_vec_lo) > 0.0 && dot(d_ca, cb_vec_hi) < 0.0
}

/// Maximum radius (`8.20 Å`) from an iron-sulfur cluster (`SF4`/`F3S`/`FES`) component's
/// $\mathbf{C}_\beta$ centroid $\bar{\mathbf{c}}$ permitted under mixed-cofactor shell gating.
const HOLO_FES_SHELL_MAX_CENTROID_DIST_SQ: f32 = 8.20 * 8.20;

/// Tighter single-linkage threshold (`8.50 Å`) used when separating a mononuclear metal sub-core
/// from neighboring organic cofactor (`NAD`/`ATP`/`SAM`) contacts in a shared active-site cleft.
const HOLO_MONONUCLEAR_SUBCORE_MAX_CB_SQ: f32 = 8.50 * 8.50;

#[expect(
    clippy::cast_precision_loss,
    reason = "Component ligand count k <= 65_535 (< 2^24), exact in IEEE-754 f32 mantissa"
)]
fn component_within_centroid_radius(
    atoms: &[BackboneResidueAtoms],
    comp: &[usize],
    max_radius_sq: f32,
) -> bool {
    if comp.is_empty() {
        return false;
    }
    let inv_k = 1.0 / (comp.len() as f32);
    let mut centroid = [0.0f32; 3];
    for &idx in comp {
        let cb = resolve_residue_cb(&atoms[idx]);
        centroid[0] += cb[0] * inv_k;
        centroid[1] += cb[1] * inv_k;
        centroid[2] += cb[2] * inv_k;
    }
    comp.iter()
        .all(|&idx| dist_sq(resolve_residue_cb(&atoms[idx]), centroid) <= max_radius_sq)
}

fn passes_mixed_cofactor_coordination_shell_gate(
    atoms: &[BackboneResidueAtoms],
    template_residues: &[Residue],
    canon_gaps: &[PolymerGapRun],
    comp: &[usize],
    max_radius_sq: f32,
) -> bool {
    let k = comp.len();
    if k < 2 || !component_within_centroid_radius(atoms, comp, max_radius_sq) {
        return false;
    }
    if k == 2 {
        let (lo, hi) = (comp[0].min(comp[1]), comp[0].max(comp[1]));
        let sep = effective_cys_metal_sep(atoms, canon_gaps, lo, hi);
        return (1..=6).contains(&sep) && sidechains_mutually_converge(atoms, lo, hi);
    }
    // Catalytic `k >= 3` metal sites (e.g. `NAD + ZN` alcohol dehydrogenase `C46/H67/C174`) may
    // lack a sequence-local `1..=6` knuckle while still assembling `>= 2` soft `{Cys, His}` ligands
    // inside the compact coordination sphere.
    let cys_his_count = comp
        .iter()
        .filter(|&&idx| matches!(template_residues[idx], Residue::C | Residue::H))
        .count();
    if cys_his_count >= 2 {
        return true;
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

fn partition_holo_contact_components_within(
    atoms: &[BackboneResidueAtoms],
    candidates: &[usize],
    max_cb_sq: f32,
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
                if !visited[v] && dist_sq(cb_u, resolve_residue_cb(&atoms[idx_v])) <= max_cb_sq {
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

fn partition_holo_contact_components(
    atoms: &[BackboneResidueAtoms],
    candidates: &[usize],
) -> Vec<Vec<usize>> {
    partition_holo_contact_components_within(atoms, candidates, HOLO_METAL_COMPONENT_MAX_CB_SQ)
}

/// Extracts verified metal-coordinating sub-components from a mixed organic+metal contact
/// component `comp`. When an active-site organic cofactor (`NAD`, `SAM`, `FAD`, `FMN`) bridges to
/// a nearby `ZN` or `SF4`/`FES` pocket within `10.50 Å`, isolates the compact `{Cys, His}` metal
/// sub-core rather than discarding the entire site (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
fn extract_verified_mixed_metal_subcores(
    atoms: &[BackboneResidueAtoms],
    template_residues: &[Residue],
    canon_gaps: &[PolymerGapRun],
    comp: Vec<usize>,
    has_fe_s: bool,
) -> Vec<Vec<usize>> {
    let max_radius_sq = if has_fe_s {
        HOLO_FES_SHELL_MAX_CENTROID_DIST_SQ
    } else {
        HOLO_MIXED_SHELL_MAX_CENTROID_DIST_SQ
    };
    if passes_mixed_cofactor_coordination_shell_gate(
        atoms,
        template_residues,
        canon_gaps,
        &comp,
        max_radius_sq,
    ) {
        return vec![comp];
    }
    if comp.len() < 3 {
        return Vec::new();
    }
    let cys_his: Vec<usize> = comp
        .into_iter()
        .filter(|&idx| matches!(template_residues[idx], Residue::C | Residue::H))
        .collect();
    if cys_his.len() < 2 {
        return Vec::new();
    }
    let accept_subcore = |sub: &Vec<usize>| {
        sub.len() >= 2
            && component_within_centroid_radius(atoms, sub, max_radius_sq)
            && (sub.len() >= 3
                || has_fe_s
                || (1..=6).contains(&effective_cys_metal_sep(
                    atoms,
                    canon_gaps,
                    sub[0].min(sub[1]),
                    sub[0].max(sub[1]),
                )))
    };
    let sub_link_sq = if has_fe_s {
        HOLO_METAL_COMPONENT_MAX_CB_SQ
    } else {
        HOLO_MONONUCLEAR_SUBCORE_MAX_CB_SQ
    };
    let mut out = Vec::new();
    for sub in partition_holo_contact_components_within(atoms, &cys_his, sub_link_sq) {
        if accept_subcore(&sub) {
            out.push(sub);
        } else if has_fe_s && sub.len() >= 4 {
            // Separate adjacent Fe-S clusters in electron-transfer chains (e.g. `F3S`/`FES`/`SF4`
            // separated by 9-10.5 Å) using the tighter intra-cluster `8.50 Å` linkage threshold.
            for tight in partition_holo_contact_components_within(
                atoms,
                &sub,
                HOLO_MONONUCLEAR_SUBCORE_MAX_CB_SQ,
            ) {
                if accept_subcore(&tight) {
                    out.push(tight);
                }
            }
        }
    }
    out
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

/// Returns `true` for non-porphyrin transition metals and metalloclusters capable of coordinating
/// soft Cysteine thiolates ($S_\gamma$) or Histidine imidazoles, excluding hard alkaline-earth
/// cations (`CA`, `MG`) and monovalent alkali ions (`NA`, `K`, `LI`, `RB`, `CS`) that coordinate
/// oxygen donors under Pearson HSAB theory (Harding 2004/2006; `INV-W7-4`).
#[inline]
fn is_thiolate_or_imidazole_metal(code: CofactorCode) -> bool {
    code.is_non_porphyrin_metal_or_cluster()
        && !matches!(code.as_str(), "CA" | "MG" | "NA" | "K" | "LI" | "RB" | "CS")
}

fn select_verified_holo_subcores(
    input: &HoloCofactorMetalMaskInput<'_>,
    canon_gaps: &[PolymerGapRun],
    comp: Vec<usize>,
    requires_mixed_shell_gate: bool,
    has_non_porphyrin_metal: bool,
    has_fe_s: bool,
) -> Vec<Vec<usize>> {
    let raw_subcores = if requires_mixed_shell_gate {
        extract_verified_mixed_metal_subcores(
            input.atoms,
            input.template_residues,
            canon_gaps,
            comp,
            has_fe_s,
        )
    } else if has_non_porphyrin_metal && comp.len() == 2 {
        let (lo, hi) = (comp[0].min(comp[1]), comp[0].max(comp[1]));
        if (1..=6).contains(&effective_cys_metal_sep(input.atoms, canon_gaps, lo, hi)) {
            vec![comp]
        } else {
            Vec::new()
        }
    } else {
        vec![comp]
    };
    if !has_non_porphyrin_metal {
        return raw_subcores;
    }
    raw_subcores
        .into_iter()
        .flat_map(|sub| {
            prune_holo_metal_component_by_sg_geometry(
                input.atoms,
                input.template_residues,
                input.chi_frame,
                canon_gaps,
                sub,
                has_fe_s,
            )
        })
        .collect()
}

/// Closed 1-byte metal coordination chemistry partition evaluated independently per active
/// cofactor class so dual-cofactor proteins (`HEM + CU`, `HEM + ZN`, `HEM + SF4`) retain both
/// porphyrin axial ligands and non-porphyrin transition-metal/Fe-S ligands (`INV-LANE1-METAL-COFACTOR-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MetalLigandClass {
    /// Porphyrin/heme axial iron ligation (`{Cys, His, Tyr, Met, Glu}`, `min_k_template = 1`;
    /// Bowman & Bren 2008; Poulos 2014; Safarian et al. 2019).
    PorphyrinHeme = 1,
    /// Non-porphyrin transition metals and Fe-S metalloclusters (`{Cys, His, Asp, Glu}`,
    /// `min_k_template = 2`, mixed-cofactor shell gating when organic ligands co-occur; Harding 2004).
    NonPorphyrinTransitionOrCluster = 2,
}

const _: () = assert!(core::mem::size_of::<MetalLigandClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MetalLigandClass>>() == 1);

impl MetalLigandClass {
    #[inline]
    #[must_use]
    pub const fn accepts_donor(self, r: Residue) -> bool {
        match self {
            Self::PorphyrinHeme => is_heme_axial_holo_residue(r),
            Self::NonPorphyrinTransitionOrCluster => is_chelating_holo_residue(r),
        }
    }

    #[inline]
    #[must_use]
    const fn min_template_ligands(self) -> usize {
        match self {
            Self::PorphyrinHeme => 1,
            Self::NonPorphyrinTransitionOrCluster => 2,
        }
    }
}

struct HoloClassEvalContext<'a> {
    input: &'a HoloCofactorMetalMaskInput<'a>,
    canon_gaps: &'a [PolymerGapRun],
    construct_seq: &'a [Residue],
    len: usize,
    has_organic_ligand: bool,
    has_fe_s: bool,
}

fn evaluate_metal_ligand_class(
    ctx: &HoloClassEvalContext<'_>,
    ligand_class: MetalLigandClass,
    out_verified: &mut Vec<usize>,
) {
    let mut candidates: Vec<usize> = ctx
        .input
        .raw_cofactor_contacts_0based
        .iter()
        .map(|&p| usize::from(p))
        .filter(|&a| a < ctx.len && ligand_class.accepts_donor(ctx.input.template_residues[a]))
        .collect();
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.is_empty() {
        return;
    }

    let min_k_template = ligand_class.min_template_ligands();
    let is_non_porphyrin = ligand_class == MetalLigandClass::NonPorphyrinTransitionOrCluster;
    let requires_mixed_shell_gate = is_non_porphyrin && ctx.has_organic_ligand;

    for comp in partition_holo_contact_components(ctx.input.atoms, &candidates) {
        if comp.len() < min_k_template {
            continue;
        }
        for sub in select_verified_holo_subcores(
            ctx.input,
            ctx.canon_gaps,
            comp,
            requires_mixed_shell_gate,
            is_non_porphyrin,
            ctx.has_fe_s && is_non_porphyrin,
        ) {
            let k_template = sub.len();
            let intact: Vec<usize> = sub
                .into_iter()
                .filter(|&a| {
                    a < ctx.construct_seq.len()
                        && !is_mask_set(ctx.input.unmapped_atom_exclude_mask, a)
                        && ligand_class.accepts_donor(ctx.construct_seq[a])
                })
                .collect();
            if intact.len() >= k_template.min(3) {
                out_verified.extend(intact);
            }
        }
    }
}

/// Shared chelation-verified crystallographic metal-cofactor mask builder wired across
/// `evaluate_3d_geometry_report_rebased`, `PrecomputedChainSpineCore::build`, and
/// `VaultService::inspect_cluster` (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`, `INV-LANE1-METAL-COFACTOR-5`).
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
        .copied()
        .any(is_thiolate_or_imidazole_metal);
    if (!has_porphyrin && !has_non_porphyrin_metal) || input.raw_cofactor_contacts_0based.is_empty()
    {
        return HoloCofactorMetalMasks::default();
    }
    let len = input.atoms.len().min(input.template_residues.len());
    if len == 0 {
        return HoloCofactorMetalMasks::default();
    }

    let has_organic_ligand = input
        .bound_cofactors
        .iter()
        .any(|c| !c.is_coordinating_metal_or_cluster());
    let has_fe_s = input
        .bound_cofactors
        .iter()
        .any(CofactorCode::is_polynuclear_fe_s_cluster);
    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, len);
    let construct_seq = input
        .construct_atom_residues
        .unwrap_or(input.template_residues);
    let ctx = HoloClassEvalContext {
        input,
        canon_gaps: canon_gaps.as_ref(),
        construct_seq,
        len,
        has_organic_ligand,
        has_fe_s,
    };

    let mut verified_atom_indices = Vec::new();
    if has_porphyrin {
        evaluate_metal_ligand_class(
            &ctx,
            MetalLigandClass::PorphyrinHeme,
            &mut verified_atom_indices,
        );
    }
    if has_non_porphyrin_metal {
        evaluate_metal_ligand_class(
            &ctx,
            MetalLigandClass::NonPorphyrinTransitionOrCluster,
            &mut verified_atom_indices,
        );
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

/// Returns `true` iff `r` is a canonical first-shell metal/heme donor residue eligible for
/// holo-metal propagation and 3D surface projection (`{C, H, D, E}` per Harding 2004; `{C, H, Y, M}`
/// heme axial donors per Bowman & Bren 2008 / Poulos 2014).
#[inline]
#[must_use]
pub const fn is_propagatable_metal_donor_residue(r: Residue) -> bool {
    matches!(
        r,
        Residue::C | Residue::H | Residue::D | Residue::E | Residue::Y | Residue::M
    )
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
            || !input.includes_atom(i)
            || is_mask_set(input.excised_atom_mask, i)
            || !is_propagatable_metal_donor_residue(seq[i])
            || per_residue_state[i].is_some()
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_atom(ca: [f32; 3], cb: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n: [ca[0] - 1.2, ca[1], ca[2]],
            ca,
            c: [ca[0] + 1.2, ca[1], ca[2]],
            o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
            cb,
        }
    }

    #[test]
    fn test_hsab_alkaline_earth_ca_mg_excluded_from_cys_metal_mask() {
        let mut seq = vec![Residue::A; 20];
        seq[3] = Residue::D;
        seq[5] = Residue::D;
        seq[7] = Residue::C;
        let mut atoms = vec![make_atom([50.0, 0.0, 0.0], [50.0, 1.5, 0.0]); 20];
        atoms[3] = make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]);
        atoms[5] = make_atom([4.0, 0.0, 0.0], [3.5, 1.5, 0.0]);
        atoms[7] = make_atom([2.0, 4.0, 0.0], [2.0, 2.5, 0.0]);

        for code_str in ["CA", "MG"] {
            let code = CofactorCode::from_ascii_trimmed(code_str).expect("valid code");
            let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
                atoms: &atoms,
                template_residues: &seq,
                construct_atom_residues: None,
                unmapped_atom_exclude_mask: None,
                polymer_gap_runs: &[],
                bound_cofactors: &[code],
                raw_cofactor_contacts_0based: &[3, 5, 7],
                chi_frame: None,
            });
            assert!(
                masks.verified_atom_indices.is_empty(),
                "Hard alkaline-earth cation {code_str} must not mask Cys/His thiolate metal mask"
            );
        }

        // Transition metal ZN with same 3 chelating donors must still mask cleanly
        let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
        let zn_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &atoms,
            template_residues: &seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[zn],
            raw_cofactor_contacts_0based: &[3, 5, 7],
            chi_frame: None,
        });
        assert_eq!(zn_masks.verified_atom_indices, vec![3, 5, 7]);
    }

    #[test]
    fn test_k2_non_porphyrin_metal_requires_local_convergent_knuckle() {
        let mut seq = vec![Residue::A; 40];
        seq[5] = Residue::C;
        seq[8] = Residue::C; // CXXC local knuckle (sep = 3)
        seq[30] = Residue::C; // distant surface residue (sep = 25)
        let mut atoms = vec![make_atom([100.0, 0.0, 0.0], [100.0, 1.5, 0.0]); 40];
        atoms[5] = make_atom([0.0, 0.0, 0.0], [1.2, 0.5, 0.0]);
        atoms[8] = make_atom([5.2, 0.0, 0.0], [4.0, 0.5, 0.0]); // mutually convergent
        atoms[30] = make_atom([5.2, 0.0, 0.0], [4.0, 0.5, 0.0]); // distant in sequence

        let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
        let local_cxxc = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &atoms,
            template_residues: &seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[zn],
            raw_cofactor_contacts_0based: &[5, 8],
            chi_frame: None,
        });
        assert_eq!(local_cxxc.verified_atom_indices, vec![5, 8]);

        let distant_crystal_zn = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &atoms,
            template_residues: &seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[zn],
            raw_cofactor_contacts_0based: &[5, 30],
            chi_frame: None,
        });
        assert!(
            distant_crystal_zn.verified_atom_indices.is_empty(),
            "Non-local 2-ligand crystal-packing ZN must fail closed"
        );
    }

    #[test]
    fn test_mixed_nad_zn_catalytic_and_fes_chain_subcore_extraction() {
        // 1. Catalytic ZN (`C10, H30, C60`, sep > 6) bridged to a peripheral NAD-contacting D45
        let mut seq = vec![Residue::A; 80];
        seq[10] = Residue::C;
        seq[30] = Residue::H;
        seq[45] = Residue::D;
        seq[60] = Residue::C;
        let mut atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 80];
        atoms[10] = make_atom([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        atoms[30] = make_atom([4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);
        atoms[60] = make_atom([2.0, 3.5, 0.0], [2.0, 3.5, 0.0]);
        atoms[45] = make_atom([13.0, 0.0, 0.0], [13.5, 0.0, 0.0]); // 9.5 A from H30 -> bridges 10.5 A, breaks 6.8 A global radius

        let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
        let nad = CofactorCode::from_ascii_trimmed("NAD").expect("NAD");
        let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &atoms,
            template_residues: &seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[zn, nad],
            raw_cofactor_contacts_0based: &[10, 30, 45, 60],
            chi_frame: None,
        });
        assert_eq!(masks.verified_atom_indices, vec![10, 30, 60]);

        // 2. Two adjacent Fe-S clusters (SF4 + FES) separated by 9.5 A along an electron-transfer wire
        let mut fe_seq = vec![Residue::A; 80];
        for &idx in &[5usize, 8, 11, 15, 40, 43, 46, 50] {
            fe_seq[idx] = Residue::C;
        }
        let mut fe_atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 80];
        for (&idx, pt) in [5usize, 8, 11, 15].iter().zip([
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [2.5, 4.5, 0.0],
            [2.5, 1.5, 4.5],
        ]) {
            fe_atoms[idx] = make_atom(pt, pt);
        }
        for (&idx, pt) in [40usize, 43, 46, 50].iter().zip([
            [14.5, 0.0, 0.0], // 9.5 A from atom 8 -> bridges 10.5 A, separated by 8.5 A
            [19.5, 0.0, 0.0],
            [17.0, 4.5, 0.0],
            [17.0, 1.5, 4.5],
        ]) {
            fe_atoms[idx] = make_atom(pt, pt);
        }
        let sf4 = CofactorCode::from_ascii_trimmed("SF4").expect("SF4");
        let fad = CofactorCode::from_ascii_trimmed("FAD").expect("FAD");
        let fe_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &fe_atoms,
            template_residues: &fe_seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[sf4, fad],
            raw_cofactor_contacts_0based: &[5, 8, 11, 15, 40, 43, 46, 50],
            chi_frame: None,
        });
        assert_eq!(
            fe_masks.verified_atom_indices,
            vec![5, 8, 11, 15, 40, 43, 46, 50]
        );
    }

    #[test]
    fn test_s3b_heme_axial_tyr_catalase_and_met_cytochrome_c_ligation() {
        // 1. Catalase (HEM + NDP): single axial Tyr (no His/Cys needed) must be accepted.
        let mut cat_seq = vec![Residue::A; 40];
        cat_seq[12] = Residue::Y;
        let mut cat_atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 40];
        cat_atoms[12] = make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]);
        let hem = CofactorCode::from_ascii_trimmed("HEM").expect("HEM");
        let ndp = CofactorCode::from_ascii_trimmed("NDP").expect("NDP");
        let cat_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &cat_atoms,
            template_residues: &cat_seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[hem, ndp],
            raw_cofactor_contacts_0based: &[12],
            chi_frame: None,
        });
        assert_eq!(
            cat_masks.verified_atom_indices,
            vec![12],
            "Catalase HEM+NDP single axial Tyr must be recognized as holo heme ligand"
        );

        // 2. Cytochrome c (HEC): axial His18 + Met80 must both be recognized.
        let mut cyt_seq = vec![Residue::A; 90];
        cyt_seq[17] = Residue::H;
        cyt_seq[79] = Residue::M;
        let mut cyt_atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 90];
        cyt_atoms[17] = make_atom([0.0, 0.0, 0.0], [0.0, 1.5, 0.0]);
        cyt_atoms[79] = make_atom([4.2, 0.0, 0.0], [4.2, 1.5, 0.0]);
        let hec = CofactorCode::from_ascii_trimmed("HEC").expect("HEC");
        let cyt_masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
            atoms: &cyt_atoms,
            template_residues: &cyt_seq,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: &[],
            bound_cofactors: &[hec],
            raw_cofactor_contacts_0based: &[17, 79],
            chi_frame: None,
        });
        assert_eq!(
            cyt_masks.verified_atom_indices,
            vec![17, 79],
            "Cytochrome c HEC His+Met axial ligands must both be recognized"
        );
    }

    #[test]
    fn d2_m1_fe_s_ccd_ssot_parity_and_rejects_cnf_typo() {
        // 4 Cys forming an Fe-S cluster with radius ~7.3 A (passes Fe-S 8.20 A centroid gate,
        // fails non-Fe-S 6.80 A mixed-cofactor gate when paired with organic FAD).
        let mut seq = vec![Residue::A; 40];
        for &idx in &[5usize, 8, 12, 16] {
            seq[idx] = Residue::C;
        }
        let mut atoms = vec![make_atom([200.0, 0.0, 0.0], [200.0, 1.5, 0.0]); 40];
        let pts = [
            [7.3, 0.0, 0.0],
            [-7.3, 0.0, 0.0],
            [0.0, 7.3, 0.0],
            [0.0, -7.3, 0.0],
        ];
        // Pairwise distances = 7.3*sqrt(2) = 10.32 A <= 10.50 A; centroid = (0,0,0), radius = 7.3 A.
        for (&idx, pt) in [5usize, 8, 12, 16].iter().zip(pts) {
            atoms[idx] = make_atom(pt, pt);
        }
        let fad = CofactorCode::from_ascii_trimmed("FAD").expect("FAD");
        let canonical_fe_s = [
            "SF4", "F4S", "FES", "F3S", "FS2", "FS3", "FS4", "CFM", "CFN", "CLF", "FEO", "ICS",
            "NFU", "NFE", "FEC", "HC0", "HC1",
        ];
        for code_str in canonical_fe_s {
            let code = CofactorCode::from_ascii_trimmed(code_str).expect("valid CCD");
            assert!(
                code.is_polynuclear_fe_s_cluster(),
                "{code_str} must be recognized by canonical SSOT"
            );
            let masks = build_holo_cofactor_metal_masks(&HoloCofactorMetalMaskInput {
                atoms: &atoms,
                template_residues: &seq,
                construct_atom_residues: None,
                unmapped_atom_exclude_mask: None,
                polymer_gap_runs: &[],
                bound_cofactors: &[code, fad],
                raw_cofactor_contacts_0based: &[5, 8, 12, 16],
                chi_frame: None,
            });
            assert_eq!(
                masks.verified_atom_indices,
                vec![5, 8, 12, 16],
                "Fe-S CCD {code_str} must use Fe-S 8.20 A shell radius via SSOT"
            );
        }
        let typo_cnf = CofactorCode::from_ascii_trimmed("CNF").expect("CNF");
        assert!(
            !typo_cnf.is_polynuclear_fe_s_cluster(),
            "Typo CCD 'CNF' must NOT be treated as an Fe-S cluster"
        );
    }
}
