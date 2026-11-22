//! Zero-Reingest 3D-Spatially-Clustered Holo Cofactor Validation & `pdb100` Propagation Guards
//! (`pvault_audit::chain_eval::holo_propagate`).
//!
//! Enforces `INV-5`:
//! - Partitions `.p3d` Section 4 `PV3DCOF1` flat `cofactor_contact_positions` into 3D spatially
//!   coherent contact clusters ($d_{C_\beta} \le 10.5\text{ \AA}$) so distant co-bound ligands
//!   cannot rescue crystal-packing surface metals or bypass pocket conservation checks.
//! - Applies the runtime metal crystal-artifact proxy across monoatomic transition metals,
//!   polynuclear Fe-S clusters, and catalytic/alkaline-earth cations (`MG`/`MN`/`MN3`/`CA`).
//! - Applies the query-side pseudoenzyme transfer guard via certified `FrameProjection` before
//!   propagating holo ligands from `>= 85%`-identity experimental PDB templates onto apo primary
//!   models (such as AFDB), keeping `cofactor_pocket_mask` strictly separate from
//!   `quaternary_interface_mask`.

use crate::projection::AtomConstructProjection;
use pvault_core::types::{CofactorClass, CofactorCode, P3dChainId, Residue};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;

/// Minimum experimental PDB sequence identity (`%`) required to propagate holo `PV3DCOF1`
/// ligands onto an apo primary structure (`INV-5`).
pub(crate) const HOLO_PROPAGATION_MIN_PCT_ID: u8 = 85;

/// Maximum number of `>= 85%`-id experimental PDB hits scanned per chain when searching for a
/// biological holo structure.
pub(crate) const MAX_HOLO_PROPAGATION_SCAN_HITS: usize = 8;

/// Validated 3D biological cofactors and construct-frame pocket protection masks for a chain.
#[derive(Clone, Debug, Default)]
pub(crate) struct ValidatedHoloCofactorResult {
    pub(crate) verified_cofactors: Vec<CofactorCode>,
    pub(crate) cofactor_pocket_mask: Vec<bool>,
    /// Construct-frame 0-based `Cys` positions coordinated by a validated `ProstheticMetalOrRedox`
    /// transition metal or Fe-S cluster (used for metal-Cys masking when propagated onto apo AFDB).
    pub(crate) propagated_metal_cys_construct_indices: Vec<usize>,
}

#[inline]
const fn is_transition_metal_donor(res: Residue) -> bool {
    matches!(res, Residue::C | Residue::H | Residue::D | Residue::E)
}

#[inline]
const fn is_soft_or_borderline_metal_donor(res: Residue) -> bool {
    matches!(res, Residue::C | Residue::H)
}

#[inline]
const fn is_alkaline_earth_donor(res: Residue) -> bool {
    matches!(
        res,
        Residue::D | Residue::E | Residue::N | Residue::Q | Residue::S | Residue::T
    )
}

#[inline]
const fn is_acidic_carboxylate_donor(res: Residue) -> bool {
    matches!(res, Residue::D | Residue::E)
}

#[inline]
const fn is_manganese_donor(res: Residue) -> bool {
    matches!(
        res,
        Residue::H | Residue::D | Residue::E | Residue::N | Residue::Q | Residue::S | Residue::T
    )
}

#[inline]
const fn is_manganese_strong_donor(res: Residue) -> bool {
    matches!(res, Residue::H | Residue::D | Residue::E)
}

#[inline]
fn is_manganese_cation(code: CofactorCode) -> bool {
    matches!(code.as_str(), "MN" | "MN3")
}

#[inline]
const fn is_heme_axial_ligand(res: Residue) -> bool {
    matches!(res, Residue::C | Residue::H)
}

/// Maximum pairwise $C_\beta\text{–}C_\beta$ distance (`10.50 Å`) from a shared donor anchor for a
/// compact mononuclear/cluster transition-metal coordination shell (`INV-D2-PDB-HOLO-COORDINATION-4`,
/// Harding 2004).
const COMPACT_METAL_SHELL_CB_MAX_SQ: f32 = 10.50 * 10.50;

#[derive(Default)]
struct ClusterResidueProfile {
    template_transition_donors: usize,
    query_transition_donors: usize,
    template_soft_ch_donors: usize,
    query_soft_ch_donors: usize,
    has_compact_transition_shell: bool,
    template_alkaline_donors: usize,
    query_alkaline_donors: usize,
    template_acidic_de_donors: usize,
    query_acidic_de_donors: usize,
    template_mn_donors: usize,
    query_mn_donors: usize,
    template_mn_strong_donors: usize,
    query_mn_strong_donors: usize,
    query_heme_axials: usize,
    mapped_count: usize,
    exact_query_matches: usize,
}

fn has_compact_3donor_shell(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    donor_atom_indices: &[usize],
) -> bool {
    if donor_atom_indices.len() < 3 {
        return false;
    }
    for &anchor_idx in donor_atom_indices {
        let Some(anchor) = atoms0.get(anchor_idx) else {
            continue;
        };
        let mut within_shell = 0usize;
        for &other_idx in donor_atom_indices {
            let Some(other) = atoms0.get(other_idx) else {
                continue;
            };
            let dx = anchor.cb[0] - other.cb[0];
            let dy = anchor.cb[1] - other.cb[1];
            let dz = anchor.cb[2] - other.cb[2];
            if dx * dx + dy * dy + dz * dz <= COMPACT_METAL_SHELL_CB_MAX_SQ {
                within_shell += 1;
            }
        }
        if within_shell >= 3 {
            return true;
        }
    }
    false
}

fn evaluate_cluster_profile(
    cluster_atoms: &[usize],
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    template_residues: &[Residue],
    template_sg_disulfide_mask: &[bool],
    construct_residues: &[Residue],
    proj: &AtomConstructProjection,
) -> ClusterResidueProfile {
    let mut prof = ClusterResidueProfile::default();
    let mut query_transition_atoms: Vec<usize> = Vec::with_capacity(cluster_atoms.len());
    for &a_idx in cluster_atoms {
        let Some(&t_res) = template_residues.get(a_idx) else {
            continue;
        };
        let is_template_disulfide_cys = t_res == Residue::C
            && template_sg_disulfide_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false);
        let t_is_trans = is_transition_metal_donor(t_res) && !is_template_disulfide_cys;
        let t_is_soft = is_soft_or_borderline_metal_donor(t_res) && !is_template_disulfide_cys;
        if t_is_trans {
            prof.template_transition_donors += 1;
        }
        if t_is_soft {
            prof.template_soft_ch_donors += 1;
        }
        if is_alkaline_earth_donor(t_res) {
            prof.template_alkaline_donors += 1;
        }
        if is_acidic_carboxylate_donor(t_res) {
            prof.template_acidic_de_donors += 1;
        }
        if is_manganese_donor(t_res) {
            prof.template_mn_donors += 1;
        }
        if is_manganese_strong_donor(t_res) {
            prof.template_mn_strong_donors += 1;
        }
        if let Some(q_idx) = proj.atom_to_construct.get(a_idx).copied().flatten()
            && let Some(&q_res) = construct_residues.get(q_idx)
        {
            prof.mapped_count += 1;
            if q_res == t_res {
                prof.exact_query_matches += 1;
            }
            if t_is_trans && is_transition_metal_donor(q_res) {
                prof.query_transition_donors += 1;
                query_transition_atoms.push(a_idx);
            }
            if t_is_soft && is_soft_or_borderline_metal_donor(q_res) {
                prof.query_soft_ch_donors += 1;
            }
            if is_alkaline_earth_donor(t_res) && is_alkaline_earth_donor(q_res) {
                prof.query_alkaline_donors += 1;
            }
            if is_acidic_carboxylate_donor(t_res) && is_acidic_carboxylate_donor(q_res) {
                prof.query_acidic_de_donors += 1;
            }
            if is_manganese_donor(t_res) && is_manganese_donor(q_res) {
                prof.query_mn_donors += 1;
            }
            if is_manganese_strong_donor(t_res) && is_manganese_strong_donor(q_res) {
                prof.query_mn_strong_donors += 1;
            }
            if is_heme_axial_ligand(t_res)
                && !is_template_disulfide_cys
                && is_heme_axial_ligand(q_res)
            {
                prof.query_heme_axials += 1;
            }
        }
    }
    prof.has_compact_transition_shell = has_compact_3donor_shell(atoms0, &query_transition_atoms);
    prof
}

impl ClusterResidueProfile {
    #[inline]
    const fn passes_organic_pocket_identity(&self) -> bool {
        self.mapped_count >= 2
            && self.exact_query_matches.saturating_mul(10) >= self.mapped_count.saturating_mul(7)
    }

    #[inline]
    const fn passes_transition_metal_or_fes(
        &self,
        cluster_has_validated_organic: bool,
        is_propagated_template: bool,
    ) -> bool {
        if self.template_transition_donors >= 3 && self.query_transition_donors >= 3 {
            if !is_propagated_template {
                return true;
            }
            return self.template_soft_ch_donors >= 1
                && self.query_soft_ch_donors >= 1
                && self.has_compact_transition_shell;
        }
        cluster_has_validated_organic
            && self.template_transition_donors >= 2
            && self.query_transition_donors >= 2
            && self.template_soft_ch_donors >= 1
            && self.query_soft_ch_donors >= 1
    }

    #[inline]
    const fn passes_heme(&self) -> bool {
        self.query_heme_axials >= 1 && self.mapped_count >= 1
    }

    #[inline]
    const fn passes_manganese_cation(&self, cluster_has_validated_organic: bool) -> bool {
        if self.template_mn_donors >= 3
            && self.query_mn_donors >= 3
            && self.template_mn_strong_donors >= 1
            && self.query_mn_strong_donors >= 1
        {
            return true;
        }
        cluster_has_validated_organic
            && self.template_mn_strong_donors >= 1
            && self.query_mn_strong_donors >= 1
    }

    #[inline]
    const fn passes_alkaline_earth_cation(&self, cluster_has_validated_organic: bool) -> bool {
        if self.template_alkaline_donors >= 3
            && self.query_alkaline_donors >= 3
            && self.template_acidic_de_donors >= 2
            && self.query_acidic_de_donors >= 2
        {
            return true;
        }
        cluster_has_validated_organic
            && self.template_alkaline_donors >= 1
            && self.query_alkaline_donors >= 1
    }
}

#[inline]
fn is_organic_non_heme_cofactor(code: CofactorCode) -> bool {
    code.classify_cofactor().is_some()
        && !code.is_covalent_glycan_monosaccharide()
        && !code.is_structural_transition_metal()
        && !code.is_polynuclear_fe_s_cluster()
        && !code.is_catalytic_alkaline_earth_cation()
        && !code.is_porphyrin_heme()
}

#[inline]
fn is_propagatable_cofactor_class(code: CofactorCode) -> bool {
    matches!(
        code.classify_cofactor(),
        Some(CofactorClass::ProstheticMetalOrRedox | CofactorClass::FoldingEssentialLigand)
    ) || matches!(
        code.as_str(),
        "NAD" | "NAI" | "NAP" | "NDP" | "SAM" | "SAH" | "COA" | "ACO"
    )
}

#[inline]
fn is_nucleoside_or_coenzyme_for_cation_support(code: CofactorCode) -> bool {
    is_propagatable_cofactor_class(code)
        || matches!(
            code.as_str(),
            "ATP" | "ADP" | "AMP" | "ANP" | "ACP" | "AGS" | "APC"
        )
}

struct EvaluatedClusterFlags {
    verified_cofactors: Vec<CofactorCode>,
    validated_cluster_flags: Vec<bool>,
    validated_metal_cluster_flags: Vec<bool>,
}

fn evaluate_cofactors_against_clusters(
    bio_cofactors: &[CofactorCode],
    profiles: &[ClusterResidueProfile],
    is_propagated_template: bool,
) -> EvaluatedClusterFlags {
    let mut verified_cofactors = Vec::new();
    let mut validated_cluster_flags = vec![false; profiles.len()];
    let mut validated_metal_cluster_flags = vec![false; profiles.len()];
    // INV-D2-PDB-HOLO-COORDINATION-4: track validated non-glycan organic ligands PER spatial
    // cluster so a distant organic cofactor or covalent glycan cannot rescue buffer `CA`/`MG`.
    let mut cluster_has_validated_organic = vec![false; profiles.len()];

    // Pass 1: Validate non-glycan organic ligands per cluster (`>= 70%` query pocket identity).
    // On propagated templates (`is_propagated_template == true`), emit strictly obligate
    // prosthetic/folding-essential cofactors and canonical coenzymes (`NAD`/`SAM`/`CoA`), while
    // allowing co-bound nucleotide tri/diphosphates (`ATP`/`ADP`/`ANP`) to validate co-localized
    // catalytic `MG`/`MN` in the same spatial cluster without propagating cryoprotectants or drugs.
    for &code in bio_cofactors {
        if !is_organic_non_heme_cofactor(code) {
            continue;
        }
        if is_propagated_template && !is_nucleoside_or_coenzyme_for_cation_support(code) {
            continue;
        }
        let emit_code = !is_propagated_template || is_propagatable_cofactor_class(code);
        let mut matched_any = false;
        for (idx, prof) in profiles.iter().enumerate() {
            if prof.passes_organic_pocket_identity() {
                cluster_has_validated_organic[idx] = true;
                if emit_code {
                    validated_cluster_flags[idx] = true;
                    matched_any = true;
                }
            }
        }
        if emit_code && matched_any && !verified_cofactors.contains(&code) {
            verified_cofactors.push(code);
        }
    }

    // Pass 2: Validate prosthetic transition metals, Fe-S clusters, and heme/porphyrins.
    for &code in bio_cofactors {
        if code.is_structural_transition_metal() || code.is_polynuclear_fe_s_cluster() {
            let mut matched_any = false;
            for (idx, prof) in profiles.iter().enumerate() {
                if prof.passes_transition_metal_or_fes(
                    cluster_has_validated_organic[idx],
                    is_propagated_template,
                ) {
                    validated_cluster_flags[idx] = true;
                    validated_metal_cluster_flags[idx] = true;
                    matched_any = true;
                }
            }
            if matched_any && !verified_cofactors.contains(&code) {
                verified_cofactors.push(code);
            }
        } else if code.is_porphyrin_heme() {
            let mut matched_any = false;
            for (idx, prof) in profiles.iter().enumerate() {
                if prof.passes_heme() {
                    validated_cluster_flags[idx] = true;
                    matched_any = true;
                }
            }
            if matched_any && !verified_cofactors.contains(&code) {
                verified_cofactors.push(code);
            }
        }
    }

    // Pass 3: Validate `FoldingEssentialLigand` cations (`MG`, `MN`, `MN3`, `CA`).
    for &code in bio_cofactors {
        if !code.is_catalytic_alkaline_earth_cation() {
            continue;
        }
        let is_mn = is_manganese_cation(code);
        let mut matched_any = false;
        for (idx, prof) in profiles.iter().enumerate() {
            let passed = if is_mn {
                prof.passes_manganese_cation(cluster_has_validated_organic[idx])
            } else {
                prof.passes_alkaline_earth_cation(cluster_has_validated_organic[idx])
            };
            if passed {
                validated_cluster_flags[idx] = true;
                matched_any = true;
            }
        }
        if matched_any && !verified_cofactors.contains(&code) {
            verified_cofactors.push(code);
        }
    }

    EvaluatedClusterFlags {
        verified_cofactors,
        validated_cluster_flags,
        validated_metal_cluster_flags,
    }
}

/// Evaluates a single candidate holo `.p3d` chain against `construct_residues`, applying
/// 3D spatial contact clustering ($d_{C_\beta} \le 10.5\text{ \AA}$), Pearson HSAB & Harding
/// coordination-sphere geometry, template `SG-SG` disulfide exclusion, and the query-side
/// pseudoenzyme conservation guard (`INV-5`, `INV-D2-PDB-HOLO-COORDINATION-4`).
pub(crate) fn validate_holo_chain_cofactors(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
) -> ValidatedHoloCofactorResult {
    validate_holo_chain_cofactors_filtered(
        holo_ctx,
        construct_residues,
        is_propagated_template,
        None,
    )
}

fn validate_holo_chain_cofactors_filtered(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
    allowed_codes: Option<&[CofactorCode]>,
) -> ValidatedHoloCofactorResult {
    let mut out = ValidatedHoloCofactorResult {
        verified_cofactors: Vec::new(),
        cofactor_pocket_mask: vec![false; construct_residues.len()],
        propagated_metal_cys_construct_indices: Vec::new(),
    };
    let bio_cofactors: Vec<CofactorCode> = holo_ctx
        .resolved_3d
        .bound_cofactors
        .iter()
        .copied()
        .filter(|c| {
            c.classify_cofactor().is_some()
                && !c.is_covalent_glycan_monosaccharide()
                && allowed_codes.is_none_or(|allowed| {
                    allowed.contains(c)
                        || (is_propagated_template
                            && is_organic_non_heme_cofactor(*c)
                            && is_nucleoside_or_coenzyme_for_cation_support(*c)
                            && !is_propagatable_cofactor_class(*c))
                })
        })
        .collect();
    if bio_cofactors.is_empty() {
        return out;
    }

    let atoms0 = &holo_ctx.atoms0;
    let active_template = holo_ctx.active_3d_residues();
    let template_slice = &active_template[..atoms0.len().min(active_template.len())];
    let proj = AtomConstructProjection::build(holo_ctx, construct_residues);
    let clusters = pvault_3d::partition_cofactor_contact_clusters(
        atoms0,
        &holo_ctx.resolved_3d.cofactor_contact_positions,
    );
    if clusters.is_empty() {
        if !is_propagated_template && proj.is_identity {
            for code in bio_cofactors {
                if is_organic_non_heme_cofactor(code) && !out.verified_cofactors.contains(&code) {
                    out.verified_cofactors.push(code);
                }
            }
        }
        return out;
    }

    let gap_runs = holo_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let template_sg_disulfide_mask = pvault_3d::hse::detect_covalent_sg_disulfide_cys_mask(
        &pvault_3d::HseSapInput {
            residues: Some(template_slice),
            polymer_gap_runs: gap_runs,
            chi_frame: Some(&holo_ctx.resolved_3d.ensemble.state0),
            ..pvault_3d::HseSapInput::new(atoms0)
        },
        None,
    );

    let profiles: Vec<ClusterResidueProfile> = clusters
        .iter()
        .map(|cl| {
            evaluate_cluster_profile(
                cl,
                atoms0,
                template_slice,
                &template_sg_disulfide_mask,
                construct_residues,
                &proj,
            )
        })
        .collect();
    let eval =
        evaluate_cofactors_against_clusters(&bio_cofactors, &profiles, is_propagated_template);
    let mut validated_contact_positions_0b = collect_validated_pocket_and_metal_contacts(
        &clusters,
        &eval,
        &proj,
        is_propagated_template,
        &mut out.cofactor_pocket_mask,
    );
    out.verified_cofactors = eval.verified_cofactors;

    // INV-D2-DISULFIDE-METAL-PRECEDENCE-1 + INV-3D-HOLO-COFACTOR-METAL-MASK-5:
    // On propagated templates (`is_propagated_template == true`), derive metal-coordinated `Cys`
    // positions strictly via `build_holo_cofactor_metal_masks` (preserving mixed-cofactor subcore
    // isolation by retaining non-coordinating organic ligands from `template_bound_cofactors`)
    // and exclude template `SG-SG` covalent disulfide cysteines.
    if is_propagated_template && !validated_contact_positions_0b.is_empty() {
        out.propagated_metal_cys_construct_indices = collect_propagated_metal_cys_indices(
            &PropagatedMetalCysInputs {
                atoms0,
                template_slice,
                gap_runs,
                verified_cofactors: &out.verified_cofactors,
                template_bound_cofactors: &holo_ctx.resolved_3d.bound_cofactors,
                template_sg_disulfide_mask: &template_sg_disulfide_mask,
                proj: &proj,
                construct_residues,
            },
            &mut validated_contact_positions_0b,
        );
    }
    out
}

fn collect_validated_pocket_and_metal_contacts(
    clusters: &[Vec<usize>],
    eval: &EvaluatedClusterFlags,
    proj: &AtomConstructProjection,
    is_propagated_template: bool,
    cofactor_pocket_mask: &mut [bool],
) -> Vec<u16> {
    let mut validated_contact_positions_0b = Vec::new();
    for (cl, (&val, &is_metal_cl)) in clusters.iter().zip(
        eval.validated_cluster_flags
            .iter()
            .zip(eval.validated_metal_cluster_flags.iter()),
    ) {
        if !val {
            continue;
        }
        for &a_idx in cl {
            if let Some(q_idx) = proj.atom_to_construct.get(a_idx).copied().flatten()
                && let Some(slot) = cofactor_pocket_mask.get_mut(q_idx)
            {
                *slot = true;
            }
            if is_propagated_template
                && is_metal_cl
                && let Ok(pos0) = u16::try_from(a_idx)
            {
                validated_contact_positions_0b.push(pos0);
            }
        }
    }
    validated_contact_positions_0b
}

struct PropagatedMetalCysInputs<'a> {
    atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    template_slice: &'a [Residue],
    gap_runs: &'a [pvault_3d::PolymerGapRun],
    verified_cofactors: &'a [CofactorCode],
    template_bound_cofactors: &'a [CofactorCode],
    template_sg_disulfide_mask: &'a [bool],
    proj: &'a AtomConstructProjection,
    construct_residues: &'a [Residue],
}

fn collect_propagated_metal_cys_indices(
    inp: &PropagatedMetalCysInputs<'_>,
    validated_contact_positions_0b: &mut Vec<u16>,
) -> Vec<usize> {
    validated_contact_positions_0b.sort_unstable();
    validated_contact_positions_0b.dedup();
    let mut mask_bound_cofactors: Vec<CofactorCode> = inp
        .verified_cofactors
        .iter()
        .copied()
        .filter(|c| c.is_structural_transition_metal() || c.is_polynuclear_fe_s_cluster())
        .collect();
    if mask_bound_cofactors.is_empty() {
        return Vec::new();
    }
    // Preserve non-coordinating organic ligands from the template so `build_holo_cofactor_metal_masks`
    // activates `INV-3D-HOLO-COFACTOR-METAL-MASK-5` mixed-cofactor subcore isolation (`6.80 A` / `8.20 A`)
    // whenever the template's contact clusters can mix organic-pocket residues with metal ligands.
    for &code in inp.template_bound_cofactors {
        if !code.is_coordinating_metal_or_cluster() && !mask_bound_cofactors.contains(&code) {
            mask_bound_cofactors.push(code);
        }
    }
    let masks =
        pvault_3d::build_holo_cofactor_metal_masks(&pvault_3d::HoloCofactorMetalMaskInput {
            atoms: inp.atoms0,
            template_residues: inp.template_slice,
            construct_atom_residues: None,
            unmapped_atom_exclude_mask: None,
            polymer_gap_runs: inp.gap_runs,
            bound_cofactors: &mask_bound_cofactors,
            raw_cofactor_contacts_0based: validated_contact_positions_0b,
        });
    let mut indices = Vec::new();
    for (a_idx, &is_metal) in masks.motif_metal_ligand_mask.iter().enumerate() {
        if !is_metal
            || inp
                .template_sg_disulfide_mask
                .get(a_idx)
                .copied()
                .unwrap_or(false)
        {
            continue;
        }
        if let Some(q_idx) = inp.proj.atom_to_construct.get(a_idx).copied().flatten()
            && inp.construct_residues.get(q_idx) == Some(&Residue::C)
        {
            indices.push(q_idx);
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}

fn has_candidate_propagatable_cofactor(
    p3d: &pvault_storage::p3d::StructureVaultReader,
    cid: P3dChainId,
) -> bool {
    p3d.chain_cofactors(cid)
        .into_iter()
        .any(|c| !c.is_covalent_glycan_monosaccharide() && is_propagatable_cofactor_class(c))
}

fn projection_meets_holo_identity_floor(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
) -> bool {
    let active = holo_ctx.active_3d_residues();
    let template_slice = &active[..holo_ctx.atoms0.len().min(active.len())];
    let proj = AtomConstructProjection::build(holo_ctx, construct_residues);
    let mut aligned = 0usize;
    let mut exact = 0usize;
    for (a_idx, &t_res) in template_slice.iter().enumerate() {
        if let Some(q_idx) = proj.atom_to_construct.get(a_idx).copied().flatten()
            && let Some(&q_res) = construct_residues.get(q_idx)
        {
            aligned += 1;
            if q_res == t_res {
                exact += 1;
            }
        }
    }
    aligned >= 30
        && exact.saturating_mul(100)
            >= aligned.saturating_mul(usize::from(HOLO_PROPAGATION_MIN_PCT_ID))
}

fn collect_sibling_experimental_holo_cids(
    p3d: &pvault_storage::p3d::StructureVaultReader,
    primary_3d: Option<&PrecomputedCluster3d>,
    afdb_disorder_3d: Option<&PrecomputedCluster3d>,
    construct_len: usize,
) -> Vec<P3dChainId> {
    if primary_3d.is_none() && afdb_disorder_3d.is_none() {
        return Vec::new();
    }
    let seq_len_u16 = u16::try_from(construct_len).unwrap_or(u16::MAX);
    let p3d_view = p3d.index_view();
    let is_primary_exp = primary_3d.is_some_and(|p3d_ctx| {
        p3d_ctx
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental)
    });
    let probes = [
        primary_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref()),
        (!is_primary_exp)
            .then(|| primary_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref()))
            .flatten(),
        afdb_disorder_3d.and_then(|p| p.resolved_3d.secondary_accession.as_deref()),
        afdb_disorder_3d.and_then(|p| p.resolved_3d.primary_accession.as_deref()),
    ];
    let mut cids = Vec::new();
    for raw_acc in probes.into_iter().flatten() {
        let trimmed = raw_acc.trim();
        if trimmed.is_empty() {
            continue;
        }
        for cid in p3d.resolve_matching_chain_ids_for_accession(trimmed, seq_len_u16) {
            if cids.contains(&cid) {
                continue;
            }
            let is_exp = p3d_view
                .soa_3d()
                .source(cid.get() as usize)
                .is_some_and(pvault_core::types::StructureSource::is_experimental);
            if is_exp && has_candidate_propagatable_cofactor(p3d, cid) {
                cids.push(cid);
            }
        }
    }
    if cids.len() > 1 {
        cids.sort_unstable_by_key(|&cid| p3d_view.chain_priority_key(cid, Some(seq_len_u16)));
        // Deduplicate homo-oligomer chains sharing the same `PV3DASM2` entry ordinal so an
        // 8-chain homo-octamer never starves distinct PDB entries required for cross-PDB
        // monoatomic metal replication (`MAX_HOLO_PROPAGATION_SCAN_HITS = 8`).
        let mut seen_entries: Vec<u32> = Vec::with_capacity(MAX_HOLO_PROPAGATION_SCAN_HITS);
        let mut distinct_cids = Vec::with_capacity(MAX_HOLO_PROPAGATION_SCAN_HITS);
        for cid in cids {
            if let Some(eid) = p3d_view.assembly_entry_id(cid) {
                if seen_entries.contains(&eid) {
                    continue;
                }
                seen_entries.push(eid);
            }
            distinct_cids.push(cid);
            if distinct_cids.len() >= MAX_HOLO_PROPAGATION_SCAN_HITS {
                break;
            }
        }
        return distinct_cids;
    }
    cids.truncate(MAX_HOLO_PROPAGATION_SCAN_HITS);
    cids
}

fn is_monoatomic_metal_only(cofactors: &[CofactorCode]) -> bool {
    !cofactors.is_empty()
        && cofactors
            .iter()
            .all(|c| c.is_structural_transition_metal() || c.is_catalytic_alkaline_earth_cation())
}

fn pdb4_stem_of(holo_ctx: &PrecomputedCluster3d) -> Option<[u8; 4]> {
    let acc = holo_ctx.resolved_3d.primary_accession.as_deref()?;
    let stem = acc.split('_').next().unwrap_or(acc);
    let bytes = stem.as_bytes();
    if bytes.len() == 4 && bytes.iter().all(u8::is_ascii_alphanumeric) {
        Some([
            bytes[0].to_ascii_uppercase(),
            bytes[1].to_ascii_uppercase(),
            bytes[2].to_ascii_uppercase(),
            bytes[3].to_ascii_uppercase(),
        ])
    } else {
        None
    }
}

pub(crate) fn accept_propagated_holo_candidate(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_primary_apo_exp: bool,
    seen_metal_pdb4s: &mut Vec<(CofactorCode, [u8; 4])>,
) -> Option<ValidatedHoloCofactorResult> {
    let propagated = validate_holo_chain_cofactors(holo_ctx, construct_residues, true);
    if propagated.verified_cofactors.is_empty() {
        return None;
    }
    if !is_primary_apo_exp || !is_monoatomic_metal_only(&propagated.verified_cofactors) {
        return Some(propagated);
    }
    let pdb4 = pdb4_stem_of(holo_ctx)?;
    let mut replicated = Vec::new();
    for &code in &propagated.verified_cofactors {
        let has_distinct_pdb = seen_metal_pdb4s
            .iter()
            .any(|&(prev_code, prev_pdb4)| prev_code == code && prev_pdb4 != pdb4);
        if has_distinct_pdb {
            replicated.push(code);
        } else if !seen_metal_pdb4s.contains(&(code, pdb4)) {
            seen_metal_pdb4s.push((code, pdb4));
        }
    }
    if replicated.is_empty() {
        return None;
    }
    if replicated.len() < propagated.verified_cofactors.len() {
        let filtered = validate_holo_chain_cofactors_filtered(
            holo_ctx,
            construct_residues,
            true,
            Some(&replicated),
        );
        return (!filtered.verified_cofactors.is_empty()).then_some(filtered);
    }
    Some(propagated)
}

fn merge_direct_inhibitor_cofactors(
    mut prop: ValidatedHoloCofactorResult,
    inhibitor_only_direct: Option<&ValidatedHoloCofactorResult>,
) -> ValidatedHoloCofactorResult {
    if let Some(direct) = inhibitor_only_direct {
        for &code in &direct.verified_cofactors {
            if !prop.verified_cofactors.contains(&code) {
                prop.verified_cofactors.push(code);
            }
        }
        for (dst, &src) in prop
            .cofactor_pocket_mask
            .iter_mut()
            .zip(direct.cofactor_pocket_mask.iter())
        {
            *dst |= src;
        }
    }
    prop
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Resolves validated 3D biological cofactors and `cofactor_pocket_mask` for a chain.
    ///
    /// - If `primary_3d` already carries biological `PV3DCOF1` ligands, validates them directly
    ///   through the 3D-clustered runtime metal-artifact & pocket guards.
    /// - Otherwise, first checks up to [`MAX_HOLO_PROPAGATION_SCAN_HITS`] (`8`) priority-ranked
    ///   sibling experimental holo PDB chains sharing `primary_3d`'s canonical `UniProt` accession
    ///   (`>= 85%` projected construct identity, $O(1)$ `SoA` prefiltered for non-glycan biological
    ///   cofactors so apo/glycan-only siblings incur zero `.p3d.pack` I/O). When `primary_3d` is
    ///   already an apo experimental PDB, monoatomic metal-only sibling hits require cross-PDB
    ///   replication (`>= 2` distinct PDB entries) so single-crystal salt soaks cannot override an
    ///   apo experimental structure. Falls back to `>= 85%`-identity experimental `chain_p3d_hits`.
    pub(crate) fn resolve_validated_chain_holo_cofactors(
        self,
        construct_residues: &[Residue],
        primary_3d: Option<&PrecomputedCluster3d>,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
        chain_p3d_hits: &[P3dStructuralSearchHitDto],
    ) -> ValidatedHoloCofactorResult {
        let mut inhibitor_only_direct: Option<ValidatedHoloCofactorResult> = None;
        if let Some(p3d_ctx) = primary_3d
            && !p3d_ctx.resolved_3d.bound_cofactors.is_empty()
        {
            let direct = validate_holo_chain_cofactors(p3d_ctx, construct_residues, false);
            if !direct.verified_cofactors.is_empty() {
                let has_bio_cofactor = direct.verified_cofactors.iter().any(|c| {
                    c.classify_cofactor()
                        .is_some_and(|cl| cl != CofactorClass::SmallMoleculeLigandOrInhibitor)
                });
                if has_bio_cofactor {
                    return direct;
                }
                inhibitor_only_direct = Some(direct);
            }
        }

        let Some(p3d) = self.structure_vault() else {
            return inhibitor_only_direct.unwrap_or_else(|| ValidatedHoloCofactorResult {
                cofactor_pocket_mask: vec![false; construct_residues.len()],
                ..ValidatedHoloCofactorResult::default()
            });
        };
        let is_primary_apo_exp = primary_3d.is_some_and(|p3d_ctx| {
            p3d_ctx
                .resolved_3d
                .structure_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        });
        let sibling_cids = collect_sibling_experimental_holo_cids(
            p3d,
            primary_3d,
            afdb_disorder_3d,
            construct_residues.len(),
        );
        let mut seen_metal_pdb4s: Vec<(CofactorCode, [u8; 4])> = Vec::new();
        for &cid in &sibling_cids {
            let Some(holo_ctx) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if holo_ctx.resolved_3d.bound_cofactors.is_empty()
                || !projection_meets_holo_identity_floor(&holo_ctx, construct_residues)
            {
                continue;
            }
            if let Some(res) = accept_propagated_holo_candidate(
                &holo_ctx,
                construct_residues,
                is_primary_apo_exp,
                &mut seen_metal_pdb4s,
            ) {
                return merge_direct_inhibitor_cofactors(res, inhibitor_only_direct.as_ref());
            }
        }

        let p3d_view = p3d.index_view();
        let mut scanned = 0usize;
        for hit in chain_p3d_hits {
            if scanned >= MAX_HOLO_PROPAGATION_SCAN_HITS {
                break;
            }
            if hit.pct_id_1d < HOLO_PROPAGATION_MIN_PCT_ID {
                continue;
            }
            let Some(cid) = P3dChainId::new(hit.chain_id) else {
                continue;
            };
            if sibling_cids.contains(&cid) {
                continue;
            }
            let is_exp = p3d_view
                .soa_3d()
                .source(cid.get() as usize)
                .is_some_and(pvault_core::types::StructureSource::is_experimental);
            if !is_exp || !has_candidate_propagatable_cofactor(p3d, cid) {
                continue;
            }
            scanned += 1;
            let Some(holo_ctx) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if holo_ctx.resolved_3d.bound_cofactors.is_empty() {
                continue;
            }
            if let Some(res) = accept_propagated_holo_candidate(
                &holo_ctx,
                construct_residues,
                is_primary_apo_exp,
                &mut seen_metal_pdb4s,
            ) {
                return merge_direct_inhibitor_cofactors(res, inhibitor_only_direct.as_ref());
            }
        }

        inhibitor_only_direct.unwrap_or_else(|| ValidatedHoloCofactorResult {
            cofactor_pocket_mask: vec![false; construct_residues.len()],
            ..ValidatedHoloCofactorResult::default()
        })
    }
}

/// Closed 1-byte canonical chemical-species group for permutation-invariant cofactor deduplication
/// (`INV-W1B-COFACTOR-MOTIF-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CanonicalCofactorGroup {
    Heme = 1,
    Zinc = 2,
    Iron = 3,
    Copper = 4,
    Magnesium = 5,
    Manganese = 6,
    Calcium = 7,
    Cobalt = 8,
    IronSulfur = 9,
    Flavin = 10,
    Plp = 11,
    Thiamine = 12,
    Biotin = 13,
    Cobalamin = 14,
    GuanineNucleotide = 15,
    AdenineNucleotide = 16,
    Nad = 17,
    Sam = 18,
    Coa = 19,
}

const _: () = assert!(core::mem::size_of::<CanonicalCofactorGroup>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CanonicalCofactorGroup>>() == 1);

fn canonical_group_from_ccd(code: CofactorCode) -> Option<CanonicalCofactorGroup> {
    if code.is_porphyrin_heme() {
        return Some(CanonicalCofactorGroup::Heme);
    }
    if code.is_polynuclear_fe_s_cluster() {
        return Some(CanonicalCofactorGroup::IronSulfur);
    }
    match code.as_str() {
        "ZN" => Some(CanonicalCofactorGroup::Zinc),
        "FE" | "FE2" => Some(CanonicalCofactorGroup::Iron),
        "CU" | "CU1" | "CU3" => Some(CanonicalCofactorGroup::Copper),
        "MG" => Some(CanonicalCofactorGroup::Magnesium),
        "MN" | "MN3" => Some(CanonicalCofactorGroup::Manganese),
        "CA" => Some(CanonicalCofactorGroup::Calcium),
        "CO" | "CO3" => Some(CanonicalCofactorGroup::Cobalt),
        "FAD" | "FMN" => Some(CanonicalCofactorGroup::Flavin),
        "PLP" | "PMP" => Some(CanonicalCofactorGroup::Plp),
        "TPP" | "TDP" => Some(CanonicalCofactorGroup::Thiamine),
        "BTN" => Some(CanonicalCofactorGroup::Biotin),
        "B12" | "CNC" | "COB" => Some(CanonicalCofactorGroup::Cobalamin),
        "GDP" | "GTP" | "GNP" | "GSP" | "GCP" => Some(CanonicalCofactorGroup::GuanineNucleotide),
        "ATP" | "ADP" | "AMP" | "ANP" | "ACP" | "APC" => {
            Some(CanonicalCofactorGroup::AdenineNucleotide)
        }
        "NAD" | "NAI" | "NAP" | "NDP" => Some(CanonicalCofactorGroup::Nad),
        "SAM" | "SAH" => Some(CanonicalCofactorGroup::Sam),
        "COA" | "ACO" => Some(CanonicalCofactorGroup::Coa),
        _ => None,
    }
}

/// Maps unambiguous single-species cofactor CCD codes and text hints to a canonical chemical group
/// (`INV-W1B-COFACTOR-MOTIF-7`). Returns `None` for multi-metal heteronuclear labels (e.g.
/// `"Cu2+ / Zn2+"`, `"GDP / GTP / Mg2+"`) and novel small-molecule inhibitors so distinct species
/// are never collapsed.
#[must_use]
pub(crate) fn canonical_cofactor_chemical_group(
    label: &str,
    class: CofactorClass,
) -> Option<CanonicalCofactorGroup> {
    let trimmed = label.trim();
    if let Some(code) = CofactorCode::from_ascii_trimmed(trimmed)
        && let Some(group) = canonical_group_from_ccd(code)
    {
        return Some(group);
    }
    if class == CofactorClass::SmallMoleculeLigandOrInhibitor {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains('/') {
        if lower == "zn2+ / structural metal" {
            return Some(CanonicalCofactorGroup::Zinc);
        }
        if lower.contains("gtp") && lower.contains("gdp") && !lower.contains("mg") {
            return Some(CanonicalCofactorGroup::GuanineNucleotide);
        }
        return None;
    }
    if lower.contains("mo-3fe-4s") || lower.contains("femo") {
        return None;
    }
    if lower.contains("fe-s")
        || lower.contains("4fe-4s")
        || lower.contains("2fe-2s")
        || lower.contains("3fe-4s")
        || lower.contains("iron-sulfur")
        || lower.contains("iron sulfur")
        || lower.contains("rieske")
        || lower.contains("radical sam")
    {
        Some(CanonicalCofactorGroup::IronSulfur)
    } else if lower.contains("heme")
        || lower.contains("haem")
        || lower.contains("porphyrin")
        || lower.contains("siroheme")
        || lower.contains("cytochrome c")
        || lower.contains("cytochrome p450")
    {
        Some(CanonicalCofactorGroup::Heme)
    } else if lower.contains("zn2+") || lower.contains("zinc") {
        Some(CanonicalCofactorGroup::Zinc)
    } else if lower.contains("fe2+") || lower.contains("fe3+") || lower.contains("iron") {
        Some(CanonicalCofactorGroup::Iron)
    } else if lower.contains("cu2+") || lower.contains("cu+") || lower.contains("copper") {
        Some(CanonicalCofactorGroup::Copper)
    } else if lower.contains("mg2+") || lower.contains("magnesium") {
        Some(CanonicalCofactorGroup::Magnesium)
    } else if lower.contains("mn2+") || lower.contains("manganese") {
        Some(CanonicalCofactorGroup::Manganese)
    } else if lower.contains("ca2+") || lower.contains("calcium") {
        Some(CanonicalCofactorGroup::Calcium)
    } else if lower.contains("co2+") || lower.contains("cobalt") {
        Some(CanonicalCofactorGroup::Cobalt)
    } else if lower.contains("flavin") || lower == "fad" || lower == "fmn" {
        Some(CanonicalCofactorGroup::Flavin)
    } else if lower.contains("plp") || lower.contains("pyridoxal") {
        Some(CanonicalCofactorGroup::Plp)
    } else if lower.contains("thiamine") || lower.contains("tpp") {
        Some(CanonicalCofactorGroup::Thiamine)
    } else if lower.contains("biotin") {
        Some(CanonicalCofactorGroup::Biotin)
    } else if lower.contains("cobalamin") || lower.contains("b12") {
        Some(CanonicalCofactorGroup::Cobalamin)
    } else if lower.contains("nad(p)") || lower.contains("nadp") || lower.contains("nadh") {
        Some(CanonicalCofactorGroup::Nad)
    } else if lower.contains("s-adenosyl") {
        Some(CanonicalCofactorGroup::Sam)
    } else if lower.contains("coenzyme a") {
        Some(CanonicalCofactorGroup::Coa)
    } else {
        None
    }
}

/// Permutation-invariant, `PdbHolo`-preserving canonical cofactor upsert (`INV-W1B-COFACTOR-MOTIF-7`):
/// - Exact `(label, cofactor_class)` duplicates merge by taking the higher provenance (and evicting
///   strictly lower-provenance peers in the same `CanonicalCofactorGroup`).
/// - Higher provenance (`PdbHolo > Geometry3d > Motif1d`) removes/supersedes all lower-provenance
///   entries in the same `CanonicalCofactorGroup` regardless of insertion order (`Heme (b-type)` +
///   `HEM` -> `HEM [PdbHolo]`; `Zn2+` + `ZN` -> `ZN [PdbHolo]`).
/// - Distinct `PdbHolo` CCD codes within the same group (e.g., co-bound `HEM`+`HEC`, `FAD`+`FMN`,
///   `SF4`+`FES`) are all preserved (merging strictly on exact `(label, cofactor_class)`).
/// - Equal-provenance non-`PdbHolo` entries (`Motif1d` vs `Motif1d`, `Geometry3d` vs `Geometry3d`)
///   sharing the same `Some(CanonicalCofactorGroup)` resolve via deterministic total order
///   `(label.len(), label.as_str())`.
pub(crate) fn upsert_cofactor_annotation_canonical(
    cofactors: &mut Vec<crate::dto::CofactorAnnotationDto>,
    ann: crate::dto::CofactorAnnotationDto,
) {
    let group_opt = canonical_cofactor_chemical_group(&ann.label, ann.cofactor_class);
    if let Some(existing) = cofactors
        .iter_mut()
        .find(|e| e.label == ann.label && e.cofactor_class == ann.cofactor_class)
    {
        if ann.provenance > existing.provenance {
            let upgraded = ann.provenance;
            existing.provenance = upgraded;
            existing.verified_3d = upgraded.is_verified_3d();
            if let Some(group) = group_opt {
                cofactors.retain(|e| {
                    !(e.provenance < upgraded
                        && canonical_cofactor_chemical_group(&e.label, e.cofactor_class)
                            == Some(group))
                });
            }
        }
        return;
    }
    let Some(group) = group_opt else {
        cofactors.push(ann);
        return;
    };
    if cofactors.iter().any(|e| {
        e.provenance > ann.provenance
            && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
    }) {
        return;
    }
    cofactors.retain(|e| {
        !(e.provenance < ann.provenance
            && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group))
    });
    if ann.provenance != crate::dto::CofactorProvenance::PdbHolo
        && let Some(existing) = cofactors.iter_mut().find(|e| {
            e.provenance == ann.provenance
                && canonical_cofactor_chemical_group(&e.label, e.cofactor_class) == Some(group)
        })
    {
        if (ann.label.len(), ann.label.as_str()) < (existing.label.len(), existing.label.as_str()) {
            *existing = ann;
        }
        return;
    }
    cofactors.push(ann);
}

/// Maps a validated [`CofactorCode`] into a [`crate::dto::CofactorAnnotationDto`]
/// (`provenance = PdbHolo`, `verified_3d = true`).
#[inline]
#[must_use]
pub(crate) fn annotation_from_verified_3d_code(
    code: CofactorCode,
) -> Option<crate::dto::CofactorAnnotationDto> {
    let cofactor_class = code.classify_cofactor()?;
    let provenance = crate::dto::CofactorProvenance::PdbHolo;
    Some(crate::dto::CofactorAnnotationDto {
        label: code.as_str().to_owned(),
        cofactor_class,
        provenance,
        verified_3d: provenance.is_verified_3d(),
    })
}

/// Classifies a sequence/UniProt cofactor hint string into a [`crate::dto::CofactorAnnotationDto`]
/// with explicit [`crate::dto::CofactorProvenance`] (`verified_3d` strictly derived from `provenance`).
#[inline]
#[must_use]
pub(crate) fn annotation_from_cofactor_hint(
    hint: &str,
    provenance: crate::dto::CofactorProvenance,
) -> crate::dto::CofactorAnnotationDto {
    let cofactor_class: CofactorClass = pvault_core::types::classify_cofactor_hint(hint);
    crate::dto::CofactorAnnotationDto {
        label: hint.to_owned(),
        cofactor_class,
        provenance,
        verified_3d: provenance.is_verified_3d(),
    }
}
