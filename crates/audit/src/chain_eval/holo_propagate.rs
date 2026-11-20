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
const fn is_alkaline_earth_donor(res: Residue) -> bool {
    matches!(
        res,
        Residue::D | Residue::E | Residue::N | Residue::Q | Residue::S | Residue::T
    )
}

#[inline]
const fn is_heme_axial_ligand(res: Residue) -> bool {
    matches!(res, Residue::C | Residue::H)
}

#[derive(Default)]
struct ClusterResidueProfile {
    template_transition_donors: usize,
    query_transition_donors: usize,
    template_alkaline_donors: usize,
    query_alkaline_donors: usize,
    query_heme_axials: usize,
    mapped_count: usize,
    exact_query_matches: usize,
}

fn evaluate_cluster_profile(
    cluster_atoms: &[usize],
    template_residues: &[Residue],
    construct_residues: &[Residue],
    proj: &AtomConstructProjection,
) -> ClusterResidueProfile {
    let mut prof = ClusterResidueProfile::default();
    for &a_idx in cluster_atoms {
        let Some(&t_res) = template_residues.get(a_idx) else {
            continue;
        };
        if is_transition_metal_donor(t_res) {
            prof.template_transition_donors += 1;
        }
        if is_alkaline_earth_donor(t_res) {
            prof.template_alkaline_donors += 1;
        }
        if let Some(q_idx) = proj.atom_to_construct.get(a_idx).copied().flatten()
            && let Some(&q_res) = construct_residues.get(q_idx)
        {
            prof.mapped_count += 1;
            if q_res == t_res {
                prof.exact_query_matches += 1;
            }
            if is_transition_metal_donor(t_res) && is_transition_metal_donor(q_res) {
                prof.query_transition_donors += 1;
            }
            if is_alkaline_earth_donor(t_res) && is_alkaline_earth_donor(q_res) {
                prof.query_alkaline_donors += 1;
            }
            if is_heme_axial_ligand(t_res) && is_heme_axial_ligand(q_res) {
                prof.query_heme_axials += 1;
            }
        }
    }
    prof
}

impl ClusterResidueProfile {
    #[inline]
    const fn passes_organic_pocket_identity(&self) -> bool {
        self.mapped_count >= 2
            && self.exact_query_matches.saturating_mul(10) >= self.mapped_count.saturating_mul(7)
    }

    #[inline]
    const fn passes_transition_metal_or_fes(&self) -> bool {
        self.template_transition_donors >= 3 && self.query_transition_donors >= 3
    }

    #[inline]
    const fn passes_heme(&self) -> bool {
        self.query_heme_axials >= 1 && self.mapped_count >= 1
    }

    #[inline]
    const fn passes_alkaline_earth_cation(&self, has_validated_organic_cofactor: bool) -> bool {
        if self.template_alkaline_donors >= 3 && self.query_alkaline_donors >= 3 {
            return true;
        }
        has_validated_organic_cofactor
            && self.template_alkaline_donors >= 1
            && self.query_alkaline_donors >= 1
    }
}

#[inline]
fn is_organic_non_heme_cofactor(code: CofactorCode) -> bool {
    code.classify_cofactor().is_some()
        && !code.is_structural_transition_metal()
        && !code.is_polynuclear_fe_s_cluster()
        && !code.is_catalytic_alkaline_earth_cation()
        && !code.is_porphyrin_heme()
}

struct EvaluatedClusterFlags {
    verified_cofactors: Vec<CofactorCode>,
    validated_cluster_flags: Vec<bool>,
    validated_metal_cluster_flags: Vec<bool>,
}

fn evaluate_cofactors_against_clusters(
    bio_cofactors: &[CofactorCode],
    profiles: &[ClusterResidueProfile],
) -> EvaluatedClusterFlags {
    let mut verified_cofactors = Vec::new();
    let mut validated_cluster_flags = vec![false; profiles.len()];
    let mut validated_metal_cluster_flags = vec![false; profiles.len()];

    // Pass 1: Validate organic ligands first (`>= 70%` query pocket identity across `>= 2` mapped
    // residues in at least one spatial cluster) so `MG/MN/MN3/CA` can require a co-present
    // validated organic ligand when `< 3` protein donors coordinate the cation.
    let mut has_validated_organic = false;
    for &code in bio_cofactors {
        if !is_organic_non_heme_cofactor(code) {
            continue;
        }
        let mut matched_any = false;
        for (idx, prof) in profiles.iter().enumerate() {
            if prof.passes_organic_pocket_identity() {
                validated_cluster_flags[idx] = true;
                matched_any = true;
            }
        }
        if matched_any {
            has_validated_organic = true;
            if !verified_cofactors.contains(&code) {
                verified_cofactors.push(code);
            }
        }
    }

    // Pass 2: Validate prosthetic transition metals, Fe-S clusters, and heme/porphyrins.
    for &code in bio_cofactors {
        if code.is_structural_transition_metal() || code.is_polynuclear_fe_s_cluster() {
            let mut matched_any = false;
            for (idx, prof) in profiles.iter().enumerate() {
                if prof.passes_transition_metal_or_fes() {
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
        let mut matched_any = false;
        for (idx, prof) in profiles.iter().enumerate() {
            if prof.passes_alkaline_earth_cation(has_validated_organic) {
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
/// 3D spatial contact clustering ($d_{C_\beta} \le 10.5\text{ \AA}$), the runtime metal
/// crystal-artifact proxy, and the query-side pseudoenzyme conservation guard (`INV-5`).
pub(crate) fn validate_holo_chain_cofactors(
    holo_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    is_propagated_template: bool,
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
        .filter(|c| c.classify_cofactor().is_some())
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

    let profiles: Vec<ClusterResidueProfile> = clusters
        .iter()
        .map(|cl| evaluate_cluster_profile(cl, template_slice, construct_residues, &proj))
        .collect();
    let eval = evaluate_cofactors_against_clusters(&bio_cofactors, &profiles);
    out.verified_cofactors = eval.verified_cofactors;

    for (cl, (&val, &is_metal_cl)) in clusters.iter().zip(
        eval.validated_cluster_flags
            .iter()
            .zip(eval.validated_metal_cluster_flags.iter()),
    ) {
        if !val {
            continue;
        }
        for &a_idx in cl {
            if let Some(q_idx) = proj.atom_to_construct.get(a_idx).copied().flatten() {
                if let Some(slot) = out.cofactor_pocket_mask.get_mut(q_idx) {
                    *slot = true;
                }
                if is_propagated_template
                    && is_metal_cl
                    && construct_residues.get(q_idx) == Some(&Residue::C)
                {
                    out.propagated_metal_cys_construct_indices.push(q_idx);
                }
            }
        }
    }
    out.propagated_metal_cys_construct_indices.sort_unstable();
    out.propagated_metal_cys_construct_indices.dedup();
    out
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Resolves validated 3D biological cofactors and `cofactor_pocket_mask` for a chain.
    ///
    /// - If `primary_3d` already carries biological `PV3DCOF1` ligands, validates them directly
    ///   through the 3D-clustered runtime metal-artifact & pocket guards.
    /// - Otherwise (e.g., apo AFDB primary model), scans up to [`MAX_HOLO_PROPAGATION_SCAN_HITS`]
    ///   (`8`) `>= 85%`-identity experimental `pdb100` hits from `chain_p3d_hits` until a
    ///   biologically validated holo template passes the pseudoenzyme conservation guard.
    pub(crate) fn resolve_validated_chain_holo_cofactors(
        self,
        construct_residues: &[Residue],
        primary_3d: Option<&PrecomputedCluster3d>,
        chain_p3d_hits: &[P3dStructuralSearchHitDto],
    ) -> ValidatedHoloCofactorResult {
        if let Some(p3d_ctx) = primary_3d
            && !p3d_ctx.resolved_3d.bound_cofactors.is_empty()
        {
            let direct = validate_holo_chain_cofactors(p3d_ctx, construct_residues, false);
            if !direct.verified_cofactors.is_empty() {
                return direct;
            }
        }

        let Some(p3d) = self.structure_vault() else {
            return ValidatedHoloCofactorResult {
                cofactor_pocket_mask: vec![false; construct_residues.len()],
                ..ValidatedHoloCofactorResult::default()
            };
        };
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
            let is_exp = p3d_view
                .soa_3d()
                .source(cid.get() as usize)
                .is_some_and(pvault_core::types::StructureSource::is_experimental);
            if !is_exp {
                continue;
            }
            scanned += 1;
            let Some(holo_ctx) = self.load_p3d_chain_as_precomputed(cid) else {
                continue;
            };
            if holo_ctx.resolved_3d.bound_cofactors.is_empty() {
                continue;
            }
            let propagated = validate_holo_chain_cofactors(&holo_ctx, construct_residues, true);
            if !propagated.verified_cofactors.is_empty() {
                return propagated;
            }
        }

        ValidatedHoloCofactorResult {
            cofactor_pocket_mask: vec![false; construct_residues.len()],
            ..ValidatedHoloCofactorResult::default()
        }
    }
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
