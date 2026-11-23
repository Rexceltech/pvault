//! Construct-to-3D Atom Projection & Evolutionary / `State3Di-v2` Prior Blending
//! (`pvault_query::service::audit::projection`).

use super::dto::ChainSurfaceAuditDto;
use pvault_core::types::{
    CentroidCol, CentroidCol0, Construct, ConstructPos0, FrameProjection, ModelAtom, ModelAtomIdx0,
    Residue, StructureSource,
};
use pvault_query::reader::{CladeConservationProfile, HoistedClusterEpistasisTable};
use pvault_query::service::ResidueEvolutionaryPrior;
use pvault_query::service::discovery::PrecomputedCluster3d;

/// Minimum mapped construct residues (`30 aa`) required for general/modeled 3D surface auditing
/// (`INV-AUDIT-HEADER-3D-HOMOLOGY-1`).
pub(crate) const MIN_SURFACE_3D_MAPPED_RESIDUES: usize = 30;
/// Lowered mapped-residue floor (`15 aa`) strictly for high-identity (`>= 80%`), high-coverage
/// (`>= 90%`) experimental PDB structures (e.g., 21-aa mature Insulin A-chain on PDB `1BEN`,
/// `INV-W1C-5`).
pub(crate) const MIN_EXPERIMENTAL_HIGH_ID_SURFACE_3D_MAPPED_RESIDUES: usize = 15;
/// Minimum projected 1D identity (`>= 80%`) for short (`15..30 aa`) experimental PDB 3D surface
/// projection (`INV-W1C-5`).
pub(crate) const MIN_EXPERIMENTAL_SHORT_SURFACE_3D_IDENTITY_PCT: usize = 80;
/// Minimum projected query coverage (`>= 90%`) for short (`15..30 aa`) experimental PDB 3D surface
/// projection (`INV-W1C-5`).
pub(crate) const MIN_EXPERIMENTAL_SHORT_SURFACE_3D_COVERAGE_PCT: usize = 90;

/// Single-pass construct-frame alignment identity and coverage statistics projected from a 3D
/// template onto a query construct (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-3D-DUAL-TRACK-DISORDER-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProjectedIdentityCoverage {
    pub(crate) pct_id_1d: u8,
    pub(crate) raw_cov_pct: u8,
    pub(crate) mature_cov_pct: u8,
    pub(crate) aligned_pairs: usize,
    pub(crate) exact_matches: usize,
}

impl ProjectedIdentityCoverage {
    /// Returns effective coverage percentage (`raw_cov_pct.max(mature_cov_pct)` for experimental
    /// templates so cleaved signal peptides and N-terminal cassettes never demote mature-core
    /// experimental structures below full-length AFDB predictions; `raw_cov_pct` for predicted models).
    #[inline]
    #[must_use]
    pub(crate) const fn effective_cov_pct(self, is_experimental: bool) -> u8 {
        if is_experimental && self.mature_cov_pct > self.raw_cov_pct {
            self.mature_cov_pct
        } else {
            self.raw_cov_pct
        }
    }

    /// Returns `true` iff a predicted AFDB candidate satisfies the strict dual-track disorder
    /// admission gate (`aligned_pairs >= 30`, `>= 50%` construct coverage, `>= 85%` projected 1D identity).
    #[inline]
    #[must_use]
    pub(crate) const fn meets_afdb_disorder_gate(self, construct_len: usize) -> bool {
        construct_len > 0
            && self.aligned_pairs >= 30
            && self.aligned_pairs.saturating_mul(2) >= construct_len
            && self.exact_matches.saturating_mul(100) >= self.aligned_pairs.saturating_mul(85)
    }

    /// Returns `true` iff the projected construct-to-template alignment satisfies the minimum
    /// construct homology floor (`>= 50%` construct coverage and `>= 40%` aligned 1D identity).
    #[inline]
    #[must_use]
    pub(crate) const fn meets_construct_homology(self, construct_len: usize) -> bool {
        construct_len > 0
            && self.aligned_pairs > 0
            && self.aligned_pairs.saturating_mul(2) >= construct_len
            && self.exact_matches.saturating_mul(5) >= self.aligned_pairs.saturating_mul(2)
    }
}

#[derive(Clone)]
pub(crate) struct AtomConstructProjection {
    pub(crate) atom_to_construct: Vec<Option<usize>>,
    pub(crate) construct_to_atom: Vec<Option<usize>>,
    pub(crate) is_identity: bool,
}

impl AtomConstructProjection {
    pub(crate) fn build(p3d_ctx: &PrecomputedCluster3d, construct_residues: &[Residue]) -> Self {
        let atoms_len = p3d_ctx.atoms0.len();
        let active_full = p3d_ctx.active_3d_residues();
        let active_seq = &active_full[..atoms_len.min(active_full.len())];
        let construct_len = construct_residues.len();
        if atoms_len == 0 || construct_len == 0 {
            return Self {
                atom_to_construct: vec![None; atoms_len],
                construct_to_atom: vec![None; construct_len],
                is_identity: false,
            };
        }
        if active_seq.len() == atoms_len
            && atoms_len < construct_len
            && let Some(sp) = p3d_ctx.resolved_3d.span
        {
            let s0 = sp.start().as_usize();
            let state0 = &p3d_ctx.resolved_3d.ensemble.state0;
            if state0.gap_runs.is_empty() {
                if s0 + atoms_len <= construct_len
                    && &construct_residues[s0..s0 + atoms_len] == active_seq
                {
                    return Self::from_offset(atoms_len, construct_len, 0, s0, atoms_len);
                }
            } else if let Some(gapped_proj) =
                Self::try_from_gapped_span(state0, active_seq, construct_residues, s0)
            {
                return gapped_proj;
            }
        }
        let proj = FrameProjection::<ModelAtom, Construct>::build(active_seq, construct_residues);
        let is_identity = atoms_len == active_seq.len()
            && atoms_len == construct_len
            && proj.is_exact_sequence_identity();
        let atom_to_construct = (0..atoms_len)
            .map(|a_idx| {
                ModelAtomIdx0::try_from_usize(a_idx)
                    .and_then(|a0| proj.project_0based(a0))
                    .map(ConstructPos0::as_usize)
            })
            .collect();
        let construct_to_atom = (0..construct_len)
            .map(|q_idx| {
                ConstructPos0::try_from_usize(q_idx)
                    .and_then(|q0| proj.project_back_0based(q0))
                    .map(ModelAtomIdx0::as_usize)
                    .filter(|&a| a < atoms_len)
            })
            .collect();
        Self {
            atom_to_construct,
            construct_to_atom,
            is_identity,
        }
    }

    fn from_offset(
        atoms_len: usize,
        construct_len: usize,
        atom_offset: usize,
        construct_offset: usize,
        span_len: usize,
    ) -> Self {
        let mut atom_to_construct = vec![None; atoms_len];
        let mut construct_to_atom = vec![None; construct_len];
        for k in 0..span_len {
            let a_idx = atom_offset + k;
            let q_idx = construct_offset + k;
            if a_idx < atoms_len && q_idx < construct_len {
                atom_to_construct[a_idx] = Some(q_idx);
                construct_to_atom[q_idx] = Some(a_idx);
            }
        }
        Self {
            atom_to_construct,
            construct_to_atom,
            is_identity: false,
        }
    }

    fn try_from_gapped_span(
        state0: &pvault_3d::nerf::AnchoredTorsionFrame,
        active_seq: &[Residue],
        construct_residues: &[Residue],
        s0: usize,
    ) -> Option<Self> {
        let atoms_len = active_seq.len();
        let construct_len = construct_residues.len();
        let poly_span = state0.polymer_span_len();
        if s0.checked_add(poly_span)? > construct_len {
            return None;
        }
        let mut atom_to_construct = vec![None; atoms_len];
        let mut construct_to_atom = vec![None; construct_len];
        for (a_idx, &res) in active_seq.iter().enumerate() {
            let q_idx = s0 + state0.polymer_offset_0based(a_idx);
            if construct_residues.get(q_idx).copied() != Some(res) {
                return None;
            }
            atom_to_construct[a_idx] = Some(q_idx);
            construct_to_atom[q_idx] = Some(a_idx);
        }
        Some(Self {
            atom_to_construct,
            construct_to_atom,
            is_identity: false,
        })
    }

    pub(crate) fn project_construct_mask_to_atoms(
        &self,
        construct_mask: &[bool],
        unmapped_default: bool,
    ) -> Vec<bool> {
        self.atom_to_construct
            .iter()
            .map(|&opt_q| {
                opt_q.map_or(unmapped_default, |q_idx| {
                    construct_mask.get(q_idx).copied().unwrap_or(false)
                })
            })
            .collect()
    }

    pub(crate) fn project_atom_mask_to_construct(
        &self,
        atom_mask: &[bool],
        construct_mask: &mut [bool],
    ) {
        for (a_idx, &flag) in atom_mask.iter().enumerate() {
            if flag
                && let Some(Some(q_idx)) = self.atom_to_construct.get(a_idx)
                && let Some(slot) = construct_mask.get_mut(*q_idx)
            {
                *slot = true;
            }
        }
    }

    /// Computes exact aligned 1D identity, raw construct coverage, and dimensionally homogeneous
    /// post-signal-peptide mature coverage (`[sp_cleavage_pos .. construct_residues.len())`) in a
    /// single pass (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-3D-DUAL-TRACK-DISORDER-2`).
    #[must_use]
    pub(crate) fn projected_identity_and_coverage(
        &self,
        active_3d_residues: &[Residue],
        construct_residues: &[Residue],
        sp_cleavage_pos: usize,
    ) -> ProjectedIdentityCoverage {
        let construct_len = construct_residues.len();
        if construct_len == 0 || active_3d_residues.is_empty() {
            return ProjectedIdentityCoverage::default();
        }
        let mut aligned_pairs = 0usize;
        let mut exact_matches = 0usize;
        let mut mature_aligned = 0usize;
        for (q_idx, &q_res) in construct_residues.iter().enumerate() {
            let Some(a_idx) = self.construct_to_atom.get(q_idx).copied().flatten() else {
                continue;
            };
            let Some(&a_res) = active_3d_residues.get(a_idx) else {
                continue;
            };
            aligned_pairs += 1;
            if q_idx >= sp_cleavage_pos {
                mature_aligned += 1;
            }
            if a_res == q_res {
                exact_matches += 1;
            }
        }
        let pct_id_1d = exact_matches
            .saturating_mul(100)
            .checked_div(aligned_pairs)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        let raw_cov_pct =
            u8::try_from(((aligned_pairs.saturating_mul(100)) / construct_len).min(100))
                .unwrap_or(100);
        let mature_len = construct_len.saturating_sub(sp_cleavage_pos);
        let mature_cov_pct = if sp_cleavage_pos > 0 && mature_len > 0 && raw_cov_pct >= 50 {
            u8::try_from(((mature_aligned.saturating_mul(100)) / mature_len).min(100))
                .unwrap_or(100)
        } else {
            0
        };
        ProjectedIdentityCoverage {
            pct_id_1d,
            raw_cov_pct,
            mature_cov_pct,
            aligned_pairs,
            exact_matches,
        }
    }

    /// Returns `true` iff this projection satisfies the dual 3D surface coverage floor
    /// (`INV-AUDIT-HEADER-3D-HOMOLOGY-1`, `INV-W1C-5`):
    /// - General / modeled templates: `>= 30` mapped residues AND `>= 50%` construct coverage.
    /// - Experimental PDB templates (`StructureSource::is_experimental()`): also admits short
    ///   chains with `>= 15` mapped residues, `>= 80%` projected 1D identity, AND `>= 90%` query
    ///   coverage using exact integer cross-multiplication.
    #[must_use]
    pub(crate) fn has_sufficient_surface_3d_coverage(
        &self,
        p3d_ctx: &PrecomputedCluster3d,
        construct_residues: &[Residue],
    ) -> bool {
        let construct_len = construct_residues.len();
        if construct_len == 0 {
            return false;
        }
        let cov = self.projected_identity_and_coverage(
            p3d_ctx.active_3d_residues(),
            construct_residues,
            0,
        );
        let mapped = cov.aligned_pairs;
        if mapped >= MIN_SURFACE_3D_MAPPED_RESIDUES && mapped.saturating_mul(2) >= construct_len {
            return true;
        }
        let is_experimental = p3d_ctx
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental);
        is_experimental
            && mapped >= MIN_EXPERIMENTAL_HIGH_ID_SURFACE_3D_MAPPED_RESIDUES
            && cov.exact_matches.saturating_mul(100)
                >= mapped.saturating_mul(MIN_EXPERIMENTAL_SHORT_SURFACE_3D_IDENTITY_PCT)
            && mapped.saturating_mul(100)
                >= construct_len.saturating_mul(MIN_EXPERIMENTAL_SHORT_SURFACE_3D_COVERAGE_PCT)
    }

    /// Rebases a cargo-frame [`AtomConstructProjection`] into a containing `eval_chain` frame of
    /// length `eval_len` at 0-based offset `cargo_offset_in_eval` in $O(L)$ with zero Gotoh
    /// re-alignment (`INV-W4C-CARGO-NORM-1`).
    #[must_use]
    pub(crate) fn rebase_into_eval_frame(
        &self,
        cargo_offset_in_eval: usize,
        eval_len: usize,
    ) -> Self {
        let atom_to_construct: Vec<Option<usize>> = self
            .atom_to_construct
            .iter()
            .map(|&opt_q| {
                opt_q
                    .and_then(|q| q.checked_add(cargo_offset_in_eval))
                    .filter(|&eq| eq < eval_len)
            })
            .collect();
        let mut construct_to_atom = vec![None; eval_len];
        for (q_idx, &opt_a) in self.construct_to_atom.iter().enumerate() {
            if let Some(eq) = q_idx.checked_add(cargo_offset_in_eval)
                && eq < eval_len
            {
                construct_to_atom[eq] = opt_a;
            }
        }
        Self {
            atom_to_construct,
            construct_to_atom,
            is_identity: false,
        }
    }

    /// Computes exact integer template coverage percentage (`0..=100`) of `construct_len`
    /// construct residues aligned onto modeled 3D template atoms (`None` when `construct_len == 0`).
    #[must_use]
    pub(crate) fn template_coverage_pct(&self, construct_len: usize) -> Option<u8> {
        if construct_len == 0 {
            return None;
        }
        if self.is_identity {
            return Some(100);
        }
        let mapped = self
            .construct_to_atom
            .iter()
            .take(construct_len)
            .filter(|opt| opt.is_some())
            .count();
        let pct = mapped
            .saturating_mul(100)
            .checked_div(construct_len)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        Some(pct)
    }

    pub(crate) fn project_surface_summary(
        &self,
        s: pvault_3d::SpatialConservationSummaryDto<pvault_core::types::ModelAtom>,
        construct_residues: &[Residue],
    ) -> ChainSurfaceAuditDto {
        let template_coverage_pct = self.template_coverage_pct(construct_residues.len());
        if self.is_identity {
            let s_construct = s.filter_map_positions(|a_pos1| {
                pvault_core::types::ConstructPos1::new(a_pos1.get())
            });
            let (metal_coordinated_residues, metal_coordinated_cysteines_count) =
                normalize_projected_metal_residues(
                    s_construct.metal_coordinated_residues,
                    construct_residues,
                );
            let ss_total = s_construct
                .disulfide_pairs_total_count
                .max(u16::try_from(s_construct.disulfide_pairs.len()).unwrap_or(u16::MAX));
            let cys_total = s_construct
                .exposed_free_cysteines_total_count
                .max(u16::try_from(s_construct.exposed_free_cysteines.len()).unwrap_or(u16::MAX));
            return ChainSurfaceAuditDto {
                max_sap_8a: s_construct.max_sap_8a,
                folded_surface_residues_count: s_construct.folded_surface_residues_count,
                disulfide_pairs: s_construct.disulfide_pairs,
                disulfide_pairs_total_count: ss_total,
                interchain_disulfide_cysteines_count: s_construct
                    .interchain_disulfide_cysteines_count,
                exposed_free_cysteines: s_construct.exposed_free_cysteines,
                exposed_free_cysteines_total_count: cys_total,
                buried_free_cysteines_count: s_construct.buried_free_cysteines_count,
                metal_coordinated_cysteines_count,
                metal_coordinated_residues,
                protected_interface_residues_count: s_construct.protected_interface_residues_count,
                template_accession: None,
                template_source: None,
                template_coverage_pct,
                projected_domains: Vec::new(),
            };
        }
        self.project_non_identity_surface_summary(s, construct_residues, template_coverage_pct)
    }

    fn map_atom_pos_to_construct(
        &self,
        pos_1based: pvault_core::types::ModelAtomPos1,
        construct_len: usize,
    ) -> Option<(usize, pvault_core::types::ConstructPos1)> {
        let a_idx = pos_1based.to_0based().as_usize();
        let q_idx = (*self.atom_to_construct.get(a_idx)?)?;
        if q_idx >= construct_len || q_idx >= usize::from(u16::MAX) {
            return None;
        }
        Some((
            q_idx,
            pvault_core::types::ConstructPos1::try_from_usize(q_idx + 1)?,
        ))
    }

    fn project_disulfide_pairs(
        &self,
        pairs: Vec<pvault_3d::DisulfideCysPairDto<pvault_core::types::ModelAtom>>,
        construct_residues: &[Residue],
    ) -> Vec<pvault_3d::DisulfideCysPairDto> {
        let c_len = construct_residues.len();
        pairs
            .into_iter()
            .filter_map(|d| {
                let (qi, pi) = self.map_atom_pos_to_construct(d.res_i_1based, c_len)?;
                let (qj, pj) = self.map_atom_pos_to_construct(d.res_j_1based, c_len)?;
                (construct_residues[qi] == Residue::C && construct_residues[qj] == Residue::C)
                    .then_some(pvault_3d::DisulfideCysPairDto {
                        res_i_1based: pi.min(pj),
                        res_j_1based: pi.max(pj),
                        cb_distance_a: d.cb_distance_a,
                        ca_distance_a: d.ca_distance_a,
                    })
            })
            .collect()
    }

    fn project_exposed_free_cysteines(
        &self,
        cysteines: Vec<pvault_3d::ExposedFreeCysDto<pvault_core::types::ModelAtom>>,
        construct_residues: &[Residue],
    ) -> Vec<pvault_3d::ExposedFreeCysDto> {
        let c_len = construct_residues.len();
        cysteines
            .into_iter()
            .filter_map(|c| {
                let (q_idx, residue_1based) =
                    self.map_atom_pos_to_construct(c.residue_1based, c_len)?;
                (construct_residues[q_idx] == Residue::C).then_some(pvault_3d::ExposedFreeCysDto {
                    residue_1based,
                    hse_up: c.hse_up,
                    coord_8a: c.coord_8a,
                })
            })
            .collect()
    }

    fn project_non_identity_surface_summary(
        &self,
        s: pvault_3d::SpatialConservationSummaryDto<pvault_core::types::ModelAtom>,
        construct_residues: &[Residue],
        template_coverage_pct: Option<u8>,
    ) -> ChainSurfaceAuditDto {
        let c_len = construct_residues.len();
        let raw_ss_len = s.disulfide_pairs.len();
        let raw_cys_len = s.exposed_free_cysteines.len();
        let disulfide_pairs = self.project_disulfide_pairs(s.disulfide_pairs, construct_residues);
        let exposed_free_cysteines =
            self.project_exposed_free_cysteines(s.exposed_free_cysteines, construct_residues);
        let mapped_metal = s
            .metal_coordinated_residues
            .into_iter()
            .filter_map(|p| self.map_atom_pos_to_construct(p, c_len).map(|(_, cp)| cp))
            .collect();
        let (metal_coordinated_residues, metal_coordinated_cysteines_count) =
            normalize_projected_metal_residues(mapped_metal, construct_residues);
        let ss_total = reconcile_projected_total_count(
            raw_ss_len,
            pvault_3d::MAX_REPORTED_CYS_AUDIT_ENTRIES,
            disulfide_pairs.len(),
            s.disulfide_pairs_total_count,
        );
        let cys_total = reconcile_projected_total_count(
            raw_cys_len,
            16,
            exposed_free_cysteines.len(),
            s.exposed_free_cysteines_total_count,
        );
        ChainSurfaceAuditDto {
            max_sap_8a: s.max_sap_8a,
            folded_surface_residues_count: s.folded_surface_residues_count,
            disulfide_pairs,
            disulfide_pairs_total_count: ss_total,
            interchain_disulfide_cysteines_count: s.interchain_disulfide_cysteines_count,
            exposed_free_cysteines,
            exposed_free_cysteines_total_count: cys_total,
            buried_free_cysteines_count: s.buried_free_cysteines_count,
            metal_coordinated_cysteines_count,
            metal_coordinated_residues,
            protected_interface_residues_count: s.protected_interface_residues_count,
            template_accession: None,
            template_source: None,
            template_coverage_pct,
            projected_domains: Vec::new(),
        }
    }
}

fn reconcile_projected_total_count(
    raw_len: usize,
    cap: usize,
    projected_len: usize,
    orig_total: u16,
) -> u16 {
    let proj_u16 = u16::try_from(projected_len).unwrap_or(u16::MAX);
    if raw_len < cap {
        proj_u16
    } else {
        orig_total.max(proj_u16)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "1-based construct coordinates are bounded to <= u16::MAX"
)]
fn normalize_projected_metal_residues(
    raw_positions: Vec<pvault_core::types::ConstructPos1>,
    construct_residues: &[Residue],
) -> (Vec<pvault_core::types::ConstructPos1>, u16) {
    let mut metal_coordinated_residues: Vec<pvault_core::types::ConstructPos1> = raw_positions
        .into_iter()
        .filter(|&pos_1based| {
            construct_residues
                .get(pos_1based.to_0based().as_usize())
                .is_some_and(|&r| matches!(r, Residue::C | Residue::H))
        })
        .collect();
    metal_coordinated_residues.sort_unstable();
    metal_coordinated_residues.dedup();
    let metal_coordinated_cysteines_count = metal_coordinated_residues
        .iter()
        .filter(|&&pos_1based| {
            construct_residues.get(pos_1based.to_0based().as_usize()) == Some(&Residue::C)
        })
        .count() as u16;
    (
        metal_coordinated_residues,
        metal_coordinated_cysteines_count,
    )
}

pub(crate) struct AtomEvolutionaryPriorInput<'a> {
    pub(crate) active_3d_residues: &'a [Residue],
    pub(crate) construct_residues: &'a [Residue],
    /// `0`-based offset of `construct_residues` inside the full construct (`0` on single-template
    /// chains; `win_s0` on composite multi-domain windows, `INV-D3-MULTIDOMAIN-3D-PROJECTION-4`).
    /// All construct boolean protection masks (`quaternary_interface_mask`, `cofactor_pocket_mask`,
    /// `construct_topology_exclude_mask`) and `metal_coordinated_construct_positions` are indexed
    /// uniformly in full-construct coordinates (`full_q = construct_offset0 + q_idx`).
    pub(crate) construct_offset0: usize,
    pub(crate) clade_profile: &'a CladeConservationProfile,
    pub(crate) hoisted: &'a HoistedClusterEpistasisTable,
    pub(crate) resolved_3d: &'a pvault_storage::p3d::ResolvedSequenceEnsemble3D,
    pub(crate) projection: Option<&'a AtomConstructProjection>,
    pub(crate) quaternary_interface_mask: Option<&'a [bool]>,
    pub(crate) cofactor_pocket_mask: Option<&'a [bool]>,
    pub(crate) construct_topology_exclude_mask: Option<&'a [bool]>,
    pub(crate) atom_topology_exclude_mask: Option<&'a [bool]>,
    pub(crate) metal_coordinated_construct_positions:
        Option<&'a [pvault_core::types::ConstructPos1]>,
    pub(crate) intent: pvault_core::biophysics::ConstructCompartmentIntent,
}

/// Empirical `State3Di-v2` 20-state surface amino-acid preference distribution (`[state_3di][aa_idx]`,
/// percentages summing to 100%, `400 B` in `.rodata`) used as a Dirichlet prior ($\alpha = 10 / (\text{Neff} + 10)$)
/// when MSA depth is shallow ($\text{Neff} < 20$) or for *de novo* (`Neff = 1`) proteins (`RM-116`).
pub(super) const STATE3DI_SURFACE_AA_PRIOR_PCT: [[u8; 20]; 20] = [
    // A,  C,  D,  E,  F,  G,  H,  I,  K,  L,  M,  N,  P,  Q,  R,  S,  T,  V,  W,  Y
    [
        11, 1, 8, 12, 2, 4, 2, 3, 11, 6, 2, 5, 2, 7, 8, 6, 5, 3, 1, 1,
    ], // 0: alpha-helix exposed
    [
        10, 1, 7, 11, 2, 5, 2, 4, 10, 7, 2, 5, 3, 6, 8, 6, 5, 4, 1, 1,
    ], // 1: alpha-helix amphipathic
    [9, 1, 9, 10, 2, 7, 3, 3, 9, 5, 1, 7, 5, 6, 7, 8, 5, 2, 0, 1], // 2: helix N-cap
    [8, 1, 8, 9, 2, 11, 3, 3, 9, 5, 1, 7, 4, 6, 7, 8, 5, 2, 0, 1], // 3: helix C-cap
    [6, 1, 7, 8, 3, 6, 2, 5, 8, 6, 1, 6, 4, 5, 7, 8, 9, 5, 1, 2],  // 4: beta-strand edge
    [7, 1, 6, 8, 3, 5, 2, 6, 8, 7, 1, 5, 3, 5, 7, 8, 9, 6, 1, 2],  // 5: beta-sheet surface
    [6, 1, 10, 9, 2, 12, 3, 2, 9, 4, 1, 8, 7, 5, 6, 8, 5, 1, 0, 1], // 6: beta-hairpin turn
    [7, 1, 9, 9, 2, 10, 3, 2, 8, 4, 1, 7, 8, 5, 6, 9, 6, 2, 0, 1], // 7: tight loop / coil
    [8, 1, 8, 10, 2, 8, 2, 3, 9, 5, 1, 6, 6, 6, 7, 8, 6, 3, 0, 1], // 8: polar loop
    [9, 1, 7, 11, 2, 5, 2, 4, 10, 6, 2, 5, 3, 6, 8, 7, 5, 5, 1, 1], // 9: bent helix
    [8, 1, 8, 9, 2, 7, 3, 4, 9, 5, 1, 6, 5, 6, 7, 8, 6, 3, 1, 1],  // 10: 3_10 helix
    [7, 1, 8, 8, 3, 6, 2, 5, 8, 6, 1, 6, 4, 5, 7, 8, 8, 5, 1, 1],  // 11: extended bridge
    [8, 1, 9, 10, 2, 9, 2, 3, 9, 4, 1, 7, 6, 6, 7, 8, 5, 2, 0, 1], // 12: solvent turn
    [9, 1, 8, 11, 2, 6, 2, 3, 10, 5, 2, 6, 4, 6, 8, 7, 5, 3, 1, 1], // 13: exposed kink
    [7, 1, 7, 9, 3, 6, 2, 5, 8, 6, 1, 5, 4, 5, 7, 8, 8, 5, 1, 2],  // 14: beta-bulge
    [8, 1, 8, 9, 2, 8, 3, 3, 9, 5, 1, 6, 5, 6, 7, 8, 6, 3, 1, 1],  // 15: coil-to-strand
    [8, 1, 8, 10, 2, 7, 2, 3, 9, 5, 1, 6, 5, 6, 7, 8, 6, 4, 1, 1], // 16: strand-to-helix
    [9, 1, 8, 10, 2, 6, 2, 4, 9, 6, 1, 6, 4, 6, 8, 7, 5, 4, 1, 1], // 17: surface arch
    [7, 1, 9, 9, 2, 9, 3, 3, 9, 4, 1, 7, 6, 6, 7, 8, 6, 2, 0, 1],  // 18: exposed loop
    [8, 1, 8, 10, 2, 7, 2, 3, 9, 5, 1, 6, 5, 6, 7, 8, 6, 4, 1, 1], // 19: generic surface
];

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Frequencies are clamped to [0.0, 100.0] before rounding to u8"
)]
fn blend_column_aa_priors(
    col_stat: &pvault_query::reader::ColumnConservationStats,
    wt_residue: Residue,
    s3di_idx: Option<usize>,
    use_3di_blend: bool,
    alpha: f32,
    epistasis_row: &[f32; 20],
) -> ([f32; 20], [u8; 20]) {
    let mut aa_log2_odds = col_stat.dms_delta_e;
    let mut aa_freq_pct = [0u8; 20];
    let wt_idx = wt_residue.as_usize().min(19);
    let wt_prob_blended = if let Some(s_idx) = s3di_idx
        && use_3di_blend
    {
        let prior_wt = f32::from(STATE3DI_SURFACE_AA_PRIOR_PCT[s_idx][wt_idx]) * 0.01;
        ((1.0 - alpha) * col_stat.aa_frequencies[wt_idx] + alpha * prior_wt).max(0.01)
    } else {
        col_stat.aa_frequencies[wt_idx].max(0.01)
    };

    for (aa_idx, (&prob, pct_slot)) in col_stat
        .aa_frequencies
        .iter()
        .zip(aa_freq_pct.iter_mut())
        .enumerate()
    {
        let blended_prob = if let Some(s_idx) = s3di_idx
            && use_3di_blend
        {
            let prior_p = f32::from(STATE3DI_SURFACE_AA_PRIOR_PCT[s_idx][aa_idx]) * 0.01;
            (1.0 - alpha) * prob + alpha * prior_p
        } else {
            prob
        };
        *pct_slot = (blended_prob * 100.0).round().clamp(0.0, 100.0) as u8;
        if use_3di_blend {
            aa_log2_odds[aa_idx] = (blended_prob.max(0.005) / wt_prob_blended).log2();
        }
        if aa_log2_odds[aa_idx] >= 0.0 && *pct_slot >= 5 && epistasis_row[aa_idx] < -0.25 {
            aa_log2_odds[aa_idx] = -1.0;
        }
    }
    (aa_log2_odds, aa_freq_pct)
}

struct AtomPriorColLookup<'a> {
    c_len: usize,
    span_start_0based: usize,
    col_map: &'a [Option<usize>],
    q_to_clean_c_col: &'a [Option<usize>],
    projection: Option<&'a AtomConstructProjection>,
}

impl AtomPriorColLookup<'_> {
    fn resolve(&self, atom_idx: usize) -> Option<(usize, usize)> {
        if let Some(proj) = self.projection {
            let q_idx = (*proj.atom_to_construct.get(atom_idx)?)?;
            let c_col = (*self.q_to_clean_c_col.get(q_idx)?)?;
            return Some((c_col, q_idx));
        }
        let c_col = self.span_start_0based.saturating_add(atom_idx);
        if c_col < self.c_len
            && let Some(q_idx) = has_clean_5col_window(self.col_map, c_col)
        {
            return Some((c_col, q_idx));
        }
        None
    }
}

fn build_q_to_clean_c_col(
    c_len: usize,
    construct_len: usize,
    col_map: &[Option<usize>],
    has_projection: bool,
) -> Vec<Option<usize>> {
    if !has_projection {
        return Vec::new();
    }
    let mut out = vec![None; construct_len];
    for c_col in 0..c_len {
        if let Some(q_idx) = has_clean_5col_window(col_map, c_col)
            && let Some(slot) = out.get_mut(q_idx)
        {
            *slot = Some(c_col);
        }
    }
    out
}

fn is_atom_topology_excluded(
    input: &AtomEvolutionaryPriorInput<'_>,
    atom_idx: usize,
    full_q_idx: usize,
) -> bool {
    input
        .construct_topology_exclude_mask
        .and_then(|m| m.get(full_q_idx).copied())
        .unwrap_or(false)
        || input
            .atom_topology_exclude_mask
            .and_then(|m| m.get(atom_idx).copied())
            .unwrap_or(false)
}

fn is_atom_site_protected(
    input: &AtomEvolutionaryPriorInput<'_>,
    col_stat: &pvault_query::reader::ColumnConservationStats,
    atom_idx: usize,
    full_q_idx: usize,
    construct_pos: pvault_core::types::ConstructPos1,
) -> bool {
    let in_cofactor = input
        .resolved_3d
        .cofactor_contact_positions
        .binary_search(&u16::try_from(atom_idx).unwrap_or(u16::MAX))
        .is_ok()
        || input
            .cofactor_pocket_mask
            .and_then(|m| m.get(full_q_idx).copied())
            .unwrap_or(false);
    let in_interface = input
        .quaternary_interface_mask
        .and_then(|m| m.get(full_q_idx).copied())
        .unwrap_or(false);
    let in_topo_excluded = is_atom_topology_excluded(input, atom_idx, full_q_idx);
    let in_metal = input
        .metal_coordinated_construct_positions
        .is_some_and(|positions| positions.binary_search(&construct_pos).is_ok());
    col_stat.is_ultraconserved() || in_cofactor || in_interface || in_topo_excluded || in_metal
}

pub(crate) fn build_atom_evolutionary_priors_with_input(
    input: &AtomEvolutionaryPriorInput<'_>,
) -> Vec<ResidueEvolutionaryPrior> {
    let active_3d_residues = input.active_3d_residues;
    let construct_residues = input.construct_residues;
    let clade_profile = input.clade_profile;
    let resolved_3d = input.resolved_3d;
    let num_atoms = active_3d_residues.len();
    let has_explicit_chain_seq = resolved_3d.chain_residues.len() >= num_atoms && num_atoms > 0;
    let col_map =
        map_construct_to_centroid_columns(construct_residues, &input.hoisted.centroid_residues);
    let col_epistasis = input
        .hoisted
        .evaluate_all_column_epistasis_for_construct(construct_residues);
    let c_len = clade_profile.columns.len();
    let span_start_0based = if num_atoms < c_len {
        resolved_3d.span.map_or(0, |s| s.start().as_usize())
    } else {
        0
    };
    let q_to_clean_c_col = build_q_to_clean_c_col(
        c_len,
        construct_residues.len(),
        &col_map,
        input.projection.is_some(),
    );
    let col_lookup = AtomPriorColLookup {
        c_len,
        span_start_0based,
        col_map: &col_map,
        q_to_clean_c_col: &q_to_clean_c_col,
        projection: input.projection,
    };
    let states_3di_slice = resolved_3d.states_3di.as_deref();

    let mut priors: Vec<ResidueEvolutionaryPrior> = Vec::with_capacity(num_atoms);
    for (atom_idx, &wt_3d_res) in active_3d_residues.iter().enumerate() {
        let prior = if let Some((c_col, q_idx)) = col_lookup.resolve(atom_idx)
            && let Some(&wt_residue) = construct_residues.get(q_idx)
            && (!has_explicit_chain_seq || wt_residue == wt_3d_res)
            && let Some(full_q_idx) = input.construct_offset0.checked_add(q_idx)
            && let Some(construct_pos) =
                pvault_core::types::ConstructPos1::try_from_usize(full_q_idx + 1)
        {
            let col_stat = &clade_profile.columns[c_col];
            let is_protected_site =
                is_atom_site_protected(input, col_stat, atom_idx, full_q_idx, construct_pos);
            let s3di_idx = states_3di_slice
                .and_then(|s| s.get(atom_idx))
                .map(|st| usize::from(st.as_u8()).min(19));
            let eff_depth = if col_stat.non_gap_count == 0 {
                0.0
            } else {
                (clade_profile.neff * col_stat.occupancy).max(1.0)
            };
            let in_topo_excluded = is_atom_topology_excluded(input, atom_idx, full_q_idx);
            let use_3di_blend = input.intent
                != pvault_core::biophysics::ConstructCompartmentIntent::Membrane
                && !in_topo_excluded
                && eff_depth < 20.0
                && s3di_idx.is_some();
            let alpha = 10.0 / (eff_depth + 10.0);
            let epistasis_row = col_epistasis.get(c_col).copied().unwrap_or([0.0; 20]);
            let (aa_log2_odds, aa_freq_pct) = blend_column_aa_priors(
                col_stat,
                wt_residue,
                s3di_idx,
                use_3di_blend,
                alpha,
                &epistasis_row,
            );

            ResidueEvolutionaryPrior {
                construct_pos: Some(construct_pos),
                wt_residue,
                aa_log2_odds,
                aa_freq_pct,
                shannon_entropy_bits: if col_stat.non_gap_count <= 1 && use_3di_blend {
                    2.10
                } else {
                    col_stat.shannon_entropy_bits
                },
                occupancy: if col_stat.non_gap_count == 0 && use_3di_blend {
                    1.0
                } else {
                    col_stat.occupancy
                },
                is_protected_site,
                has_msa_coverage: col_stat.non_gap_count > 1 || use_3di_blend,
            }
        } else {
            ResidueEvolutionaryPrior::default()
        };
        priors.push(prior);
    }
    priors
}

pub(crate) fn map_construct_to_centroid_columns(
    construct_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Vec<Option<usize>> {
    let c_len = centroid_residues.len();
    if c_len == 0 || construct_residues.is_empty() {
        return vec![None; c_len];
    }
    let proj =
        FrameProjection::<Construct, CentroidCol>::build(construct_residues, centroid_residues);
    (0..c_len)
        .map(|c_idx| {
            CentroidCol0::try_from_usize(c_idx)
                .and_then(|c0| proj.project_back_0based(c0))
                .map(ConstructPos0::as_usize)
        })
        .collect()
}

pub(crate) fn has_clean_5col_window(col_map: &[Option<usize>], c_col: usize) -> Option<usize> {
    let c_len = col_map.len();
    if c_col >= c_len {
        return None;
    }
    let q_center = col_map[c_col]?;
    let lo = c_col.saturating_sub(2);
    let hi = (c_col + 2).min(c_len - 1);
    for slot in &col_map[lo..=hi] {
        if slot.is_none() {
            return None;
        }
    }
    let q_lo = col_map[lo]?;
    let q_hi = col_map[hi]?;
    if q_hi.checked_sub(q_lo) == Some(hi - lo) {
        Some(q_center)
    } else {
        None
    }
}
