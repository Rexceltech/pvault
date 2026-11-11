//! Construct-to-3D Atom Projection & Evolutionary / `State3Di-v2` Prior Blending
//! (`pvault_query::service::audit::projection`).

use super::super::ResidueEvolutionaryPrior;
use super::super::discovery::PrecomputedCluster3d;
use super::dto::ChainSurfaceAuditDto;
use crate::reader::{CladeConservationProfile, HoistedClusterEpistasisTable};
use pvault_core::types::Residue;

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
        if atoms_len == construct_len
            && (active_seq == construct_residues
                || p3d_ctx.rep_residues.len() == atoms_len
                || ungapped_identity_at_least_half(active_seq, construct_residues))
        {
            return Self {
                atom_to_construct: (0..atoms_len).map(Some).collect(),
                construct_to_atom: (0..construct_len).map(Some).collect(),
                is_identity: true,
            };
        }
        if construct_len <= active_seq.len()
            && let Some(a_off) = active_seq
                .windows(construct_len)
                .position(|w| w == construct_residues)
        {
            return Self::from_offset(atoms_len, construct_len, a_off, 0, construct_len);
        }
        if active_seq.len() == atoms_len && atoms_len <= construct_len {
            let has_explicit_chain_seq = p3d_ctx.resolved_3d.chain_residues.len() == atoms_len;
            if has_explicit_chain_seq
                && let Some(q_off) = construct_residues
                    .windows(atoms_len)
                    .position(|w| w == active_seq)
            {
                return Self::from_offset(atoms_len, construct_len, 0, q_off, atoms_len);
            }
            if let Some(sp) = p3d_ctx.resolved_3d.span {
                let s0 = usize::from(sp.start.0);
                if s0 + atoms_len <= construct_len
                    && ((!has_explicit_chain_seq && construct_residues == p3d_ctx.rep_residues)
                        || ungapped_identity_at_least_half(
                            active_seq,
                            &construct_residues[s0..s0 + atoms_len],
                        ))
                {
                    return Self::from_offset(atoms_len, construct_len, 0, s0, atoms_len);
                }
            }
            if !has_explicit_chain_seq
                && let Some(q_off) = construct_residues
                    .windows(atoms_len)
                    .position(|w| w == active_seq)
            {
                return Self::from_offset(atoms_len, construct_len, 0, q_off, atoms_len);
            }
        }
        let col_map = map_construct_to_centroid_columns(construct_residues, active_seq);
        let mut atom_to_construct = vec![None; atoms_len];
        let mut construct_to_atom = vec![None; construct_len];
        for (a_idx, &opt_q) in col_map.iter().enumerate().take(atoms_len) {
            if let Some(q_idx) = opt_q
                && q_idx < construct_len
            {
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

    pub(crate) fn project_surface_summary(
        &self,
        s: pvault_3d::SpatialConservationSummaryDto,
        construct_residues: &[Residue],
    ) -> ChainSurfaceAuditDto {
        if self.is_identity {
            let (metal_coordinated_residues, metal_coordinated_cysteines_count) =
                normalize_projected_metal_residues(
                    s.metal_coordinated_residues,
                    construct_residues,
                );
            let sap_total = s
                .surface_aggregation_patch_total_count
                .max(u16::try_from(s.surface_aggregation_patches.len()).unwrap_or(u16::MAX));
            let cys_total = s
                .exposed_free_cysteines_total_count
                .max(u16::try_from(s.exposed_free_cysteines.len()).unwrap_or(u16::MAX));
            let ep_total = s
                .electrostatic_patch_total_count
                .max(u16::try_from(s.electrostatic_patches.len()).unwrap_or(u16::MAX));
            return ChainSurfaceAuditDto {
                max_sap_8a: s.max_sap_8a,
                surface_aggregation_patches: s.surface_aggregation_patches,
                surface_aggregation_patch_total_count: sap_total,
                folded_surface_residues_count: s.folded_surface_residues_count,
                disulfide_pairs: s.disulfide_pairs,
                exposed_free_cysteines: s.exposed_free_cysteines,
                exposed_free_cysteines_total_count: cys_total,
                buried_free_cysteines_count: s.buried_free_cysteines_count,
                metal_coordinated_cysteines_count,
                metal_coordinated_residues,
                electrostatic_patches: s.electrostatic_patches,
                electrostatic_patch_total_count: ep_total,
                dipole_moment_debye: s.dipole_moment_debye,
                dipole_per_100aa: s.dipole_per_100aa,
                high_viscosity_dipole_risk: s.high_viscosity_dipole_risk,
                isoelectric_point_3d: s.isoelectric_point_3d,
                protected_interface_residues_count: s.protected_interface_residues_count,
            };
        }
        self.project_non_identity_surface_summary(s, construct_residues)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "1-based construct coordinates are bounded to <= u16::MAX"
    )]
    fn project_non_identity_surface_summary(
        &self,
        s: pvault_3d::SpatialConservationSummaryDto,
        construct_residues: &[Residue],
    ) -> ChainSurfaceAuditDto {
        let map_pos = |pos_1based: u16| -> Option<usize> {
            let a_idx = usize::from(pos_1based.checked_sub(1)?);
            let q_idx = (*self.atom_to_construct.get(a_idx)?)?;
            (q_idx < construct_residues.len() && q_idx < usize::from(u16::MAX)).then_some(q_idx)
        };
        let raw_sap_len = s.surface_aggregation_patches.len();
        let raw_cys_len = s.exposed_free_cysteines.len();
        let raw_ep_len = s.electrostatic_patches.len();
        let surface_aggregation_patches: Vec<_> = s
            .surface_aggregation_patches
            .into_iter()
            .filter_map(|mut p| {
                let q_idx = map_pos(p.residue_1based)?;
                p.residue_1based = (q_idx + 1) as u16;
                p.residue = construct_residues[q_idx].to_char();
                Some(p)
            })
            .collect();
        let disulfide_pairs = s
            .disulfide_pairs
            .into_iter()
            .filter_map(|mut d| {
                let qi = map_pos(d.res_i_1based)?;
                let qj = map_pos(d.res_j_1based)?;
                if construct_residues[qi] != Residue::C || construct_residues[qj] != Residue::C {
                    return None;
                }
                let lo = qi.min(qj);
                let hi = qi.max(qj);
                d.res_i_1based = (lo + 1) as u16;
                d.res_j_1based = (hi + 1) as u16;
                Some(d)
            })
            .collect();
        let exposed_free_cysteines: Vec<_> = s
            .exposed_free_cysteines
            .into_iter()
            .filter_map(|mut c| {
                let q_idx = map_pos(c.residue_1based)?;
                (construct_residues[q_idx] == Residue::C).then(|| {
                    c.residue_1based = (q_idx + 1) as u16;
                    c
                })
            })
            .collect();
        let electrostatic_patches: Vec<_> = s
            .electrostatic_patches
            .into_iter()
            .filter_map(|mut e| {
                let q_idx = map_pos(e.residue_1based)?;
                e.residue_1based = (q_idx + 1) as u16;
                e.residue = construct_residues[q_idx].to_char();
                Some(e)
            })
            .collect();
        let mapped_metal: Vec<u16> = s
            .metal_coordinated_residues
            .into_iter()
            .filter_map(|pos_1based| map_pos(pos_1based).map(|q_idx| (q_idx + 1) as u16))
            .collect();
        let (metal_coordinated_residues, metal_coordinated_cysteines_count) =
            normalize_projected_metal_residues(mapped_metal, construct_residues);
        let sap_total = if raw_sap_len < 8 {
            surface_aggregation_patches.len() as u16
        } else {
            s.surface_aggregation_patch_total_count
                .max(surface_aggregation_patches.len() as u16)
        };
        let cys_total = if raw_cys_len < 16 {
            exposed_free_cysteines.len() as u16
        } else {
            s.exposed_free_cysteines_total_count
                .max(exposed_free_cysteines.len() as u16)
        };
        let ep_total = if raw_ep_len < 8 {
            electrostatic_patches.len() as u16
        } else {
            s.electrostatic_patch_total_count
                .max(electrostatic_patches.len() as u16)
        };
        ChainSurfaceAuditDto {
            max_sap_8a: s.max_sap_8a,
            surface_aggregation_patches,
            surface_aggregation_patch_total_count: sap_total,
            folded_surface_residues_count: s.folded_surface_residues_count,
            disulfide_pairs,
            exposed_free_cysteines,
            exposed_free_cysteines_total_count: cys_total,
            buried_free_cysteines_count: s.buried_free_cysteines_count,
            metal_coordinated_cysteines_count,
            metal_coordinated_residues,
            electrostatic_patches,
            electrostatic_patch_total_count: ep_total,
            dipole_moment_debye: s.dipole_moment_debye,
            dipole_per_100aa: s.dipole_per_100aa,
            high_viscosity_dipole_risk: s.high_viscosity_dipole_risk,
            isoelectric_point_3d: s.isoelectric_point_3d,
            protected_interface_residues_count: s.protected_interface_residues_count,
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "1-based construct coordinates are bounded to <= u16::MAX"
)]
fn normalize_projected_metal_residues(
    raw_positions: Vec<u16>,
    construct_residues: &[Residue],
) -> (Vec<u16>, u16) {
    let mut metal_coordinated_residues: Vec<u16> = raw_positions
        .into_iter()
        .filter(|&pos_1based| {
            pos_1based
                .checked_sub(1)
                .and_then(|idx| construct_residues.get(usize::from(idx)))
                .is_some_and(|&r| matches!(r, Residue::C | Residue::H))
        })
        .collect();
    metal_coordinated_residues.sort_unstable();
    metal_coordinated_residues.dedup();
    let metal_coordinated_cysteines_count = metal_coordinated_residues
        .iter()
        .filter(|&&pos_1based| {
            pos_1based
                .checked_sub(1)
                .and_then(|idx| construct_residues.get(usize::from(idx)))
                == Some(&Residue::C)
        })
        .count() as u16;
    (
        metal_coordinated_residues,
        metal_coordinated_cysteines_count,
    )
}

#[inline]
fn ungapped_identity_at_least_half(a: &[Residue], b: &[Residue]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    matches * 2 >= a.len()
}

pub(crate) struct AtomEvolutionaryPriorInput<'a> {
    pub(crate) active_3d_residues: &'a [Residue],
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) clade_profile: &'a CladeConservationProfile,
    pub(crate) hoisted: &'a HoistedClusterEpistasisTable,
    pub(crate) resolved_3d: &'a pvault_storage::p3d::ResolvedSequenceEnsemble3D,
    pub(crate) projection: Option<&'a AtomConstructProjection>,
    pub(crate) quaternary_interface_mask: Option<&'a [bool]>,
    pub(crate) construct_topology_exclude_mask: Option<&'a [bool]>,
    pub(crate) atom_topology_exclude_mask: Option<&'a [bool]>,
    pub(crate) metal_coordinated_construct_positions: Option<&'a [u16]>,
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
    col_stat: &crate::reader::ColumnConservationStats,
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

fn is_atom_site_protected(
    input: &AtomEvolutionaryPriorInput<'_>,
    col_stat: &crate::reader::ColumnConservationStats,
    atom_idx: usize,
    q_idx: usize,
    construct_pos_1based: u16,
) -> bool {
    let in_cofactor = input
        .resolved_3d
        .cofactor_contact_positions
        .binary_search(&u16::try_from(atom_idx).unwrap_or(u16::MAX))
        .is_ok();
    let in_interface = input
        .quaternary_interface_mask
        .and_then(|m| m.get(q_idx).copied())
        .unwrap_or(false);
    let in_topo_excluded = input
        .construct_topology_exclude_mask
        .and_then(|m| m.get(q_idx).copied())
        .unwrap_or(false)
        || input
            .atom_topology_exclude_mask
            .and_then(|m| m.get(atom_idx).copied())
            .unwrap_or(false);
    let in_metal = input
        .metal_coordinated_construct_positions
        .is_some_and(|positions| positions.binary_search(&construct_pos_1based).is_ok());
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
        resolved_3d.span.map_or(0, |s| usize::from(s.start.0))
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
            && let Ok(construct_pos_1based) = u16::try_from(q_idx + 1)
        {
            let col_stat = &clade_profile.columns[c_col];
            let is_protected_site =
                is_atom_site_protected(input, col_stat, atom_idx, q_idx, construct_pos_1based);
            let s3di_idx = states_3di_slice
                .and_then(|s| s.get(atom_idx))
                .map(|st| usize::from(st.as_u8()).min(19));
            let eff_depth = if col_stat.non_gap_count == 0 {
                0.0
            } else {
                (clade_profile.neff * col_stat.occupancy).max(1.0)
            };
            let use_3di_blend = eff_depth < 20.0 && s3di_idx.is_some();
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
                construct_pos_1based,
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
    if construct_residues == centroid_residues {
        return (0..c_len).map(Some).collect();
    }
    let aln = pvault_core::search::align_query_to_centroid(construct_residues, centroid_residues);
    let mut col_map = vec![None; c_len];
    let mut q_pos = usize::from(aln.query_to_centroid.start_pos.0).min(construct_residues.len());
    let mut c_pos = 0usize;
    for op in &aln.query_to_centroid.ops {
        match op {
            pvault_core::types::DeltaOp::Match { len } => {
                for _ in 0..usize::from(len.get()) {
                    if c_pos < c_len && q_pos < construct_residues.len() {
                        col_map[c_pos] = Some(q_pos);
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            pvault_core::types::DeltaOp::Substitute { ranks } => {
                for _ in 0..ranks.len() {
                    if c_pos < c_len && q_pos < construct_residues.len() {
                        col_map[c_pos] = Some(q_pos);
                    }
                    q_pos += 1;
                    c_pos += 1;
                }
            }
            pvault_core::types::DeltaOp::Insert { residues } => {
                c_pos += residues.len();
            }
            pvault_core::types::DeltaOp::Delete { len } => {
                q_pos += usize::from(len.get());
            }
        }
    }
    col_map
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
