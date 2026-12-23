//! Construct-to-3D Atom Projection & Evolutionary / `State3Di-v2` Prior Blending
//! (`pvault_query::service::audit::projection`).

use super::dto::ChainSurfaceAuditDto;
use crate::structural_model::DomainResidueMap;
use pvault_core::types::{
    Construct, ConstructPos0, FrameMask, FrameMaskRef, FrameProjection, ModelAtom, ModelAtomIdx0,
    PolymerGapRun, Pos0, Residue, StructureSource, canonicalize_polymer_gap_runs,
    has_gap_run_at_slice,
};
use pvault_query::service::discovery::PrecomputedCluster3d;

/// Half-width (`±5 aa`, up to 10 flanking positions excluding central Cys) of the local-register
/// confidence window gating 3D disulfide calls on non-identity templates (`Chothia & Lesk 1986`,
/// `Sánchez & Šali 1998`, `Fiser et al. 2000`).
const DISULFIDE_LOCAL_REGISTER_HALF_WINDOW: usize = 5;
/// Minimum flanking positions inside `[eff_lo..=eff_hi]` (excluding central Cys and crystallographic
/// `PolymerGapRun` missing-density residues) required to evaluate local-register sequence identity.
const DISULFIDE_LOCAL_REGISTER_MIN_FLANK_LEN: usize = 2;
/// Minimum local flanking sequence identity (`40%`, exact integer cross-multiplication) around each
/// paired Cys required to assert a 3D disulfide bridge on a non-identity template.
const DISULFIDE_LOCAL_REGISTER_MIN_IDENTITY_PCT: usize = 40;

/// Minimum mapped construct residues (`30 aa`) required for general/modeled 3D surface auditing
/// (`INV-AUDIT-HEADER-3D-HOMOLOGY-1`).
const MIN_SURFACE_3D_MAPPED_RESIDUES: usize = 30;
/// Lowered mapped-residue floor (`15 aa`) strictly for high-identity (`>= 80%`), high-coverage
/// (`>= 90%`) experimental PDB structures (e.g., 21-aa mature Insulin A-chain on PDB `1BEN`,
/// `INV-W1C-5`).
const MIN_EXPERIMENTAL_HIGH_ID_SURFACE_3D_MAPPED_RESIDUES: usize = 15;
/// Minimum projected 1D identity (`>= 80%`) for short (`15..30 aa`) experimental PDB 3D surface
/// projection (`INV-W1C-5`).
const MIN_EXPERIMENTAL_SHORT_SURFACE_3D_IDENTITY_PCT: usize = 80;
/// Minimum projected query coverage (`>= 90%`) for short (`15..30 aa`) experimental PDB 3D surface
/// projection (`INV-W1C-5`).
const MIN_EXPERIMENTAL_SHORT_SURFACE_3D_COVERAGE_PCT: usize = 90;
/// Minimum mapped residues (`40 aa`) and query coverage (`15%`) for an experimental PDB folded
/// domain template intentionally selected by Pillar A (`TemplateCoverageTier::FoldedSubdomain`)
/// so His6-TEV/SUMO tags or multi-domain IDR tails never drop a solved domain's 3D surface audit.
const MIN_EXPERIMENTAL_FOLDED_DOMAIN_MAPPED_RESIDUES: usize = 40;
const MIN_EXPERIMENTAL_FOLDED_DOMAIN_COVERAGE_PCT: usize = 15;
/// Minimum mapped residues (`100 aa`) and 1D identity (`>= 50%`) for a large globular-compact
/// experimental PDB domain inside a multi-domain construct whose whole-length coverage falls below
/// `50%` (e.g., BRCA2 `1MIU` ~650 aa at `78%` ID on `3,418 aa`).
const MIN_LARGE_EXPERIMENTAL_DOMAIN_MAPPED_AA: usize = 100;
const MIN_LARGE_EXPERIMENTAL_DOMAIN_IDENTITY_PCT: usize = 50;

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
pub(crate) struct AtomConstructProjection<F = Construct> {
    pub(crate) atom_to_construct: Vec<Option<Pos0<F>>>,
    pub(crate) construct_to_atom: Vec<Option<ModelAtomIdx0>>,
    pub(crate) is_identity: bool,
    /// Canonicalized crystallographic missing-density `PolymerGapRun`s from the template's
    /// `state0.gap_runs` (empty on gapless templates; zero extra allocation when empty), used by
    /// [`Self::projected_identity_and_coverage`] so missing crystal loops never penalize WT
    /// `pct_id_1d` below `100%` while real construct indels always penalize `pct_id_1d < 100`
    /// (`INV-W10-4`).
    pub(crate) template_gap_runs: Vec<PolymerGapRun>,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructPos0>>() == 2);
const _: () = assert!(core::mem::size_of::<Option<ModelAtomIdx0>>() == 2);

impl<F> AtomConstructProjection<F> {
    pub(crate) fn build(p3d_ctx: &PrecomputedCluster3d, construct_residues: &[Residue]) -> Self {
        let atoms_len = p3d_ctx.atoms0.len();
        let active_full = p3d_ctx.active_3d_residues();
        let active_seq = &active_full[..atoms_len.min(active_full.len())];
        let construct_len = construct_residues.len();
        let template_gap_runs = if p3d_ctx.resolved_3d.ensemble.state0.gap_runs.is_empty() {
            Vec::new()
        } else {
            canonicalize_polymer_gap_runs(&p3d_ctx.resolved_3d.ensemble.state0.gap_runs, atoms_len)
                .into_owned()
        };
        if atoms_len == 0 || construct_len == 0 {
            return Self {
                atom_to_construct: vec![None; atoms_len],
                construct_to_atom: vec![None; construct_len],
                is_identity: false,
                template_gap_runs,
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
            } else if let Some(mut gapped_proj) =
                Self::try_from_gapped_span(state0, active_seq, construct_residues, s0)
            {
                gapped_proj.template_gap_runs = template_gap_runs;
                return gapped_proj;
            }
        }
        let proj = FrameProjection::<ModelAtom, F>::build(active_seq, construct_residues);
        let is_identity = atoms_len == active_seq.len()
            && atoms_len == construct_len
            && proj.is_exact_sequence_identity();
        let mut atom_to_construct: Vec<Option<Pos0<F>>> = (0..atoms_len)
            .map(|a_idx| {
                ModelAtomIdx0::try_from_usize(a_idx).and_then(|a0| proj.project_0based(a0))
            })
            .collect();
        let mut construct_to_atom: Vec<Option<ModelAtomIdx0>> = (0..construct_len)
            .map(|q_idx| {
                Pos0::<F>::try_from_usize(q_idx)
                    .and_then(|q0| proj.project_back_0based(q0))
                    .filter(|a| a.as_usize() < atoms_len)
            })
            .collect();
        if !template_gap_runs.is_empty() && !is_identity {
            Self::reconcile_gap_run_boundary_shifts(
                active_seq,
                construct_residues,
                &template_gap_runs,
                &mut atom_to_construct,
                &mut construct_to_atom,
            );
        }
        Self {
            atom_to_construct,
            construct_to_atom,
            is_identity,
            template_gap_runs,
        }
    }

    /// Resolves score-equivalent Gotoh gap-placement tie-breaks adjacent to crystallographic
    /// missing-density [`PolymerGapRun`] boundaries (e.g., identical flanking residues across an
    /// unmodeled ICL3 loop in `9Q3L_A`). Shifts a contiguous block of `<= 8` atoms across the
    /// query deletion onto the true crystallographic gap boundary strictly when `new_matches >=
    /// old_matches`, preserving bijection and exact alignment score while eliminating artificial
    /// double-gap penalties and coordinate teleportation across missing loops.
    fn reconcile_gap_run_boundary_shifts(
        active_seq: &[Residue],
        construct_residues: &[Residue],
        template_gap_runs: &[PolymerGapRun],
        atom_to_construct: &mut [Option<Pos0<F>>],
        construct_to_atom: &mut [Option<ModelAtomIdx0>],
    ) {
        const MAX_SHIFT_AA: usize = 8;
        let atoms_len = active_seq.len().min(atom_to_construct.len());
        for gap in template_gap_runs {
            let g = usize::from(gap.atom_idx);
            let missing = usize::from(gap.missing_residues);
            if g == 0 || g >= atoms_len || missing == 0 {
                continue;
            }
            let (Some(ql_pos), Some(qr_pos)) = (atom_to_construct[g - 1], atom_to_construct[g])
            else {
                continue;
            };
            let ql = ql_pos.as_usize();
            let qr = qr_pos.as_usize();
            // Gap is already aligned at `g` (or non-contiguous); leave untouched.
            if qr != ql.saturating_add(1) {
                continue;
            }
            if Self::try_shift_left_gap_to_boundary(
                active_seq,
                construct_residues,
                g,
                MAX_SHIFT_AA,
                atom_to_construct,
                construct_to_atom,
            ) {
                continue;
            }
            Self::try_shift_right_gap_to_boundary(
                active_seq,
                construct_residues,
                g,
                MAX_SHIFT_AA,
                atom_to_construct,
                construct_to_atom,
            );
        }
    }

    fn try_shift_left_gap_to_boundary(
        active_seq: &[Residue],
        construct_residues: &[Residue],
        g: usize,
        max_shift: usize,
        atom_to_construct: &mut [Option<Pos0<F>>],
        construct_to_atom: &mut [Option<ModelAtomIdx0>],
    ) -> bool {
        let min_a = g.saturating_sub(max_shift).max(1);
        for a in (min_a..g).rev() {
            let (Some(qp_pos), Some(qa_pos)) = (atom_to_construct[a - 1], atom_to_construct[a])
            else {
                return false;
            };
            let qp = qp_pos.as_usize();
            let qa = qa_pos.as_usize();
            if qa == qp.saturating_add(1) {
                continue;
            }
            if qa <= qp.saturating_add(1) {
                return false;
            }
            let k = g - a;
            let new_start = qp + 1;
            if new_start.saturating_add(k) > qa {
                return false;
            }
            let contiguous_and_free = (0..k).all(|t| {
                atom_to_construct[a + t].map(Pos0::as_usize) == Some(qa + t)
                    && construct_to_atom[new_start + t].is_none()
            });
            if !contiguous_and_free {
                return false;
            }
            let old_matches: usize = (0..k)
                .filter(|&t| active_seq[a + t] == construct_residues[qa + t])
                .count();
            let new_matches: usize = (0..k)
                .filter(|&t| active_seq[a + t] == construct_residues[new_start + t])
                .count();
            if new_matches < old_matches {
                return false;
            }
            for t in 0..k {
                construct_to_atom[qa + t] = None;
            }
            for t in 0..k {
                if let (Some(q_pos), Some(a_idx)) = (
                    Pos0::<F>::try_from_usize(new_start + t),
                    ModelAtomIdx0::try_from_usize(a + t),
                ) {
                    atom_to_construct[a + t] = Some(q_pos);
                    construct_to_atom[new_start + t] = Some(a_idx);
                }
            }
            return true;
        }
        false
    }

    fn try_shift_right_gap_to_boundary(
        active_seq: &[Residue],
        construct_residues: &[Residue],
        g: usize,
        max_shift: usize,
        atom_to_construct: &mut [Option<Pos0<F>>],
        construct_to_atom: &mut [Option<ModelAtomIdx0>],
    ) {
        let atoms_len = active_seq.len().min(atom_to_construct.len());
        let construct_len = construct_residues.len().min(construct_to_atom.len());
        let max_a = g.saturating_add(max_shift).min(atoms_len.saturating_sub(1));
        for a in g..max_a {
            let (Some(qa_pos), Some(qn_pos)) = (atom_to_construct[a], atom_to_construct[a + 1])
            else {
                return;
            };
            let qa = qa_pos.as_usize();
            let qn = qn_pos.as_usize();
            if qn == qa.saturating_add(1) {
                continue;
            }
            if qn <= qa.saturating_add(1) || qn > construct_len {
                return;
            }
            let k = a + 1 - g;
            let Some(old_start) = (qa + 1).checked_sub(k) else {
                return;
            };
            let Some(new_start) = qn.checked_sub(k) else {
                return;
            };
            if new_start < old_start.saturating_add(k) {
                return;
            }
            let contiguous_and_free = (0..k).all(|t| {
                atom_to_construct[g + t].map(Pos0::as_usize) == Some(old_start + t)
                    && construct_to_atom[new_start + t].is_none()
            });
            if !contiguous_and_free {
                return;
            }
            let old_matches: usize = (0..k)
                .filter(|&t| active_seq[g + t] == construct_residues[old_start + t])
                .count();
            let new_matches: usize = (0..k)
                .filter(|&t| active_seq[g + t] == construct_residues[new_start + t])
                .count();
            if new_matches < old_matches {
                return;
            }
            for t in 0..k {
                construct_to_atom[old_start + t] = None;
            }
            for t in 0..k {
                if let (Some(q_pos), Some(a_idx)) = (
                    Pos0::<F>::try_from_usize(new_start + t),
                    ModelAtomIdx0::try_from_usize(g + t),
                ) {
                    atom_to_construct[g + t] = Some(q_pos);
                    construct_to_atom[new_start + t] = Some(a_idx);
                }
            }
            return;
        }
    }

    pub(crate) fn from_offset(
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
            if a_idx < atoms_len
                && q_idx < construct_len
                && let (Some(q0), Some(a0)) = (
                    Pos0::<F>::try_from_usize(q_idx),
                    ModelAtomIdx0::try_from_usize(a_idx),
                )
            {
                atom_to_construct[a_idx] = Some(q0);
                construct_to_atom[q_idx] = Some(a0);
            }
        }
        Self {
            atom_to_construct,
            construct_to_atom,
            is_identity: false,
            template_gap_runs: Vec::new(),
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
            let q0 = Pos0::<F>::try_from_usize(q_idx)?;
            let a0 = ModelAtomIdx0::try_from_usize(a_idx)?;
            atom_to_construct[a_idx] = Some(q0);
            construct_to_atom[q_idx] = Some(a0);
        }
        Some(Self {
            atom_to_construct,
            construct_to_atom,
            is_identity: false,
            template_gap_runs: Vec::new(),
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn atom_to_construct_usize(&self, a_idx: usize) -> Option<usize> {
        self.atom_to_construct
            .get(a_idx)
            .copied()
            .flatten()
            .map(Pos0::as_usize)
    }

    #[inline]
    #[must_use]
    pub(crate) fn construct_to_atom_usize(&self, q_idx: usize) -> Option<usize> {
        self.construct_to_atom
            .get(q_idx)
            .copied()
            .flatten()
            .map(ModelAtomIdx0::as_usize)
    }

    pub(crate) fn project_construct_mask_to_atoms(
        &self,
        construct_mask: FrameMaskRef<'_, F>,
        unmapped_default: bool,
    ) -> FrameMask<ModelAtom> {
        let raw: Vec<bool> = self
            .atom_to_construct
            .iter()
            .map(|&opt_q| opt_q.map_or(unmapped_default, |q0| construct_mask.get(q0)))
            .collect();
        FrameMask::from_vec(raw)
    }

    pub(crate) fn project_atom_mask_to_construct(
        &self,
        atom_mask: FrameMaskRef<'_, ModelAtom>,
        construct_mask: &mut FrameMask<F>,
    ) {
        for (a_idx, &flag) in atom_mask.as_bool_slice().iter().enumerate() {
            if flag && let Some(Some(q0)) = self.atom_to_construct.get(a_idx) {
                construct_mask.set(*q0, true);
            }
        }
    }

    /// Overlays `construct_residues` onto `p3d_ctx.active_3d_residues()[..atom_len]` through this
    /// projection, borrowing `construct_residues[..atom_len]` with zero allocation on identity
    /// projections (`self.is_identity && construct_residues.len() >= atom_len`).
    #[must_use]
    pub(crate) fn build_overlaid_atom_residues_for_len<'a>(
        &self,
        p3d_ctx: &PrecomputedCluster3d,
        atom_len: usize,
        construct_residues: &'a [Residue],
    ) -> std::borrow::Cow<'a, [Residue]> {
        if self.is_identity && construct_residues.len() >= atom_len {
            return std::borrow::Cow::Borrowed(&construct_residues[..atom_len]);
        }
        let active_full = p3d_ctx.active_3d_residues();
        let mut overlaid = active_full[..atom_len.min(active_full.len())].to_vec();
        for (a_idx, &opt_q) in self.atom_to_construct.iter().enumerate() {
            if let Some(q0) = opt_q
                && let (Some(dst), Some(&src)) = (
                    overlaid.get_mut(a_idx),
                    construct_residues.get(q0.as_usize()),
                )
            {
                *dst = src;
            }
        }
        std::borrow::Cow::Owned(overlaid)
    }

    /// Overlays `construct_residues` onto `p3d_ctx.active_3d_residues()[..p3d_ctx.atoms0.len()]`.
    #[must_use]
    pub(crate) fn build_overlaid_atom_residues<'a>(
        &self,
        p3d_ctx: &PrecomputedCluster3d,
        construct_residues: &'a [Residue],
    ) -> std::borrow::Cow<'a, [Residue]> {
        self.build_overlaid_atom_residues_for_len(p3d_ctx, p3d_ctx.atoms0.len(), construct_residues)
    }

    /// Returns an optional per-atom exclusion mask marking atoms unmapped to any construct
    /// residue, returning `None` in $O(1)$ on full-coverage identity projections.
    #[must_use]
    pub(crate) fn unmapped_atom_exclude_mask(
        &self,
        atom_len: usize,
        construct_len: usize,
    ) -> Option<Vec<bool>> {
        (!self.is_identity || construct_len < atom_len).then(|| {
            (0..atom_len)
                .map(|a| self.atom_to_construct_usize(a).is_none())
                .collect()
        })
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
        let mut internal_gap_cols = 0usize;
        let mut prev_pair: Option<(usize, usize)> = None;
        let mut gap_cursor = 0usize;
        for (q_idx, &q_res) in construct_residues.iter().enumerate() {
            let Some(a_idx) = self.construct_to_atom_usize(q_idx) else {
                continue;
            };
            let Some(&a_res) = active_3d_residues.get(a_idx) else {
                continue;
            };
            if let Some((q_prev, a_prev)) = prev_pair
                && q_idx > q_prev
                && a_idx > a_prev
            {
                let dq = q_idx - q_prev - 1;
                let da = a_idx - a_prev - 1;
                while gap_cursor < self.template_gap_runs.len()
                    && usize::from(self.template_gap_runs[gap_cursor].atom_idx) <= a_prev
                {
                    gap_cursor += 1;
                }
                let mut crystal_missing = 0usize;
                while gap_cursor < self.template_gap_runs.len()
                    && usize::from(self.template_gap_runs[gap_cursor].atom_idx) <= a_idx
                {
                    crystal_missing = crystal_missing.saturating_add(usize::from(
                        self.template_gap_runs[gap_cursor].missing_residues,
                    ));
                    gap_cursor += 1;
                }
                internal_gap_cols = internal_gap_cols
                    .saturating_add(dq.abs_diff(crystal_missing))
                    .saturating_add(da);
            }
            prev_pair = Some((q_idx, a_idx));
            aligned_pairs += 1;
            if q_idx >= sp_cleavage_pos {
                mature_aligned += 1;
            }
            if a_res == q_res {
                exact_matches += 1;
            }
        }
        let gapped_aln_cols = aligned_pairs.saturating_add(internal_gap_cols);
        let pct_id_1d =
            pvault_core::search::gapped_alignment_pct_id(exact_matches, gapped_aln_cols);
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
        if !is_experimental {
            return false;
        }
        // Large multi-domain folded experimental crystal floor (e.g., BRCA2 `1MIU` ~650 aa at
        // 78% identity = 19% of 3,418 aa): admit verified globular-compact experimental domains
        // (`>= 100 aa`, `>= 50%` identity) rather than discarding hundreds of real crystal
        // residues below the 50% whole-length threshold.
        if mapped >= MIN_LARGE_EXPERIMENTAL_DOMAIN_MAPPED_AA
            && cov.exact_matches.saturating_mul(100)
                >= mapped.saturating_mul(MIN_LARGE_EXPERIMENTAL_DOMAIN_IDENTITY_PCT)
            && p3d_ctx.disorder_contacts().fold_authority
                == pvault_3d::GlobularFoldAuthority::GlobularCompact
        {
            return true;
        }
        if cov.exact_matches.saturating_mul(100)
            < mapped.saturating_mul(MIN_EXPERIMENTAL_SHORT_SURFACE_3D_IDENTITY_PCT)
        {
            return false;
        }
        (mapped >= MIN_EXPERIMENTAL_HIGH_ID_SURFACE_3D_MAPPED_RESIDUES
            && mapped.saturating_mul(100)
                >= construct_len.saturating_mul(MIN_EXPERIMENTAL_SHORT_SURFACE_3D_COVERAGE_PCT))
            || (mapped >= MIN_EXPERIMENTAL_FOLDED_DOMAIN_MAPPED_RESIDUES
                && mapped.saturating_mul(100)
                    >= construct_len.saturating_mul(MIN_EXPERIMENTAL_FOLDED_DOMAIN_COVERAGE_PCT))
    }

    /// Rebases a frame-`F` [`AtomConstructProjection`] into a containing `eval_chain` [`Construct`]
    /// frame of length `eval_len` at 0-based offset `cargo_offset_in_eval` in $O(L)$ with zero
    /// Gotoh re-alignment (`INV-W4C-CARGO-NORM-1`, `INV-SEAM-2`).
    #[must_use]
    pub(crate) fn rebase_into_eval_frame(
        &self,
        cargo_offset_in_eval: usize,
        eval_len: usize,
    ) -> AtomConstructProjection<Construct> {
        let atom_to_construct: Vec<Option<ConstructPos0>> = self
            .atom_to_construct
            .iter()
            .map(|&opt_q| {
                opt_q
                    .and_then(|q| q.as_usize().checked_add(cargo_offset_in_eval))
                    .filter(|&eq| eq < eval_len)
                    .and_then(ConstructPos0::try_from_usize)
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
        AtomConstructProjection {
            atom_to_construct,
            construct_to_atom,
            is_identity: false,
            template_gap_runs: self.template_gap_runs.clone(),
        }
    }

    /// Returns `true` iff `q_idx` mapped to template atom `a_idx` satisfies local-register
    /// confidence for 3D disulfide pairing (`Chothia & Lesk 1986`, `Sánchez & Šali 1998`,
    /// `Fiser et al. 2000`):
    /// 1. Identity fast path (`self.is_identity`) returns `true` in $O(1)$.
    /// 2. Zero adjacent alignment indels immediately flanking `q_idx` (ignoring crystallographic
    ///    `PolymerGapRun` missing-density breaks in `canon_gaps` and template/segment boundaries).
    /// 3. `>= 40%` local sequence identity across flanking positions (`k != q_idx`) inside the
    ///    clamped `±5 aa` window intersected with the template's modeled construct extent
    ///    `[modeled_q_lo..=modeled_q_hi]` and the active `DomainResidueMap` segment
    ///    `[seg_q_s0..seg_q_e0)` (excluding crystallographic missing-density gaps from `flank_len`).
    #[must_use]
    pub(crate) fn has_confident_disulfide_local_register(
        &self,
        a_idx: usize,
        q_idx: usize,
        ctx: DisulfideLocalRegisterCtx<'_>,
    ) -> bool {
        if self.is_identity {
            return true;
        }
        let DisulfideLocalRegisterCtx {
            template_residues,
            construct_residues,
            canon_gaps,
            modeled_q_bounds,
            seg_q_bounds,
        } = ctx;
        let c_len = construct_residues.len();
        let t_len = template_residues.len();
        if q_idx >= c_len || a_idx >= t_len || seg_q_bounds.1 <= seg_q_bounds.0 {
            return false;
        }
        // Fail closed when the template carries a substitution at the query Cys site itself
        // (e.g., `1HNL_A` `A95` aligned to WT `P61626` `C95`), marking `a_idx` untrusted so
        // `hse::cys_metal` abstains on its disulfide partner and `diagnostics_view` abstains from
        // an exhaustive `Proven3d` disulfide-count ceiling (`INV-CORE-TEMPLATE-MUT-COMP-3`).
        if template_residues.get(a_idx) != construct_residues.get(q_idx) {
            return false;
        }
        let eff_lo = seg_q_bounds.0.max(modeled_q_bounds.0);
        let eff_hi = seg_q_bounds
            .1
            .saturating_sub(1)
            .min(modeled_q_bounds.1)
            .min(c_len.saturating_sub(1));
        if q_idx < eff_lo || q_idx > eff_hi {
            return false;
        }
        // Adjacent alignment indel checks (crystallographic `PolymerGapRun`-aware).
        if q_idx > eff_lo
            && a_idx > 0
            && !has_gap_run_at_slice(canon_gaps, a_idx)
            && self.construct_to_atom_usize(q_idx - 1) != Some(a_idx - 1)
        {
            return false;
        }
        if q_idx < eff_hi
            && a_idx + 1 < t_len
            && !has_gap_run_at_slice(canon_gaps, a_idx + 1)
            && self.construct_to_atom_usize(q_idx + 1) != Some(a_idx + 1)
        {
            return false;
        }

        let win_lo = q_idx
            .saturating_sub(DISULFIDE_LOCAL_REGISTER_HALF_WINDOW)
            .max(eff_lo);
        let win_hi = q_idx
            .saturating_add(DISULFIDE_LOCAL_REGISTER_HALF_WINDOW)
            .min(eff_hi);
        let mut flank_len = 0usize;
        let mut flank_exact = 0usize;
        for k in win_lo..=win_hi {
            if k == q_idx {
                continue;
            }
            if let Some(ak) = self.construct_to_atom_usize(k) {
                flank_len += 1;
                if template_residues.get(ak) == construct_residues.get(k) {
                    flank_exact += 1;
                }
            } else if !self.is_construct_pos_in_crystallographic_gap(k, eff_lo, eff_hi, canon_gaps)
            {
                flank_len += 1;
            }
        }
        flank_len >= DISULFIDE_LOCAL_REGISTER_MIN_FLANK_LEN
            && flank_exact.saturating_mul(100)
                >= flank_len.saturating_mul(DISULFIDE_LOCAL_REGISTER_MIN_IDENTITY_PCT)
    }

    /// Returns `true` iff unmapped construct index `k` sits strictly between consecutive mapped
    /// template atoms `(a_prev, a_prev + 1)` bridged by a crystallographic `PolymerGapRun`.
    fn is_construct_pos_in_crystallographic_gap(
        &self,
        k: usize,
        eff_lo: usize,
        eff_hi: usize,
        canon_gaps: &[PolymerGapRun],
    ) -> bool {
        if canon_gaps.is_empty() {
            return false;
        }
        let mut prev_a: Option<usize> = None;
        let mut p = k;
        while p > eff_lo {
            p -= 1;
            if let Some(a) = self.construct_to_atom_usize(p) {
                prev_a = Some(a);
                break;
            }
        }
        let Some(a_prev) = prev_a else {
            return false;
        };
        let mut next_a: Option<usize> = None;
        let mut n = k;
        while n < eff_hi {
            n += 1;
            if let Some(a) = self.construct_to_atom_usize(n) {
                next_a = Some(a);
                break;
            }
        }
        next_a == Some(a_prev + 1) && has_gap_run_at_slice(canon_gaps, a_prev + 1)
    }

    /// Builds a per-atom (`0..atoms_len`) untrusted-register mask marking every mapped Cys atom
    /// failing [`Self::has_confident_disulfide_local_register`] (`None` with zero heap allocation
    /// on identity templates or constructs with `< 2` cysteines).
    #[must_use]
    pub(crate) fn build_disulfide_register_untrusted_atom_mask(
        &self,
        p3d_ctx: &PrecomputedCluster3d,
        construct_residues: &[Residue],
        residue_map: Option<&DomainResidueMap>,
    ) -> Option<Vec<bool>> {
        if self.is_identity {
            return None;
        }
        let cys_count = construct_residues
            .iter()
            .filter(|&&r| r == Residue::C)
            .count();
        if cys_count < 2 {
            return None;
        }
        let atoms_len = p3d_ctx.atoms0.len();
        let active_full = p3d_ctx.active_3d_residues();
        let template_residues = &active_full[..atoms_len.min(active_full.len())];
        if atoms_len == 0 || template_residues.is_empty() {
            return None;
        }
        let modeled_bounds = self.modeled_construct_bounds(construct_residues.len())?;
        let canon_gaps =
            canonicalize_polymer_gap_runs(&p3d_ctx.resolved_3d.ensemble.state0.gap_runs, atoms_len);
        let mut mask: Option<Vec<bool>> = None;
        for (q_idx, &res) in construct_residues.iter().enumerate() {
            if res != Residue::C {
                continue;
            }
            let Some(a_idx) = self.construct_to_atom_usize(q_idx) else {
                continue;
            };
            if a_idx >= atoms_len {
                continue;
            }
            let seg_bounds = residue_map
                .and_then(|rm| rm.local_segment_bounds(q_idx))
                .unwrap_or((0, construct_residues.len()));
            if !self.has_confident_disulfide_local_register(
                a_idx,
                q_idx,
                DisulfideLocalRegisterCtx {
                    template_residues,
                    construct_residues,
                    canon_gaps: canon_gaps.as_ref(),
                    modeled_q_bounds: modeled_bounds,
                    seg_q_bounds: seg_bounds,
                },
            ) {
                let buf = mask.get_or_insert_with(|| vec![false; atoms_len]);
                buf[a_idx] = true;
            }
        }
        mask
    }

    fn modeled_construct_bounds(&self, construct_len: usize) -> Option<(usize, usize)> {
        let mut first: Option<usize> = None;
        let mut last: usize = 0;
        for (q_idx, slot) in self
            .construct_to_atom
            .iter()
            .enumerate()
            .take(construct_len)
        {
            if slot.is_some() {
                first.get_or_insert(q_idx);
                last = q_idx;
            }
        }
        first.map(|lo| (lo, last))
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
        let max_sap_8a = s.max_sap_8a;
        let folded_surface_residues_count = s.folded_surface_residues_count;
        let interchain_disulfide_cysteines_count = s.interchain_disulfide_cysteines_count;
        let buried_free_cysteines_count = s.buried_free_cysteines_count;
        let protected_interface_residues_count = s.protected_interface_residues_count;
        let (
            disulfide_pairs,
            disulfide_pairs_total_count,
            exposed_free_cysteines,
            exposed_free_cysteines_total_count,
            raw_metal_positions,
        ) = if self.is_identity {
            let s_construct = s.filter_map_positions(|a_pos1| {
                pvault_core::types::ConstructPos1::new(a_pos1.get())
            });
            let ss_total = s_construct
                .disulfide_pairs_total_count
                .max(u16::try_from(s_construct.disulfide_pairs.len()).unwrap_or(u16::MAX));
            let cys_total = s_construct
                .exposed_free_cysteines_total_count
                .max(u16::try_from(s_construct.exposed_free_cysteines.len()).unwrap_or(u16::MAX));
            (
                s_construct.disulfide_pairs,
                ss_total,
                s_construct.exposed_free_cysteines,
                cys_total,
                s_construct.metal_coordinated_residues,
            )
        } else {
            let c_len = construct_residues.len();
            let raw_ss_len = s.disulfide_pairs.len();
            let raw_cys_len = s.exposed_free_cysteines.len();
            let disulfide_pairs =
                self.project_disulfide_pairs(s.disulfide_pairs, construct_residues);
            let exposed_free_cysteines =
                self.project_exposed_free_cysteines(s.exposed_free_cysteines, construct_residues);
            let mapped_metal = s
                .metal_coordinated_residues
                .into_iter()
                .filter_map(|p| self.map_atom_pos_to_construct(p, c_len).map(|(_, cp)| cp))
                .collect();
            let ss_total = reconcile_projected_total_count(
                raw_ss_len,
                disulfide_pairs.len(),
                s.disulfide_pairs_total_count,
            );
            let cys_total = reconcile_projected_total_count(
                raw_cys_len,
                exposed_free_cysteines.len(),
                s.exposed_free_cysteines_total_count,
            );
            (
                disulfide_pairs,
                ss_total,
                exposed_free_cysteines,
                cys_total,
                mapped_metal,
            )
        };
        let (metal_coordinated_residues, metal_coordinated_cysteines_count) =
            normalize_projected_metal_residues(raw_metal_positions, construct_residues);
        let disulfide_pairs_truncated =
            disulfide_pairs.len() < usize::from(disulfide_pairs_total_count);
        ChainSurfaceAuditDto {
            max_sap_8a,
            folded_surface_residues_count,
            disulfide_pairs,
            disulfide_pairs_total_count,
            disulfide_pairs_truncated,
            catalytic_cxxc_pairs_count: 0,
            interchain_disulfide_cysteines_count,
            exposed_free_cysteines,
            exposed_free_cysteines_total_count,
            buried_free_cysteines_count,
            abstained_free_cysteines_count: 0,
            unmodeled_mature_cys_count: 0,
            mature_cys_count: 0,
            metal_coordinated_cysteines_count,
            metal_coordinated_residues,
            protected_interface_residues_count,
            template_accession: None,
            template_source: None,
            template_coverage_pct,
            template_target_coverage_pct: None,
            projected_domains: Vec::new(),
        }
    }

    fn map_atom_pos_to_construct(
        &self,
        pos_1based: pvault_core::types::ModelAtomPos1,
        construct_len: usize,
    ) -> Option<(usize, pvault_core::types::ConstructPos1)> {
        let a_idx = pos_1based.to_0based().as_usize();
        let q_idx = self.atom_to_construct_usize(a_idx)?;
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
}

fn reconcile_projected_total_count(raw_len: usize, projected_len: usize, orig_total: u16) -> u16 {
    let proj_u16 = u16::try_from(projected_len).unwrap_or(u16::MAX);
    if raw_len >= usize::from(orig_total) {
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
                .is_some_and(|&r| pvault_3d::hse::is_propagatable_metal_donor_residue(r))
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

/// Domain-local context for evaluating local-register confidence around a projected Cys residue
/// (`Chothia & Lesk 1986`, `Sánchez & Šali 1998`, `Fiser et al. 2000`).
#[derive(Copy, Clone)]
pub(crate) struct DisulfideLocalRegisterCtx<'a> {
    pub(crate) template_residues: &'a [Residue],
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) canon_gaps: &'a [PolymerGapRun],
    pub(crate) modeled_q_bounds: (usize, usize),
    pub(crate) seg_q_bounds: (usize, usize),
}

/// Checks 5-column gap-free alignment continuity around `c_col`, additionally rejecting windows
/// that straddle an excision seam in a discontinuous [`DomainResidueMap`]
/// (`INV-STAGE23-DOMAIN-MAP-TOTALITY`).
#[cfg(test)]
pub(crate) fn has_clean_5col_window_with_map(
    col_map: &[Option<usize>],
    c_col: usize,
    residue_map: Option<&DomainResidueMap>,
) -> Option<usize> {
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
    if q_hi.checked_sub(q_lo) != Some(hi - lo) {
        return None;
    }
    if residue_map.is_some_and(|rm| !rm.are_contiguous_in_construct(q_lo, q_hi)) {
        return None;
    }
    Some(q_center)
}
