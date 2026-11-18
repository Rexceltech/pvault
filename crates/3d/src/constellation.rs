//! Scoped 3D Geometric Constellation & Catalytic Triad Specification and Two-Stage Evaluator
//! (`pvault_3d::constellation`, `RM-46` / `INV-P3D-CONSTELLATION-TRIAD`).
//!
//! Architecture & Invariants:
//! - **Zero-Allocation Stack ADTs**: [`ResidueAtomAnchor`], [`DistanceConstraintSpec`], and [`ConstellationSpec`]
//!   use fixed-capacity stack arrays (`MAX_CONSTELLATION_CONSTRAINTS = 6`, `MAX_CONSTELLATION_NODES = 12`)
//!   with precomputed squared Euclidean distance bounds (`[d_min^2, d_max^2]`) and required 20-letter
//!   amino-acid multiplicity tables (`[u8; 20]`).
//! - **Stage 1 (`~50 ns` / chain, Zero `NeRF` Math)**: Verifies anchored 1-based residue positions and
//!   required canonical amino-acid multiplicities directly on unpacked 5-bit residue slices before
//!   touching any torsion frames or trigonometric `NeRF` coordinate reconstruction.
//! - **Stage 2 (`~2.2–15 µs` / chain)**: Evaluates candidate residue positions ordered by ascending
//!   domain cardinality (anchored and rare catalytic residues first) using early-pruned backtracking
//!   over squared $C_\beta$ (or $C_\alpha$) distances.

use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq};
use core::num::NonZeroU16;
use pvault_core::types::{
    Canonical, CanonicalPos1, PolymerGapRun, Pos1, Residue, canonicalize_polymer_gap_runs,
    polymer_offset_0based_slice, translate_canonical_1based_exact,
};
use serde::{Deserialize, Serialize};

/// Maximum number of pairwise distance constraints permitted in a single [`ConstellationSpec`] (`6`).
pub const MAX_CONSTELLATION_CONSTRAINTS: usize = 6;

/// Maximum number of distinct residue nodes across all constraints in a [`ConstellationSpec`] (`12`).
pub const MAX_CONSTELLATION_NODES: usize = MAX_CONSTELLATION_CONSTRAINTS * 2;

/// Maximum number of candidate `.p3d` chains permitted for a batch 3D constellation filter (`4,096`,
/// `INV-SCOPED-3D-CONSTELLATION`).
pub const MAX_3D_CONSTELLATION_CANDIDATES: usize = 4_096;

/// Maximum physical pairwise distance bound permitted in a constellation constraint (`50.0 Å`).
pub const MAX_CONSTELLATION_DIST_ANGSTROM: f32 = 50.0;

/// Closed atom anchor selector for 3D constellation distance evaluation (`Option<ResidueAtomAnchor>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ResidueAtomAnchor {
    /// Backbone $C_\alpha$ carbon atom (`@CA`).
    Ca = 1,
    /// Sidechain $C_\beta$ carbon atom (`@CB`, automatically falling back to $C_\alpha$ for Glycine `G`).
    #[default]
    Cb = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ResidueAtomAnchor>>() == 1);

impl ResidueAtomAnchor {
    /// Returns the canonical wire label (`"CA"` or `"CB"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ca => "CA",
            Self::Cb => "CB",
        }
    }

    /// Selects the corresponding 3D coordinate from `atoms` (Note: `atoms.cb` equals `atoms.ca` for `Gly`).
    #[inline]
    #[must_use]
    pub const fn select_xyz(self, atoms: &BackboneResidueAtoms) -> [f32; 3] {
        match self {
            Self::Ca => atoms.ca,
            Self::Cb => atoms.cb,
        }
    }
}

/// Unique node identifier within a [`ConstellationSpec`] graph.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstellationNodeSpec {
    /// Required canonical amino acid (`0..20`).
    pub residue: Residue,
    /// Optional 1-based sequence/alignment position anchor (e.g. `195` in `195S`).
    pub pos_1based: Option<NonZeroU16>,
    /// Disambiguating role index (`0` by default, or explicit `1..=9` as in `C1-C2`, or auto-incremented on self-edges `C-C`).
    pub role_index: u8,
}

/// Single pairwise 3D distance constraint between two residues in a [`ConstellationSpec`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DistanceConstraintSpec {
    /// First residue type (`ACDEFGHIKLMNPQRSTVWY`).
    pub res_a: Residue,
    /// Optional 1-based position anchor for the first residue (e.g. `195` in `195S`).
    pub pos_a_1based: Option<NonZeroU16>,
    /// Second residue type (`ACDEFGHIKLMNPQRSTVWY`).
    pub res_b: Residue,
    /// Optional 1-based position anchor for the second residue (e.g. `57` in `57H`).
    pub pos_b_1based: Option<NonZeroU16>,
    /// Graph node index (`0..num_nodes`) for endpoint A.
    pub node_a: u8,
    /// Graph node index (`0..num_nodes`) for endpoint B.
    pub node_b: u8,
    /// Atom anchor (`Ca` or `Cb`, default `Cb`).
    pub atom_anchor: ResidueAtomAnchor,
    /// Minimum Euclidean distance in Ångströms (`>= 0.0`).
    pub min_dist_angstrom: f32,
    /// Maximum Euclidean distance in Ångströms (`<= 50.0`).
    pub max_dist_angstrom: f32,
    /// Precomputed `min_dist_angstrom^2`.
    pub min_dist_sq: f32,
    /// Precomputed `max_dist_angstrom^2`.
    pub max_dist_sq: f32,
}

/// Verified pairwise distance measurement for a single constraint in a matched 3D constellation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct ConstellationConstraintMatchDto<S = Canonical> {
    /// 1-based residue position for endpoint A in coordinate frame `S`.
    pub pos_a_1based: Pos1<S>,
    /// Single-letter amino acid code for endpoint A.
    pub res_a: String,
    /// 1-based residue position for endpoint B in coordinate frame `S`.
    pub pos_b_1based: Pos1<S>,
    /// Single-letter amino acid code for endpoint B.
    pub res_b: String,
    /// Atom anchor (`"CB"` or `"CA"`).
    pub atom_anchor: String,
    /// Measured Euclidean distance in Ångströms (rounded to 3 decimal places).
    pub distance_angstroms: f32,
}

/// Cohesive, stack-allocated 3D geometric constellation / catalytic triad specification (`RM-46`).
#[derive(Clone, Debug, PartialEq)]
pub struct ConstellationSpec {
    constraints_buf: [DistanceConstraintSpec; MAX_CONSTELLATION_CONSTRAINTS],
    num_constraints: u8,
    nodes_buf: [ConstellationNodeSpec; MAX_CONSTELLATION_NODES],
    num_nodes: u8,
    /// Minimum required multiplicity for each of the 20 canonical amino acids (`Residue as usize`).
    required_aa_counts: [u8; 20],
    /// Sum of `required_aa_counts` across all 20 canonical amino acids.
    total_required_aa: u8,
    /// True if every node in `nodes_buf[..num_nodes]` has an explicit `pos_1based` anchor.
    all_nodes_anchored: bool,
}

const DUMMY_NODE: ConstellationNodeSpec = ConstellationNodeSpec {
    residue: Residue::A,
    pos_1based: None,
    role_index: 0,
};

const DUMMY_CONSTRAINT: DistanceConstraintSpec = DistanceConstraintSpec {
    res_a: Residue::A,
    pos_a_1based: None,
    res_b: Residue::A,
    pos_b_1based: None,
    node_a: 0,
    node_b: 0,
    atom_anchor: ResidueAtomAnchor::Cb,
    min_dist_angstrom: 0.0,
    max_dist_angstrom: 0.0,
    min_dist_sq: 0.0,
    max_dist_sq: 0.0,
};

#[derive(Default)]
struct MultiClauseRoleTracker<'a> {
    clauses_touching_aa: [u8; 20],
    saw_unnumbered: [bool; 20],
    saw_role_numbered: [bool; 20],
    saw_unnumbered_homotypic: [bool; 20],
    seen_edges: [((u8, u8), &'a str); MAX_CONSTELLATION_CONSTRAINTS],
}

impl<'a> MultiClauseRoleTracker<'a> {
    fn record_clause_tokens(
        &mut self,
        raw_a: ConstellationNodeSpec,
        raw_b: ConstellationNodeSpec,
        pair_part: &str,
        clause: &str,
    ) -> anyhow::Result<ConstellationNodeSpec> {
        let aa_a = raw_a.residue as usize;
        let aa_b = raw_b.residue as usize;
        if aa_a < 20 {
            self.clauses_touching_aa[aa_a] = self.clauses_touching_aa[aa_a].saturating_add(1);
        }
        if aa_b < 20 && aa_b != aa_a {
            self.clauses_touching_aa[aa_b] = self.clauses_touching_aa[aa_b].saturating_add(1);
        }
        for ep in [raw_a, raw_b] {
            let idx = ep.residue as usize;
            if idx < 20 {
                if ep.pos_1based.is_none() && ep.role_index == 0 {
                    self.saw_unnumbered[idx] = true;
                }
                if ep.role_index > 0 {
                    self.saw_role_numbered[idx] = true;
                }
            }
        }

        let mut resolved_b = raw_b;
        if raw_a == raw_b {
            if raw_a.pos_1based.is_some() {
                anyhow::bail!(
                    "Self-distance constraint '{pair_part}' in '{clause}' references the same anchored position twice"
                );
            }
            if raw_a.role_index > 0 {
                let ch = raw_a.residue.to_char();
                anyhow::bail!(
                    "Self-distance constraint '{pair_part}' in '{clause}' references the same role-numbered node twice (use distinct role indices, e.g. '{ch}1-{ch}2')"
                );
            }
            if aa_a < 20 {
                self.saw_unnumbered_homotypic[aa_a] = true;
            }
            resolved_b.role_index = 1;
        }
        Ok(resolved_b)
    }

    fn record_edge(&mut self, edge_idx: usize, idx_a: u8, idx_b: u8, pair_part: &'a str) {
        self.seen_edges[edge_idx] = ((idx_a.min(idx_b), idx_a.max(idx_b)), pair_part);
    }

    fn validate_global_unambiguity(
        &self,
        num_constraints: usize,
        full_spec: &str,
    ) -> anyhow::Result<()> {
        for aa_idx in 0..20 {
            let ch = Residue::ALL[aa_idx].to_char();
            if num_constraints >= 2
                && self.saw_unnumbered_homotypic[aa_idx]
                && self.clauses_touching_aa[aa_idx] >= 2
            {
                anyhow::bail!(
                    "Ambiguous unnumbered homotypic '{ch}-{ch}' in multi-clause 3D constellation '{full_spec}': disambiguate with explicit role indices (e.g. '{ch}1-{ch}2:5.0..7.5, {ch}1-{ch}3:5.0..8.5' or '{ch}1-{ch}2:..., {ch}3-{ch}4:...')"
                );
            }
            if self.saw_unnumbered[aa_idx] && self.saw_role_numbered[aa_idx] {
                anyhow::bail!(
                    "Mixed unnumbered '{ch}' and role-numbered '{ch}1'/'{ch}2' across clauses in 3D constellation '{full_spec}': number every unanchored '{ch}' role explicitly (e.g. '{ch}1', '{ch}2')"
                );
            }
        }
        for edge_idx in 0..num_constraints {
            let (undirected, pair_part) = self.seen_edges[edge_idx];
            if self.seen_edges[..edge_idx]
                .iter()
                .any(|&(prev, _)| prev == undirected)
            {
                anyhow::bail!(
                    "Duplicate constraint edge '{pair_part}' in 3D constellation '{full_spec}': each residue pair may only be constrained once"
                );
            }
        }
        Ok(())
    }
}

impl ConstellationSpec {
    /// Parses a comma-separated 3D constellation specification string, such as:
    /// - Unanchored catalytic triad: `"S-H:2.5..5.5, H-D:2.5..5.0"`
    /// - Sequence-anchored catalytic triad: `"195S-57H:2.5..5.5, 57H-102D:2.5..5.0"`
    /// - Atom-anchor qualified constraint: `"C-C:3.0..6.5@CA"` or `"S-H:2.5..5.5@CB"`
    /// - Role-disambiguated multi-residue motif: `"C1-C2:2.8..5.0, C1-H1:2.8..5.0, H1-H2:2.8..5.0"`
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!(
                "Empty 3D constellation specification (expected e.g. 'S-H:2.5..5.5, H-D:2.5..5.0' or '195S-57H:2.5..5.5')"
            );
        }

        let mut constraints_buf = [DUMMY_CONSTRAINT; MAX_CONSTELLATION_CONSTRAINTS];
        let mut num_constraints = 0usize;
        let mut nodes_buf = [DUMMY_NODE; MAX_CONSTELLATION_NODES];
        let mut num_nodes = 0usize;
        let mut role_tracker = MultiClauseRoleTracker::default();

        for part in trimmed.split(',') {
            let item = part.trim();
            if item.is_empty() {
                anyhow::bail!("Empty constraint clause in 3D constellation '{trimmed}'");
            }
            if num_constraints >= MAX_CONSTELLATION_CONSTRAINTS {
                anyhow::bail!(
                    "3D constellation '{trimmed}' exceeds maximum of {MAX_CONSTELLATION_CONSTRAINTS} distance constraints"
                );
            }

            let (pair_part, dist_and_anchor_part) = item.split_once(':').ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid 3D constellation clause '{item}': expected '<ResA>-<ResB>:<min>..<max>[@CA|@CB]' (e.g. 'S-H:2.5..5.5')"
                )
            })?;

            let (raw_a, raw_b) = pair_part.trim().split_once('-').ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid residue pair '{pair_part}' in '{item}': expected '<ResA>-<ResB>' (e.g. 'S-H' or '195S-57H')"
                )
            })?;

            let node_spec_a = parse_endpoint_token(raw_a.trim())?;
            let raw_spec_b = parse_endpoint_token(raw_b.trim())?;
            let node_spec_b = role_tracker.record_clause_tokens(
                node_spec_a,
                raw_spec_b,
                pair_part.trim(),
                item,
            )?;

            let (dist_part, atom_anchor) = parse_distance_and_anchor(dist_and_anchor_part.trim())?;
            let (min_dist, max_dist) = parse_distance_bounds(dist_part, item)?;

            let idx_a = intern_node(&mut nodes_buf, &mut num_nodes, node_spec_a);
            let idx_b = intern_node(&mut nodes_buf, &mut num_nodes, node_spec_b);
            role_tracker.record_edge(num_constraints, idx_a, idx_b, pair_part.trim());

            constraints_buf[num_constraints] = DistanceConstraintSpec {
                res_a: node_spec_a.residue,
                pos_a_1based: node_spec_a.pos_1based,
                res_b: node_spec_b.residue,
                pos_b_1based: node_spec_b.pos_1based,
                node_a: idx_a,
                node_b: idx_b,
                atom_anchor,
                min_dist_angstrom: min_dist,
                max_dist_angstrom: max_dist,
                min_dist_sq: min_dist * min_dist,
                max_dist_sq: max_dist * max_dist,
            };
            num_constraints += 1;
        }
        role_tracker.validate_global_unambiguity(num_constraints, trimmed)?;

        let mut required_aa_counts = [0u8; 20];
        let mut total_required_aa = 0u8;
        let mut all_nodes_anchored = true;
        for node in &nodes_buf[..num_nodes] {
            let aa_idx = node.residue as usize;
            if aa_idx < 20 {
                required_aa_counts[aa_idx] = required_aa_counts[aa_idx].saturating_add(1);
                total_required_aa = total_required_aa.saturating_add(1);
            }
            if node.pos_1based.is_none() {
                all_nodes_anchored = false;
            }
        }

        #[expect(
            clippy::cast_possible_truncation,
            reason = "num_constraints <= 6 and num_nodes <= 12 fit in u8"
        )]
        Ok(Self {
            constraints_buf,
            num_constraints: num_constraints as u8,
            nodes_buf,
            num_nodes: num_nodes as u8,
            required_aa_counts,
            total_required_aa,
            all_nodes_anchored,
        })
    }

    /// Returns the slice of active [`DistanceConstraintSpec`]s (`1..=6`).
    #[inline]
    #[must_use]
    pub fn constraints(&self) -> &[DistanceConstraintSpec] {
        &self.constraints_buf[..usize::from(self.num_constraints)]
    }

    /// Returns the slice of distinct [`ConstellationNodeSpec`]s (`2..=12`).
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[ConstellationNodeSpec] {
        &self.nodes_buf[..usize::from(self.num_nodes)]
    }

    /// Returns the minimum required count for each of the 20 canonical amino acids (`Residue as usize`).
    #[inline]
    #[must_use]
    pub const fn required_aa_counts(&self) -> &[u8; 20] {
        &self.required_aa_counts
    }

    /// **Stage 1 (`~50 ns` / chain, Zero `NeRF` Math)**:
    /// Checks whether `residues` (unpacked from `.p3d` Section 3 5-bit packed sequence) satisfies
    /// all anchored 1-based residue positions and minimum canonical amino-acid multiplicities.
    #[inline]
    #[must_use]
    pub fn matches_stage1_residues(&self, residues: &[Residue], span_start_0based: u16) -> bool {
        self.matches_stage1_residues_with_gaps(residues, span_start_0based, &[])
    }

    /// Polymer-gap-aware Stage-1 residue prefilter (`INV-P3D-GAP-RUN-BIJECTION-4`).
    #[inline]
    #[must_use]
    pub fn matches_stage1_residues_with_gaps(
        &self,
        residues: &[Residue],
        span_start_0based: u16,
        gap_runs: &[PolymerGapRun],
    ) -> bool {
        if usize::from(self.total_required_aa) > residues.len()
            || u16::try_from(residues.len()).is_err()
        {
            return false;
        }
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, residues.len());
        let gap_runs = canon_gaps.as_ref();

        let nodes = self.nodes();
        for node in nodes {
            if let Some(pos_1based) = node.pos_1based {
                let p1 = usize::from(pos_1based.get());
                let Some(rel_range) = translate_canonical_1based_exact(
                    span_start_0based,
                    residues.len(),
                    gap_runs,
                    p1,
                    p1,
                ) else {
                    return false;
                };
                if residues.get(rel_range.start) != Some(&node.residue) {
                    return false;
                }
            }
        }

        if self.all_nodes_anchored {
            return true;
        }

        let mut remaining = self.total_required_aa;
        let mut counts = [0u8; 20];
        for &r in residues {
            let idx = r as usize;
            if idx < 20 {
                let req = self.required_aa_counts[idx];
                if counts[idx] < req {
                    counts[idx] += 1;
                    remaining -= 1;
                    if remaining == 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// **Stage 2 (`~2.2–15 µs` / chain)**:
    /// Verifies whether there exists an assignment of pairwise-distinct residue positions in `atoms`
    /// satisfying all pairwise squared-distance bounds `[d_min^2, d_max^2]`.
    #[must_use]
    pub fn matches_stage2_atoms(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        span_start_0based: u16,
    ) -> bool {
        self.matches_stage2_atoms_with_gaps(residues, atoms, span_start_0based, &[])
    }

    /// Polymer-gap-aware variant of [`Self::matches_stage2_atoms`].
    #[must_use]
    pub fn matches_stage2_atoms_with_gaps(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        span_start_0based: u16,
        gap_runs: &[PolymerGapRun],
    ) -> bool {
        let len = residues.len().min(atoms.len()).min(usize::from(u16::MAX));
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, len);
        let gap_runs = canon_gaps.as_ref();
        let mut cands = CandidateTable::default();
        if !self.collect_candidates(&residues[..len], span_start_0based, gap_runs, &mut cands) {
            return false;
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_atoms(cands.slice(), atoms);
        self.solve_with_coords(&cands, coords.slice()).is_some()
    }

    /// **Stage 2 Active-Block `NeRF` Evaluator (`INV-3D-CONSTELLATION-ACTIVE-ANCHOR-BLOCKS-2`)**:
    /// Collects candidate residue positions on `residues` first and reconstructs only the active
    /// 25-residue `ANCHOR_STRIDE` blocks of `frame` (starting at `frame_offset` in `frame`) needed
    /// to evaluate all pairwise distance bounds.
    pub fn matches_stage2_frame(
        &self,
        residues: &[Residue],
        frame: &AnchoredTorsionFrame,
        frame_offset: usize,
        span_start_0based: u16,
    ) -> anyhow::Result<bool> {
        let sub_end = frame_offset.saturating_add(residues.len());
        if sub_end > frame.len() {
            anyhow::bail!(
                "Residue slice {frame_offset}..{sub_end} exceeds frame len {}",
                frame.len()
            );
        }
        let len = residues.len().min(usize::from(u16::MAX));
        let canon_frame_gaps = canonicalize_polymer_gap_runs(&frame.gap_runs, frame.len());
        let rebased_gaps;
        let active_gaps: &[PolymerGapRun] = if frame_offset == 0 && sub_end == frame.len() {
            canon_frame_gaps.as_ref()
        } else {
            rebased_gaps = rebase_subslice_gaps(canon_frame_gaps.as_ref(), frame_offset, sub_end);
            &rebased_gaps
        };
        let mut cands = CandidateTable::default();
        if !self.collect_candidates(&residues[..len], span_start_0based, active_gaps, &mut cands) {
            return Ok(false);
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_frame(&residues[..len], frame, frame_offset, cands.slice())?;
        Ok(self.solve_with_coords(&cands, coords.slice()).is_some())
    }

    /// **Stage 2 with Detailed Measurements**:
    /// Finds the first valid assignment of pairwise-distinct residue positions satisfying all
    /// [`DistanceConstraintSpec`]s and returns the measured [`ConstellationConstraintMatchDto`] list.
    #[must_use]
    pub fn evaluate_stage2_match(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        span_start_0based: u16,
    ) -> Option<Vec<ConstellationConstraintMatchDto>> {
        self.evaluate_stage2_match_with_gaps(residues, atoms, span_start_0based, &[])
    }

    /// Polymer-gap-aware variant of [`Self::evaluate_stage2_match`].
    #[must_use]
    pub fn evaluate_stage2_match_with_gaps(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        span_start_0based: u16,
        gap_runs: &[PolymerGapRun],
    ) -> Option<Vec<ConstellationConstraintMatchDto>> {
        let len = residues.len().min(atoms.len()).min(usize::from(u16::MAX));
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, len);
        let gap_runs = canon_gaps.as_ref();
        let mut cands = CandidateTable::default();
        if !self.collect_candidates(&residues[..len], span_start_0based, gap_runs, &mut cands) {
            return None;
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_atoms(cands.slice(), atoms);
        let (assigned_pos, assigned_cand_idx) = self.solve_with_coords(&cands, coords.slice())?;
        Some(self.build_match_dtos(
            &assigned_pos,
            &assigned_cand_idx,
            coords.slice(),
            span_start_0based,
            gap_runs,
        ))
    }

    /// **Stage 2 Active-Block `NeRF` Evaluator with Detailed Measurements**:
    /// Reconstructs only the active 25-residue `ANCHOR_STRIDE` blocks of `frame` containing candidate
    /// residues and returns the measured [`ConstellationConstraintMatchDto`] list on a match.
    pub fn evaluate_stage2_frame(
        &self,
        residues: &[Residue],
        frame: &AnchoredTorsionFrame,
        frame_offset: usize,
        span_start_0based: u16,
    ) -> anyhow::Result<Option<Vec<ConstellationConstraintMatchDto>>> {
        let sub_end = frame_offset.saturating_add(residues.len());
        if sub_end > frame.len() {
            anyhow::bail!(
                "Residue slice {frame_offset}..{sub_end} exceeds frame len {}",
                frame.len()
            );
        }
        let len = residues.len().min(usize::from(u16::MAX));
        let canon_frame_gaps = canonicalize_polymer_gap_runs(&frame.gap_runs, frame.len());
        let rebased_gaps;
        let active_gaps: &[PolymerGapRun] = if frame_offset == 0 && sub_end == frame.len() {
            canon_frame_gaps.as_ref()
        } else {
            rebased_gaps = rebase_subslice_gaps(canon_frame_gaps.as_ref(), frame_offset, sub_end);
            &rebased_gaps
        };
        let mut cands = CandidateTable::default();
        if !self.collect_candidates(&residues[..len], span_start_0based, active_gaps, &mut cands) {
            return Ok(None);
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_frame(&residues[..len], frame, frame_offset, cands.slice())?;
        let Some((assigned_pos, assigned_cand_idx)) =
            self.solve_with_coords(&cands, coords.slice())
        else {
            return Ok(None);
        };
        Ok(Some(self.build_match_dtos(
            &assigned_pos,
            &assigned_cand_idx,
            coords.slice(),
            span_start_0based,
            active_gaps,
        )))
    }

    fn build_match_dtos(
        &self,
        assigned_pos: &[u16; MAX_CONSTELLATION_NODES],
        assigned_cand_idx: &[usize; MAX_CONSTELLATION_NODES],
        cand_ca_cb: &[[[f32; 3]; 2]],
        span_start_0based: u16,
        gap_runs: &[PolymerGapRun],
    ) -> Vec<ConstellationConstraintMatchDto> {
        let constraints = self.constraints();
        let mut out = Vec::with_capacity(constraints.len());
        for c in constraints {
            let node_a = usize::from(c.node_a);
            let node_b = usize::from(c.node_b);
            let slot = usize::from(c.atom_anchor == ResidueAtomAnchor::Cb);
            let coord_a = cand_ca_cb[assigned_cand_idx[node_a]][slot];
            let coord_b = cand_ca_cb[assigned_cand_idx[node_b]][slot];
            let dist = dist_sq(coord_a, coord_b).sqrt();
            let dist_rounded = (dist * 1000.0).round() / 1000.0;
            let poly_off_a = u16::try_from(polymer_offset_0based_slice(
                gap_runs,
                usize::from(assigned_pos[node_a]),
            ))
            .unwrap_or(u16::MAX);
            let poly_off_b = u16::try_from(polymer_offset_0based_slice(
                gap_runs,
                usize::from(assigned_pos[node_b]),
            ))
            .unwrap_or(u16::MAX);
            let Some(pos_a_1based) = CanonicalPos1::new(
                poly_off_a
                    .saturating_add(span_start_0based)
                    .saturating_add(1),
            ) else {
                continue;
            };
            let Some(pos_b_1based) = CanonicalPos1::new(
                poly_off_b
                    .saturating_add(span_start_0based)
                    .saturating_add(1),
            ) else {
                continue;
            };
            out.push(ConstellationConstraintMatchDto {
                pos_a_1based,
                res_a: char::from(c.res_a.to_ascii_upper()).to_string(),
                pos_b_1based,
                res_b: char::from(c.res_b.to_ascii_upper()).to_string(),
                atom_anchor: c.atom_anchor.as_str().to_owned(),
                distance_angstroms: dist_rounded,
            });
        }
        out
    }

    fn collect_candidates(
        &self,
        residues: &[Residue],
        span_start_0based: u16,
        gap_runs: &[PolymerGapRun],
        out: &mut CandidateTable,
    ) -> bool {
        let len = residues.len().min(usize::from(u16::MAX));
        let nodes = self.nodes();
        let n_nodes = nodes.len();
        if n_nodes == 0 || len < n_nodes {
            return false;
        }
        if u16::try_from(len).is_err() {
            return false;
        }

        for (v, node) in nodes.iter().enumerate() {
            let start_len = out.len();
            out.offsets[v] = start_len;
            if let Some(pos_1based) = node.pos_1based {
                let p1 = usize::from(pos_1based.get());
                if let Some(rel_range) =
                    translate_canonical_1based_exact(span_start_0based, len, gap_runs, p1, p1)
                    && residues[rel_range.start] == node.residue
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "rel_range.start < len <= u16::MAX"
                    )]
                    out.push(rel_range.start as u16);
                }
            } else if let Some(prev_v) = (0..v)
                .find(|&pv| nodes[pv].pos_1based.is_none() && nodes[pv].residue == node.residue)
            {
                out.copy_node_range(prev_v);
            } else {
                let target_aa = node.residue;
                for (idx, &r) in residues[..len].iter().enumerate() {
                    if r == target_aa {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "idx < len <= u16::MAX"
                        )]
                        out.push(idx as u16);
                    }
                }
            }
            if out.len() == start_len {
                return false;
            }
        }
        out.offsets[n_nodes] = out.len();
        true
    }

    fn solve_with_coords(
        &self,
        cands: &CandidateTable,
        cand_ca_cb: &[[[f32; 3]; 2]],
    ) -> Option<(
        [u16; MAX_CONSTELLATION_NODES],
        [usize; MAX_CONSTELLATION_NODES],
    )> {
        let n_nodes = self.nodes().len();
        let mut node_order = [0u8; MAX_CONSTELLATION_NODES];
        for (i, slot) in node_order[..n_nodes].iter_mut().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "n_nodes <= 12")]
            {
                *slot = i as u8;
            }
        }
        node_order[..n_nodes].sort_unstable_by_key(|&v| {
            let vi = usize::from(v);
            cands.offsets[vi + 1] - cands.offsets[vi]
        });

        let mut inv_order = [0u8; MAX_CONSTELLATION_NODES];
        for (d, &v) in node_order[..n_nodes].iter().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "n_nodes <= 12")]
            {
                inv_order[usize::from(v)] = d as u8;
            }
        }

        let mut depth_edge_offsets = [0u8; MAX_CONSTELLATION_NODES + 1];
        let mut depth_edges = [DepthIncidentEdge::default(); MAX_CONSTELLATION_CONSTRAINTS];
        let mut edge_count = 0usize;
        for d in 0..n_nodes {
            #[expect(clippy::cast_possible_truncation, reason = "edge_count <= 6")]
            {
                depth_edge_offsets[d] = edge_count as u8;
            }
            let v = node_order[d];
            for c in self.constraints() {
                let prev_opt = if c.node_a == v && usize::from(inv_order[usize::from(c.node_b)]) < d
                {
                    Some(c.node_b)
                } else if c.node_b == v && usize::from(inv_order[usize::from(c.node_a)]) < d {
                    Some(c.node_a)
                } else {
                    None
                };
                if let Some(prev_node) = prev_opt {
                    depth_edges[edge_count] = DepthIncidentEdge {
                        prev_node,
                        anchor_slot: u8::from(c.atom_anchor == ResidueAtomAnchor::Cb),
                        min_dist_sq: c.min_dist_sq,
                        max_dist_sq: c.max_dist_sq,
                    };
                    edge_count += 1;
                }
            }
        }
        #[expect(clippy::cast_possible_truncation, reason = "edge_count <= 6")]
        {
            depth_edge_offsets[n_nodes] = edge_count as u8;
        }

        let mut assigned_pos = [u16::MAX; MAX_CONSTELLATION_NODES];
        let mut assigned_cand_idx = [usize::MAX; MAX_CONSTELLATION_NODES];
        let ctx = BacktrackCtx {
            node_order: &node_order[..n_nodes],
            cand_offsets: &cands.offsets,
            cand_flat: cands.slice(),
            cand_ca_cb,
            depth_edge_offsets: &depth_edge_offsets,
            depth_edges: &depth_edges[..edge_count],
        };
        if ctx.search(0, &mut assigned_pos, &mut assigned_cand_idx) {
            Some((assigned_pos, assigned_cand_idx))
        } else {
            None
        }
    }
}

const STACK_CAND_CAP: usize = 128;

#[inline]
fn rebase_subslice_gaps(
    gap_runs: &[PolymerGapRun],
    frame_offset: usize,
    sub_end: usize,
) -> Vec<PolymerGapRun> {
    if gap_runs.is_empty() {
        return Vec::new();
    }
    gap_runs
        .iter()
        .filter_map(|g| {
            let idx = usize::from(g.atom_idx);
            if idx > frame_offset && idx < sub_end {
                u16::try_from(idx - frame_offset)
                    .ok()
                    .map(|rel| PolymerGapRun {
                        atom_idx: rel,
                        missing_residues: g.missing_residues,
                    })
            } else {
                None
            }
        })
        .collect()
}

struct CandidateTable {
    offsets: [usize; MAX_CONSTELLATION_NODES + 1],
    stack: [u16; STACK_CAND_CAP],
    len: usize,
    heap: Vec<u16>,
}

impl Default for CandidateTable {
    #[inline]
    fn default() -> Self {
        Self {
            offsets: [0usize; MAX_CONSTELLATION_NODES + 1],
            stack: [0u16; STACK_CAND_CAP],
            len: 0,
            heap: Vec::new(),
        }
    }
}

impl CandidateTable {
    #[inline]
    fn len(&self) -> usize {
        if self.heap.is_empty() {
            self.len
        } else {
            self.heap.len()
        }
    }

    #[inline]
    fn push(&mut self, pos: u16) {
        if self.heap.is_empty() {
            if self.len < STACK_CAND_CAP {
                self.stack[self.len] = pos;
                self.len += 1;
                return;
            }
            self.heap.reserve(STACK_CAND_CAP * 2);
            self.heap.extend_from_slice(&self.stack[..self.len]);
        }
        self.heap.push(pos);
    }

    #[inline]
    fn copy_node_range(&mut self, prev_v: usize) {
        let start = self.offsets[prev_v];
        let end = self.offsets[prev_v + 1];
        for idx in start..end {
            let val = self.slice()[idx];
            self.push(val);
        }
    }

    #[inline]
    fn slice(&self) -> &[u16] {
        if self.heap.is_empty() {
            &self.stack[..self.len]
        } else {
            &self.heap
        }
    }
}

struct CandidateCoordBuf {
    stack: [[[f32; 3]; 2]; STACK_CAND_CAP],
    len: usize,
    heap: Vec<[[f32; 3]; 2]>,
}

impl Default for CandidateCoordBuf {
    #[inline]
    fn default() -> Self {
        Self {
            stack: [[[0.0f32; 3]; 2]; STACK_CAND_CAP],
            len: 0,
            heap: Vec::new(),
        }
    }
}

impl CandidateCoordBuf {
    #[inline]
    fn alloc_slice(&mut self, n: usize) -> &mut [[[f32; 3]; 2]] {
        self.len = n;
        if n <= STACK_CAND_CAP {
            &mut self.stack[..n]
        } else {
            self.heap.resize(n, [[0.0f32; 3]; 2]);
            &mut self.heap
        }
    }

    #[inline]
    fn populate_from_atoms(&mut self, cand_flat: &[u16], atoms: &[BackboneResidueAtoms]) {
        let out = self.alloc_slice(cand_flat.len());
        for (slot, &pos) in out.iter_mut().zip(cand_flat) {
            let a = &atoms[usize::from(pos)];
            *slot = [a.ca, a.cb];
        }
    }

    #[inline]
    fn populate_from_frame(
        &mut self,
        sub_seq: &[Residue],
        frame: &AnchoredTorsionFrame,
        frame_offset: usize,
        cand_flat: &[u16],
    ) -> anyhow::Result<()> {
        let out = self.alloc_slice(cand_flat.len());
        frame.reconstruct_sparse_ca_cb_into(sub_seq, frame_offset, cand_flat, out)
    }

    #[inline]
    fn slice(&self) -> &[[[f32; 3]; 2]] {
        if self.len <= STACK_CAND_CAP {
            &self.stack[..self.len]
        } else {
            &self.heap
        }
    }
}

#[derive(Copy, Clone, Default)]
struct DepthIncidentEdge {
    prev_node: u8,
    anchor_slot: u8,
    min_dist_sq: f32,
    max_dist_sq: f32,
}

struct BacktrackCtx<'a> {
    node_order: &'a [u8],
    cand_offsets: &'a [usize; MAX_CONSTELLATION_NODES + 1],
    cand_flat: &'a [u16],
    cand_ca_cb: &'a [[[f32; 3]; 2]],
    depth_edge_offsets: &'a [u8; MAX_CONSTELLATION_NODES + 1],
    depth_edges: &'a [DepthIncidentEdge],
}

impl BacktrackCtx<'_> {
    fn search(
        &self,
        depth: usize,
        assigned_pos: &mut [u16; MAX_CONSTELLATION_NODES],
        assigned_cand_idx: &mut [usize; MAX_CONSTELLATION_NODES],
    ) -> bool {
        if depth == self.node_order.len() {
            return true;
        }
        let v = usize::from(self.node_order[depth]);
        let cand_start = self.cand_offsets[v];
        let cand_end = self.cand_offsets[v + 1];
        let edge_start = usize::from(self.depth_edge_offsets[depth]);
        let edge_end = usize::from(self.depth_edge_offsets[depth + 1]);
        let edges = &self.depth_edges[edge_start..edge_end];

        let mut resolved_edges =
            [([0.0f32; 3], 0usize, 0.0f32, 0.0f32); MAX_CONSTELLATION_CONSTRAINTS];
        for (slot_out, e) in resolved_edges[..edges.len()].iter_mut().zip(edges) {
            let prev_cand = assigned_cand_idx[usize::from(e.prev_node)];
            let anchor_slot = usize::from(e.anchor_slot);
            *slot_out = (
                self.cand_ca_cb[prev_cand][anchor_slot],
                anchor_slot,
                e.min_dist_sq,
                e.max_dist_sq,
            );
        }
        let active_edges = &resolved_edges[..edges.len()];

        'cand_loop: for cand_idx in cand_start..cand_end {
            let coords_v = &self.cand_ca_cb[cand_idx];
            for &(coord_u, anchor_slot, min_d2, max_d2) in active_edges {
                let d2 = dist_sq(coords_v[anchor_slot], coord_u);
                if d2 < min_d2 || d2 > max_d2 {
                    continue 'cand_loop;
                }
            }

            let cand_pos = self.cand_flat[cand_idx];
            for &prev_v in &self.node_order[..depth] {
                if assigned_pos[usize::from(prev_v)] == cand_pos {
                    continue 'cand_loop;
                }
            }

            assigned_pos[v] = cand_pos;
            assigned_cand_idx[v] = cand_idx;
            if self.search(depth + 1, assigned_pos, assigned_cand_idx) {
                return true;
            }
            assigned_pos[v] = u16::MAX;
        }
        false
    }
}

fn intern_node(
    nodes_buf: &mut [ConstellationNodeSpec; MAX_CONSTELLATION_NODES],
    num_nodes: &mut usize,
    spec: ConstellationNodeSpec,
) -> u8 {
    for (idx, existing) in nodes_buf[..*num_nodes].iter().enumerate() {
        if *existing == spec {
            #[expect(clippy::cast_possible_truncation, reason = "idx < 12 fits in u8")]
            return idx as u8;
        }
    }
    let idx = *num_nodes;
    nodes_buf[idx] = spec;
    *num_nodes += 1;
    #[expect(clippy::cast_possible_truncation, reason = "idx < 12 fits in u8")]
    {
        idx as u8
    }
}

fn parse_endpoint_token(raw: &str) -> anyhow::Result<ConstellationNodeSpec> {
    let s = raw.trim();
    if s.is_empty() {
        anyhow::bail!("Empty residue endpoint in 3D constellation");
    }
    let bytes = s.as_bytes();

    // Case 1: Leading 1-based sequence position, e.g. `195S` or `57H`
    let mut lead_digits = 0usize;
    while lead_digits < bytes.len() && bytes[lead_digits].is_ascii_digit() {
        lead_digits += 1;
    }
    if lead_digits > 0 {
        let pos_str = &s[..lead_digits];
        let rest = &s[lead_digits..];
        let pos_val: u16 = pos_str.parse().map_err(|_| {
            anyhow::anyhow!("Invalid 1-based residue position '{pos_str}' in '{s}'")
        })?;
        let pos_nz = NonZeroU16::new(pos_val).ok_or_else(|| {
            anyhow::anyhow!("Residue position in '{s}' must be 1-based (>= 1), got 0")
        })?;
        let res = parse_canonical_aa_token(rest, s)?;
        return Ok(ConstellationNodeSpec {
            residue: res,
            pos_1based: Some(pos_nz),
            role_index: 0,
        });
    }

    // Case 2: Trailing role index or position, e.g. `S`, `C1`, `C2`, or `SER`
    let mut trail_digits_start = bytes.len();
    while trail_digits_start > 0 && bytes[trail_digits_start - 1].is_ascii_digit() {
        trail_digits_start -= 1;
    }
    let aa_part = &s[..trail_digits_start];
    let digit_part = &s[trail_digits_start..];
    let res = parse_canonical_aa_token(aa_part, s)?;
    if digit_part.is_empty() {
        return Ok(ConstellationNodeSpec {
            residue: res,
            pos_1based: None,
            role_index: 0,
        });
    }
    let role_num: u16 = digit_part
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid residue role/position '{digit_part}' in '{s}'"))?;
    // Single-digit 1..=9 after a residue code (e.g. C1, C2) acts as an unanchored role index;
    // larger numbers (e.g. Ser195 / S195) are treated as 1-based sequence positions.
    if digit_part.len() == 1 && (1..=9).contains(&role_num) {
        #[expect(clippy::cast_possible_truncation, reason = "role_num in 1..=9")]
        Ok(ConstellationNodeSpec {
            residue: res,
            pos_1based: None,
            role_index: role_num as u8,
        })
    } else {
        let pos_nz = NonZeroU16::new(role_num).ok_or_else(|| {
            anyhow::anyhow!("Residue position in '{s}' must be 1-based (>= 1), got 0")
        })?;
        Ok(ConstellationNodeSpec {
            residue: res,
            pos_1based: Some(pos_nz),
            role_index: 0,
        })
    }
}

fn parse_canonical_aa_token(aa_str: &str, full_token: &str) -> anyhow::Result<Residue> {
    let trimmed = aa_str.trim();
    let res_opt = if trimmed.len() == 1 {
        Residue::from_ascii(trimmed.as_bytes()[0])
    } else if trimmed.len() == 3 {
        crate::pdb_ingest::parse_three_letter_residue(trimmed)
    } else {
        None
    };
    let Some(res) = res_opt else {
        anyhow::bail!(
            "Invalid amino acid '{trimmed}' in constellation token '{full_token}' (expected 1-letter canonical AA code A..Y)"
        );
    };
    if (res as usize) >= 20 {
        anyhow::bail!(
            "Non-canonical amino acid '{trimmed}' in constellation token '{full_token}' (expected one of the 20 standard amino acids ACDEFGHIKLMNPQRSTVWY)"
        );
    }
    Ok(res)
}

fn parse_distance_and_anchor(raw: &str) -> anyhow::Result<(&str, ResidueAtomAnchor)> {
    if let Some((dist_str, anchor_str)) = raw.rsplit_once('@') {
        let anchor = match anchor_str.trim().to_ascii_uppercase().as_str() {
            "CA" | "C_ALPHA" | "CALPHA" => ResidueAtomAnchor::Ca,
            "CB" | "C_BETA" | "CBETA" => ResidueAtomAnchor::Cb,
            other => anyhow::bail!(
                "Invalid atom anchor '@{other}' in 3D constellation (expected '@CA' or '@CB')"
            ),
        };
        Ok((dist_str.trim(), anchor))
    } else {
        Ok((raw, ResidueAtomAnchor::Cb))
    }
}

fn parse_distance_bounds(dist_str: &str, clause: &str) -> anyhow::Result<(f32, f32)> {
    let (lo_str, hi_str) = dist_str.split_once("..").ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid distance range '{dist_str}' in '{clause}': expected '<min>..<max>' in Ångströms (e.g. '2.5..5.5')"
        )
    })?;
    let hi_clean = hi_str.strip_prefix('=').unwrap_or(hi_str).trim();
    let lo: f32 = lo_str.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid minimum distance '{lo_str}' in constellation clause '{clause}'")
    })?;
    let hi: f32 = hi_clean.parse().map_err(|_| {
        anyhow::anyhow!("Invalid maximum distance '{hi_str}' in constellation clause '{clause}'")
    })?;
    if !lo.is_finite()
        || !hi.is_finite()
        || lo < 0.0
        || hi < lo
        || hi > MAX_CONSTELLATION_DIST_ANGSTROM
    {
        anyhow::bail!(
            "Invalid distance bounds {lo}..{hi} Å in '{clause}' (require 0.0 <= min <= max <= {MAX_CONSTELLATION_DIST_ANGSTROM:.1} Å)"
        );
    }
    Ok((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::synthesize_ideal_backbone;

    #[test]
    fn test_constellation_parse_and_two_stage_matching() {
        let spec = ConstellationSpec::parse("S-H:2.5..12.0, H-D:2.5..12.0").unwrap();
        assert_eq!(spec.constraints().len(), 2);
        assert_eq!(spec.nodes().len(), 3);
        assert_eq!(spec.required_aa_counts()[Residue::S as usize], 1);
        assert_eq!(spec.required_aa_counts()[Residue::H as usize], 1);
        assert_eq!(spec.required_aa_counts()[Residue::D as usize], 1);

        // Chain missing 'D' fails Stage 1 immediately
        let seq_no_d = [Residue::A, Residue::S, Residue::H, Residue::A];
        assert!(!spec.matches_stage1_residues(&seq_no_d, 0));

        // Chain with S, H, D adjacent passes Stage 1 and Stage 2
        let seq_triad = [Residue::A, Residue::S, Residue::H, Residue::D, Residue::G];
        assert!(spec.matches_stage1_residues(&seq_triad, 0));
        let angles_triad = vec![(-1.05, -0.78, core::f32::consts::PI); seq_triad.len()];
        let atoms = synthesize_ideal_backbone(&seq_triad, &angles_triad);
        assert!(spec.matches_stage2_atoms(&seq_triad, &atoms, 0));
        let details = spec.evaluate_stage2_match(&seq_triad, &atoms, 0).unwrap();
        assert_eq!(details.len(), 2);
        assert_eq!(details[0].pos_a_1based.get(), 2);
        assert_eq!(details[0].pos_b_1based.get(), 3);
        assert_eq!(details[1].pos_a_1based.get(), 3);
        assert_eq!(details[1].pos_b_1based.get(), 4);

        // Anchored specification at wrong positions fails Stage 1
        let anchored_wrong = ConstellationSpec::parse("4S-3H:2.5..12.0, 3H-5D:2.5..12.0").unwrap();
        assert!(!anchored_wrong.matches_stage1_residues(&seq_triad, 0));

        // Anchored specification at exact 1-based positions passes Stage 1 and Stage 2
        let anchored_ok =
            ConstellationSpec::parse("2S-3H:2.5..12.0@CB, 3H-4D:2.5..12.0@CA").unwrap();
        assert!(anchored_ok.matches_stage1_residues(&seq_triad, 0));
        assert!(anchored_ok.matches_stage2_atoms(&seq_triad, &atoms, 0));
    }

    #[test]
    fn test_self_edge_requires_two_distinct_residues() {
        let spec = ConstellationSpec::parse("C-C:2.0..15.0@CB").unwrap();
        assert_eq!(spec.nodes().len(), 2);
        assert_eq!(spec.required_aa_counts()[Residue::C as usize], 2);

        let one_cys = [Residue::A, Residue::C, Residue::G];
        assert!(!spec.matches_stage1_residues(&one_cys, 0));

        let two_cys = [Residue::A, Residue::C, Residue::G, Residue::C, Residue::A];
        assert!(spec.matches_stage1_residues(&two_cys, 0));
        let angles_cys = vec![(-1.05, -0.78, core::f32::consts::PI); two_cys.len()];
        let atoms = synthesize_ideal_backbone(&two_cys, &angles_cys);
        assert!(spec.matches_stage2_atoms(&two_cys, &atoms, 0));
    }

    #[test]
    fn test_stage2_frame_active_blocks_bit_exact_with_full_and_sliced_chains() {
        let len = 180usize;
        let mut seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
        // Place a catalytic triad and a Glycine @CB edge inside block 3 (residues 75..100)
        seq[82] = Residue::S;
        seq[83] = Residue::H;
        seq[84] = Residue::D;
        seq[85] = Residue::G;
        let angles: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "test length <= 180 fits in f32")]
                let fi = i as f32;
                (
                    -1.05 + (fi * 0.02).sin() * 0.1,
                    -0.78 + (fi * 0.02).cos() * 0.1,
                    core::f32::consts::PI,
                )
            })
            .collect();
        let ideal_atoms = synthesize_ideal_backbone(&seq, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&seq, &ideal_atoms, None).unwrap();
        let full_atoms = frame.reconstruct_full(&seq).unwrap();

        for raw_spec in [
            "S-H:2.0..9.0@CB, H-D:2.0..9.0@CA, D-G:2.0..9.0@CB",
            "83S-84H:2.0..9.0@CB, 84H-85D:2.0..9.0@CB",
            "W-C:1.0..2.0@CB",
        ] {
            let spec = ConstellationSpec::parse(raw_spec).unwrap();
            let m_atoms = spec.matches_stage2_atoms(&seq, &full_atoms, 0);
            let m_frame = spec.matches_stage2_frame(&seq, &frame, 0, 0).unwrap();
            assert_eq!(m_atoms, m_frame);

            let dto_atoms = spec.evaluate_stage2_match(&seq, &full_atoms, 0);
            let dto_frame = spec.evaluate_stage2_frame(&seq, &frame, 0, 0).unwrap();
            assert_eq!(dto_atoms, dto_frame);

            // Domain sub-slice s0..e0 = 33..140 crossing multiple 25-residue anchor boundaries
            let s0 = 33usize;
            let e0 = 140usize;
            let sub_seq = &seq[s0..e0];
            let sub_atoms = frame.reconstruct_segment(&seq, s0..e0).unwrap();
            #[expect(clippy::cast_possible_truncation, reason = "s0 == 33 fits in u16")]
            let span_start = s0 as u16;
            let m_sub_atoms = spec.matches_stage2_atoms(sub_seq, &sub_atoms, span_start);
            let m_sub_frame = spec
                .matches_stage2_frame(sub_seq, &frame, s0, span_start)
                .unwrap();
            assert_eq!(m_sub_atoms, m_sub_frame);

            let dto_sub_atoms = spec.evaluate_stage2_match(sub_seq, &sub_atoms, span_start);
            let dto_sub_frame = spec
                .evaluate_stage2_frame(sub_seq, &frame, s0, span_start)
                .unwrap();
            assert_eq!(dto_sub_atoms, dto_sub_frame);
        }

        // INV-CONSTELLATION-CANONICAL-FRAME-1: On sub_seq (s0 = 33, triad at slice 49..=51 -> canonical 83..=85),
        // canonical 83S-84H-85D matches and reports 83..=85, whereas slice-relative 50S-51H-52D is rejected
        // (even if canonical positions 50..=52 inside sub_seq[16..=18] do not harbor S-H-D, and never mixes frames).
        let s0 = 33usize;
        let e0 = 140usize;
        let sub_seq = &seq[s0..e0];
        let sub_atoms = frame.reconstruct_segment(&seq, s0..e0).unwrap();
        let canonical_spec =
            ConstellationSpec::parse("83S-84H:2.0..9.0@CB, 84H-85D:2.0..9.0@CB").unwrap();
        assert!(canonical_spec.matches_stage1_residues(sub_seq, 33));
        let canonical_dtos = canonical_spec
            .evaluate_stage2_match(sub_seq, &sub_atoms, 33)
            .expect("canonical anchor coordinates match sub-chain slice");
        assert_eq!(canonical_dtos[0].pos_a_1based.get(), 83);
        assert_eq!(canonical_dtos[0].pos_b_1based.get(), 84);
        assert_eq!(canonical_dtos[1].pos_a_1based.get(), 84);
        assert_eq!(canonical_dtos[1].pos_b_1based.get(), 85);

        let slice_relative_spec =
            ConstellationSpec::parse("50S-51H:2.0..9.0@CB, 51H-52D:2.0..9.0@CB").unwrap();
        assert!(!slice_relative_spec.matches_stage1_residues(sub_seq, 33));
        assert!(!slice_relative_spec.matches_stage2_atoms(sub_seq, &sub_atoms, 33));
        assert!(
            !slice_relative_spec
                .matches_stage2_frame(sub_seq, &frame, s0, 33)
                .unwrap()
        );

        let mixed_frame_spec = ConstellationSpec::parse("50S-84H:2.0..9.0@CB").unwrap();
        assert!(!mixed_frame_spec.matches_stage1_residues(sub_seq, 33));
        assert!(!mixed_frame_spec.matches_stage2_atoms(sub_seq, &sub_atoms, 33));

        let underflow_spec = ConstellationSpec::parse("10S-84H:2.0..9.0@CB").unwrap();
        assert!(!underflow_spec.matches_stage1_residues(sub_seq, 33));
        assert!(!underflow_spec.matches_stage2_atoms(sub_seq, &sub_atoms, 33));
    }

    #[test]
    fn test_constellation_role_unambiguity_self_edges_and_duplicate_edges() {
        // 1. Anchored & role-numbered self-edges rejected immediately
        assert!(ConstellationSpec::parse("94H-94H:2.5..5.5").is_err());
        let self_role_err = ConstellationSpec::parse("H1-H1:2.5..5.5")
            .unwrap_err()
            .to_string();
        assert!(
            self_role_err.contains("H1-H2"),
            "expected actionable self-edge role hint, got: {self_role_err}"
        );

        // 2. Single-clause unnumbered homotypic shorthand remains valid (`C#0 - C#1`)
        let cys_pair = ConstellationSpec::parse("C-C:3.0..6.5").unwrap();
        assert_eq!(cys_pair.nodes().len(), 2);
        assert_eq!(cys_pair.constraints().len(), 1);

        // 3. Multi-clause unnumbered homotypic clauses sharing an AA with another clause are rejected
        for ambiguous in [
            "H-H:2.5..5.5, H-H:2.5..5.5",
            "C-C:3.0..6.5, C-H:2.5..5.5",
            "C-H:2.5..5.5, C-C:3.0..6.5",
        ] {
            let err = ConstellationSpec::parse(ambiguous).unwrap_err().to_string();
            assert!(
                err.contains("explicit role indices"),
                "expected role-index hint for '{ambiguous}', got: {err}"
            );
        }

        // 4. Mixing unnumbered R and role-numbered R1/R2 for the same AA is rejected
        assert!(ConstellationSpec::parse("C-H:2.5..5.5, C1-D:2.5..5.0").is_err());
        assert!(ConstellationSpec::parse("H1-D:2.5..5.0, S-H:2.5..5.5").is_err());

        // 5. Duplicate undirected edges across clauses are rejected
        assert!(ConstellationSpec::parse("H1-H2:2.5..5.5, H2-H1:3.0..6.0").is_err());
        assert!(ConstellationSpec::parse("S-H:2.5..5.5, H-S:2.5..5.0").is_err());

        // 6. Unnumbered heterotypic shared-node triads & explicit role-numbered motifs succeed
        let triad = ConstellationSpec::parse("S-H:2.5..5.5, H-D:2.5..5.0").unwrap();
        assert_eq!(triad.nodes().len(), 3);
        assert_eq!(triad.constraints().len(), 2);

        let zn_site =
            ConstellationSpec::parse("H1-H2:5.0..7.5, H1-H3:5.0..8.5, H2-E:2.5..5.5").unwrap();
        assert_eq!(zn_site.nodes().len(), 4);
        assert_eq!(zn_site.constraints().len(), 3);
    }
}
