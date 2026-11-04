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

use crate::nerf::{BackboneResidueAtoms, dist_sq};
use core::num::NonZeroU16;
use pvault_core::types::Residue;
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

impl ConstellationNodeSpec {
    #[inline]
    fn matches_pos(self, idx_0based: usize, span_start_0based: u16) -> bool {
        let Some(target_1based) = self.pos_1based else {
            return true;
        };
        let target_0based = usize::from(target_1based.get() - 1);
        idx_0based == target_0based
            || (span_start_0based > 0
                && idx_0based.saturating_add(usize::from(span_start_0based)) == target_0based)
    }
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
pub struct ConstellationConstraintMatchDto {
    /// 1-based chain residue position for endpoint A.
    pub pos_a_1based: u16,
    /// Single-letter amino acid code for endpoint A.
    pub res_a: String,
    /// 1-based chain residue position for endpoint B.
    pub pos_b_1based: u16,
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
            let mut node_spec_b = parse_endpoint_token(raw_b.trim())?;

            // If both endpoints on the same edge are identical unanchored/same-role tokens (e.g. `C-C`),
            // assign distinct role indices so they match two distinct residues in the chain.
            if node_spec_a == node_spec_b {
                if node_spec_a.pos_1based.is_some() {
                    anyhow::bail!(
                        "Self-distance constraint '{pair_part}' in '{item}' references the same anchored position twice"
                    );
                }
                node_spec_b.role_index = node_spec_a.role_index.saturating_add(1);
            }

            let (dist_part, atom_anchor) = parse_distance_and_anchor(dist_and_anchor_part.trim())?;
            let (min_dist, max_dist) = parse_distance_bounds(dist_part, item)?;

            let idx_a = intern_node(&mut nodes_buf, &mut num_nodes, node_spec_a);
            let idx_b = intern_node(&mut nodes_buf, &mut num_nodes, node_spec_b);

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
        if usize::from(self.total_required_aa) > residues.len() {
            return false;
        }

        let nodes = self.nodes();
        for node in nodes {
            if let Some(pos_1based) = node.pos_1based {
                let target_0based = usize::from(pos_1based.get() - 1);
                let direct_ok = residues.get(target_0based) == Some(&node.residue);
                let span_ok = span_start_0based > 0
                    && target_0based >= usize::from(span_start_0based)
                    && residues.get(target_0based - usize::from(span_start_0based))
                        == Some(&node.residue);
                if !direct_ok && !span_ok {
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
        self.solve_assignment(residues, atoms, span_start_0based)
            .is_some()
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
        let assigned = self.solve_assignment(residues, atoms, span_start_0based)?;
        let constraints = self.constraints();
        let mut out = Vec::with_capacity(constraints.len());
        for c in constraints {
            let idx_a = usize::from(assigned[usize::from(c.node_a)]);
            let idx_b = usize::from(assigned[usize::from(c.node_b)]);
            let coord_a = c.atom_anchor.select_xyz(&atoms[idx_a]);
            let coord_b = c.atom_anchor.select_xyz(&atoms[idx_b]);
            let dist = dist_sq(coord_a, coord_b).sqrt();
            let dist_rounded = (dist * 1000.0).round() / 1000.0;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "chain length <= 65535 fits in u16"
            )]
            let pos_a_1based = (idx_a as u16)
                .saturating_add(span_start_0based)
                .saturating_add(1);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "chain length <= 65535 fits in u16"
            )]
            let pos_b_1based = (idx_b as u16)
                .saturating_add(span_start_0based)
                .saturating_add(1);
            out.push(ConstellationConstraintMatchDto {
                pos_a_1based,
                res_a: char::from(c.res_a.to_ascii_upper()).to_string(),
                pos_b_1based,
                res_b: char::from(c.res_b.to_ascii_upper()).to_string(),
                atom_anchor: c.atom_anchor.as_str().to_owned(),
                distance_angstroms: dist_rounded,
            });
        }
        Some(out)
    }

    fn solve_assignment(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        span_start_0based: u16,
    ) -> Option<[u16; MAX_CONSTELLATION_NODES]> {
        let len = residues.len().min(atoms.len()).min(usize::from(u16::MAX));
        let nodes = self.nodes();
        let n_nodes = nodes.len();
        if n_nodes == 0 || len < n_nodes {
            return None;
        }

        // Collect candidate 0-based residue positions for each node in a flat CSR buffer.
        let mut cand_offsets = [0usize; MAX_CONSTELLATION_NODES + 1];
        let mut cand_flat: Vec<u16> = Vec::with_capacity(n_nodes * 16);
        for (v, node) in nodes.iter().enumerate() {
            cand_offsets[v] = cand_flat.len();
            if let Some(pos_1based) = node.pos_1based {
                let target_0based = usize::from(pos_1based.get() - 1);
                if target_0based < len && residues[target_0based] == node.residue {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "target_0based < len <= u16::MAX"
                    )]
                    cand_flat.push(target_0based as u16);
                }
                if span_start_0based > 0 && target_0based >= usize::from(span_start_0based) {
                    let rel = target_0based - usize::from(span_start_0based);
                    if rel < len && rel != target_0based && residues[rel] == node.residue {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "rel < len <= u16::MAX"
                        )]
                        cand_flat.push(rel as u16);
                    }
                }
            } else {
                for (idx, &r) in residues[..len].iter().enumerate() {
                    if r == node.residue && node.matches_pos(idx, span_start_0based) {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "idx < len <= u16::MAX"
                        )]
                        cand_flat.push(idx as u16);
                    }
                }
            }
            if cand_flat.len() == cand_offsets[v] {
                return None;
            }
        }
        cand_offsets[n_nodes] = cand_flat.len();

        // Order nodes by ascending candidate count so anchored and rare residues bind first.
        let mut node_order = [0u8; MAX_CONSTELLATION_NODES];
        for (i, slot) in node_order[..n_nodes].iter_mut().enumerate() {
            #[expect(clippy::cast_possible_truncation, reason = "n_nodes <= 12")]
            {
                *slot = i as u8;
            }
        }
        node_order[..n_nodes].sort_unstable_by_key(|&v| {
            let vi = usize::from(v);
            cand_offsets[vi + 1] - cand_offsets[vi]
        });

        let mut assigned = [u16::MAX; MAX_CONSTELLATION_NODES];
        let ctx = BacktrackCtx {
            spec: self,
            atoms,
            node_order: &node_order[..n_nodes],
            cand_offsets: &cand_offsets,
            cand_flat: &cand_flat,
        };
        if ctx.search(0, &mut assigned) {
            Some(assigned)
        } else {
            None
        }
    }
}

struct BacktrackCtx<'a> {
    spec: &'a ConstellationSpec,
    atoms: &'a [BackboneResidueAtoms],
    node_order: &'a [u8],
    cand_offsets: &'a [usize; MAX_CONSTELLATION_NODES + 1],
    cand_flat: &'a [u16],
}

impl BacktrackCtx<'_> {
    fn search(&self, depth: usize, assigned: &mut [u16; MAX_CONSTELLATION_NODES]) -> bool {
        if depth == self.node_order.len() {
            return true;
        }
        let v = usize::from(self.node_order[depth]);
        let cands = &self.cand_flat[self.cand_offsets[v]..self.cand_offsets[v + 1]];
        let constraints = self.spec.constraints();

        'cand_loop: for &cand_pos in cands {
            // 1. Enforce pairwise-distinct residue positions across all assigned nodes.
            for &prev_v in &self.node_order[..depth] {
                if assigned[usize::from(prev_v)] == cand_pos {
                    continue 'cand_loop;
                }
            }

            // 2. Check all distance constraints incident to `v` whose other endpoint is already assigned.
            let pos_v = usize::from(cand_pos);
            for c in constraints {
                let (other_node, is_incident) = if usize::from(c.node_a) == v {
                    (usize::from(c.node_b), true)
                } else if usize::from(c.node_b) == v {
                    (usize::from(c.node_a), true)
                } else {
                    (0, false)
                };
                if !is_incident {
                    continue;
                }
                let other_pos = assigned[other_node];
                if other_pos == u16::MAX {
                    continue;
                }
                let coord_v = c.atom_anchor.select_xyz(&self.atoms[pos_v]);
                let coord_u = c
                    .atom_anchor
                    .select_xyz(&self.atoms[usize::from(other_pos)]);
                let d2 = dist_sq(coord_v, coord_u);
                if d2 < c.min_dist_sq || d2 > c.max_dist_sq {
                    continue 'cand_loop;
                }
            }

            assigned[v] = cand_pos;
            if self.search(depth + 1, assigned) {
                return true;
            }
            assigned[v] = u16::MAX;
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
        assert_eq!(details[0].pos_a_1based, 2);
        assert_eq!(details[0].pos_b_1based, 3);
        assert_eq!(details[1].pos_a_1based, 3);
        assert_eq!(details[1].pos_b_1based, 4);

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
}
