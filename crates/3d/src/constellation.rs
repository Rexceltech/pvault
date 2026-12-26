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

use crate::math::{cross, dot, sub};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq};
use core::num::NonZeroU16;
use pvault_core::types::{
    Canonical, CanonicalPos1, PolymerGapRun, Pos1, RawRefSeqSegment, RefSegmentTarget, Residue,
    canonical_pos_1based_for_atom_with_segments, canonicalize_polymer_gap_runs,
    polymer_offset_0based_slice, resolve_target_ref_accession, translate_canonical_1based_exact,
    translate_canonical_pos_1based_with_segments,
};
use serde::{Deserialize, Serialize};

/// Default minimum absolute dimensionless sine of elevation (`0.05` rad ~ `2.87 deg`) required to
/// classify a 4-node constellation tetrad as non-coplanar for $SO(3)$ chirality verification
/// (`INV-LANE1-CONSTELLATION-SO3-6`).
pub const DEFAULT_CHIRAL_MIN_ABS_SIN_ELEVATION: f32 = 0.05;

/// Closed 1-byte $SO(3)$ chirality constraint discriminator for `>= 4`-node 3D constellations
/// (`INV-LANE1-CONSTELLATION-SO3-6`).
///
/// Distinguishes proper rigid superpositions ($SE(3) = \mathbb{R}^3 \rtimes SO(3)$, $\det(R) = +1$)
/// from mirror-image enantiomers ($O(3) \setminus SO(3)$, $\det(R) = -1$) via the signed scalar
/// triple product `((p1 - p0) x (p2 - p0)) . (p3 - p0)`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConstellationChirality {
    /// Distance-only specification without an explicit 3D reference orientation (pure $E(3)$).
    #[default]
    Unconstrained = 0,
    /// Positive right-handed scalar triple product `((p1 - p0) x (p2 - p0)) . (p3 - p0) > 0`.
    RightHanded = 1,
    /// Negative left-handed scalar triple product `((p1 - p0) x (p2 - p0)) . (p3 - p0) < 0`.
    LeftHanded = 2,
}

const _: () = assert!(core::mem::size_of::<ConstellationChirality>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ConstellationChirality>>() == 1);

/// Resolves the canonical 3D anchor coordinate for a constellation residue (`D1-H2`).
///
/// For [`ResidueAtomAnchor::Ca`], returns `atom.ca`. For [`ResidueAtomAnchor::Cb`], evaluates
/// Glycine (`Residue::G`, which lacks a heavy $C_\beta$ sidechain) consistently at `atom.ca`
/// (matching [`AnchoredTorsionFrame::reconstruct_sparse_ca_cb_into`]) and all non-Glycine
/// residues at `atom.cb`.
#[inline]
#[must_use]
pub const fn constellation_anchor_coord(
    residue: Residue,
    atom: &BackboneResidueAtoms,
    anchor: ResidueAtomAnchor,
) -> [f32; 3] {
    match anchor {
        ResidueAtomAnchor::Ca => atom.ca,
        ResidueAtomAnchor::Cb => match residue {
            Residue::G => atom.ca,
            _ => atom.cb,
        },
    }
}

/// Stack-allocated 4-node proper $SO(3)$ handedness constraint (`INV-LANE1-CONSTELLATION-SO3-6`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChiralTetradConstraint {
    /// Four distinct node indices (`0..num_nodes`) defining the oriented tetrahedron `(p0, p1, p2, p3)`.
    pub nodes: [u8; 4],
    /// Atom anchor (`Ca` or `Cb`) evaluated at all 4 nodes.
    pub atom_anchor: ResidueAtomAnchor,
    /// Required $SO(3)$ handedness (`RightHanded` or `LeftHanded`; `Unconstrained` disables gating).
    pub chirality: ConstellationChirality,
    /// Minimum absolute dimensionless elevation sine `|((p1-p0) x (p2-p0)) . (p3-p0)| / (|(p1-p0) x (p2-p0)| * |p3-p0|)`.
    pub min_abs_sin_elevation: f32,
}

impl ChiralTetradConstraint {
    #[inline]
    #[must_use]
    fn signed_sin_elevation(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> Option<f32> {
        let v1 = sub(p1, p0);
        let v2 = sub(p2, p0);
        let v3 = sub(p3, p0);
        let normal = cross(v1, v2);
        let normal_sq = dot(normal, normal);
        let v3_sq = dot(v3, v3);
        if !normal_sq.is_finite() || !v3_sq.is_finite() || normal_sq <= 1e-8 || v3_sq <= 1e-8 {
            return None;
        }
        let sin_elev = dot(normal, v3) / (normal_sq * v3_sq).sqrt();
        sin_elev.is_finite().then_some(sin_elev)
    }

    #[inline]
    #[must_use]
    fn accepts_assignment(
        self,
        assigned_cand_idx: &[usize; MAX_CONSTELLATION_NODES],
        cand_ca_cb: &[[[f32; 3]; 2]],
    ) -> bool {
        if self.chirality == ConstellationChirality::Unconstrained {
            return true;
        }
        let slot = usize::from(self.atom_anchor == ResidueAtomAnchor::Cb);
        let p0 = cand_ca_cb[assigned_cand_idx[usize::from(self.nodes[0])]][slot];
        let p1 = cand_ca_cb[assigned_cand_idx[usize::from(self.nodes[1])]][slot];
        let p2 = cand_ca_cb[assigned_cand_idx[usize::from(self.nodes[2])]][slot];
        let p3 = cand_ca_cb[assigned_cand_idx[usize::from(self.nodes[3])]][slot];
        let Some(sin_elev) = Self::signed_sin_elevation(p0, p1, p2, p3) else {
            return false;
        };
        let min_sin = self.min_abs_sin_elevation.max(0.0);
        match self.chirality {
            ConstellationChirality::Unconstrained => true,
            ConstellationChirality::RightHanded => sin_elev >= min_sin,
            ConstellationChirality::LeftHanded => sin_elev <= -min_sin,
        }
    }
}

/// Closed 1-byte ranking objective selector for multi-match constellation search
/// (`INV-LANE1-CONSTELLATION-SO3-6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstellationRankMode {
    /// Pure geometric fit: mean squared normalized distance residual $\tilde{G} \in [0, 1]$.
    GeometryOnly = 1,
    /// Dimensionless joint conservation + geometry score $\tilde{H} + \tilde{G} \in [0, 2]$,
    /// eliminating continuous-`f32` lexicographical shadowing of geometric fit by tiny entropy noise.
    JointConservationAndGeometry = 2,
}

const _: () = assert!(core::mem::size_of::<ConstellationRankMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ConstellationRankMode>>() == 1);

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
    /// Disambiguating role index (`0` by default, or explicit `1..=9` as in `C#1-C#2`, or auto-incremented on single-edge `C-C`).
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

/// Closed coordinate frame selector for 3D constellation evaluation, unifying linear polymer chains
/// and chimeric multi-segment `PV3DREF1` chains (`INV-PV3DREF1-COORD-SAFETY-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ConstellationEvalFrame<'a> {
    /// Linear single-origin chain (`origin_0based + polymer_offset + 1`).
    Linear { origin_0based: u16 },
    /// Chimeric multi-segment `PV3DREF1` chain targeting a specific reference accession.
    RefSegments {
        ref_segments: &'a [RawRefSeqSegment],
        target: RefSegmentTarget<'a>,
    },
}

impl ConstellationEvalFrame<'_> {
    #[inline]
    #[must_use]
    fn is_atom_included(self, modeled_len: usize, atom_idx: usize) -> bool {
        if atom_idx >= modeled_len {
            return false;
        }
        match self {
            Self::Linear { .. } => true,
            Self::RefSegments {
                ref_segments,
                target,
            } => {
                if ref_segments.is_empty() {
                    return true;
                }
                let Some(key) = resolve_target_ref_accession(ref_segments, target) else {
                    return false;
                };
                ref_segments.iter().any(|seg| {
                    seg.ref_accession == key
                        && usize::from(seg.chain_atom_end) <= modeled_len
                        && atom_idx >= usize::from(seg.chain_atom_start)
                        && atom_idx < usize::from(seg.chain_atom_end)
                })
            }
        }
    }

    #[inline]
    #[must_use]
    fn translate_anchored_pos1(
        self,
        modeled_len: usize,
        gap_runs: &[PolymerGapRun],
        pos_1based: u16,
    ) -> Option<usize> {
        match self {
            Self::Linear { origin_0based } => {
                let p1 = usize::from(pos_1based);
                translate_canonical_1based_exact(origin_0based, modeled_len, gap_runs, p1, p1)
                    .map(|r| r.start)
            }
            Self::RefSegments {
                ref_segments,
                target,
            } => translate_canonical_pos_1based_with_segments(
                0,
                modeled_len,
                gap_runs,
                ref_segments,
                target,
                pos_1based,
            )
            .ok(),
        }
    }

    #[inline]
    #[must_use]
    fn atom_to_canonical_pos1(
        self,
        modeled_len: usize,
        gap_runs: &[PolymerGapRun],
        atom_idx: usize,
    ) -> Option<CanonicalPos1> {
        match self {
            Self::Linear { origin_0based } => {
                let poly_off = u16::try_from(polymer_offset_0based_slice(gap_runs, atom_idx))
                    .unwrap_or(u16::MAX);
                CanonicalPos1::new(poly_off.saturating_add(origin_0based).saturating_add(1))
            }
            Self::RefSegments {
                ref_segments,
                target,
            } => canonical_pos_1based_for_atom_with_segments(
                0,
                modeled_len,
                gap_runs,
                ref_segments,
                target,
                atom_idx,
            )
            .and_then(|p| u16::try_from(p).ok())
            .and_then(CanonicalPos1::new),
        }
    }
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
    /// Optional 4-node proper $SO(3)$ chirality constraint rejecting mirror-image enantiomers.
    chiral_tetrad: Option<ChiralTetradConstraint>,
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
                    "Self-distance constraint '{pair_part}' in '{clause}' references the same role-numbered node twice (use distinct role indices, e.g. '{ch}#1-{ch}#2')"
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
                    "Ambiguous unnumbered homotypic '{ch}-{ch}' in multi-clause 3D constellation '{full_spec}': disambiguate with explicit role indices '#<1..=9>' (e.g. '{ch}#1-{ch}#2:5.0..7.5, {ch}#1-{ch}#3:5.0..8.5' or '{ch}#1-{ch}#2:..., {ch}#3-{ch}#4:...')"
                );
            }
            if self.saw_unnumbered[aa_idx] && self.saw_role_numbered[aa_idx] {
                anyhow::bail!(
                    "Mixed unnumbered '{ch}' and role-numbered '{ch}#1'/'{ch}#2' across clauses in 3D constellation '{full_spec}': number every unanchored '{ch}' role explicitly (e.g. '{ch}#1', '{ch}#2')"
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
    /// - Role-disambiguated multi-residue motif: `"C#1-C#2:2.8..5.0, C#1-H#1:2.8..5.0, H#1-H#2:2.8..5.0"`
    /// - Optional 4-node $SO(3)$ chirality clause: `"S-H:2.5..5.5, H-D:2.5..5.0, S-E:4.0..8.0, CHIRAL(S,H,D,E)=RH@CB"`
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
        let mut chiral_clause: Option<&str> = None;

        for part in split_top_level_clauses(trimmed)? {
            let item = part.trim();
            if item.is_empty() {
                anyhow::bail!("Empty constraint clause in 3D constellation '{trimmed}'");
            }
            if is_chiral_clause(item) {
                if chiral_clause.is_some() {
                    anyhow::bail!(
                        "Duplicate CHIRAL(...) clause in 3D constellation '{trimmed}': at most one 4-node chirality constraint is allowed"
                    );
                }
                chiral_clause = Some(item);
                continue;
            }
            if num_constraints >= MAX_CONSTELLATION_CONSTRAINTS {
                anyhow::bail!(
                    "3D constellation '{trimmed}' exceeds maximum of {MAX_CONSTELLATION_CONSTRAINTS} distance constraints"
                );
            }

            let parsed = parse_distance_constraint_clause(
                item,
                num_constraints,
                &mut nodes_buf,
                &mut num_nodes,
                &mut role_tracker,
            )?;
            constraints_buf[num_constraints] = parsed;
            num_constraints += 1;
        }
        if num_constraints == 0 {
            anyhow::bail!(
                "3D constellation '{trimmed}' requires at least one pairwise distance constraint"
            );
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
        let spec = Self {
            constraints_buf,
            num_constraints: num_constraints as u8,
            nodes_buf,
            num_nodes: num_nodes as u8,
            required_aa_counts,
            total_required_aa,
            all_nodes_anchored,
            chiral_tetrad: None,
        };
        if let Some(clause) = chiral_clause {
            parse_and_attach_chiral_clause(spec, clause)
        } else {
            Ok(spec)
        }
    }

    /// Attaches an explicit 4-node proper $SO(3)$ chirality constraint rejecting mirror-image
    /// ($O(3) \setminus SO(3)$) enantiomers (`INV-LANE1-CONSTELLATION-SO3-6`).
    pub fn with_chiral_tetrad(
        mut self,
        nodes: [u8; 4],
        atom_anchor: ResidueAtomAnchor,
        chirality: ConstellationChirality,
    ) -> anyhow::Result<Self> {
        let n = self.num_nodes;
        if n < 4 {
            anyhow::bail!("Chiral tetrad requires >= 4 constellation nodes (spec has {n} nodes)");
        }
        for (i, &ni) in nodes.iter().enumerate() {
            if ni >= n {
                anyhow::bail!("Chiral tetrad node index {ni} out of range 0..{n}");
            }
            if nodes[..i].contains(&ni) {
                anyhow::bail!("Chiral tetrad contains duplicate node index {ni}");
            }
        }
        self.chiral_tetrad = (chirality != ConstellationChirality::Unconstrained).then_some(
            ChiralTetradConstraint {
                nodes,
                atom_anchor,
                chirality,
                min_abs_sin_elevation: DEFAULT_CHIRAL_MIN_ABS_SIN_ELEVATION,
            },
        );
        Ok(self)
    }

    /// Automatically extracts the maximally non-coplanar 4-node $SO(3)$ chirality constraint from
    /// reference 3D coordinates `node_coords` (one `[f32; 3]` per node in `self.nodes()`).
    ///
    /// Leaves chirality [`ConstellationChirality::Unconstrained`] when `self.nodes().len() < 4`
    /// or all 4-node subsets are coplanar (`|sin_elev| < DEFAULT_CHIRAL_MIN_ABS_SIN_ELEVATION`).
    pub fn with_reference_chirality_from_coords(
        mut self,
        node_coords: &[[f32; 3]],
        atom_anchor: ResidueAtomAnchor,
    ) -> anyhow::Result<Self> {
        let n = self.nodes().len();
        if node_coords.len() != n {
            anyhow::bail!(
                "Reference coordinate count {} != constellation node count {n}",
                node_coords.len()
            );
        }
        if n < 4 {
            self.chiral_tetrad = None;
            return Ok(self);
        }
        let mut best: Option<([u8; 4], f32)> = None;
        for a in 0..n {
            for b in (a + 1)..n {
                for c in (b + 1)..n {
                    for d in (c + 1)..n {
                        if let Some(sin_elev) = ChiralTetradConstraint::signed_sin_elevation(
                            node_coords[a],
                            node_coords[b],
                            node_coords[c],
                            node_coords[d],
                        ) && sin_elev.abs() >= DEFAULT_CHIRAL_MIN_ABS_SIN_ELEVATION
                            && best.is_none_or(|(_, best_s)| sin_elev.abs() > best_s.abs())
                        {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "node indices a,b,c,d < n <= MAX_CONSTELLATION_NODES (12) fit in u8"
                            )]
                            let tuple = [a as u8, b as u8, c as u8, d as u8];
                            best = Some((tuple, sin_elev));
                        }
                    }
                }
            }
        }
        self.chiral_tetrad = best.map(|(nodes, sin_elev)| ChiralTetradConstraint {
            nodes,
            atom_anchor,
            chirality: if sin_elev > 0.0 {
                ConstellationChirality::RightHanded
            } else {
                ConstellationChirality::LeftHanded
            },
            min_abs_sin_elevation: DEFAULT_CHIRAL_MIN_ABS_SIN_ELEVATION,
        });
        Ok(self)
    }

    /// Returns the active [`ChiralTetradConstraint`], if any.
    #[inline]
    #[must_use]
    pub const fn chiral_tetrad(&self) -> Option<ChiralTetradConstraint> {
        self.chiral_tetrad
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
        self.matches_stage1_in_frame(
            residues,
            ConstellationEvalFrame::Linear {
                origin_0based: span_start_0based,
            },
            gap_runs,
        )
    }

    /// Segment-aware and gap-aware Stage-1 residue prefilter (`INV-PV3DREF1-COORD-SAFETY-4`).
    #[inline]
    #[must_use]
    pub fn matches_stage1_in_frame(
        &self,
        residues: &[Residue],
        frame_coord: ConstellationEvalFrame<'_>,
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
                let Some(atom_idx) =
                    frame_coord.translate_anchored_pos1(residues.len(), gap_runs, pos_1based.get())
                else {
                    return false;
                };
                if residues.get(atom_idx) != Some(&node.residue) {
                    return false;
                }
            }
        }

        if self.all_nodes_anchored {
            return true;
        }

        let mut remaining = self.total_required_aa;
        let mut counts = [0u8; 20];
        for (idx_atom, &r) in residues.iter().enumerate() {
            if !frame_coord.is_atom_included(residues.len(), idx_atom) {
                continue;
            }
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
        self.matches_stage2_atoms_in_frame(
            residues,
            atoms,
            ConstellationEvalFrame::Linear {
                origin_0based: span_start_0based,
            },
            gap_runs,
        )
    }

    /// Segment-aware and gap-aware Stage-2 atoms predicate (`INV-PV3DREF1-COORD-SAFETY-4`).
    #[must_use]
    pub fn matches_stage2_atoms_in_frame(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        frame_coord: ConstellationEvalFrame<'_>,
        gap_runs: &[PolymerGapRun],
    ) -> bool {
        let len = residues.len().min(atoms.len()).min(usize::from(u16::MAX));
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, len);
        let gap_runs = canon_gaps.as_ref();
        let mut cands = CandidateTable::default();
        if !self.collect_candidates_in_frame(&residues[..len], frame_coord, gap_runs, &mut cands) {
            return false;
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_atoms(self.nodes(), &cands, atoms);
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
        self.matches_stage2_frame_in_frame(
            residues,
            frame,
            frame_offset,
            ConstellationEvalFrame::Linear {
                origin_0based: span_start_0based,
            },
        )
    }

    /// Segment-aware active-block `NeRF` Stage-2 predicate (`INV-PV3DREF1-COORD-SAFETY-4`).
    pub fn matches_stage2_frame_in_frame(
        &self,
        residues: &[Residue],
        frame: &AnchoredTorsionFrame,
        frame_offset: usize,
        frame_coord: ConstellationEvalFrame<'_>,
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
        if !self.collect_candidates_in_frame(&residues[..len], frame_coord, active_gaps, &mut cands)
        {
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
        self.evaluate_stage2_match_in_frame(
            residues,
            atoms,
            ConstellationEvalFrame::Linear {
                origin_0based: span_start_0based,
            },
            gap_runs,
        )
    }

    /// Segment-aware and gap-aware Stage-2 witness evaluator (`INV-PV3DREF1-COORD-SAFETY-4`).
    #[must_use]
    pub fn evaluate_stage2_match_in_frame(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        frame_coord: ConstellationEvalFrame<'_>,
        gap_runs: &[PolymerGapRun],
    ) -> Option<Vec<ConstellationConstraintMatchDto>> {
        let len = residues.len().min(atoms.len()).min(usize::from(u16::MAX));
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, len);
        let gap_runs = canon_gaps.as_ref();
        let mut cands = CandidateTable::default();
        if !self.collect_candidates_in_frame(&residues[..len], frame_coord, gap_runs, &mut cands) {
            return None;
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_atoms(self.nodes(), &cands, atoms);
        let (assigned_pos, assigned_cand_idx) = self.solve_with_coords(&cands, coords.slice())?;
        Some(self.build_match_dtos_in_frame(
            &assigned_pos,
            &assigned_cand_idx,
            coords.slice(),
            len,
            frame_coord,
            gap_runs,
        ))
    }

    /// Solves this constellation on a reference 3D chain and derives its maximally non-coplanar
    /// 4-node proper $SO(3)$ chirality constraint via [`Self::with_reference_chirality_from_coords`]
    /// (`HA-11`, `INV-LANE1-CONSTELLATION-SO3-6`).
    ///
    /// Returns `Ok(None)` when the reference chain does not match the distance constraints, or
    /// `Ok(Some(spec))` with chirality attached (`Unconstrained` when `nodes.len() < 4` or all
    /// tetrads are coplanar).
    pub fn derive_chiral_from_atoms_in_frame(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        frame_coord: ConstellationEvalFrame<'_>,
        gap_runs: &[PolymerGapRun],
    ) -> anyhow::Result<Option<Self>> {
        let len = residues.len().min(atoms.len()).min(usize::from(u16::MAX));
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, len);
        let gap_runs = canon_gaps.as_ref();
        let mut cands = CandidateTable::default();
        if !self.collect_candidates_in_frame(&residues[..len], frame_coord, gap_runs, &mut cands) {
            return Ok(None);
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_atoms(self.nodes(), &cands, atoms);
        let Some((assigned_pos, _)) = self.solve_with_coords(&cands, coords.slice()) else {
            return Ok(None);
        };
        let n = self.nodes().len();
        let anchor = if self
            .constraints()
            .iter()
            .all(|c| c.atom_anchor == ResidueAtomAnchor::Ca)
        {
            ResidueAtomAnchor::Ca
        } else {
            ResidueAtomAnchor::Cb
        };
        let mut node_coords = [[0.0f32; 3]; MAX_CONSTELLATION_NODES];
        for i in 0..n {
            let atom_idx = usize::from(assigned_pos[i]);
            let (Some(&res), Some(atom)) = (residues.get(atom_idx), atoms.get(atom_idx)) else {
                return Ok(None);
            };
            node_coords[i] = constellation_anchor_coord(res, atom, anchor);
        }
        self.clone()
            .with_reference_chirality_from_coords(&node_coords[..n], anchor)
            .map(Some)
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
        self.evaluate_stage2_frame_in_frame(
            residues,
            frame,
            frame_offset,
            ConstellationEvalFrame::Linear {
                origin_0based: span_start_0based,
            },
        )
    }

    /// Segment-aware active-block `NeRF` Stage-2 witness evaluator (`INV-PV3DREF1-COORD-SAFETY-4`).
    pub fn evaluate_stage2_frame_in_frame(
        &self,
        residues: &[Residue],
        frame: &AnchoredTorsionFrame,
        frame_offset: usize,
        frame_coord: ConstellationEvalFrame<'_>,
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
        if !self.collect_candidates_in_frame(&residues[..len], frame_coord, active_gaps, &mut cands)
        {
            return Ok(None);
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_frame(&residues[..len], frame, frame_offset, cands.slice())?;
        let Some((assigned_pos, assigned_cand_idx)) =
            self.solve_with_coords(&cands, coords.slice())
        else {
            return Ok(None);
        };
        Ok(Some(self.build_match_dtos_in_frame(
            &assigned_pos,
            &assigned_cand_idx,
            coords.slice(),
            len,
            frame_coord,
            active_gaps,
        )))
    }

    /// **Single-Target Ranked Stage 2 Evaluator (`INV-3D-CONSTELLATION-RANKED-SINGLE-1`)**:
    /// Enumerates distinct feasible assignments into an $O(1)$ stack-allocated top-`K` (`1..=3`)
    /// accumulator ranked by (1) lowest mean Shannon entropy when `col_entropies` is provided,
    /// (2) lowest dimensionless normalized interval-midpoint L2 residual, and (3) sorted canonical
    /// residue positions (strictly invariant to clause/node interning order).
    #[must_use]
    pub fn evaluate_stage2_match_ranked_with_gaps(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        span_start_0based: u16,
        gap_runs: &[PolymerGapRun],
        col_entropies: Option<&[f32]>,
        top_k: usize,
    ) -> Vec<Vec<ConstellationConstraintMatchDto>> {
        self.evaluate_stage2_match_ranked_in_frame(
            residues,
            atoms,
            ConstellationEvalFrame::Linear {
                origin_0based: span_start_0based,
            },
            gap_runs,
            col_entropies,
            top_k,
        )
    }

    /// Segment-aware single-target ranked Stage-2 atoms evaluator (`INV-PV3DREF1-COORD-SAFETY-4`).
    #[must_use]
    pub fn evaluate_stage2_match_ranked_in_frame(
        &self,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        frame_coord: ConstellationEvalFrame<'_>,
        gap_runs: &[PolymerGapRun],
        col_entropies: Option<&[f32]>,
        top_k: usize,
    ) -> Vec<Vec<ConstellationConstraintMatchDto>> {
        let len = residues.len().min(atoms.len()).min(usize::from(u16::MAX));
        let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, len);
        let gap_runs = canon_gaps.as_ref();
        let mut cands = CandidateTable::default();
        if !self.collect_candidates_in_frame(&residues[..len], frame_coord, gap_runs, &mut cands) {
            return Vec::new();
        }
        if let Some(ent) = col_entropies {
            cands.sort_nodes_by_entropy(self.nodes().len(), ent);
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_atoms(self.nodes(), &cands, atoms);
        let ranked = self.solve_ranked_with_coords(&cands, coords.slice(), col_entropies, top_k);
        ranked
            .as_slice()
            .iter()
            .map(|entry| {
                self.build_match_dtos_in_frame(
                    &entry.assigned_pos,
                    &entry.assigned_cand_idx,
                    coords.slice(),
                    len,
                    frame_coord,
                    gap_runs,
                )
            })
            .collect()
    }

    /// **Single-Target Ranked Stage 2 Active-Block `NeRF` Evaluator (`INV-3D-CONSTELLATION-RANKED-SINGLE-1`)**:
    /// Sparse active-anchor variant of [`Self::evaluate_stage2_match_ranked_with_gaps`] operating
    /// directly on an [`AnchoredTorsionFrame`].
    pub fn evaluate_stage2_frame_ranked(
        &self,
        residues: &[Residue],
        frame: &AnchoredTorsionFrame,
        frame_offset: usize,
        span_start_0based: u16,
        col_entropies: Option<&[f32]>,
        top_k: usize,
    ) -> anyhow::Result<Vec<Vec<ConstellationConstraintMatchDto>>> {
        self.evaluate_stage2_frame_ranked_in_frame(
            residues,
            frame,
            frame_offset,
            ConstellationEvalFrame::Linear {
                origin_0based: span_start_0based,
            },
            col_entropies,
            top_k,
        )
    }

    /// Segment-aware single-target ranked Stage-2 active-block `NeRF` evaluator (`INV-PV3DREF1-COORD-SAFETY-4`).
    pub fn evaluate_stage2_frame_ranked_in_frame(
        &self,
        residues: &[Residue],
        frame: &AnchoredTorsionFrame,
        frame_offset: usize,
        frame_coord: ConstellationEvalFrame<'_>,
        col_entropies: Option<&[f32]>,
        top_k: usize,
    ) -> anyhow::Result<Vec<Vec<ConstellationConstraintMatchDto>>> {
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
        if !self.collect_candidates_in_frame(&residues[..len], frame_coord, active_gaps, &mut cands)
        {
            return Ok(Vec::new());
        }
        if let Some(ent) = col_entropies {
            cands.sort_nodes_by_entropy(self.nodes().len(), ent);
        }
        let mut coords = CandidateCoordBuf::default();
        coords.populate_from_frame(&residues[..len], frame, frame_offset, cands.slice())?;
        let ranked = self.solve_ranked_with_coords(&cands, coords.slice(), col_entropies, top_k);
        Ok(ranked
            .as_slice()
            .iter()
            .map(|entry| {
                self.build_match_dtos_in_frame(
                    &entry.assigned_pos,
                    &entry.assigned_cand_idx,
                    coords.slice(),
                    len,
                    frame_coord,
                    active_gaps,
                )
            })
            .collect())
    }

    fn build_match_dtos_in_frame(
        &self,
        assigned_pos: &[u16; MAX_CONSTELLATION_NODES],
        assigned_cand_idx: &[usize; MAX_CONSTELLATION_NODES],
        cand_ca_cb: &[[[f32; 3]; 2]],
        modeled_len: usize,
        frame_coord: ConstellationEvalFrame<'_>,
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
            let Some(pos_a_1based) = frame_coord.atom_to_canonical_pos1(
                modeled_len,
                gap_runs,
                usize::from(assigned_pos[node_a]),
            ) else {
                continue;
            };
            let Some(pos_b_1based) = frame_coord.atom_to_canonical_pos1(
                modeled_len,
                gap_runs,
                usize::from(assigned_pos[node_b]),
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

    fn collect_candidates_in_frame(
        &self,
        residues: &[Residue],
        frame_coord: ConstellationEvalFrame<'_>,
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
                if let Some(atom_idx) =
                    frame_coord.translate_anchored_pos1(len, gap_runs, pos_1based.get())
                    && residues.get(atom_idx) == Some(&node.residue)
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "atom_idx < len <= u16::MAX"
                    )]
                    out.push(atom_idx as u16);
                }
            } else if let Some(prev_v) = (0..v)
                .find(|&pv| nodes[pv].pos_1based.is_none() && nodes[pv].residue == node.residue)
            {
                out.copy_node_range(prev_v);
            } else {
                let target_aa = node.residue;
                for (idx, &r) in residues[..len].iter().enumerate() {
                    if r == target_aa && frame_coord.is_atom_included(len, idx) {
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
            chiral_tetrad: self.chiral_tetrad,
        };
        if ctx.search(0, &mut assigned_pos, &mut assigned_cand_idx) {
            Some((assigned_pos, assigned_cand_idx))
        } else {
            None
        }
    }

    fn build_backtrack_plan(&self, cands: &CandidateTable) -> BacktrackPlan {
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
        BacktrackPlan {
            node_order,
            n_nodes,
            depth_edge_offsets,
            depth_edges,
            edge_count,
        }
    }

    fn solve_ranked_with_coords(
        &self,
        cands: &CandidateTable,
        cand_ca_cb: &[[[f32; 3]; 2]],
        col_entropies: Option<&[f32]>,
        top_k: usize,
    ) -> RankedTopKAssignments {
        let plan = self.build_backtrack_plan(cands);
        let ctx = BacktrackCtx {
            node_order: &plan.node_order[..plan.n_nodes],
            cand_offsets: &cands.offsets,
            cand_flat: cands.slice(),
            cand_ca_cb,
            depth_edge_offsets: &plan.depth_edge_offsets,
            depth_edges: &plan.depth_edges[..plan.edge_count],
            chiral_tetrad: self.chiral_tetrad,
        };
        let mut state = RankedSearchState {
            spec: self,
            col_entropies,
            assigned_pos: [u16::MAX; MAX_CONSTELLATION_NODES],
            assigned_cand_idx: [usize::MAX; MAX_CONSTELLATION_NODES],
            remaining_visits: MAX_RANKED_SOLVER_VISITS,
            top_k: RankedTopKAssignments::new(top_k),
        };
        ctx.search_ranked(0, &mut state);
        state.top_k
    }

    fn score_ranked_assignment(
        &self,
        assigned_pos: &[u16; MAX_CONSTELLATION_NODES],
        assigned_cand_idx: &[usize; MAX_CONSTELLATION_NODES],
        cand_ca_cb: &[[[f32; 3]; 2]],
        col_entropies: Option<&[f32]>,
    ) -> RankedAssignment {
        let n_nodes = self.nodes().len();
        let rank_mode = if col_entropies.is_some() {
            ConstellationRankMode::JointConservationAndGeometry
        } else {
            ConstellationRankMode::GeometryOnly
        };
        let mean_entropy = col_entropies.map_or(0.0f32, |ent| {
            if n_nodes == 0 {
                return MAX_SHANNON_ENTROPY_BITS;
            }
            let sum: f32 = assigned_pos[..n_nodes]
                .iter()
                .map(|&pos| finite_node_entropy(ent, pos))
                .sum();
            #[expect(clippy::cast_precision_loss, reason = "n_nodes <= 12 fits in f32")]
            let denom = n_nodes as f32;
            sum / denom
        });

        let mut geom_residual = 0.0f32;
        for c in self.constraints() {
            let slot = usize::from(c.atom_anchor == ResidueAtomAnchor::Cb);
            let ca = cand_ca_cb[assigned_cand_idx[usize::from(c.node_a)]][slot];
            let cb = cand_ca_cb[assigned_cand_idx[usize::from(c.node_b)]][slot];
            let dist = dist_sq(ca, cb).sqrt();
            let mid = f32::midpoint(c.min_dist_angstrom, c.max_dist_angstrom);
            let half_width = (0.5 * (c.max_dist_angstrom - c.min_dist_angstrom))
                .max(RANKED_GEOM_HALF_WIDTH_FLOOR_A);
            let norm = (dist - mid) / half_width;
            geom_residual += norm * norm;
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "constraint count <= MAX_CONSTELLATION_CONSTRAINTS (6) fits in f32"
        )]
        let mean_geom_norm = geom_residual / (self.constraints().len().max(1) as f32);
        let joint_score = match rank_mode {
            ConstellationRankMode::GeometryOnly => mean_geom_norm,
            ConstellationRankMode::JointConservationAndGeometry => {
                (mean_entropy / MAX_SHANNON_ENTROPY_BITS).clamp(0.0, 1.0) + mean_geom_norm
            }
        };

        let mut sorted_pos_key = [u16::MAX; MAX_CONSTELLATION_NODES];
        sorted_pos_key[..n_nodes].copy_from_slice(&assigned_pos[..n_nodes]);
        sorted_pos_key[..n_nodes].sort_unstable();

        RankedAssignment {
            joint_score,
            mean_entropy,
            geom_residual,
            sorted_pos_key,
            assigned_pos: *assigned_pos,
            assigned_cand_idx: *assigned_cand_idx,
        }
    }
}

/// Maximum number of ranked distinct constellation assignments returned by single-target evaluation (`INV-3D-CONSTELLATION-RANKED-SINGLE-1`).
pub const MAX_RANKED_CONSTELLATION_TOP_K: usize = 3;
const MAX_RANKED_SOLVER_VISITS: usize = 8_192;
const RANKED_GEOM_HALF_WIDTH_FLOOR_A: f32 = 1e-3;
const MAX_SHANNON_ENTROPY_BITS: f32 = 4.321_928;

#[inline]
fn finite_node_entropy(col_entropies: &[f32], pos: u16) -> f32 {
    col_entropies
        .get(usize::from(pos))
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(MAX_SHANNON_ENTROPY_BITS)
}

struct BacktrackPlan {
    node_order: [u8; MAX_CONSTELLATION_NODES],
    n_nodes: usize,
    depth_edge_offsets: [u8; MAX_CONSTELLATION_NODES + 1],
    depth_edges: [DepthIncidentEdge; MAX_CONSTELLATION_CONSTRAINTS],
    edge_count: usize,
}

#[derive(Copy, Clone)]
struct RankedAssignment {
    joint_score: f32,
    mean_entropy: f32,
    geom_residual: f32,
    sorted_pos_key: [u16; MAX_CONSTELLATION_NODES],
    assigned_pos: [u16; MAX_CONSTELLATION_NODES],
    assigned_cand_idx: [usize; MAX_CONSTELLATION_NODES],
}

impl Default for RankedAssignment {
    fn default() -> Self {
        Self {
            joint_score: f32::INFINITY,
            mean_entropy: f32::INFINITY,
            geom_residual: f32::INFINITY,
            sorted_pos_key: [u16::MAX; MAX_CONSTELLATION_NODES],
            assigned_pos: [u16::MAX; MAX_CONSTELLATION_NODES],
            assigned_cand_idx: [usize::MAX; MAX_CONSTELLATION_NODES],
        }
    }
}

impl RankedAssignment {
    #[inline]
    fn cmp_rank(&self, other: &Self) -> core::cmp::Ordering {
        self.joint_score
            .total_cmp(&other.joint_score)
            .then_with(|| self.geom_residual.total_cmp(&other.geom_residual))
            .then_with(|| self.mean_entropy.total_cmp(&other.mean_entropy))
            .then_with(|| self.sorted_pos_key.cmp(&other.sorted_pos_key))
    }
}

struct RankedTopKAssignments {
    entries: [RankedAssignment; MAX_RANKED_CONSTELLATION_TOP_K],
    len: usize,
    cap: usize,
}

impl RankedTopKAssignments {
    #[inline]
    fn new(top_k: usize) -> Self {
        Self {
            entries: [RankedAssignment::default(); MAX_RANKED_CONSTELLATION_TOP_K],
            len: 0,
            cap: top_k.clamp(1, MAX_RANKED_CONSTELLATION_TOP_K),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[RankedAssignment] {
        &self.entries[..self.len]
    }

    fn insert(&mut self, cand: RankedAssignment) {
        if let Some(existing) = self.entries[..self.len]
            .iter_mut()
            .find(|e| e.sorted_pos_key == cand.sorted_pos_key)
        {
            if cand.cmp_rank(existing).is_lt() {
                *existing = cand;
                self.entries[..self.len].sort_by(RankedAssignment::cmp_rank);
            }
            return;
        }
        if self.len < self.cap {
            self.entries[self.len] = cand;
            self.len += 1;
            self.entries[..self.len].sort_by(RankedAssignment::cmp_rank);
        } else if cand.cmp_rank(&self.entries[self.cap - 1]).is_lt() {
            self.entries[self.cap - 1] = cand;
            self.entries[..self.cap].sort_by(RankedAssignment::cmp_rank);
        }
    }
}

struct RankedSearchState<'a> {
    spec: &'a ConstellationSpec,
    col_entropies: Option<&'a [f32]>,
    assigned_pos: [u16; MAX_CONSTELLATION_NODES],
    assigned_cand_idx: [usize; MAX_CONSTELLATION_NODES],
    remaining_visits: usize,
    top_k: RankedTopKAssignments,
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

    fn sort_nodes_by_entropy(&mut self, n_nodes: usize, col_entropies: &[f32]) {
        let offsets = self.offsets;
        let data = if self.heap.is_empty() {
            &mut self.stack[..self.len]
        } else {
            &mut self.heap[..]
        };
        for v in 0..n_nodes {
            let start = offsets[v];
            let end = offsets[v + 1];
            data[start..end].sort_unstable_by(|&a, &b| {
                finite_node_entropy(col_entropies, a)
                    .total_cmp(&finite_node_entropy(col_entropies, b))
                    .then_with(|| a.cmp(&b))
            });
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
    fn populate_from_atoms(
        &mut self,
        nodes: &[ConstellationNodeSpec],
        cands: &CandidateTable,
        atoms: &[BackboneResidueAtoms],
    ) {
        let cand_flat = cands.slice();
        let out = self.alloc_slice(cand_flat.len());
        if nodes.iter().any(|n| n.residue == Residue::G) {
            Self::populate_from_atoms_with_glycine(nodes, cands, atoms, out);
            return;
        }
        for (slot, &pos) in out.iter_mut().zip(cand_flat) {
            let a = &atoms[usize::from(pos)];
            *slot = [a.ca, a.cb];
        }
    }

    #[cold]
    fn populate_from_atoms_with_glycine(
        nodes: &[ConstellationNodeSpec],
        cands: &CandidateTable,
        atoms: &[BackboneResidueAtoms],
        out: &mut [[[f32; 3]; 2]],
    ) {
        let cand_flat = cands.slice();
        // Candidate slices in `cands` are partitioned by node `v` and filtered to
        // `residues[pos] == nodes[v].residue` in `collect_candidates_in_frame`, so hoisting the
        // Glycine check outside the inner candidate loop preserves exact `constellation_anchor_coord`
        // semantics with zero per-candidate `residues[]` reads or branches.
        for (v, node) in nodes.iter().enumerate() {
            let start = cands.offsets[v];
            let end = cands.offsets[v + 1];
            if node.residue == Residue::G {
                for (slot, &pos) in out[start..end].iter_mut().zip(&cand_flat[start..end]) {
                    let a = &atoms[usize::from(pos)];
                    *slot = [a.ca, a.ca];
                }
            } else {
                for (slot, &pos) in out[start..end].iter_mut().zip(&cand_flat[start..end]) {
                    let a = &atoms[usize::from(pos)];
                    *slot = [a.ca, a.cb];
                }
            }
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
    chiral_tetrad: Option<ChiralTetradConstraint>,
}

impl BacktrackCtx<'_> {
    fn search(
        &self,
        depth: usize,
        assigned_pos: &mut [u16; MAX_CONSTELLATION_NODES],
        assigned_cand_idx: &mut [usize; MAX_CONSTELLATION_NODES],
    ) -> bool {
        if depth == self.node_order.len() {
            return self
                .chiral_tetrad
                .is_none_or(|c| c.accepts_assignment(assigned_cand_idx, self.cand_ca_cb));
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

    fn search_ranked(&self, depth: usize, state: &mut RankedSearchState<'_>) {
        if state.remaining_visits == 0 {
            return;
        }
        state.remaining_visits -= 1;

        if depth == self.node_order.len() {
            if !self
                .chiral_tetrad
                .is_none_or(|c| c.accepts_assignment(&state.assigned_cand_idx, self.cand_ca_cb))
            {
                return;
            }
            let scored = state.spec.score_ranked_assignment(
                &state.assigned_pos,
                &state.assigned_cand_idx,
                self.cand_ca_cb,
                state.col_entropies,
            );
            state.top_k.insert(scored);
            return;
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
            let prev_cand = state.assigned_cand_idx[usize::from(e.prev_node)];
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
            if state.remaining_visits == 0 {
                break;
            }
            let coords_v = &self.cand_ca_cb[cand_idx];
            for &(coord_u, anchor_slot, min_d2, max_d2) in active_edges {
                let d2 = dist_sq(coords_v[anchor_slot], coord_u);
                if d2 < min_d2 || d2 > max_d2 {
                    continue 'cand_loop;
                }
            }

            let cand_pos = self.cand_flat[cand_idx];
            for &prev_v in &self.node_order[..depth] {
                if state.assigned_pos[usize::from(prev_v)] == cand_pos {
                    continue 'cand_loop;
                }
            }

            state.assigned_pos[v] = cand_pos;
            state.assigned_cand_idx[v] = cand_idx;
            self.search_ranked(depth + 1, state);
            state.assigned_pos[v] = u16::MAX;
        }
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

fn split_top_level_clauses(raw: &str) -> anyhow::Result<Vec<&str>> {
    let mut out = Vec::new();
    let mut depth = 0u32;
    let mut start = 0usize;
    for (idx, ch) in raw.char_indices() {
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => {
                if depth == 0 {
                    anyhow::bail!("Unmatched ')' in 3D constellation '{raw}'");
                }
                depth -= 1;
            }
            ',' if depth == 0 => {
                out.push(&raw[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        anyhow::bail!("Unclosed '(' in 3D constellation '{raw}'");
    }
    out.push(&raw[start..]);
    Ok(out)
}

#[inline]
fn parse_distance_constraint_clause<'a>(
    item: &'a str,
    constraint_idx: usize,
    nodes_buf: &mut [ConstellationNodeSpec; MAX_CONSTELLATION_NODES],
    num_nodes: &mut usize,
    role_tracker: &mut MultiClauseRoleTracker<'a>,
) -> anyhow::Result<DistanceConstraintSpec> {
    let (pair_part, dist_and_anchor_part) = item.split_once(':').ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid 3D constellation clause '{item}': expected '<ResA>-<ResB>:<min>..<max>[@CA|@CB]' (e.g. 'S-H:2.5..5.5, H-D:2.5..5.0')"
        )
    })?;

    let (raw_a, raw_b) = pair_part.trim().split_once('-').ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid residue pair '{pair_part}' in '{item}': expected '<ResA>-<ResB>' (e.g. 'S-H:2.5..5.5, H-D:2.5..5.0' or '195S-57H:2.5..5.5')"
        )
    })?;
    if raw_b.contains('-') {
        anyhow::bail!(
            "Invalid residue pair '{pair_part}' in '{item}': each clause constrains a single residue pair '<ResA>-<ResB>:<min>..<max>[@CA|@CB]' (split triads into comma-separated pairs, e.g. 'S-H:2.5..5.5, H-D:2.5..5.0')"
        );
    }

    let node_spec_a = parse_endpoint_token(raw_a.trim())?;
    let raw_spec_b = parse_endpoint_token(raw_b.trim())?;
    let node_spec_b =
        role_tracker.record_clause_tokens(node_spec_a, raw_spec_b, pair_part.trim(), item)?;

    let (dist_part, atom_anchor) = parse_distance_and_anchor(dist_and_anchor_part.trim())?;
    let (min_dist, max_dist) = parse_distance_bounds(dist_part, item)?;

    let idx_a = intern_node(nodes_buf, num_nodes, node_spec_a);
    let idx_b = intern_node(nodes_buf, num_nodes, node_spec_b);
    role_tracker.record_edge(constraint_idx, idx_a, idx_b, pair_part.trim());

    Ok(DistanceConstraintSpec {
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
    })
}

fn is_chiral_clause(clause: &str) -> bool {
    clause.len() >= 7 && clause.as_bytes()[..7].eq_ignore_ascii_case(b"chiral(")
}

fn parse_and_attach_chiral_clause(
    spec: ConstellationSpec,
    clause: &str,
) -> anyhow::Result<ConstellationSpec> {
    let inner_and_rhs = &clause[7..];
    let (nodes_str, rhs_raw) = inner_and_rhs.split_once(')').ok_or_else(|| {
        anyhow::anyhow!(
            "Invalid CHIRAL clause '{clause}': expected 'CHIRAL(<n0>,<n1>,<n2>,<n3>)=RH|LH[@CA|@CB]'"
        )
    })?;
    let rhs = rhs_raw.trim();
    let Some(val_and_anchor) = rhs.strip_prefix('=') else {
        anyhow::bail!(
            "Invalid CHIRAL clause '{clause}': missing '=RH' or '=LH' handedness specifier"
        );
    };
    let (hand_raw, anchor) = if let Some((h, a)) = val_and_anchor.split_once('@') {
        let anchor = match a.trim().to_ascii_uppercase().as_str() {
            "CA" => ResidueAtomAnchor::Ca,
            "CB" => ResidueAtomAnchor::Cb,
            other => anyhow::bail!(
                "Invalid atom anchor '@{other}' in CHIRAL clause '{clause}' (expected '@CA' or '@CB')"
            ),
        };
        (h.trim(), anchor)
    } else {
        (val_and_anchor.trim(), ResidueAtomAnchor::Cb)
    };
    let chirality = match hand_raw.to_ascii_uppercase().as_str() {
        "RH" | "RIGHT" => ConstellationChirality::RightHanded,
        "LH" | "LEFT" => ConstellationChirality::LeftHanded,
        other => anyhow::bail!(
            "Invalid chirality handedness '{other}' in '{clause}' (expected 'RH' or 'LH')"
        ),
    };
    let node_tokens: Vec<&str> = nodes_str.split(',').map(str::trim).collect();
    if node_tokens.len() != 4 {
        anyhow::bail!(
            "Invalid CHIRAL clause '{clause}': expected exactly 4 declared nodes, got {}",
            node_tokens.len()
        );
    }
    let declared = spec.nodes();
    let mut node_indices = [0u8; 4];
    for (slot, tok) in node_tokens.iter().enumerate() {
        let ep = parse_endpoint_token(tok)?;
        let pos = declared.iter().position(|&n| n == ep).ok_or_else(|| {
            anyhow::anyhow!(
                "CHIRAL node '{tok}' in '{clause}' is not declared by any distance constraint"
            )
        })?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "declared.len() <= MAX_CONSTELLATION_NODES (12) fits in u8"
        )]
        {
            node_indices[slot] = pos as u8;
        }
    }
    spec.with_chiral_tetrad(node_indices, anchor, chirality)
}

fn parse_endpoint_token(raw: &str) -> anyhow::Result<ConstellationNodeSpec> {
    let s = raw.trim();
    if s.is_empty() {
        anyhow::bail!("Empty residue endpoint in 3D constellation");
    }

    // Case 1: Explicit `#<1..=9>` unanchored homotypic role sigil, e.g. `C#1`, `C#2`, `His#1`
    // (`INV-CONSTELLATION-ROLE-SIGIL-1`).
    if let Some((aa_part, role_part)) = s.split_once('#') {
        let res = parse_canonical_aa_token(aa_part, s)?;
        let role_trimmed = role_part.trim();
        let role_num: u8 = role_trimmed.parse().map_err(|_| {
            anyhow::anyhow!(
                "Invalid role index '#{role_part}' in constellation token '{s}' (expected '#1'..'#9')"
            )
        })?;
        if role_trimmed.len() != 1 || !(1..=9).contains(&role_num) {
            anyhow::bail!(
                "Role index '#{role_part}' out of range in constellation token '{s}' (expected '#1'..'#9')"
            );
        }
        return Ok(ConstellationNodeSpec {
            residue: res,
            pos_1based: None,
            role_index: role_num,
        });
    }

    let bytes = s.as_bytes();

    // Case 2: Leading 1-based sequence position, e.g. `1S`, `5S`, `195S`, `57H`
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

    // Case 3: Unanchored residue (`S`, `Ser`) or trailing 1-based sequence position (`S1`, `Ser5`, `S195`, `Ser195`)
    // All bare trailing digits ALWAYS parse unambiguously as 1-based sequence positions.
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
    let pos_val: u16 = digit_part
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid 1-based residue position '{digit_part}' in '{s}'"))?;
    let pos_nz = NonZeroU16::new(pos_val).ok_or_else(|| {
        anyhow::anyhow!("Residue position in '{s}' must be 1-based (>= 1), got 0")
    })?;
    Ok(ConstellationNodeSpec {
        residue: res,
        pos_1based: Some(pos_nz),
        role_index: 0,
    })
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
            "Invalid distance range '{dist_str}' in '{clause}': expected '<min>..<max>' in Ångströms (e.g. 'S-H:2.5..5.5, H-D:2.5..5.0')"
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
        let self_role_err = ConstellationSpec::parse("H#1-H#1:2.5..5.5")
            .unwrap_err()
            .to_string();
        assert!(
            self_role_err.contains("H#1-H#2"),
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
                err.contains("#<1..=9>") || err.contains("C#1-C#2") || err.contains("H#1-H#2"),
                "expected '#<1..=9>' role-index hint for '{ambiguous}', got: {err}"
            );
        }

        // 4. Mixing unnumbered R and role-numbered R#1/R#2 for the same AA is rejected
        assert!(ConstellationSpec::parse("C-H:2.5..5.5, C#1-D:2.5..5.0").is_err());
        assert!(ConstellationSpec::parse("H#1-D:2.5..5.0, S-H:2.5..5.5").is_err());

        // 5. Duplicate undirected edges across clauses are rejected
        assert!(ConstellationSpec::parse("H#1-H#2:2.5..5.5, H#2-H#1:3.0..6.0").is_err());
        assert!(ConstellationSpec::parse("S-H:2.5..5.5, H-S:2.5..5.0").is_err());

        // 6. Unnumbered heterotypic shared-node triads & explicit `#<1..=9>` role-numbered motifs succeed
        let triad = ConstellationSpec::parse("S-H:2.5..5.5, H-D:2.5..5.0").unwrap();
        assert_eq!(triad.nodes().len(), 3);
        assert_eq!(triad.constraints().len(), 2);

        let zn_site =
            ConstellationSpec::parse("H#1-H#2:5.0..7.5, H#1-H#3:5.0..8.5, H#2-E:2.5..5.5").unwrap();
        assert_eq!(zn_site.nodes().len(), 4);
        assert_eq!(zn_site.constraints().len(), 3);
        assert!(zn_site.nodes().iter().all(|n| n.pos_1based.is_none()));

        let c2h_site = ConstellationSpec::parse("C#1-C#2:3.0..6.8, C#1-H:3.0..6.8").unwrap();
        assert_eq!(c2h_site.nodes().len(), 3);
        assert_eq!(c2h_site.constraints().len(), 2);
        assert!(c2h_site.nodes().iter().all(|n| n.pos_1based.is_none()));

        // 7. All bare leading or trailing digits ALWAYS parse unambiguously as 1-based position anchors
        for (raw, expected_a, expected_b) in [
            ("1S-5H:2.5..5.5", 1u16, 5u16),
            ("S1-H5:2.5..5.5", 1, 5),
            ("Ser1-His5:2.5..5.5", 1, 5),
            ("195S-57H:2.5..5.5", 195, 57),
            ("S195-H57:2.5..5.5", 195, 57),
            ("Ser195-His57:2.5..5.5", 195, 57),
            ("C1-C2:3.0..6.8", 1, 2),
        ] {
            let spec = ConstellationSpec::parse(raw).unwrap();
            assert_eq!(
                spec.nodes()[0].pos_1based.map(NonZeroU16::get),
                Some(expected_a),
                "{raw}"
            );
            assert_eq!(
                spec.nodes()[1].pos_1based.map(NonZeroU16::get),
                Some(expected_b),
                "{raw}"
            );
            assert_eq!(spec.nodes()[0].role_index, 0, "{raw}");
            assert_eq!(spec.nodes()[1].role_index, 0, "{raw}");
        }

        // 8. Invalid role indices & combined position+role tokens are rejected
        for invalid in [
            "C#0-C#1:3.0..6.8",
            "C#10-C#2:3.0..6.8",
            "C#01-C#2:3.0..6.8",
            "C#-C#2:3.0..6.8",
            "195C#1-H:3.0..6.8",
            "S0-H5:2.5..5.5",
        ] {
            assert!(
                ConstellationSpec::parse(invalid).is_err(),
                "expected invalid constellation '{invalid}' to be rejected"
            );
        }
    }

    fn make_constellation_test_atom(cb: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n: [cb[0] - 1.0, cb[1] - 1.5, cb[2]],
            ca: [cb[0], cb[1] - 1.5, cb[2]],
            c: [cb[0] + 1.0, cb[1] - 1.5, cb[2]],
            o: [cb[0] + 1.5, cb[1] - 1.0, cb[2]],
            cb,
        }
    }

    #[test]
    fn rca7_ranked_constellation_entropy_priority_and_no_128_cap() {
        // Conserved C-terminal triad outranks 140 earlier N-terminal decoys (> 128 leaf cap).
        let mut seq = Vec::new();
        let mut atoms = Vec::new();
        let mut entropies = Vec::new();
        for decoy in 0..140usize {
            #[expect(clippy::cast_precision_loss, reason = "decoy < 140 fits in f32")]
            let x = (decoy as f32) * 40.0;
            seq.extend_from_slice(&[Residue::S, Residue::H, Residue::D]);
            atoms.push(make_constellation_test_atom([x, 0.0, 0.0]));
            atoms.push(make_constellation_test_atom([x + 6.0, 0.0, 0.0]));
            atoms.push(make_constellation_test_atom([x + 6.0, 5.75, 0.0]));
            entropies.extend_from_slice(&[3.2f32, 3.2f32, 3.2f32]);
        }
        let conserved_start = seq.len();
        let cx = 140.0 * 40.0;
        seq.extend_from_slice(&[Residue::S, Residue::H, Residue::D]);
        atoms.push(make_constellation_test_atom([cx, 0.0, 0.0]));
        atoms.push(make_constellation_test_atom([cx + 6.0, 0.0, 0.0]));
        atoms.push(make_constellation_test_atom([cx + 6.0, 5.75, 0.0]));
        entropies.extend_from_slice(&[0.05f32, 0.05f32, 0.05f32]);

        let spec = ConstellationSpec::parse("S-H:4.5..7.5, H-D:4.5..7.0").unwrap();
        let ranked = spec.evaluate_stage2_match_ranked_with_gaps(
            &seq,
            &atoms,
            0,
            &[],
            Some(&entropies),
            MAX_RANKED_CONSTELLATION_TOP_K,
        );
        assert_eq!(ranked.len(), MAX_RANKED_CONSTELLATION_TOP_K);
        assert_eq!(
            usize::from(ranked[0][0].pos_a_1based.get()),
            conserved_start + 1,
            "Conserved C-terminal triad must rank #1 ahead of 140 N-terminal decoys"
        );
    }

    #[test]
    fn rca7_ranked_constellation_midpoint_permutation_invariance_and_degenerate() {
        let spec = ConstellationSpec::parse("S-H:4.5..7.5, H-D:4.5..7.0").unwrap();
        let seq2 = vec![
            Residue::S,
            Residue::H,
            Residue::D,
            Residue::S,
            Residue::H,
            Residue::D,
        ];
        // Without entropies, tighter normalized midpoint L2 residual outranks boundary decoy.
        let atoms2 = vec![
            make_constellation_test_atom([0.0, 0.0, 0.0]),
            make_constellation_test_atom([7.45, 0.0, 0.0]),
            make_constellation_test_atom([7.45, 6.95, 0.0]),
            make_constellation_test_atom([50.0, 0.0, 0.0]),
            make_constellation_test_atom([56.0, 0.0, 0.0]),
            make_constellation_test_atom([56.0, 5.75, 0.0]),
        ];
        let ranked_no_ent = spec.evaluate_stage2_match_ranked_with_gaps(
            &seq2,
            &atoms2,
            0,
            &[],
            None,
            MAX_RANKED_CONSTELLATION_TOP_K,
        );
        assert_eq!(ranked_no_ent.len(), 2);
        assert_eq!(ranked_no_ent[0][0].pos_a_1based.get(), 4);
        assert_eq!(ranked_no_ent[1][0].pos_a_1based.get(), 1);

        // Clause-reordering permutation invariance on exact ties + degenerate min == max interval.
        let atoms_tie = vec![
            make_constellation_test_atom([0.0, 0.0, 0.0]),
            make_constellation_test_atom([6.0, 0.0, 0.0]),
            make_constellation_test_atom([6.0, 5.75, 0.0]),
            make_constellation_test_atom([50.0, 0.0, 0.0]),
            make_constellation_test_atom([56.0, 0.0, 0.0]),
            make_constellation_test_atom([56.0, 5.75, 0.0]),
        ];
        let spec_rev = ConstellationSpec::parse("H-D:4.5..7.0, S-H:4.5..7.5").unwrap();
        let fwd = spec.evaluate_stage2_match_ranked_with_gaps(&seq2, &atoms_tie, 0, &[], None, 3);
        let rev =
            spec_rev.evaluate_stage2_match_ranked_with_gaps(&seq2, &atoms_tie, 0, &[], None, 3);
        let pos_sets = |m: &[Vec<ConstellationConstraintMatchDto>]| -> Vec<Vec<u16>> {
            m.iter()
                .map(|assign| {
                    let mut p = Vec::new();
                    for edge in assign {
                        p.push(edge.pos_a_1based.get());
                        p.push(edge.pos_b_1based.get());
                    }
                    p.sort_unstable();
                    p.dedup();
                    p
                })
                .collect()
        };
        assert_eq!(pos_sets(&fwd), pos_sets(&rev));

        let deg_spec = ConstellationSpec::parse("S-H:6.0..6.0").unwrap();
        let deg_ranked =
            deg_spec.evaluate_stage2_match_ranked_with_gaps(&seq2, &atoms_tie, 0, &[], None, 3);
        assert_eq!(deg_ranked.len(), 2);
        assert!(deg_ranked[0][0].distance_angstroms.is_finite());
    }

    #[test]
    fn test_constellation_parse_actionable_pairwise_error_hints() {
        // Canonical pairwise grammar (Cβ default and @CA anchor) parses cleanly.
        assert!(ConstellationSpec::parse("S-H:2.5..5.5, H-D:2.5..5.0").is_ok());
        assert!(ConstellationSpec::parse("S-H:2.5..5.5@CA, H-D:2.5..5.0@CA").is_ok());

        // Broken 3-node triad shorthand `'H-D-S:4.5,6.0'` returns an actionable pairwise hint.
        let err_triad = ConstellationSpec::parse("H-D-S:4.5,6.0")
            .expect_err("3-node triad shorthand must fail closed")
            .to_string();
        assert!(
            err_triad.contains("S-H:2.5..5.5, H-D:2.5..5.0"),
            "missing canonical example in error: {err_triad}"
        );

        // Single scalar distance without '..' range returns an actionable range hint.
        let err_scalar = ConstellationSpec::parse("H-D:4.5")
            .expect_err("scalar distance without '..' must fail closed")
            .to_string();
        assert!(
            err_scalar.contains("S-H:2.5..5.5, H-D:2.5..5.0"),
            "missing canonical example in error: {err_scalar}"
        );
    }

    #[test]
    fn ha11_chiral_clause_parse_and_mirror_image_enantiomer_rejection() {
        let base_str = "S-H:4.0..6.0, H-D:4.0..6.0, S-E:4.0..6.0, H-E:4.0..6.0";
        let base = ConstellationSpec::parse(base_str).expect("base 4-node spec");
        assert!(base.chiral_tetrad().is_none());

        // Non-coplanar right-handed reference tetrad (S, H, D, E):
        let seq = [Residue::S, Residue::H, Residue::D, Residue::E];
        let coords_rh = [
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [2.5, 4.3, 0.0],
            [2.5, 1.5, 4.0],
        ];
        let atoms_rh: Vec<BackboneResidueAtoms> = coords_rh
            .iter()
            .map(|&p| make_constellation_test_atom(p))
            .collect();
        // Mirror-image reflection across z = 0 (det(R) = -1): exact same pairwise distances!
        let atoms_lh: Vec<BackboneResidueAtoms> = coords_rh
            .iter()
            .map(|&[x, y, z]| make_constellation_test_atom([x, y, -z]))
            .collect();

        // 1. Derive chirality automatically from reference atoms via derive_chiral_from_atoms_in_frame:
        let derived = base
            .derive_chiral_from_atoms_in_frame(
                &seq,
                &atoms_rh,
                ConstellationEvalFrame::Linear { origin_0based: 0 },
                &[],
            )
            .expect("derive ok")
            .expect("reference matches");
        let chiral = derived
            .chiral_tetrad()
            .expect("4-node non-coplanar site must derive chiral constraint");
        assert_eq!(chiral.chirality, ConstellationChirality::RightHanded);
        assert!(derived.evaluate_stage2_match(&seq, &atoms_rh, 0).is_some());
        assert!(
            derived.evaluate_stage2_match(&seq, &atoms_lh, 0).is_none(),
            "Mirror-image enantiomer (det(R) = -1) MUST be rejected!"
        );

        // 2. Explicit CHIRAL(...) clause in ConstellationSpec::parse enforces exact same handedness:
        let parsed_rh = ConstellationSpec::parse(&format!("{base_str}, CHIRAL(S,H,D,E)=RH@CB"))
            .expect("CHIRAL RH parse");
        assert!(
            parsed_rh
                .evaluate_stage2_match(&seq, &atoms_rh, 0)
                .is_some()
        );
        assert!(
            parsed_rh
                .evaluate_stage2_match(&seq, &atoms_lh, 0)
                .is_none()
        );

        let parsed_lh = ConstellationSpec::parse(&format!("{base_str}, CHIRAL(S,H,D,E)=LH@CB"))
            .expect("CHIRAL LH parse");
        assert!(
            parsed_lh
                .evaluate_stage2_match(&seq, &atoms_rh, 0)
                .is_none()
        );
        assert!(
            parsed_lh
                .evaluate_stage2_match(&seq, &atoms_lh, 0)
                .is_some()
        );

        // 3. Malformed CHIRAL(...) clauses fail closed with actionable errors:
        assert!(ConstellationSpec::parse(&format!("{base_str}, CHIRAL(S,H,D)=RH")).is_err());
        assert!(ConstellationSpec::parse(&format!("{base_str}, CHIRAL(S,H,D,S)=RH")).is_err());
        assert!(ConstellationSpec::parse(&format!("{base_str}, CHIRAL(S,H,D,K)=RH")).is_err());
        assert!(ConstellationSpec::parse(&format!("{base_str}, CHIRAL(S,H,D,E)=XX")).is_err());
        assert!(ConstellationSpec::parse("CHIRAL(S,H,D,E)=RH").is_err());
    }

    #[test]
    fn d1_h2_glycine_cb_chiral_constellation_self_matches_and_rejects_enantiomer() {
        // Construct a real Glycine-bearing 4-point @CB constellation whose Glycine backbone
        // (N, CA, C) has a virtual tetrahedral C_beta pointing across the (S, H, D) plane
        // in the opposite z-direction from Glycine's actual CA coordinate (z = +0.6 vs virtual
        // CB z = -0.9). Previously derive_chiral_from_atoms_in_frame used resolve_residue_cb
        // while runtime evaluation used atom.ca, inverting handedness and rejecting self!
        let seq = [Residue::S, Residue::H, Residue::D, Residue::G];
        let base_str = "S-H:4.0..6.0, H-D:4.0..6.0, S-G:2.0..6.0, H-G:2.0..6.0";
        let base = ConstellationSpec::parse(base_str).expect("glycine 4-node spec");

        let gly_ca_rh = [2.5f32, 1.5, 0.7];
        let gly_ca_lh = [2.5f32, 1.5, -0.7];
        // Build L-amino acid residues (S, H, D) whose NeRF-reconstructed C_beta lies near z = 0,
        // and Glycine whose CA lies at z = +0.7 while its virtual tetrahedral C_beta points across
        // z = 0 to z < 0. Reflecting Glycine to z = -0.7 preserves all 4 pairwise distances and
        // valid L-amino acid backbone geometry while inverting the 4-point constellation chirality!
        let make_l_res = |ca: [f32; 3]| -> BackboneResidueAtoms {
            let base = BackboneResidueAtoms {
                n: [ca[0] - 1.45, ca[1], ca[2]],
                ca,
                c: [ca[0] + 0.50, ca[1] + 1.40, ca[2]],
                o: [ca[0] + 0.50, ca[1] + 2.60, ca[2]],
                cb: ca,
            };
            let vcb = crate::state3di::resolve_residue_cb(&base);
            BackboneResidueAtoms { cb: vcb, ..base }
        };
        let s_atom = make_l_res([0.0, 0.0, 1.2]);
        let h_atom = make_l_res([5.0, 0.0, 1.2]);
        let d_atom = make_l_res([2.5, 4.3, 1.2]);
        let cb_plane_z = s_atom.cb[2];
        let gly_atom_rh = BackboneResidueAtoms {
            n: [gly_ca_rh[0] - 1.45, gly_ca_rh[1], gly_ca_rh[2]],
            ca: gly_ca_rh,
            c: [gly_ca_rh[0] + 0.50, gly_ca_rh[1] + 1.40, gly_ca_rh[2]],
            o: [gly_ca_rh[0] + 0.50, gly_ca_rh[1] + 2.60, gly_ca_rh[2]],
            cb: gly_ca_rh,
        };
        let virtual_cb = crate::state3di::resolve_residue_cb(&gly_atom_rh);
        assert!(
            virtual_cb[2] < cb_plane_z && gly_ca_rh[2] > cb_plane_z,
            "test fixture must place virtual CB ({virtual_cb:?}) and CA ({gly_ca_rh:?}) on opposite sides of S/H/D CB plane z={cb_plane_z}"
        );
        let gly_atom_lh = BackboneResidueAtoms {
            n: [gly_ca_lh[0] - 1.45, gly_ca_lh[1], gly_ca_lh[2]],
            ca: gly_ca_lh,
            c: [gly_ca_lh[0] + 0.50, gly_ca_lh[1] + 1.40, gly_ca_lh[2]],
            o: [gly_ca_lh[0] + 0.50, gly_ca_lh[1] + 2.60, gly_ca_lh[2]],
            cb: gly_ca_lh,
        };

        let atoms_rh = [s_atom, h_atom, d_atom, gly_atom_rh];
        let atoms_lh = [s_atom, h_atom, d_atom, gly_atom_lh];

        let derived = base
            .derive_chiral_from_atoms_in_frame(
                &seq,
                &atoms_rh,
                ConstellationEvalFrame::Linear { origin_0based: 0 },
                &[],
            )
            .expect("derive ok")
            .expect("reference Glycine site matches");
        let chiral = derived
            .chiral_tetrad()
            .expect("non-coplanar Glycine tetrad must derive chirality");
        assert_eq!(chiral.atom_anchor, ResidueAtomAnchor::Cb);
        assert_eq!(chiral.chirality, ConstellationChirality::RightHanded);

        // Must self-match on its own coordinates and reject its mirror-image enantiomer:
        assert!(
            derived.evaluate_stage2_match(&seq, &atoms_rh, 0).is_some(),
            "Glycine-bearing chiral constellation MUST self-match on reference coordinates"
        );
        assert!(
            derived.evaluate_stage2_match(&seq, &atoms_lh, 0).is_none(),
            "Glycine-bearing chiral constellation MUST reject its mirror-image enantiomer"
        );

        // Parity with AnchoredTorsionFrame sparse NeRF reconstruction:
        let frame_rh =
            AnchoredTorsionFrame::from_cartesian(&seq, &atoms_rh, None).expect("frame rh");
        let frame_lh =
            AnchoredTorsionFrame::from_cartesian(&seq, &atoms_lh, None).expect("frame lh");
        assert!(
            derived
                .evaluate_stage2_frame(&seq, &frame_rh, 0, 0)
                .expect("frame rh")
                .is_some(),
            "Glycine chiral constellation must self-match on AnchoredTorsionFrame"
        );
        assert!(
            derived
                .evaluate_stage2_frame(&seq, &frame_lh, 0, 0)
                .expect("frame lh")
                .is_none(),
            "Glycine chiral constellation must reject mirrored AnchoredTorsionFrame"
        );
    }
}
