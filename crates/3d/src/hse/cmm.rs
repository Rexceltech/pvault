//! Apo Backbone/Donor-Shell Metal Coordination Geometric Screener (`INV-CMM-1`,
//! `INV-LANE1-METAL-COFACTOR-5`; inspired by Harding 2004 *Acta Cryst. D* 60:849, Andreini et al.
//! 2008 *JBIC* 13:1205, and Zheng et al. 2014/2017 ligand-shell chemistry criteria).
//!
//! **Scope & Provenance Note**: Despite the historical `cmm` module filename, this module is an
//! **apo backbone/donor-shell geometric screening heuristic**, NOT full all-atom crystallographic
//! `CheckMyMetal` validation (Zheng et al. 2014/2017). Because `.p3d` torsion frames do not persist
//! `HETATM` metal ion Cartesian coordinates, this module evaluates apo backbone+sidechain donor
//! chemistry, backbone carbonyl (`C=O`) convergence, spatial compactness, and pocket burial rather
//! than metal-centered Bond Valence Sum (BVS), Valence Vector Sum (VECSUM), or coordination
//! polyhedron geometry RMSD (gRMSD).

use crate::math::{dist_sq, dot, is_finite_xyz, sub};
use crate::nerf::BackboneResidueAtoms;
use crate::state3di::resolve_residue_cb;
use pvault_core::types::{CofactorCode, Residue};

/// Maximum squared distance (`6.0 Å * 6.0 Å = 36.0 Å²`) from an alkaline-earth anchor pocket
/// centroid to a coordinating backbone carbonyl oxygen `O` (Harding 2004 EF-hand / C2 shell).
const CARBONYL_POCKET_CENTROID_MAX_DIST_SQ: f32 = 6.0 * 6.0;
/// Maximum squared distance (`8.5 Å * 8.5 Å = 72.25 Å²`) from a coordinating backbone carbonyl
/// oxygen `O` to at least one acidic/polar anchor residue $C_\beta$ in the same coordination shell.
const CARBONYL_ANCHOR_MAX_DIST_SQ: f32 = 8.5 * 8.5;

/// Minimum mean non-local $C_\alpha$ neighbor count within $10.0\text{ \AA}$ (`|i - j| > 1`)
/// required across conserved alkaline-earth (`MG`/`CA`) donor residues to distinguish folded
/// physiological EF-hand/C2/catalytic pockets from surface crystal-packing carboxylates
/// (`INV-CMM-1`; Harding 2004; Zheng et al. 2014).
pub const ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A: f32 = 5.0;

/// Closed 1-byte chemical partition over active non-porphyrin biological metal/metallocluster CCD
/// codes (`INV-CMM-1`, `HA-15`; Harding 2004; Andreini et al. 2008; Zheng et al. 2014).
///
/// Stands in exact 1-to-1 bijection with [`CofactorCode::is_non_porphyrin_metal_or_cluster`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MetalClass {
    /// Structural or catalytic transition metals (`ZN`, `FE`, `FE2`, `CU3`, `CUA`, `CUO`, `CO`,
    /// `CO3`, `MO`, `MOO`, `V`, `NI3`) accepting `{Cys, His, Asp, Glu, Tyr, Met}` with at least
    /// one soft/borderline `{Cys, His}` anchor (including transferrin `2 Tyr + 1 His + 1 Asp`
    /// Fe³⁺ sites and cupredoxin `Met` thioethers).
    TransitionThiolateImidazole = 1,
    /// Mononuclear copper (`CU`, `CU1`) accepting `{Cys, His, Asp, Glu, Tyr, Met}` plus linear
    /// bis-thiolate `Cu+` chaperone shells (`>= 2` conserved Cys within `10.50 Å`, e.g. `ATOX1`
    /// `MxCxxC`).
    CopperMonoOrDivalent = 2,
    /// Polynuclear Fe-S / `FeMo` / `FeNi` metalloclusters (`SF4`, `F4S`, `FES`, `F3S`, `FS2`,
    /// `FS3`, `FS4`, `CFM`, `CFN`, `CLF`, `FEO`, `ICS`, `NFU`, `NFE`, `FEC`, `HC0`, `HC1`)
    /// strictly restricted to `{Cys, His, Asp, Glu}` (excluding `Tyr`/`Met`).
    IronSulfurCluster = 3,
    /// Redox/catalytic manganese ions & clusters (`MN`, `MN3`, `OEC`, `OEX`) coordinated by
    /// `{His, Asp, Glu}` + polar oxygen donors.
    ManganeseRedox = 4,
    /// Hard alkaline-earth cations (`MG`, `CA`) coordinated by acidic/polar oxygen donors in buried pockets.
    AlkalineEarthHard = 5,
}

const _: () = assert!(core::mem::size_of::<MetalClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MetalClass>>() == 1);

impl MetalClass {
    /// Exhaustively classifies active non-porphyrin biological metal/metallocluster CCD codes into
    /// their coordination-chemistry class (`INV-CMM-1`, `HA-15`), returning `None` for porphyrins,
    /// polyatomic organic/macrocycle cofactors (`F43`, `MGD`, `PCD`, `6MO`, `B12`), artifact ions
    /// (`NI`), and exogenous ligands/phasing metals (`RH`, `SN`, `BI`).
    #[inline]
    #[must_use]
    pub fn from_code(code: CofactorCode) -> Option<Self> {
        if code.is_polynuclear_fe_s_cluster() {
            Some(Self::IronSulfurCluster)
        } else if code.is_structural_transition_metal() {
            if matches!(code.as_str(), "CU" | "CU1") {
                Some(Self::CopperMonoOrDivalent)
            } else {
                Some(Self::TransitionThiolateImidazole)
            }
        } else if code.is_redox_manganese_metal() {
            Some(Self::ManganeseRedox)
        } else if code.is_alkaline_earth_cation() {
            Some(Self::AlkalineEarthHard)
        } else {
            None
        }
    }

    /// Returns `true` iff `r` is an accepted sidechain donor residue for this metal coordination
    /// chemistry class (`INV-CMM-1`, `INV-LANE1-METAL-COFACTOR-5`, `INV-PDB-MODIFIED-DONOR-1`,
    /// `HA-15`; Harding 2004; Andreini et al. 2008). Selenocysteine (`Residue::U`, soft selenolate)
    /// is accepted strictly by soft/borderline thiolate classes and rejected by hard oxygen classes.
    #[inline]
    #[must_use]
    pub const fn accepts_donor(self, r: Residue) -> bool {
        match self {
            Self::TransitionThiolateImidazole | Self::CopperMonoOrDivalent => matches!(
                r,
                Residue::C
                    | Residue::U
                    | Residue::H
                    | Residue::D
                    | Residue::E
                    | Residue::Y
                    | Residue::M
            ),
            Self::IronSulfurCluster => {
                matches!(
                    r,
                    Residue::C | Residue::U | Residue::H | Residue::D | Residue::E
                )
            }
            Self::ManganeseRedox => matches!(
                r,
                Residue::H
                    | Residue::D
                    | Residue::E
                    | Residue::N
                    | Residue::Q
                    | Residue::S
                    | Residue::T
            ),
            Self::AlkalineEarthHard => matches!(
                r,
                Residue::D | Residue::E | Residue::N | Residue::Q | Residue::S | Residue::T
            ),
        }
    }
}

/// Closed 1-byte indicator of whether a validated non-glycan organic cofactor/nucleotide is
/// co-localized in the same 3D spatial contact cluster (`INV-CMM-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ClusterOrganicSupport {
    /// No validated organic cofactor or nucleotide shares this spatial contact cluster.
    Absent = 1,
    /// A validated organic cofactor or nucleotide (`ATP`/`ADP`/`GDP`/`GTP`/coenzyme) shares this cluster.
    CoLocalizedValidatedOrganic = 2,
}

const _: () = assert!(core::mem::size_of::<ClusterOrganicSupport>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ClusterOrganicSupport>>() == 1);

/// Compact 1-byte bitflags recording whether conserved query donor atoms form a compact
/// $d_{C_\beta} \le 10.50\text{ \AA}$ coordination shell per metal class (`INV-CMM-1`, `HA-15`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompactShellFlags(u8);

impl CompactShellFlags {
    pub const EMPTY: Self = Self(0);
    const TRANSITION: u8 = 1 << 0;
    const MANGANESE: u8 = 1 << 1;
    const ALKALINE_EARTH: u8 = 1 << 2;
    const IRON_SULFUR: u8 = 1 << 3;
    const LINEAR_2CYS: u8 = 1 << 4;

    #[inline]
    #[must_use]
    pub const fn with_transition(self, present: bool) -> Self {
        if present {
            Self(self.0 | Self::TRANSITION)
        } else {
            Self(self.0 & !Self::TRANSITION)
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_manganese(self, present: bool) -> Self {
        if present {
            Self(self.0 | Self::MANGANESE)
        } else {
            Self(self.0 & !Self::MANGANESE)
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_alkaline_earth(self, present: bool) -> Self {
        if present {
            Self(self.0 | Self::ALKALINE_EARTH)
        } else {
            Self(self.0 & !Self::ALKALINE_EARTH)
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_iron_sulfur(self, present: bool) -> Self {
        if present {
            Self(self.0 | Self::IRON_SULFUR)
        } else {
            Self(self.0 & !Self::IRON_SULFUR)
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_linear_2cys(self, present: bool) -> Self {
        if present {
            Self(self.0 | Self::LINEAR_2CYS)
        } else {
            Self(self.0 & !Self::LINEAR_2CYS)
        }
    }

    #[inline]
    #[must_use]
    pub const fn has_transition(self) -> bool {
        (self.0 & Self::TRANSITION) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_manganese(self) -> bool {
        (self.0 & Self::MANGANESE) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_alkaline_earth(self) -> bool {
        (self.0 & Self::ALKALINE_EARTH) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_iron_sulfur(self) -> bool {
        (self.0 & Self::IRON_SULFUR) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_linear_2cys(self) -> bool {
        (self.0 & Self::LINEAR_2CYS) != 0
    }
}

/// Cohesive backbone+sidechain donor-shell geometry summary computed once per 3D spatial contact
/// cluster (`INV-CMM-1`, `INV-LANE1-METAL-COFACTOR-5`, `HA-15`; Harding 2004; Zheng et al. 2014 —
/// without `HETATM` metal ion coordinates, BVS, VECSUM, or gRMSD).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MetalShellGeometrySummary {
    /// Transition-metal donors (`{C, H, D, E, Y, M}`) in template / query.
    pub template_transition_donors: u16,
    pub query_transition_donors: u16,
    /// Strict Fe-S donors (`{C, H, D, E}`, excluding `Tyr`/`Met`) in template / query.
    pub template_fes_donors: u16,
    pub query_fes_donors: u16,
    /// Non-disulfide thiolate `{C}` donors in template / query (linear bis-thiolate `Cu+` shells).
    pub template_cys_donors: u16,
    pub query_cys_donors: u16,
    pub template_soft_ch_donors: u16,
    pub query_soft_ch_donors: u16,
    pub template_mn_donors: u16,
    pub query_mn_donors: u16,
    pub template_mn_strong_donors: u16,
    pub query_mn_strong_donors: u16,
    pub template_alkaline_donors: u16,
    pub query_alkaline_donors: u16,
    pub template_acidic_de_donors: u16,
    pub query_acidic_de_donors: u16,
    /// Convergent inward-pointing backbone carbonyl (`C=O`) oxygen donors in the template pocket
    /// (Harding 2004 major ligand class for `Ca²⁺`/`Mg²⁺` EF-hands and C2 domains).
    pub template_backbone_carbonyl_donors: u16,
    /// Convergent inward-pointing backbone carbonyl (`C=O`) oxygen donors preserved in the query pocket.
    pub query_backbone_carbonyl_donors: u16,
    pub compact_shells: CompactShellFlags,
    /// Mean non-local $C_\alpha$ neighbors within $10.0\text{ \AA}$ (`|i - j| > 1`) across
    /// conserved alkaline-earth donor residues (`0.0` when uncomputed or non-finite).
    pub alkaline_mean_ca_neighbors_10a: f32,
}

/// Computes the finite $C_\beta$ centroid of `anchor_indices` for backbone carbonyl convergence.
#[inline]
fn anchor_cb_pocket_center(
    atoms: &[BackboneResidueAtoms],
    anchor_indices: &[usize],
) -> Option<[f32; 3]> {
    let mut centroid = [0.0f64; 3];
    let mut valid_anchors = 0u32;
    for &a_idx in anchor_indices {
        let Some(atom) = atoms.get(a_idx) else {
            continue;
        };
        let cb = resolve_residue_cb(atom);
        if !is_finite_xyz(cb) {
            continue;
        }
        centroid[0] += f64::from(cb[0]);
        centroid[1] += f64::from(cb[1]);
        centroid[2] += f64::from(cb[2]);
        valid_anchors = valid_anchors.saturating_add(1);
    }
    if valid_anchors == 0 {
        return None;
    }
    let inv_k = 1.0 / f64::from(valid_anchors);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Centroid of finite f32 protein coordinates fits cleanly in finite f32"
    )]
    let pocket_center = [
        (centroid[0] * inv_k) as f32,
        (centroid[1] * inv_k) as f32,
        (centroid[2] * inv_k) as f32,
    ];
    is_finite_xyz(pocket_center).then_some(pocket_center)
}

#[inline]
fn is_convergent_carbonyl_donor(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
    pocket_center: [f32; 3],
    anchor_indices: &[usize],
) -> bool {
    let Some(atom) = atoms.get(idx) else {
        return false;
    };
    if !is_finite_xyz(atom.c) || !is_finite_xyz(atom.o) {
        return false;
    }
    let co = sub(atom.o, atom.c);
    if dot(co, co) <= 1e-6 {
        return false;
    }
    let to_center = sub(pocket_center, atom.c);
    if dot(co, to_center) <= 0.0
        || dist_sq(atom.o, pocket_center) > CARBONYL_POCKET_CENTROID_MAX_DIST_SQ
    {
        return false;
    }
    anchor_indices.iter().any(|&a_idx| {
        atoms.get(a_idx).is_some_and(|anc| {
            let cb = resolve_residue_cb(anc);
            is_finite_xyz(cb) && dist_sq(atom.o, cb) <= CARBONYL_ANCHOR_MAX_DIST_SQ
        })
    })
}

/// Collects deduplicated, anchor-disjoint atom indices in `cluster_indices` whose backbone
/// carbonyl (`C=O`) oxygen points inward toward the alkaline-earth anchor pocket defined by
/// `anchor_indices` (`Harding 2004`, `INV-LANE1-METAL-COFACTOR-5`, `INV-W1B-CARBONYL-AND-HOLO-GATE-3`).
///
/// Clears `out` before appending qualifying indices and returns the count (`u16`). Skips any index
/// already present in `anchor_indices` so sidechain donors are never double-counted as backbone
/// carbonyl donors. Fails closed to `0` on empty or non-finite inputs.
pub fn collect_convergent_backbone_carbonyl_donors(
    atoms: &[BackboneResidueAtoms],
    cluster_indices: &[usize],
    anchor_indices: &[usize],
    out: &mut Vec<usize>,
) -> u16 {
    out.clear();
    if atoms.is_empty() || cluster_indices.is_empty() || anchor_indices.is_empty() {
        return 0;
    }
    let Some(pocket_center) = anchor_cb_pocket_center(atoms, anchor_indices) else {
        return 0;
    };
    let mut count = 0u16;
    for &idx in cluster_indices {
        if anchor_indices.contains(&idx) || out.contains(&idx) {
            continue;
        }
        if is_convergent_carbonyl_donor(atoms, idx, pocket_center, anchor_indices) {
            out.push(idx);
            count = count.saturating_add(1);
        }
    }
    count
}

/// Counts anchor-disjoint backbone carbonyl (`C=O`) oxygens in `cluster_indices` whose `C -> O`
/// bond vector points inward toward the alkaline-earth anchor pocket defined by `anchor_indices`
/// (`Harding 2004`, `INV-LANE1-METAL-COFACTOR-5`, `INV-W1B-CARBONYL-AND-HOLO-GATE-3`).
///
/// Requires each counted residue to be disjoint from `anchor_indices`, have finite `(C, O)` with
/// non-degenerate `C=O` bond length, `dot(O - C, centroid - C) > 0.0`, `dist(O, centroid) <= 6.0 Å`,
/// and `dist(O, anchor_cb) <= 8.5 Å` for at least one anchor residue in `anchor_indices`. Fails
/// closed to `0` on empty/non-finite inputs.
#[must_use]
pub fn count_convergent_backbone_carbonyl_donors(
    atoms: &[BackboneResidueAtoms],
    cluster_indices: &[usize],
    anchor_indices: &[usize],
) -> u16 {
    if atoms.is_empty() || cluster_indices.is_empty() || anchor_indices.is_empty() {
        return 0;
    }
    let Some(pocket_center) = anchor_cb_pocket_center(atoms, anchor_indices) else {
        return 0;
    };
    let mut count = 0u16;
    for (pos, &idx) in cluster_indices.iter().enumerate() {
        if anchor_indices.contains(&idx) || cluster_indices[..pos].contains(&idx) {
            continue;
        }
        if is_convergent_carbonyl_donor(atoms, idx, pocket_center, anchor_indices) {
            count = count.saturating_add(1);
        }
    }
    count
}

/// Closed algebraic verdict produced by [`evaluate_holo_metal_coordination`] (`INV-CMM-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MetalCoordinationVerdict {
    /// Standalone physiological coordination shell verified in template and query.
    PhysiologicalShell {
        donor_count: u8,
        soft_donor_count: u8,
    } = 1,
    /// Catalytic metal shell co-assisted by a validated co-localized organic cofactor/nucleotide.
    OrganicCoAssisted { donor_count: u8 } = 2,
    /// Template lacks minimum coordinating donors or required HSAB/acidic anchor residues.
    RejectedInsufficientDonors = 3,
    /// Donors are spatially dispersed (`> 10.50 Å` $C_\beta$ shell) rather than a compact coordination sphere.
    RejectedNonCompactShell = 4,
    /// Standalone alkaline-earth site is surface-exposed (`mean Cα neighbors < 5.0`), typical of crystal contacts.
    RejectedCrystalSurfaceExposure = 5,
    /// Query construct does not conserve the template metal-binding ligands (pseudoenzyme / mutant loss).
    RejectedUnconservedQuery = 6,
}

impl MetalCoordinationVerdict {
    /// Returns `true` iff the coordination shell is accepted as biologically physiological.
    #[inline]
    #[must_use]
    pub const fn is_accepted(self) -> bool {
        matches!(
            self,
            Self::PhysiologicalShell { .. } | Self::OrganicCoAssisted { .. }
        )
    }
}

#[inline]
const fn clamp_u16_to_u8(v: u16) -> u8 {
    if v > u8::MAX as u16 {
        u8::MAX
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "v <= u8::MAX (255) is checked immediately above"
        )]
        let out = v as u8;
        out
    }
}

#[inline]
fn evaluate_alkaline_earth_shell(
    summary: &MetalShellGeometrySummary,
    co_assisted: bool,
) -> MetalCoordinationVerdict {
    let buried = summary.alkaline_mean_ca_neighbors_10a.is_finite()
        && summary.alkaline_mean_ca_neighbors_10a >= ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A;
    let tpl_total_donors = summary
        .template_alkaline_donors
        .saturating_add(summary.template_backbone_carbonyl_donors);
    let qry_total_donors = summary
        .query_alkaline_donors
        .saturating_add(summary.query_backbone_carbonyl_donors);
    let tpl_anchor_ok = summary.template_acidic_de_donors >= 2
        || (summary.template_acidic_de_donors >= 1
            && summary.template_backbone_carbonyl_donors >= 2);
    let qry_anchor_ok = summary.query_acidic_de_donors >= 2
        || (summary.query_acidic_de_donors >= 1 && summary.query_backbone_carbonyl_donors >= 2);
    if tpl_total_donors >= 3
        && qry_total_donors >= 3
        && tpl_anchor_ok
        && qry_anchor_ok
        && summary.compact_shells.has_alkaline_earth()
        && buried
    {
        return MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: clamp_u16_to_u8(qry_total_donors),
            soft_donor_count: clamp_u16_to_u8(summary.query_acidic_de_donors),
        };
    }
    if co_assisted && tpl_total_donors >= 1 && qry_total_donors >= 1 {
        return MetalCoordinationVerdict::OrganicCoAssisted {
            donor_count: clamp_u16_to_u8(qry_total_donors),
        };
    }
    if tpl_total_donors < 3 || !tpl_anchor_ok {
        MetalCoordinationVerdict::RejectedInsufficientDonors
    } else if qry_total_donors < 3 || !qry_anchor_ok {
        MetalCoordinationVerdict::RejectedUnconservedQuery
    } else if !summary.compact_shells.has_alkaline_earth() {
        MetalCoordinationVerdict::RejectedNonCompactShell
    } else {
        MetalCoordinationVerdict::RejectedCrystalSurfaceExposure
    }
}

#[inline]
fn evaluate_transition_shell(
    tpl_donors: u16,
    qry_donors: u16,
    tpl_soft: u16,
    qry_soft: u16,
    compact: bool,
    co_assisted: bool,
) -> MetalCoordinationVerdict {
    if tpl_donors >= 3 && qry_donors >= 3 && tpl_soft >= 1 && qry_soft >= 1 && compact {
        return MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: clamp_u16_to_u8(qry_donors),
            soft_donor_count: clamp_u16_to_u8(qry_soft),
        };
    }
    if co_assisted && tpl_donors >= 2 && qry_donors >= 2 && tpl_soft >= 1 && qry_soft >= 1 {
        return MetalCoordinationVerdict::OrganicCoAssisted {
            donor_count: clamp_u16_to_u8(qry_donors),
        };
    }
    if tpl_donors < 3 || tpl_soft < 1 {
        MetalCoordinationVerdict::RejectedInsufficientDonors
    } else if qry_donors < 3 || qry_soft < 1 {
        MetalCoordinationVerdict::RejectedUnconservedQuery
    } else {
        MetalCoordinationVerdict::RejectedNonCompactShell
    }
}

#[inline]
fn evaluate_copper_shell(
    summary: &MetalShellGeometrySummary,
    co_assisted: bool,
) -> MetalCoordinationVerdict {
    let std_verdict = evaluate_transition_shell(
        summary.template_transition_donors,
        summary.query_transition_donors,
        summary.template_soft_ch_donors,
        summary.query_soft_ch_donors,
        summary.compact_shells.has_transition(),
        co_assisted,
    );
    if std_verdict.is_accepted() {
        return std_verdict;
    }
    // Linear bis-thiolate Cu+ chaperone coordination (e.g. ATOX1 / HMA MxCxxC): strictly
    // isolated to `CopperMonoOrDivalent` (`CU`/`CU1`) with >= 2 conserved non-disulfide Cys
    // within `10.50 Å` (`HA-15`).
    if summary.template_cys_donors >= 2 {
        if summary.query_cys_donors < 2 {
            return MetalCoordinationVerdict::RejectedUnconservedQuery;
        }
        if !summary.compact_shells.has_linear_2cys() {
            return MetalCoordinationVerdict::RejectedNonCompactShell;
        }
        return MetalCoordinationVerdict::PhysiologicalShell {
            donor_count: clamp_u16_to_u8(summary.query_cys_donors),
            soft_donor_count: clamp_u16_to_u8(summary.query_cys_donors),
        };
    }
    std_verdict
}

/// Evaluates whether a 3D spatial contact cluster satisfies backbone+sidechain donor-shell
/// coordination chemistry for `metal_class` (`INV-CMM-1`, `INV-LANE1-METAL-COFACTOR-5`, `HA-15`;
/// Harding 2004 *Acta Cryst. D* 60:849; Andreini et al. 2008 *JBIC* 13:1205; Zheng et al. 2014
/// ligand-shell criteria — without `HETATM` metal coordinates, BVS, VECSUM, or gRMSD).
///
/// Strictly monotone in sidechain donor counts, soft/acidic anchor counts, convergent backbone
/// carbonyl (`C=O`) oxygen donor counts, compactness flags, pocket burial, and co-localized organic
/// support; non-finite burial values fail closed to rejection.
#[must_use]
pub fn evaluate_holo_metal_coordination(
    metal_class: MetalClass,
    summary: &MetalShellGeometrySummary,
    organic_support: ClusterOrganicSupport,
) -> MetalCoordinationVerdict {
    let co_assisted = organic_support == ClusterOrganicSupport::CoLocalizedValidatedOrganic;
    match metal_class {
        MetalClass::TransitionThiolateImidazole => evaluate_transition_shell(
            summary.template_transition_donors,
            summary.query_transition_donors,
            summary.template_soft_ch_donors,
            summary.query_soft_ch_donors,
            summary.compact_shells.has_transition(),
            co_assisted,
        ),
        MetalClass::CopperMonoOrDivalent => evaluate_copper_shell(summary, co_assisted),
        MetalClass::IronSulfurCluster => evaluate_transition_shell(
            summary.template_fes_donors,
            summary.query_fes_donors,
            summary.template_soft_ch_donors,
            summary.query_soft_ch_donors,
            summary.compact_shells.has_iron_sulfur(),
            co_assisted,
        ),
        MetalClass::ManganeseRedox => {
            if summary.template_mn_donors >= 3
                && summary.query_mn_donors >= 3
                && summary.template_mn_strong_donors >= 1
                && summary.query_mn_strong_donors >= 1
                && summary.compact_shells.has_manganese()
            {
                return MetalCoordinationVerdict::PhysiologicalShell {
                    donor_count: clamp_u16_to_u8(summary.query_mn_donors),
                    soft_donor_count: clamp_u16_to_u8(summary.query_mn_strong_donors),
                };
            }
            if co_assisted
                && summary.template_mn_strong_donors >= 1
                && summary.query_mn_strong_donors >= 1
            {
                return MetalCoordinationVerdict::OrganicCoAssisted {
                    donor_count: clamp_u16_to_u8(summary.query_mn_strong_donors),
                };
            }
            if summary.template_mn_donors < 3 || summary.template_mn_strong_donors < 1 {
                MetalCoordinationVerdict::RejectedInsufficientDonors
            } else if summary.query_mn_donors < 3 || summary.query_mn_strong_donors < 1 {
                MetalCoordinationVerdict::RejectedUnconservedQuery
            } else {
                MetalCoordinationVerdict::RejectedNonCompactShell
            }
        }
        MetalClass::AlkalineEarthHard => evaluate_alkaline_earth_shell(summary, co_assisted),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_class_accepts_donor_selenocysteine_hsab_partition() {
        assert!(MetalClass::TransitionThiolateImidazole.accepts_donor(Residue::U));
        assert!(MetalClass::CopperMonoOrDivalent.accepts_donor(Residue::U));
        assert!(MetalClass::IronSulfurCluster.accepts_donor(Residue::U));
        assert!(!MetalClass::ManganeseRedox.accepts_donor(Residue::U));
        assert!(!MetalClass::AlkalineEarthHard.accepts_donor(Residue::U));
    }
}
