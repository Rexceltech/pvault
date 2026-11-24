//! First-principles `CheckMyMetal` 3D holo metal coordination shell validation (`INV-CMM-1`;
//! Harding 2004 *Acta Cryst. D* 60:849; Andreini et al. 2008 *JBIC* 13:1205;
//! Zheng et al. 2014 *`CheckMyMetal`*).

use pvault_core::types::CofactorCode;

/// Minimum mean non-local $C_\alpha$ neighbor count within $10.0\text{ \AA}$ (`|i - j| > 1`)
/// required across conserved alkaline-earth (`MG`/`CA`) donor residues to distinguish folded
/// physiological EF-hand/C2/catalytic pockets from surface crystal-packing carboxylates
/// (`INV-CMM-1`; Harding 2004; Zheng et al. 2014).
pub const ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A: f32 = 5.0;

/// Closed 1-byte chemical partition over active non-porphyrin biological metal/metallocluster CCD
/// codes (`INV-CMM-1`; Harding 2004; Andreini et al. 2008; Zheng et al. 2014).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MetalClass {
    /// Structural or catalytic transition metals (`ZN`, `FE`, `FE2`, `CU`, `CU1`, `CU3`, `CO`,
    /// `CO3`, `MO`, `MOO`, `V`) requiring soft/borderline `{Cys, His}` anchor coordination.
    TransitionThiolateImidazole = 1,
    /// Polynuclear Fe-S / `FeMo` / diiron metalloclusters (`SF4`, `F4S`, `FES`, `F3S`, `FS2`, `FS3`,
    /// `FS4`, `CFM`, `CFN`, `CLF`, `FEO`).
    IronSulfurCluster = 2,
    /// Redox/catalytic manganese cations (`MN`, `MN3`) coordinated by `{His, Asp, Glu}` + polar donors.
    ManganeseRedox = 3,
    /// Hard alkaline-earth cations (`MG`, `CA`) coordinated by acidic/polar oxygen donors in buried pockets.
    AlkalineEarthHard = 4,
}

const _: () = assert!(core::mem::size_of::<MetalClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MetalClass>>() == 1);

impl MetalClass {
    /// Exhaustively classifies active non-porphyrin biological metal/metallocluster CCD codes into
    /// their coordination-chemistry class (`INV-CMM-1`), returning `None` for porphyrins, organic
    /// cofactors, artifact ions (e.g. `NI`), and synthetic inhibitors.
    #[inline]
    #[must_use]
    pub fn from_code(code: CofactorCode) -> Option<Self> {
        if code.is_polynuclear_fe_s_cluster() {
            Some(Self::IronSulfurCluster)
        } else if code.is_structural_transition_metal() {
            Some(Self::TransitionThiolateImidazole)
        } else if code.is_catalytic_alkaline_earth_cation() {
            match code.as_str() {
                "MN" | "MN3" => Some(Self::ManganeseRedox),
                "MG" | "CA" => Some(Self::AlkalineEarthHard),
                _ => None,
            }
        } else {
            None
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
/// `>= 3`-donor $d_{C_\beta} \le 10.50\text{ \AA}$ coordination shell per metal class (`INV-CMM-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompactShellFlags(u8);

impl CompactShellFlags {
    pub const EMPTY: Self = Self(0);
    const TRANSITION: u8 = 1 << 0;
    const MANGANESE: u8 = 1 << 1;
    const ALKALINE_EARTH: u8 = 1 << 2;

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
}

/// Cohesive `CheckMyMetal` coordination-shell geometry summary computed once per 3D spatial contact
/// cluster (`INV-CMM-1`; Harding 2004; Zheng et al. 2014).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MetalShellGeometrySummary {
    pub template_transition_donors: u16,
    pub query_transition_donors: u16,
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
    pub compact_shells: CompactShellFlags,
    /// Mean non-local $C_\alpha$ neighbors within $10.0\text{ \AA}$ (`|i - j| > 1`) across
    /// conserved alkaline-earth donor residues (`0.0` when uncomputed or non-finite).
    pub alkaline_mean_ca_neighbors_10a: f32,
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

/// Evaluates whether a 3D spatial contact cluster satisfies published first-principles inorganic
/// coordination chemistry for `metal_class` (`INV-CMM-1`; Harding 2004 *Acta Cryst. D* 60:849;
/// Andreini et al. 2008 *JBIC* 13:1205; Zheng et al. 2014 *`CheckMyMetal`*).
///
/// Strictly monotone in donor counts, soft/acidic anchor counts, compactness flags, pocket burial,
/// and co-localized organic support; non-finite burial values fail closed to rejection.
#[must_use]
pub fn evaluate_holo_metal_coordination(
    metal_class: MetalClass,
    summary: &MetalShellGeometrySummary,
    organic_support: ClusterOrganicSupport,
) -> MetalCoordinationVerdict {
    let co_assisted = organic_support == ClusterOrganicSupport::CoLocalizedValidatedOrganic;
    match metal_class {
        MetalClass::TransitionThiolateImidazole | MetalClass::IronSulfurCluster => {
            if summary.template_transition_donors >= 3
                && summary.query_transition_donors >= 3
                && summary.template_soft_ch_donors >= 1
                && summary.query_soft_ch_donors >= 1
                && summary.compact_shells.has_transition()
            {
                return MetalCoordinationVerdict::PhysiologicalShell {
                    donor_count: clamp_u16_to_u8(summary.query_transition_donors),
                    soft_donor_count: clamp_u16_to_u8(summary.query_soft_ch_donors),
                };
            }
            if co_assisted
                && summary.template_transition_donors >= 2
                && summary.query_transition_donors >= 2
                && summary.template_soft_ch_donors >= 1
                && summary.query_soft_ch_donors >= 1
            {
                return MetalCoordinationVerdict::OrganicCoAssisted {
                    donor_count: clamp_u16_to_u8(summary.query_transition_donors),
                };
            }
            if summary.template_transition_donors < 3 || summary.template_soft_ch_donors < 1 {
                MetalCoordinationVerdict::RejectedInsufficientDonors
            } else if summary.query_transition_donors < 3 || summary.query_soft_ch_donors < 1 {
                MetalCoordinationVerdict::RejectedUnconservedQuery
            } else {
                MetalCoordinationVerdict::RejectedNonCompactShell
            }
        }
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
        MetalClass::AlkalineEarthHard => {
            let buried = summary.alkaline_mean_ca_neighbors_10a.is_finite()
                && summary.alkaline_mean_ca_neighbors_10a >= ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A;
            if summary.template_alkaline_donors >= 3
                && summary.query_alkaline_donors >= 3
                && summary.template_acidic_de_donors >= 2
                && summary.query_acidic_de_donors >= 2
                && summary.compact_shells.has_alkaline_earth()
                && buried
            {
                return MetalCoordinationVerdict::PhysiologicalShell {
                    donor_count: clamp_u16_to_u8(summary.query_alkaline_donors),
                    soft_donor_count: clamp_u16_to_u8(summary.query_acidic_de_donors),
                };
            }
            if co_assisted
                && summary.template_alkaline_donors >= 1
                && summary.query_alkaline_donors >= 1
            {
                return MetalCoordinationVerdict::OrganicCoAssisted {
                    donor_count: clamp_u16_to_u8(summary.query_alkaline_donors),
                };
            }
            if summary.template_alkaline_donors < 3 || summary.template_acidic_de_donors < 2 {
                MetalCoordinationVerdict::RejectedInsufficientDonors
            } else if summary.query_alkaline_donors < 3 || summary.query_acidic_de_donors < 2 {
                MetalCoordinationVerdict::RejectedUnconservedQuery
            } else if !summary.compact_shells.has_alkaline_earth() {
                MetalCoordinationVerdict::RejectedNonCompactShell
            } else {
                MetalCoordinationVerdict::RejectedCrystalSurfaceExposure
            }
        }
    }
}
