//! Published ER Oligosaccharyltransferase (OST) N-Glycosylation Kinetics & 3D Steric
//! Accessibility Classifier (`INV-W2A-NGLYC-OST-6`).
//!
//! Grounded strictly in peer-reviewed biochemical and structural literature:
//! - Gavel & von Heijne (1990) *Protein Eng.* 3:433–442 (`N-X-T` > `N-X-S` OST affinity; `Pro` at
//!   `+1`/`+3` forbidden).
//! - Shakin-Eshleman et al. (1996) *J. Biol. Chem.* 271:6363–6366 (`X ∈ {W, D, E, L}` at `+1`
//!   suppresses `N-X-S` core-glycosylation efficiency in the ER while `N-X-T` remains robust).
//! - Shrimal et al. (2013) *J. Cell Biol.* 201:81–95 (extreme C-terminal sequons within `<= 60 aa`
//!   of the C-terminus escape co-translational STT3A transfer; `N-X-S` sites in this tail suffer
//!   sharply reduced occupancy unless rescued post-translationally by STT3B).
//! - Petrescu et al. (2004) *Glycobiology* 14:103–114 & Allen et al. (1995) *Biochemistry*
//!   34:14764–14771 (3D steric burial `HSE-up`, rigid secondary-structure core packing, and local
//!   covalent disulfide steric competition inhibit OST transfer).

use crate::types::Residue;

/// Extreme C-terminal STT3A co-translational escape distance (`<= 60 aa` from cargo C-terminus,
/// Shrimal et al. 2013 *J. Cell Biol.* 201:81–95).
pub const NGLYC_CTERM_STT3A_CUTOFF_AA: u16 = 60;

/// Unconditional 3D deep steric burial ceiling (`HSE-up > 12`, Petrescu et al. 2004; aligned with
/// `SURFACE_LIABILITY_HSE_UP_MAX = 12`).
pub const NGLYC_DEEP_BURIAL_HSE_UP_MAX: u8 = 12;

/// Moderate 3D steric burial threshold (`HSE-up > 8`) above which post-translational STT3B-only
/// C-terminal `N-X-S` sequons (`<= 60 aa`, Shrimal et al. 2013) or `WithinSequonTripeptide`
/// covalent disulfide-locked `N-C-S` sequons (Allen et al. 1995) are sterically occluded.
pub const NGLYC_MODERATE_BURIAL_HSE_UP_MAX: u8 = 8;

/// Minimum structured 3D packing (`HSE-up >= 4`) above which secondary-structure core `N-X-S`
/// sites are classified as [`NglycOccupancyTier::ReducedOccupancy`].
pub const NGLYC_COMPOUND_CTERM_HSE_UP_MIN: u8 = 4;

/// Closed 1-byte ER OST N-glycosylation occupancy classification (`size_of::<Option<Self>>() == 1`,
/// `INV-W2A-NGLYC-OST-6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NglycOccupancyTier {
    /// Favorable OST kinetics (`N-X-T` or uninhibited `N-X-S`) and sterically accessible (or `Unmodeled1d`).
    HighOccupancy = 1,
    /// Single-factor kinetic attenuation (`N-[WDEL]-S`, extreme C-terminal `<= 60 aa` `N-X-S`, or
    /// both under `Unmodeled1d`), or moderate 3D steric crowding / flanking disulfide proximity.
    ReducedOccupancy = 2,
    /// Strictly `Modeled3d`-verified steric occlusion or compounded steric + kinetic inhibition;
    /// excluded from active 3D OST-accessible glycosylation warnings.
    StericallyOccludedOrInhibited = 3,
}

const _: () = assert!(core::mem::size_of::<NglycOccupancyTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NglycOccupancyTier>>() == 1);

impl NglycOccupancyTier {
    /// Returns `true` iff this site remains OST-accessible (`HighOccupancy` or `ReducedOccupancy`).
    #[inline]
    #[must_use]
    pub const fn is_ost_accessible(self) -> bool {
        !matches!(self, Self::StericallyOccludedOrInhibited)
    }

    /// Canonical lowercase tier label.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HighOccupancy => "high_occupancy",
            Self::ReducedOccupancy => "reduced_occupancy",
            Self::StericallyOccludedOrInhibited => "sterically_occluded_or_inhibited",
        }
    }
}

/// Closed 1-byte local 3D secondary-structure fold classification at a sequon `Asn`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Nglyc3dLocalFold {
    CoilOrTurn = 1,
    SecondaryStructureCore = 2,
}

const _: () = assert!(core::mem::size_of::<Nglyc3dLocalFold>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Nglyc3dLocalFold>>() == 1);

/// Closed 1-byte proximity of a covalent 3D disulfide-bonded `Cys` to a canonical `N-X-[ST]` sequon.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Nglyc3dDisulfideProximity {
    /// No covalent 3D disulfide-bonded `Cys` at `pos - 1`, `pos + 1`, or `pos + 3`.
    None = 1,
    /// Covalent 3D disulfide-bonded `Cys` at immediate sequon flank (`pos - 1` or `pos + 3`).
    AdjacentFlank = 2,
    /// Covalent 3D disulfide-bonded `Cys` directly at sequon `X` (`pos + 1`, i.e., `N-C-[ST]`).
    WithinSequonTripeptide = 3,
}

const _: () = assert!(core::mem::size_of::<Nglyc3dDisulfideProximity>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Nglyc3dDisulfideProximity>>() == 1);

/// Closed 3D steric evidence state at a canonical `N-{P}-[ST]-{P}` sequon (`Unmodeled1d` enforces
/// strict conservative 1D abstention so no sequon is ever classified `StericallyOccludedOrInhibited`
/// without modeled 3D geometry).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Nglyc3dStericEvidence {
    Unmodeled1d,
    Modeled3d {
        hse_up: u8,
        local_fold: Nglyc3dLocalFold,
        disulfide_proximity: Nglyc3dDisulfideProximity,
    },
}

/// Cohesive domain input for [`classify_nglyc_ost_site`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NglycOstSiteInput {
    /// Residue at sequon position `+1` (`X` in `N-X-[ST]`).
    pub x_res: Residue,
    /// Residue at sequon position `+2` (`S` or `T` in `N-X-[ST]`).
    pub st_res: Residue,
    /// Distance in residues from sequon `Asn` to the cargo C-terminal boundary (`c_end - asn_pos`).
    pub c_term_dist_aa: u16,
    /// Optional modeled 3D steric accessibility evidence at the sequon `Asn`.
    pub steric_3d: Nglyc3dStericEvidence,
}

/// Returns `true` iff `x_res` is a Shakin-Eshleman et al. (1996) inhibitory `+1` residue
/// (`W, D, E, L`) for `N-X-S` sequons.
#[inline]
#[must_use]
pub const fn is_shakin_eshleman_inhibitory_x(x_res: Residue) -> bool {
    matches!(x_res, Residue::W | Residue::D | Residue::E | Residue::L)
}

/// Single-source-of-truth classifier of covalent 3D disulfide proximity around 1-based sequon `Asn`
/// position `asn_pos_1based` against a sorted slice of 1-based disulfide-bonded `Cys` positions
/// (`INV-W2A-NGLYC-OST-6`, canonical single source of truth across construct audit callers).
#[inline]
#[must_use]
pub fn classify_nglyc_disulfide_proximity(
    asn_pos_1based: u16,
    sorted_disulfide_cys_1based: &[u16],
) -> Nglyc3dDisulfideProximity {
    if sorted_disulfide_cys_1based.is_empty() || asn_pos_1based == 0 {
        return Nglyc3dDisulfideProximity::None;
    }
    if let Some(x_pos) = asn_pos_1based.checked_add(1)
        && sorted_disulfide_cys_1based.binary_search(&x_pos).is_ok()
    {
        return Nglyc3dDisulfideProximity::WithinSequonTripeptide;
    }
    let has_prev = asn_pos_1based
        .checked_sub(1)
        .is_some_and(|p| p > 0 && sorted_disulfide_cys_1based.binary_search(&p).is_ok());
    let has_p3 = asn_pos_1based
        .checked_add(3)
        .is_some_and(|p| sorted_disulfide_cys_1based.binary_search(&p).is_ok());
    if has_prev || has_p3 {
        Nglyc3dDisulfideProximity::AdjacentFlank
    } else {
        Nglyc3dDisulfideProximity::None
    }
}

/// Classifies a canonical `N-{P}-[ST]-{P}` sequon into [`NglycOccupancyTier`] from published ER
/// OST kinetics (Gavel & von Heijne 1990; Shakin-Eshleman et al. 1996; Shrimal et al. 2013) and
/// optional 3D steric evidence (Petrescu et al. 2004; Allen et al. 1995).
///
/// Guarantees:
/// - `Nglyc3dStericEvidence::Unmodeled1d` strictly caps at [`NglycOccupancyTier::ReducedOccupancy`]
///   (never returns [`NglycOccupancyTier::StericallyOccludedOrInhibited`]).
/// - Monotonic in `hse_up` (increasing burial never upgrades occupancy tier), monotonic in `N-X-T`
///   vs. `N-X-S`, monotonic in `c_term_dist_aa` (moving closer to C-terminus never upgrades tier),
///   and monotonic in disulfide proximity (`None <= AdjacentFlank <= WithinSequonTripeptide`).
#[must_use]
pub const fn classify_nglyc_ost_site(input: NglycOstSiteInput) -> NglycOccupancyTier {
    let is_nxs = matches!(input.st_res, Residue::S);
    let has_inhibitory_x = is_nxs && is_shakin_eshleman_inhibitory_x(input.x_res);
    let has_cterm_nxs = is_nxs && input.c_term_dist_aa <= NGLYC_CTERM_STT3A_CUTOFF_AA;
    let has_1d_attenuation = has_inhibitory_x || has_cterm_nxs;

    match input.steric_3d {
        Nglyc3dStericEvidence::Unmodeled1d => {
            if has_1d_attenuation {
                NglycOccupancyTier::ReducedOccupancy
            } else {
                NglycOccupancyTier::HighOccupancy
            }
        }
        Nglyc3dStericEvidence::Modeled3d {
            hse_up,
            local_fold,
            disulfide_proximity,
        } => {
            let tripeptide_disulfide = matches!(
                disulfide_proximity,
                Nglyc3dDisulfideProximity::WithinSequonTripeptide
            );
            let flank_disulfide = matches!(
                disulfide_proximity,
                Nglyc3dDisulfideProximity::AdjacentFlank
            );
            let in_ss_core = matches!(local_fold, Nglyc3dLocalFold::SecondaryStructureCore);

            if hse_up > NGLYC_DEEP_BURIAL_HSE_UP_MAX {
                return NglycOccupancyTier::StericallyOccludedOrInhibited;
            }
            if hse_up > NGLYC_MODERATE_BURIAL_HSE_UP_MAX
                && (has_cterm_nxs || (is_nxs && tripeptide_disulfide))
            {
                return NglycOccupancyTier::StericallyOccludedOrInhibited;
            }
            if has_cterm_nxs && (tripeptide_disulfide || has_inhibitory_x) {
                return NglycOccupancyTier::StericallyOccludedOrInhibited;
            }
            if has_1d_attenuation
                || tripeptide_disulfide
                || flank_disulfide
                || hse_up > NGLYC_MODERATE_BURIAL_HSE_UP_MAX
                || (is_nxs && in_ss_core && hse_up >= NGLYC_COMPOUND_CTERM_HSE_UP_MIN)
            {
                NglycOccupancyTier::ReducedOccupancy
            } else {
                NglycOccupancyTier::HighOccupancy
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nglyc_ost_unmodeled_1d_never_suppresses_to_occluded() {
        for x_res in [
            Residue::A,
            Residue::W,
            Residue::D,
            Residue::E,
            Residue::L,
            Residue::C,
        ] {
            for st_res in [Residue::S, Residue::T] {
                for c_dist in [0u16, 15, 60, 61, 300] {
                    let tier = classify_nglyc_ost_site(NglycOstSiteInput {
                        x_res,
                        st_res,
                        c_term_dist_aa: c_dist,
                        steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
                    });
                    assert!(
                        tier.is_ost_accessible(),
                        "Unmodeled1d must never return StericallyOccludedOrInhibited (x={x_res:?}, st={st_res:?}, c_dist={c_dist})"
                    );
                }
            }
        }
        assert_eq!(
            classify_nglyc_ost_site(NglycOstSiteInput {
                x_res: Residue::W,
                st_res: Residue::S,
                c_term_dist_aa: 20,
                steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
            }),
            NglycOccupancyTier::ReducedOccupancy
        );
        assert_eq!(
            classify_nglyc_ost_site(NglycOstSiteInput {
                x_res: Residue::W,
                st_res: Residue::T,
                c_term_dist_aa: 20,
                steric_3d: Nglyc3dStericEvidence::Unmodeled1d,
            }),
            NglycOccupancyTier::HighOccupancy
        );
    }

    #[test]
    fn nglyc_ost_monotonicity_across_hse_st_cterm_and_disulfide() {
        let folds = [
            Nglyc3dLocalFold::CoilOrTurn,
            Nglyc3dLocalFold::SecondaryStructureCore,
        ];
        let disulfides = [
            Nglyc3dDisulfideProximity::None,
            Nglyc3dDisulfideProximity::AdjacentFlank,
            Nglyc3dDisulfideProximity::WithinSequonTripeptide,
        ];
        for x_res in [Residue::A, Residue::E, Residue::L, Residue::W] {
            for st_res in [Residue::T, Residue::S] {
                for c_dist in [200u16, 60, 10] {
                    for local_fold in folds {
                        for dis in disulfides {
                            // Increasing hse_up must monotonically worsen (increase enum rank)
                            let mut prev = NglycOccupancyTier::HighOccupancy;
                            for hse_up in 0u8..=20 {
                                let cur = classify_nglyc_ost_site(NglycOstSiteInput {
                                    x_res,
                                    st_res,
                                    c_term_dist_aa: c_dist,
                                    steric_3d: Nglyc3dStericEvidence::Modeled3d {
                                        hse_up,
                                        local_fold,
                                        disulfide_proximity: dis,
                                    },
                                });
                                assert!(
                                    cur >= prev,
                                    "HSE-up monotonicity violated at hse_up={hse_up}: prev={prev:?}, cur={cur:?}"
                                );
                                prev = cur;
                            }
                        }
                    }
                }
            }
        }
        // N-X-T must always be at least as accessible (<= enum rank) as N-X-S
        for x_res in [Residue::A, Residue::W, Residue::D, Residue::E, Residue::L] {
            for hse_up in [0u8, 6, 9, 11, 13] {
                for c_dist in [200u16, 40] {
                    for local_fold in folds {
                        let t_tier = classify_nglyc_ost_site(NglycOstSiteInput {
                            x_res,
                            st_res: Residue::T,
                            c_term_dist_aa: c_dist,
                            steric_3d: Nglyc3dStericEvidence::Modeled3d {
                                hse_up,
                                local_fold,
                                disulfide_proximity: Nglyc3dDisulfideProximity::None,
                            },
                        });
                        let s_tier = classify_nglyc_ost_site(NglycOstSiteInput {
                            x_res,
                            st_res: Residue::S,
                            c_term_dist_aa: c_dist,
                            steric_3d: Nglyc3dStericEvidence::Modeled3d {
                                hse_up,
                                local_fold,
                                disulfide_proximity: Nglyc3dDisulfideProximity::None,
                            },
                        });
                        assert!(
                            t_tier <= s_tier,
                            "N-X-T must be >= N-X-S occupancy (x={x_res:?}, hse={hse_up}, c_dist={c_dist})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nglyc_disulfide_proximity_classifies_tripeptide_and_flanks() {
        let ss = [9u16, 21, 33, 50];
        assert_eq!(
            classify_nglyc_disulfide_proximity(20, &ss),
            Nglyc3dDisulfideProximity::WithinSequonTripeptide
        );
        assert_eq!(
            classify_nglyc_disulfide_proximity(10, &ss),
            Nglyc3dDisulfideProximity::AdjacentFlank
        );
        assert_eq!(
            classify_nglyc_disulfide_proximity(30, &ss),
            Nglyc3dDisulfideProximity::AdjacentFlank
        );
        assert_eq!(
            classify_nglyc_disulfide_proximity(40, &ss),
            Nglyc3dDisulfideProximity::None
        );
    }
}
