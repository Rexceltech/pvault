//! Canonical Cysteine-Pair 3D Disulfide Geometry SSOT & Cryo-EM Twilight-Zone Abstention
//! (`pvault_3d::hse::disulfide_geom`, `INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, `INV-T1-1`,
//! `INV-A2-1`, `INV-A2-2`, `INV-D3-INTERCHAIN-DISULFIDE-1`).
//!
//! Shared single-source-of-truth kernel invoked by both intra-chain (`cys_matching_and_sasa.rs`,
//! `cys_metal.rs`) and inter-chain (`interchain_disulfide.rs`) disulfide detection.

use super::cys_matching_and_sasa::{
    DISULFIDE_CB_IDEAL_A, DISULFIDE_FALLBACK_MIN_CA_A, DISULFIDE_FALLBACK_MIN_CB_A,
    DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A, DISULFIDE_SG_IDEAL_A,
};
use super::cys_metal::{
    DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A, DisulfideCandidateGeom, DisulfideEvidenceKind,
    IndexedCys, effective_cys_metal_sep,
};
use super::dto::{
    CysRedoxState, DISULFIDE_CA_CUTOFF_A, DISULFIDE_CB_CUTOFF_A, DISULFIDE_CB_NERF_MAX_A,
    DISULFIDE_CB_SHORT_SEP_MAX_A, DISULFIDE_SG_CA_MAX_A, DISULFIDE_SG_CB_MAX_A, DISULFIDE_SG_MAX_A,
    DISULFIDE_SG_MIN_A, DisulfideCysPairDto, HseSapInput,
};
use super::is_mask_set;
use crate::math::{cross, dist_sq, dot, sub};
use crate::nerf::BackboneResidueAtoms;
use crate::state3di::resolve_residue_cb;
use pvault_core::types::ModelAtom;

/// Minimum cosine (`cos(160°)`) for covalent `CB-SG-SG` bond angle
/// (Petersen et al. 1999 mean `104.2° ± 3.5°`; widened `[55°, 160°]` envelope accommodates `.p3d`
/// idealized-NeRF `CA-CB-SG` and NMR/moderate-resolution coordinate uncertainty before demoting
/// out-of-envelope pairs to `QuantizedFallback`, `INV-W1B-DISULFIDE-GEOM-2`).
pub const DISULFIDE_CB_SG_SG_MIN_COS: f32 = -0.939_692_6;
/// Maximum cosine (`cos(55°)`) for covalent `CB-SG-SG` bond angle (`[55°, 160°]`).
pub const DISULFIDE_CB_SG_SG_MAX_COS: f32 = 0.573_576_4;
/// Maximum signed `cos(chi3)` (`cos(15°)`) for covalent `CB-SG-SG-CB` disulfide torsion
/// (Petersen et al. 1999 LH `-87°` / RH `+97°`; excludes planar cis-eclipsed `|chi3| < 15°`
/// `CB–CB` steric / lone-pair clashes while preserving unstrained trans-extended conformations
/// `|chi3| ∈ [15°, 180°]` whose `d_CB` exceeds `4.50 Å`, `INV-W1B-DISULFIDE-GEOM-2`).
pub const DISULFIDE_CHI3_MAX_ABS_COS: f32 = 0.965_925_8;

/// Maximum per-edge deviation penalty (`9_999 mÅ`) within a single evidence tier.
const MAX_DEV_MILLI_A: u32 = 9_999;
/// Additive DP stratum offset for `CbConvergentQuantizedSgFallback` (`Tier 1`), strictly exceeding
/// the maximum 6-edge sum of `Tier 0` (`6 * 9_999 = 59_994 < 100_000`) in `k <= 12` exact bitmask DP.
const DP_STRATUM_SG_FALLBACK_MILLI_A: u32 = 100_000;
/// Additive DP stratum offset for `CbConvergentNoSg` (`Tier 2`), strictly exceeding the maximum
/// 6-edge sum of `Tier 1` (`6 * 109_999 = 659_994 < 1_000_000`) in `k <= 12` exact bitmask DP.
const DP_STRATUM_CB_ONLY_MILLI_A: u32 = 1_000_000;

#[inline]
fn deviation_milli_a(measured_a: f32, ideal_a: f32) -> u32 {
    let raw = ((measured_a - ideal_a).abs() * 1000.0).round();
    let clamped = if raw.is_finite() {
        raw.clamp(0.0, 9_999.0)
    } else {
        9_999.0
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped deviation is explicitly bounded to finite [0.0, 9_999.0]"
    )]
    let out = clamped as u32;
    out
}

/// Canonical 3-tier commensurate Single-Source-of-Truth disulfide pair ranking key shared across
/// intra-chain matching (`cys_matching_and_sasa.rs`), inter-chain matching (`interchain_disulfide.rs`),
/// cryo-EM twilight pairing (`disulfide_geom.rs`), and cross-domain partition (`cys_partition.rs`)
/// (`INV-W1B-DISULFIDE-GEOM-2`).
///
/// Ordering (`Ord`, smaller is better):
/// 1. `evidence_tier`: `0` (`SgHeavyAtomVerified`) < `1` (`CbConvergentQuantizedSgFallback`) < `2` (`CbConvergentNoSg` / `Cβ`-only DTO).
/// 2. `primary_dev_milli_a`: strictly commensurate within each tier — `|d_SG - 2.033| * 1000` for
///    tiers `0` and `1`, `|d_CB - 3.80| * 1000` for tier `2`.
/// 3. `cb_dev_milli_a`: secondary tie-breaker `|d_CB - 3.80| * 1000`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DisulfidePairRankKey {
    pub evidence_tier: u8,
    pub primary_dev_milli_a: u32,
    pub cb_dev_milli_a: u32,
}

impl DisulfidePairRankKey {
    /// Builds the canonical 3-tier ranking key from a evaluated [`DisulfideCandidateGeom`].
    #[inline]
    #[must_use]
    pub fn from_geom(geom: DisulfideCandidateGeom) -> Self {
        let cb_dev_milli_a = deviation_milli_a(geom.cb_dist_a, DISULFIDE_CB_IDEAL_A);
        match geom.evidence {
            DisulfideEvidenceKind::SgHeavyAtomVerified => Self {
                evidence_tier: 0,
                primary_dev_milli_a: geom.sg_dist_a.map_or(MAX_DEV_MILLI_A, |sg| {
                    deviation_milli_a(sg, DISULFIDE_SG_IDEAL_A)
                }),
                cb_dev_milli_a,
            },
            DisulfideEvidenceKind::CbConvergentQuantizedSgFallback => Self {
                evidence_tier: 1,
                primary_dev_milli_a: geom.sg_dist_a.map_or(MAX_DEV_MILLI_A, |sg| {
                    deviation_milli_a(sg, DISULFIDE_SG_IDEAL_A)
                }),
                cb_dev_milli_a,
            },
            DisulfideEvidenceKind::CbConvergentNoSg => Self {
                evidence_tier: 2,
                primary_dev_milli_a: cb_dev_milli_a,
                cb_dev_milli_a,
            },
        }
    }

    /// Builds a Tier-2 (`Cβ`-only) ranking key minimizing `|d_CB - 3.80 Å|` (Petersen et al. 1999).
    #[inline]
    #[must_use]
    pub fn from_cb_distance(cb_dist_a: f32) -> Self {
        let cb_dev_milli_a = deviation_milli_a(cb_dist_a, DISULFIDE_CB_IDEAL_A);
        Self {
            evidence_tier: 2,
            primary_dev_milli_a: cb_dev_milli_a,
            cb_dev_milli_a,
        }
    }

    /// Projects this 3-tier rank key onto an additive `u32` cost for exact bitmask DP (`k <= 12`)
    /// with provable multi-edge lexicographic dominance across all three evidence tiers
    /// (`6 * 9_999 < 100_000`, `6 * 109_999 < 1_000_000`).
    #[inline]
    #[must_use]
    pub const fn dp_cost_milli_a(self) -> u32 {
        match self.evidence_tier {
            0 => self.primary_dev_milli_a,
            1 => DP_STRATUM_SG_FALLBACK_MILLI_A.saturating_add(self.primary_dev_milli_a),
            _ => DP_STRATUM_CB_ONLY_MILLI_A.saturating_add(self.primary_dev_milli_a),
        }
    }
}

/// Maximum $C_\beta - C_\beta$ separation (`5.15 Å`) for the cryo-EM / moderate-resolution
/// (`> 2.20 Å`) twilight-zone disulfide abstention envelope (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
pub const DISULFIDE_CB_CRYOEM_TWILIGHT_MAX_A: f32 = 5.15;
/// Maximum reconstructed $S_\gamma - S_\gamma$ separation (`5.50 Å`) tolerated inside the
/// cryo-EM twilight-zone disulfide abstention envelope (strictly excluding clearly separated
/// reduced thiols `> 5.50 Å`).
pub const DISULFIDE_SG_CRYOEM_TWILIGHT_MAX_A: f32 = 5.50;
/// Minimum finite experimental resolution (`> 2.20 Å`) enabling cryo-EM / moderate-resolution
/// disulfide twilight-zone abstention (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
pub const CRYOEM_DISULFIDE_TWILIGHT_MIN_RES_A: f32 = 2.20;

/// Closed 1-byte policy gating cryo-EM / moderate-resolution (`> 2.20 Å` finite experimental
/// resolution) twilight-zone disulfide abstention (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CryoEmTwilightPolicy {
    /// Strict Petersen (1999) `<= 4.50 Å` disulfide cutoff only (high-res X-ray, AFDB, NMR).
    #[default]
    StrictCutoffOnly = 1,
    /// Experimental templates with finite `resolution > 2.20 Å`: convergent non-divergent pairs
    /// failing strict `VerifiedDisulfide` inside the monotone `[2.50, 5.15] Å` `Cβ` envelope
    /// abstain from `EXPOSED_FREE_CYSTEINE_3D`.
    AllowOver2_2A = 2,
}

const _: () = assert!(core::mem::size_of::<CryoEmTwilightPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CryoEmTwilightPolicy>>() == 1);

impl CryoEmTwilightPolicy {
    /// Derives the canonical twilight-zone policy strictly from experimental provenance and finite
    /// resolution (`> 2.20 Å`), excluding `PredictedApo` and `resolution == None` NMR ensembles.
    #[inline]
    #[must_use]
    pub fn from_experimental_resolution(is_experimental: bool, resolution_a: Option<f32>) -> Self {
        if is_experimental
            && resolution_a
                .is_some_and(|r| r.is_finite() && r > CRYOEM_DISULFIDE_TWILIGHT_MIN_RES_A)
        {
            Self::AllowOver2_2A
        } else {
            Self::StrictCutoffOnly
        }
    }
}

/// Sequence-separation domain descriptor unifying intra-chain and inter-chain cysteine pair
/// geometry evaluation (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CysPairSeparation {
    /// Two cysteines on the same polymer chain with gap-aware effective separation `effective_sep`.
    Intrachain { effective_sep: usize },
    /// Two cysteines on distinct polymer chains in a biological assembly.
    Interchain,
}

/// Closed 3-variant geometric verdict returned by the canonical disulfide SSOT kernel
/// [`evaluate_cys_pair_geometry`] (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum CysPairGeometryVerdict {
    /// Verified covalent disulfide bond (`SG` heavy-atom verified or strict `<= 4.50 Å` convergent).
    VerifiedDisulfide(DisulfideCandidateGeom),
    /// Convergent, non-divergent cysteine pair on a finite `> 2.20 Å` experimental template inside
    /// the monotone cryo-EM twilight envelope (`2.50..=5.15 Å` `Cβ`, `3.00..=7.50 Å` `Cα`,
    /// `sep >= 4` or interchain): abstain from `EXPOSED_FREE_CYSTEINE_3D`.
    CryoEmTwilightAmbiguous { cb_dist_a: f32, ca_dist_a: f32 },
    /// Not a disulfide bond or twilight-zone candidate.
    NotDisulfide,
}

#[derive(Copy, Clone)]
enum SgDisulfideCheck {
    DirectVerified(f32),
    QuantizedFallback(f32),
    Rejected,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SgAngleTorsionCheck {
    Valid = 1,
    AngleOrTorsionOutOfEnvelope = 2,
    DegenerateOrNonFinite = 3,
}

/// Validates Petersen et al. (1999) heavy-atom covalent disulfide bond angles
/// (`CB-SG-SG` in `[55°, 160°]` for both cysteines) and non-cis-eclipsed disulfide torsion
/// (`cos(χ3(CB_a, SG_a, SG_b, CB_b)) <= cos(15°)`, i.e., `|χ3| in [15°, 180°]`) branchlessly in
/// pure stack `f32` vector arithmetic (no `acos`/`atan2`), separating degenerate/non-finite
/// `CB-SG`/`SG-SG` vectors (`DegenerateOrNonFinite`, which fail closed to `Rejected`) from finite
/// vectors outside the direct envelope (`AngleOrTorsionOutOfEnvelope`, which demote to
/// `QuantizedFallback` guarded by strict convergent `CB-CB` backbone geometry and non-clashing
/// floors, `INV-W1B-DISULFIDE-GEOM-2`).
#[inline]
fn evaluate_cb_sg_sg_and_chi3(
    cb_a: [f32; 3],
    sg_a: [f32; 3],
    cb_b: [f32; 3],
    sg_b: [f32; 3],
) -> SgAngleTorsionCheck {
    let u_a = sub(cb_a, sg_a); // SG_a -> CB_a
    let u_b = sub(cb_b, sg_b); // SG_b -> CB_b
    let s_ab = sub(sg_b, sg_a); // SG_a -> SG_b
    let u_a_sq = dot(u_a, u_a);
    let u_b_sq = dot(u_b, u_b);
    let s_sq = dot(s_ab, s_ab);
    if !u_a_sq.is_finite()
        || !u_b_sq.is_finite()
        || !s_sq.is_finite()
        || u_a_sq <= 1e-6
        || u_b_sq <= 1e-6
        || s_sq <= 1e-6
    {
        return SgAngleTorsionCheck::DegenerateOrNonFinite;
    }
    let s_len = s_sq.sqrt();
    let cos_a = dot(u_a, s_ab) / (u_a_sq.sqrt() * s_len);
    let cos_b = -dot(u_b, s_ab) / (u_b_sq.sqrt() * s_len);
    if !cos_a.is_finite() || !cos_b.is_finite() {
        return SgAngleTorsionCheck::DegenerateOrNonFinite;
    }
    if !(DISULFIDE_CB_SG_SG_MIN_COS..=DISULFIDE_CB_SG_SG_MAX_COS).contains(&cos_a)
        || !(DISULFIDE_CB_SG_SG_MIN_COS..=DISULFIDE_CB_SG_SG_MAX_COS).contains(&cos_b)
    {
        return SgAngleTorsionCheck::AngleOrTorsionOutOfEnvelope;
    }
    // b1 = SG_a - CB_a = -u_a, b2 = SG_b - SG_a = s_ab, b3 = CB_b - SG_b = u_b
    // n1_raw = b1 x b2 = -(u_a x s_ab), n2 = b2 x b3 = s_ab x u_b;
    // signed cos(chi3) = dot(n1_raw, n2) / (|n1_raw| |n2|) = -dot(u_a x s_ab, s_ab x u_b) / (|n1| |n2|),
    // where +1.0 is cis-eclipsed (`chi3 = 0°`, steric CB-CB clash) and -1.0 is trans (`chi3 = 180°`).
    let n1 = cross(u_a, s_ab);
    let n2 = cross(s_ab, u_b);
    let n1_sq = dot(n1, n1);
    let n2_sq = dot(n2, n2);
    if !n1_sq.is_finite() || !n2_sq.is_finite() {
        return SgAngleTorsionCheck::DegenerateOrNonFinite;
    }
    if n1_sq <= 1e-6 || n2_sq <= 1e-6 {
        return SgAngleTorsionCheck::AngleOrTorsionOutOfEnvelope;
    }
    let cos_chi3 = -dot(n1, n2) / (n1_sq * n2_sq).sqrt();
    if !cos_chi3.is_finite() {
        return SgAngleTorsionCheck::DegenerateOrNonFinite;
    }
    if cos_chi3 <= DISULFIDE_CHI3_MAX_ABS_COS {
        SgAngleTorsionCheck::Valid
    } else {
        SgAngleTorsionCheck::AngleOrTorsionOutOfEnvelope
    }
}

#[inline]
fn evaluate_sg_disulfide_geometry(
    cb_a: [f32; 3],
    sg_a: [f32; 3],
    cb_b: [f32; 3],
    sg_b: [f32; 3],
    ca_sq: f32,
    cb_sq: f32,
) -> SgDisulfideCheck {
    if ca_sq > DISULFIDE_SG_CA_MAX_A * DISULFIDE_SG_CA_MAX_A
        || cb_sq > DISULFIDE_SG_CB_MAX_A * DISULFIDE_SG_CB_MAX_A
    {
        return SgDisulfideCheck::Rejected;
    }
    let sg_sq = dist_sq(sg_a, sg_b);
    let min_fb_sq = DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A * DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A;
    let max_fb_sq = DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A * DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A;
    if !sg_sq.is_finite() || !(min_fb_sq..=max_fb_sq).contains(&sg_sq) {
        return SgDisulfideCheck::Rejected;
    }
    let angle_check = evaluate_cb_sg_sg_and_chi3(cb_a, sg_a, cb_b, sg_b);
    if angle_check == SgAngleTorsionCheck::DegenerateOrNonFinite {
        return SgDisulfideCheck::Rejected;
    }
    let min_dir_sq = DISULFIDE_SG_MIN_A * DISULFIDE_SG_MIN_A;
    let max_dir_sq = DISULFIDE_SG_MAX_A * DISULFIDE_SG_MAX_A;
    if angle_check == SgAngleTorsionCheck::Valid && (min_dir_sq..=max_dir_sq).contains(&sg_sq) {
        return SgDisulfideCheck::DirectVerified(sg_sq.sqrt());
    }
    // Every `QuantizedFallback` demotion path (whether `d_SG < 1.70 Å`, `d_SG > 2.55 Å`, or
    // `AngleOrTorsionOutOfEnvelope`) unconditionally enforces non-clashing backbone floors
    // (`d_CA >= 3.00 Å`, `d_CB >= 2.50 Å`) so folded-back steric clashes fail closed.
    if ca_sq < DISULFIDE_FALLBACK_MIN_CA_A * DISULFIDE_FALLBACK_MIN_CA_A
        || cb_sq < DISULFIDE_FALLBACK_MIN_CB_A * DISULFIDE_FALLBACK_MIN_CB_A
    {
        return SgDisulfideCheck::Rejected;
    }
    SgDisulfideCheck::QuantizedFallback(sg_sq.sqrt())
}

#[derive(Copy, Clone)]
struct PairVecGeom {
    cb_dist: f32,
    ca_dist: f32,
    proj_a_cos: f32,
    proj_b_cos: f32,
    convergent: bool,
    non_divergent: bool,
}

#[inline]
fn compute_pair_vec_geom(
    atom_a: &BackboneResidueAtoms,
    atom_b: &BackboneResidueAtoms,
    cb_a: [f32; 3],
    cb_b: [f32; 3],
    d_ca: [f32; 3],
    ca_sq: f32,
    cb_sq: f32,
) -> PairVecGeom {
    let cb_dist = cb_sq.sqrt();
    let ca_dist = ca_sq.sqrt();
    let cb_a_vec = sub(cb_a, atom_a.ca);
    let cb_b_vec = sub(cb_b, atom_b.ca);
    let cb_a_sq = dot(cb_a_vec, cb_a_vec);
    let cb_b_sq = dot(cb_b_vec, cb_b_vec);
    let proj_a = dot(d_ca, cb_a_vec);
    let proj_b = dot(d_ca, cb_b_vec);
    // Dimensionless cosines in [-1, 1]; degenerate CA == CB or CA_a == CA_b fail closed to (-1, +1).
    let proj_a_cos = if ca_dist > 1e-6 && cb_a_sq.is_finite() && cb_a_sq > 1e-12 {
        (proj_a / (ca_dist * cb_a_sq.sqrt())).clamp(-1.0, 1.0)
    } else {
        -1.0
    };
    let proj_b_cos = if ca_dist > 1e-6 && cb_b_sq.is_finite() && cb_b_sq > 1e-12 {
        (proj_b / (ca_dist * cb_b_sq.sqrt())).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let convergent = proj_a > 0.0 && proj_b < 0.0;
    let non_divergent = cb_dist <= ca_dist + 0.01 || (cb_dist < ca_dist + 0.30 && convergent);
    PairVecGeom {
        cb_dist,
        ca_dist,
        proj_a_cos,
        proj_b_cos,
        convergent,
        non_divergent,
    }
}

#[inline]
fn evaluate_cryoem_twilight_fallback(
    geom: PairVecGeom,
    sg_a: Option<[f32; 3]>,
    sg_b: Option<[f32; 3]>,
    separation: CysPairSeparation,
) -> CysPairGeometryVerdict {
    // Exclude adjacent `C-C` (`sep == 1`) and reduced `C-x-x-C` (`sep == 3`) catalytic/Zn-finger
    // motifs while permitting `C-x-C` β-turn disulfides (`sep == 2`, e.g., TFRC `Cys556–Cys558`
    // in `11QC_A`) and long-range (`sep >= 4`) / interchain pairs (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
    let sep_ok = match separation {
        CysPairSeparation::Interchain => true,
        CysPairSeparation::Intrachain { effective_sep } => effective_sep >= 2 && effective_sep != 3,
    };
    // Strict convergence OR cryo-EM net-convergent (`d_CB <= d_CA - 0.15 Å` with neither Cβ vector
    // pointing strongly away from the partner Cα, covering ~3.2 Å cryo-EM backbone/Cβ uncertainty
    // such as `8GGM_R` `Cys184–Cys190` at `d_CA = 5.87 Å, d_CB = 4.96 Å`).
    let geometry_convergent = (geom.convergent && geom.non_divergent)
        || (geom.cb_dist <= geom.ca_dist - 0.15
            && geom.proj_a_cos > -0.25
            && geom.proj_b_cos < 0.25);
    if !sep_ok
        || !geometry_convergent
        || !(DISULFIDE_FALLBACK_MIN_CB_A..=DISULFIDE_CB_CRYOEM_TWILIGHT_MAX_A)
            .contains(&geom.cb_dist)
        || !(DISULFIDE_FALLBACK_MIN_CA_A..=DISULFIDE_SG_CA_MAX_A).contains(&geom.ca_dist)
    {
        return CysPairGeometryVerdict::NotDisulfide;
    }
    if let (Some(sa), Some(sb)) = (sg_a, sg_b) {
        let sg_sq = dist_sq(sa, sb);
        let min_sq =
            DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A * DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A;
        let max_sq = DISULFIDE_SG_CRYOEM_TWILIGHT_MAX_A * DISULFIDE_SG_CRYOEM_TWILIGHT_MAX_A;
        if !sg_sq.is_finite() || !(min_sq..=max_sq).contains(&sg_sq) {
            return CysPairGeometryVerdict::NotDisulfide;
        }
    }
    CysPairGeometryVerdict::CryoEmTwilightAmbiguous {
        cb_dist_a: geom.cb_dist,
        ca_dist_a: geom.ca_dist,
    }
}

/// Canonical single-source-of-truth cysteine-pair 3D disulfide geometry kernel shared by both
/// intra-chain and inter-chain detection (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, `INV-T1-1`,
/// `INV-A2-1`, `INV-A2-2`, `INV-D3-INTERCHAIN-DISULFIDE-1`).
#[must_use]
pub fn evaluate_cys_pair_geometry(
    atom_a: &BackboneResidueAtoms,
    atom_b: &BackboneResidueAtoms,
    sg_a: Option<[f32; 3]>,
    sg_b: Option<[f32; 3]>,
    separation: CysPairSeparation,
    twilight_policy: CryoEmTwilightPolicy,
) -> CysPairGeometryVerdict {
    if matches!(separation, CysPairSeparation::Intrachain { effective_sep } if effective_sep < 2) {
        return CysPairGeometryVerdict::NotDisulfide;
    }
    let cb_a = resolve_residue_cb(atom_a);
    let cb_b = resolve_residue_cb(atom_b);
    let d_ca = sub(atom_b.ca, atom_a.ca);
    let ca_sq = dot(d_ca, d_ca);
    let d_cb = sub(cb_b, cb_a);
    let cb_sq = dot(d_cb, d_cb);
    if !ca_sq.is_finite() || !cb_sq.is_finite() {
        return CysPairGeometryVerdict::NotDisulfide;
    }

    let (fallback_sg_dist, sg_strict_rejected) = if let (Some(sa), Some(sb)) = (sg_a, sg_b) {
        match evaluate_sg_disulfide_geometry(cb_a, sa, cb_b, sb, ca_sq, cb_sq) {
            SgDisulfideCheck::DirectVerified(sg_dist) => {
                return CysPairGeometryVerdict::VerifiedDisulfide(DisulfideCandidateGeom {
                    cb_dist_a: cb_sq.sqrt(),
                    ca_dist_a: ca_sq.sqrt(),
                    sg_dist_a: Some(sg_dist),
                    evidence: DisulfideEvidenceKind::SgHeavyAtomVerified,
                });
            }
            SgDisulfideCheck::QuantizedFallback(sg_dist) => (Some(sg_dist), false),
            SgDisulfideCheck::Rejected => (None, true),
        }
    } else {
        (None, false)
    };

    let geom = compute_pair_vec_geom(atom_a, atom_b, cb_a, cb_b, d_ca, ca_sq, cb_sq);
    let is_short_sep =
        matches!(separation, CysPairSeparation::Intrachain { effective_sep } if effective_sep <= 3);
    let passes_strict_backbone = !sg_strict_rejected
        && ca_sq <= DISULFIDE_CA_CUTOFF_A * DISULFIDE_CA_CUTOFF_A
        && cb_sq <= DISULFIDE_CB_NERF_MAX_A * DISULFIDE_CB_NERF_MAX_A
        && (!is_short_sep || cb_sq <= DISULFIDE_CB_SHORT_SEP_MAX_A * DISULFIDE_CB_SHORT_SEP_MAX_A)
        && geom.non_divergent
        && if is_short_sep {
            geom.cb_dist <= DISULFIDE_CB_SHORT_SEP_MAX_A
        } else if geom.cb_dist <= 4.05 {
            true
        } else {
            geom.cb_dist <= DISULFIDE_CB_CUTOFF_A && geom.convergent
        };

    if passes_strict_backbone {
        let evidence = if fallback_sg_dist.is_some() {
            DisulfideEvidenceKind::CbConvergentQuantizedSgFallback
        } else {
            DisulfideEvidenceKind::CbConvergentNoSg
        };
        return CysPairGeometryVerdict::VerifiedDisulfide(DisulfideCandidateGeom {
            cb_dist_a: geom.cb_dist,
            ca_dist_a: geom.ca_dist,
            sg_dist_a: fallback_sg_dist,
            evidence,
        });
    }

    if twilight_policy == CryoEmTwilightPolicy::AllowOver2_2A {
        return evaluate_cryoem_twilight_fallback(geom, sg_a, sg_b, separation);
    }
    CysPairGeometryVerdict::NotDisulfide
}

/// Evaluates cryo-EM twilight-zone cysteine pairs strictly on remaining unmatched non-metal
/// cysteines outside `disulfide_register_untrusted_mask`, using deterministic greedy 1-to-1
/// matching ordered canonically by `(DisulfidePairRankKey::from_cb_only(cb_dist), atom_i, atom_j)`
/// (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`, `INV-W1B-DISULFIDE-GEOM-2`).
pub(super) fn pair_cryoem_twilight_disulfides(
    input: &HseSapInput<'_>,
    cys_entries: &[IndexedCys],
    per_residue_state: &[Option<CysRedoxState>],
) -> (Vec<DisulfideCysPairDto<ModelAtom>>, Option<Vec<bool>>) {
    if input.cryo_em_twilight_policy != CryoEmTwilightPolicy::AllowOver2_2A || cys_entries.len() < 2
    {
        return (Vec::new(), None);
    }
    let mut candidates: Vec<(f32, f32, usize, usize)> = Vec::new();
    for (idx_a, &a) in cys_entries.iter().enumerate() {
        if per_residue_state[a.atom_idx].is_some()
            || is_mask_set(input.disulfide_register_untrusted_mask, a.atom_idx)
        {
            continue;
        }
        for &b in cys_entries.iter().skip(idx_a + 1) {
            if per_residue_state[b.atom_idx].is_some()
                || is_mask_set(input.disulfide_register_untrusted_mask, b.atom_idx)
            {
                continue;
            }
            let (i, j, sg_i, sg_j) = if a.atom_idx <= b.atom_idx {
                (a.atom_idx, b.atom_idx, a.sg, b.sg)
            } else {
                (b.atom_idx, a.atom_idx, b.sg, a.sg)
            };
            let sep = effective_cys_metal_sep(input.atoms, input.polymer_gap_runs, i, j);
            if let CysPairGeometryVerdict::CryoEmTwilightAmbiguous {
                cb_dist_a,
                ca_dist_a,
            } = evaluate_cys_pair_geometry(
                &input.atoms[i],
                &input.atoms[j],
                sg_i,
                sg_j,
                CysPairSeparation::Intrachain { effective_sep: sep },
                CryoEmTwilightPolicy::AllowOver2_2A,
            ) {
                candidates.push((cb_dist_a, ca_dist_a, i, j));
            }
        }
    }
    if candidates.is_empty() {
        return (Vec::new(), None);
    }
    candidates.sort_by(|x, y| {
        DisulfidePairRankKey::from_cb_distance(x.0)
            .cmp(&DisulfidePairRankKey::from_cb_distance(y.0))
            .then_with(|| x.2.cmp(&y.2))
            .then_with(|| x.3.cmp(&y.3))
    });
    let mut used = vec![false; per_residue_state.len()];
    let mut pairs = Vec::new();
    for (cb_dist_a, ca_dist_a, i, j) in candidates {
        if used[i] || used[j] {
            continue;
        }
        if let (Some(res_i_1based), Some(res_j_1based)) =
            (input.atom_pos1_opt(i), input.atom_pos1_opt(j))
        {
            used[i] = true;
            used[j] = true;
            pairs.push(DisulfideCysPairDto {
                res_i_1based,
                res_j_1based,
                cb_distance_a: (cb_dist_a * 100.0).round() / 100.0,
                ca_distance_a: (ca_dist_a * 100.0).round() / 100.0,
            });
        }
    }
    if pairs.is_empty() {
        (Vec::new(), None)
    } else {
        (pairs, Some(used))
    }
}
