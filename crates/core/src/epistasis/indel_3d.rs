//! Physics-Inspired Parameterized 3D Structural Indel Prior & Boltzmann Register Marginalization
//! (`pvault_core::epistasis::indel_3d`, `INV-INDEL-3D-PHYSICS-1`).
//!
//! Combines experimental physicochemical reference tables with empirically parameterized 3D
//! structural prior weights in base-2 bits (all strictly `<= 0.0`):
//! - **Term A** (*Engh & Huber 1991*): $C_\alpha$ backbone closure strain vs. `3.80 Å` trans-peptide
//!   contour across unbroken `chain_seg_id` segments strictly inside the active envelope, scaled by
//!   an empirical closure weight (`INDEL_3D_CLOSURE_BITS_PER_A`).
//! - **Term B** (*Pascarella & Argos 1992*; *Benner et al. 1993*; *Tsuboyama et al. 2023*):
//!   break-aware Kabsch–Sander DSSP secondary-structure interior vs. cap vs. turn/loop empirical
//!   prior penalties and affine extension factors.
//! - **Term C** (*Eriksson et al. 1992*; *Zamyatnin 1972* / *Richards 1974*; *Pace & Scholtz 1998*;
//!   *Hamelryck 2005*; *Mezei 2003*; *Dutton et al. 2024*): experimental Zamyatnin/Richards residue
//!   volumes and Pace–Scholtz (1998) $\alpha$-helix propensity $\Delta\Delta G / RT$ combined with
//!   empirically parameterized burial-weighted cavity, steric, charge-desolvation, and
//!   sheet-proline prior scales (plus optional `PVVEP07` `Struct3d` Shannon structural constraint
//!   `I_3D(a)` in `[0, log2(20)]` on analytical paths).
//! - **Term D** (*Hopf et al. 2017*; *Rost 1999*; *Jumper et al. 2021*): single-count per-site
//!   precision fusion `w_3D(c) = c_3D(a_c) / (1 + r_MSA)` with run-level
//!   monotone affine gap-open weighting and universal Boltzmann Log-Mean-Exp register
//!   marginalization over exact sequence-equivalent homopolymer and tandem-repeat runs.

use super::canonical_aa_index;
use super::evaluator::{BatchDeletionPolicy, attenuate_terminal_idr_deletion};
use super::indel_hmm::{
    ColumnIndelProfile, IndelRunSpan, score_deletion_run, score_internal_insertion,
};
use super::site_reliability::{
    ADAPTIVE_FUSION_NEFF_HALF_SAT, MsaFusionContext, OptionalUnitQ8, SiteFusionReliability,
};
use super::types::{DeletionRunScore, score_batch_deletion_run_with_policy_detail};
use crate::types::{CentroidCol, Construct, Residue, Span0};
use serde::{Deserialize, Serialize};

pub use crate::blosum::LOG2_20_BITS;

/// Closed 1-byte pure-3D structural indel physics mode carried in `RawPvvep08Header::config_pad[0]`
/// (`INV-V80-INDEL-PHYS-C2-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pvvep08IndelPhysMode {
    /// Legacy `v7.2.1` empirically bit-weighted 3D indel prior (`config_pad[0] == 0`, default).
    #[default]
    C1V721 = 0,
    /// Physics-inspired structural indel potential `C2` (`c2_fix_ins_bbvol_anmclos`,
    /// `config_pad[0] == 1`): combines experimental Zamyatnin residue volumes, Pace–Scholtz helix
    /// propensity, and literature H-bond (`-1.0/-2.0 kcal/mol`), buried-charge (`1.50 kcal/mol`),
    /// and `SheetInterior` Proline (`3.00 kcal/mol`) penalties with an empirically selected
    /// `0.25 kcal/(mol·Å²)` quadratic ANM closure spring (capped at `6.0 Å`) and an Eriksson
    /// `0.024 kcal/(mol·Å³)` cavity-slope extension (Gly-subtracted on deletions, full Zamyatnin
    /// volume on insertions) at `1 / RT` (`298.15 K`).
    C2FixInsBbvolAnmclos = 1,
}

const _: () = assert!(core::mem::size_of::<Pvvep08IndelPhysMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Pvvep08IndelPhysMode>>() == 1);

impl Pvvep08IndelPhysMode {
    /// Parses a wire header byte fail-closed (`0 => C1V721`, `1 => C2FixInsBbvolAnmclos`, `>=2 => None`).
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::C1V721),
            1 => Some(Self::C2FixInsBbvolAnmclos),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Glycine residue volume (Å³, Zamyatnin 1972) subtracted on `C2` deletion cavities.
const GLY_ZAMYATNIN_VOLUME_A3: f64 = 60.1;
/// Fallback excess side-chain volume (Å³) for non-canonical residues on `C2` deletions.
const C2_DEL_UNKNOWN_VOL_EX_A3: f64 = 50.0;
/// Fallback full residue volume (Å³) for non-canonical residues on `C2` insertions.
const C2_INS_UNKNOWN_VOL_A3: f64 = 110.0;
/// Eriksson et al. (1992) hydrophobic cavity / steric packing cost (`kcal/mol/Å³`).
const LIT_ERIKSSON_CAVITY_KCAL_PER_A3: f64 = 0.024;
/// Buried charged-residue desolvation cost (`kcal/mol`) in `C2` insertions.
const LIT_BURIED_CHARGE_KCAL: f64 = 1.50;
/// Proline `SheetInterior` amide-H donor disruption cost (`kcal/mol`) in `C2` insertions.
const LIT_SHEET_PRO_KCAL: f64 = 3.00;
/// Upper excess-distance cap (`Å`) for quadratic ANM deletion loop closure in `C2`.
const LIT_WLC_MAX_EXCESS_A: f64 = 6.0;
/// Anisotropic Network Model spring constant (`kcal/mol/Å²`) for `C2` deletion closure.
const C2_ANM_CLOSURE_K_KCAL_PER_A2: f64 = 0.25;

/// Canonical trans-peptide $C_\alpha(i) - C_\alpha(i+1)$ contour distance (`3.80 Å`, Engh & Huber 1991).
pub const TRANS_PEPTIDE_CA_CONTOUR_A: f32 = 3.80;

/// Backbone closure strain scale in bits per Ångström of excess $C_\alpha$ bridge distance
/// above [`TRANS_PEPTIDE_CA_CONTOUR_A`] (*Engh & Huber 1991*).
pub const INDEL_3D_CLOSURE_BITS_PER_A: f32 = 0.65;

/// Affine secondary-structure extension factor for multi-residue deletions (`(0, 1]`).
pub const INDEL_3D_SS_DEL_EXTEND_FACTOR: f32 = 0.50;

/// Affine secondary-structure extension factor for multi-residue insertions (`(0, 1]`).
pub const INDEL_3D_SS_INS_EXTEND_FACTOR: f32 = 0.35;

/// Buried cavity destabilization scale (bits at full burial $\beta_{\text{eff}} = 1$ and
/// Trp volume $v_{\text{norm}} = 1$, *Eriksson et al. 1992*; *Zamyatnin 1972* / *Richards 1974*).
pub const INDEL_3D_DEL_CAVITY_BITS: f32 = 2.50;

/// Weight on 3D structural sequence-constraint information content $I_{\text{3D}}(a)$
/// (bits) when scoring deletions at mapped 3D sites.
pub const INDEL_3D_DEL_STRUCT3D_INFO_WEIGHT: f32 = 0.60;

/// Strictly monotonic structural gap-open penalty (bits) for 3D-only analytical indels.
const INDEL_3D_GAP_OPEN_BITS: f32 = -1.0;

/// Structural gap-extension penalty (bits/residue) for coil/exposed 3D-only analytical indels.
const INDEL_3D_COIL_EXTEND_BITS: f32 = -0.5;

/// Transmembrane attenuation factor for single-chain 3D structural constraint information.
const INDEL_3D_TM_ATTENUATION: f32 = 0.55;

/// Exposed oligomeric-interface attenuation floor for 3D structural constraint information.
const INDEL_3D_OLIGOMER_IFACE_ATTENUATION: f32 = 0.35;

/// Buried steric insertion clash scale (bits at $\beta_{\text{junc}} = 1, v_{\text{norm}} = 1$).
pub const INDEL_3D_INS_STERIC_BITS: f32 = 2.20;

/// Buried charged-residue (`D, E, K, R`) desolvation scale for insertions (bits at $\beta_{\text{junc}} = 1$).
pub const INDEL_3D_INS_CHARGE_BURIAL_BITS: f32 = 1.40;

/// Thermodynamic thermal energy inverse `1 / (R * T)` at `T = 298.15 K`
/// (`R = 1.9872e-3 kcal/(mol·K)` -> `RT = 0.59248 kcal/mol`, `1/RT = 1.6878 nats/(kcal/mol)`).
const INV_RT_NATS_PER_KCAL: f64 = 1.0 / 0.592_48;

/// Pace & Scholtz (1998) $\alpha$-helix breaker penalty scale (`1 / (RT ln 2) ≈ 2.4350 bits/(kcal/mol)`
/// at `T = 298.15 K`), unified identically with [`INV_RT_NATS_PER_KCAL`] in `score_pure_3d_ins_phys_nats`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Physical 1/(RT ln 2) ≈ 2.4350 bits/(kcal/mol) fits cleanly in f32"
)]
pub const INDEL_3D_INS_HELIX_BREAKER_BITS_PER_KCAL: f32 =
    (INV_RT_NATS_PER_KCAL * core::f64::consts::LOG2_E) as f32;

/// Proline amide-H donor disruption penalty (bits) for insertions strictly inside `SheetInterior`.
pub const INDEL_3D_INS_SHEET_PRO_BITS: f32 = 2.20;

/// Neutral normalized volume fallback for non-canonical / ambiguous residue codes (`B, Z, J, U, O, X`).
const NEUTRAL_RESIDUE_VOLUME_NORM: f32 = 0.60;

/// Boltzmann inverse temperature ($\beta_{\text{reg}} = 2.0\text{ bits}^{-1}$) governing
/// Log-Mean-Exp register marginalization across exact sequence-equivalent indel placements.
pub const INDEL_BOLTZMANN_BETA_BITS: f32 = 2.0;

/// Hard upper bound on evaluated registers per degenerate homopolymer/tandem-repeat indel
/// (deterministic striding across `(r_min, r_max)` preserves exact shift invariance for all lengths).
pub const MAX_BOLTZMANN_REGISTERS: usize = 64;

/// Zamyatnin (1972) *Prog. Biophys. Mol. Biol.* 24:107–123 / Richards (1974) *JMB* 82:1
/// amino-acid residue volumes ($\text{\AA}^3$) in canonical `Residue` alphabetical order (`A..Y`).
pub const ZAMYATNIN_RESIDUE_VOLUMES_A3: [f32; 20] = [
    88.6,  // A (0)
    108.5, // C (1)
    111.1, // D (2)
    138.4, // E (3)
    189.9, // F (4)
    60.1,  // G (5)
    153.2, // H (6)
    166.7, // I (7)
    168.6, // K (8)
    166.7, // L (9)
    162.9, // M (10)
    114.1, // N (11)
    112.7, // P (12)
    143.8, // Q (13)
    173.4, // R (14)
    89.0,  // S (15)
    116.1, // T (16)
    140.0, // V (17)
    227.8, // W (18)
    193.6, // Y (19)
];

/// Maximum canonical residue volume (`Trp = 227.8 Å³`) normalizing [`ZAMYATNIN_RESIDUE_VOLUMES_A3`].
const MAX_ZAMYATNIN_VOLUME_A3: f32 = 227.8;

/// Pace & Scholtz (1998) *Biophys. J.* 75:422–427 Table 1 $\alpha$-helix destabilization
/// propensities ($\Delta\Delta G_{\text{helix}}$ in kcal/mol relative to `Ala = 0.00`) in canonical
/// `Residue` alphabetical order (`A..Y`).
pub const PACE_SCHOLTZ_HELIX_PROPENSITY_KCAL: [f32; 20] = [
    0.00, // A (0)
    0.68, // C (1)
    0.69, // D (2)
    0.40, // E (3)
    0.54, // F (4)
    1.00, // G (5)
    0.61, // H (6)
    0.41, // I (7)
    0.26, // K (8)
    0.21, // L (9)
    0.24, // M (10)
    0.65, // N (11)
    3.16, // P (12)
    0.39, // Q (13)
    0.21, // R (14)
    0.50, // S (15)
    0.66, // T (16)
    0.61, // V (17)
    0.49, // W (18)
    0.53, // Y (19)
];

/// Closed 6-variant break-aware Kabsch–Sander DSSP secondary-structure indel tolerance class
/// (`1 byte`, non-zero niche, `INV-INDEL-3D-PHYSICS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum IndelSsClass {
    /// DSSP unstructured `Loop`.
    #[default]
    CoilLoop = 1,
    /// DSSP tight `Turn` / hairpin (highest indel tolerance per Pascarella & Argos 1992).
    Turn = 2,
    /// Natural N-/C-cap boundary of a contiguous DSSP `Helix` segment (never across a chain break).
    HelixCap = 3,
    /// Interior core of a contiguous DSSP `Helix` segment (or break-abutting helix edge).
    HelixInterior = 4,
    /// Natural N-/C-cap boundary of a contiguous DSSP `Sheet` segment (never across a chain break).
    SheetCap = 5,
    /// Interior core of a contiguous DSSP `Sheet` segment (or break-abutting sheet edge).
    SheetInterior = 6,
}

const _: () = assert!(core::mem::size_of::<IndelSsClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<IndelSsClass>>() == 1);

impl IndelSsClass {
    /// Un-damped per-site structural deletion log-odds penalty (`<= 0.0` bits,
    /// *Pascarella & Argos 1992*; *Benner et al. 1993*; *Tsuboyama et al. 2023*).
    #[inline]
    #[must_use]
    pub const fn deletion_penalty_bits(self) -> f32 {
        match self {
            Self::Turn => -0.15,
            Self::CoilLoop => -0.35,
            Self::HelixCap => -1.20,
            Self::SheetCap => -1.40,
            Self::HelixInterior => -2.60,
            Self::SheetInterior => -2.90,
        }
    }

    /// Un-damped per-site structural insertion log-odds penalty (`<= 0.0` bits,
    /// *Pascarella & Argos 1992*; *Tsuboyama et al. 2023*).
    #[inline]
    #[must_use]
    pub const fn insertion_penalty_bits(self) -> f32 {
        match self {
            Self::Turn => -0.15,
            Self::CoilLoop => -0.30,
            Self::HelixCap => -1.10,
            Self::SheetCap => -1.25,
            Self::HelixInterior => -2.75,
            Self::SheetInterior => -3.00,
        }
    }

    #[inline]
    const fn is_helix(self) -> bool {
        matches!(self, Self::HelixCap | Self::HelixInterior)
    }

    /// Literature backbone H-bond disruption energy (`<= 0.0` kcal/mol) for `C2` pure-3D indel physics.
    #[inline]
    const fn lit_hbond_kcal(self) -> f64 {
        match self {
            Self::CoilLoop | Self::Turn => 0.0,
            Self::HelixCap | Self::SheetCap => -1.0,
            Self::HelixInterior | Self::SheetInterior => -2.0,
        }
    }
}

/// Compact per-template-atom 3D indel geometry descriptor (`24 B`, exact zero padding,
/// aligned 1:1 with template `atoms0`, `INV-INDEL-3D-PHYSICS-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Indel3dAtomSite {
    /// Template $C_\alpha$ coordinates in Ångströms (`[f32::NAN; 3]` when non-finite).
    pub ca_xyz: [f32; 3],
    /// Monotonic unbroken-polymer segment identifier incremented across every `PolymerGapRun`,
    /// physical peptide break (`dist_sq(C_{i-1}, N_i) > 6.25 Å²`), or non-finite backbone frame.
    pub chain_seg_id: u32,
    /// Per-atom `RM-153` + `RM-156` structural reliability (`HSE-up`, `CV_i`, `pLDDT`/B/long-coil, TM).
    pub reliability: SiteFusionReliability,
    /// Break-aware Kabsch–Sander DSSP interior/cap/turn/loop class.
    pub ss_class: IndelSsClass,
    /// Normalized `[0.0, 1.0]` uniform-reference 3D structural Shannon information content
    /// `u_3D = (log2(20) - H_2(p_3D)) / log2(20)` (`OptionalUnitQ8::NONE` when absent).
    pub struct3d_info_unit: OptionalUnitQ8,
}

const _: () = assert!(core::mem::size_of::<Indel3dAtomSite>() == 24);

impl Indel3dAtomSite {
    /// Decodes the stored normalized 3D structural sequence-constraint information
    /// content into base-2 bits (`[0.0, log2(20)]`), returning `None` when absent.
    #[inline]
    #[must_use]
    pub fn struct3d_info_bits(self) -> Option<f32> {
        self.struct3d_info_unit.get().map(|u| u * LOG2_20_BITS)
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_finite_ca(self) -> bool {
        self.ca_xyz[0].is_finite() && self.ca_xyz[1].is_finite() && self.ca_xyz[2].is_finite()
    }
}

/// Borrowed hoisted 3D indel physics context attached to [`super::evaluator::BatchEvalOptions`]
/// and single-construct evaluators (`Copy + Send + Sync`, `INV-INDEL-3D-PHYSICS-1`).
#[derive(Copy, Clone, Debug)]
pub struct Indel3dContext<'a> {
    /// Hoisted per-template-atom 3D indel profile (len == template `atoms0.len()`).
    pub sites: &'a [Indel3dAtomSite],
    /// Mapping from `0..col_len` alignment column -> `Option<atom_idx0>` in `sites`.
    pub col_to_atom: &'a [Option<usize>],
    /// Chain-level MSA evolutionary precision context (`r_MSA` in `[0.0, 1.0]`).
    pub msa_context: MsaFusionContext,
}

impl Indel3dContext<'_> {
    #[inline]
    #[must_use]
    fn site_at_col(self, col_idx: usize) -> Option<Indel3dAtomSite> {
        let atom_idx = self.col_to_atom.get(col_idx).copied().flatten()?;
        self.sites.get(atom_idx).copied()
    }

    #[inline]
    #[must_use]
    fn atom_idx_at_col(self, col_idx: usize) -> Option<usize> {
        let atom_idx = self.col_to_atom.get(col_idx).copied().flatten()?;
        (atom_idx < self.sites.len()).then_some(atom_idx)
    }
}

/// Floor MSA weight when a 3D template is mapped at shallow MSA depth (`r_MSA -> 0`), preserving
/// strict length monotonicity on disordered (`c_3D -> 0`) loops without letting flat shallow-MSA
/// Dirichlet gap penalties invert disordered coils below folded secondary-structure cores.
const INDEL_MSA_WEIGHT_FLOOR: f32 = 0.10;

/// Protein-level MSA evolutionary weight on 3D-mapped indel sites (`INV-INDEL-3D-PHYSICS-1`):
/// `w_MSA(r_MSA) = 0.10 + 0.90 * r_MSA in [0.10, 1.00]`.
///
/// Crucially independent of per-site `c_3D` so disordered (`pLDDT < 50`, `c_3D -> 0`) loops on
/// shallow MSAs never snap back to a flat `1.0 * ΔE_MSA` penalty that would invert rank order
/// against ordered (`pLDDT > 90`) helix/sheet cores.
#[inline]
#[must_use]
pub fn indel_msa_fusion_weight(r_msa: f32) -> f32 {
    let r = if r_msa.is_finite() && r_msa > 0.0 {
        r_msa.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (INDEL_MSA_WEIGHT_FLOOR + (1.0 - INDEL_MSA_WEIGHT_FLOOR) * r).clamp(INDEL_MSA_WEIGHT_FLOOR, 1.0)
}

/// Single-count prior-regularized per-site 3D fusion weight (`INV-INDEL-3D-PHYSICS-1`):
/// `w_3D = c_3D / (1.0 + r_MSA) in [0.0, 1.0]` (mirrors `RM-153` substitution precision scaling).
#[inline]
#[must_use]
pub fn indel_3d_fusion_weight(c_3d: f32, r_msa: f32) -> f32 {
    if !c_3d.is_finite() || c_3d <= 0.0 {
        return 0.0;
    }
    let c = c_3d.clamp(0.0, 1.0);
    let r = if r_msa.is_finite() && r_msa > 0.0 {
        r_msa.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (c / (1.0 + r)).clamp(0.0, 1.0)
}

#[inline]
#[must_use]
fn normalized_residue_volume(res: Residue) -> f32 {
    canonical_aa_index(res).map_or(NEUTRAL_RESIDUE_VOLUME_NORM, |idx| {
        ZAMYATNIN_RESIDUE_VOLUMES_A3[idx] / MAX_ZAMYATNIN_VOLUME_A3
    })
}

#[inline]
#[must_use]
fn is_charged_residue(res: Residue) -> bool {
    matches!(res, Residue::D | Residue::E | Residue::K | Residue::R)
}

#[inline]
#[must_use]
fn ca_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Numerically stable Boltzmann Log-Mean-Exp over a sequence of `<= 0.0` register energies (bits)
/// at inverse temperature [`INDEL_BOLTZMANN_BETA_BITS`] (`INV-INDEL-3D-PHYSICS-1`).
///
/// Guarantees exact `0 ULP` identity for `scores.len() == 1` and strict bounds
/// `min(scores) <= result <= max(scores) <= 0.0`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sampled register count <= 64 is exact in f64 and bounded bits fit cleanly in f32"
)]
pub(super) fn boltzmann_log_mean_exp_bits(scores: &[f32]) -> f32 {
    if scores.is_empty() {
        return 0.0;
    }
    if scores.len() == 1 {
        return scores[0].min(0.0);
    }
    let mut max_e = f32::NEG_INFINITY;
    for &s in scores {
        if s.is_finite() && s > max_e {
            max_e = s;
        }
    }
    if !max_e.is_finite() {
        return 0.0;
    }
    let beta = f64::from(INDEL_BOLTZMANN_BETA_BITS);
    let max_f64 = f64::from(max_e);
    let mut sum_exp = 0.0_f64;
    let mut count = 0usize;
    for &s in scores {
        if s.is_finite() {
            let diff = f64::from(s) - max_f64;
            sum_exp += (beta * diff * core::f64::consts::LN_2).exp();
            count += 1;
        }
    }
    if count == 0 || sum_exp <= 0.0 {
        return max_e.min(0.0);
    }
    let mean_exp = sum_exp / (count as f64);
    let lme = max_f64 + mean_exp.log2() / beta;
    if lme.is_finite() {
        (lme as f32).min(max_e).min(0.0)
    } else {
        max_e.min(0.0)
    }
}

/// Fills a fixed-size stack buffer with deterministic register indices spanning `[r_min..=r_max]`,
/// striding uniformly anchored strictly on `(r_min, r_max)` when `r_max - r_min + 1 > 64` so
/// shift invariance holds for arbitrary homopolymer lengths with bounded `O(1)` compute.
#[inline]
fn sample_register_range(
    r_min: usize,
    r_max: usize,
    out: &mut [usize; MAX_BOLTZMANN_REGISTERS],
) -> usize {
    if r_max < r_min {
        return 0;
    }
    let total = r_max - r_min + 1;
    if total <= MAX_BOLTZMANN_REGISTERS {
        for (i, slot) in out.iter_mut().take(total).enumerate() {
            *slot = r_min + i;
        }
        return total;
    }
    let span = r_max - r_min;
    let denom = MAX_BOLTZMANN_REGISTERS - 1;
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = r_min + (i * span) / denom;
    }
    MAX_BOLTZMANN_REGISTERS
}

/// Term A backbone closure bridge readout (`Copy`, stack-only) across unbroken `chain_seg_id`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct DeletionBridge3d {
    confidence: f32,
    excess_a: f32,
    closure_bits: f32,
}

impl DeletionBridge3d {
    const ZERO: Self = Self {
        confidence: 0.0,
        excess_a: 0.0,
        closure_bits: 0.0,
    };
}

/// Term B + Term C 3D insertion junction readout (`Copy`, stack-only).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct InsertionJunction3d {
    mapped: bool,
    confidence: f32,
    energy_bits: f32,
}

impl InsertionJunction3d {
    const UNMAPPED: Self = Self {
        mapped: false,
        confidence: 0.0,
        energy_bits: 0.0,
    };
}

/// Scored 3D-only analytical deletion run result (`Copy`, stack-only).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(super) struct Struct3dDeletionScore {
    pub(super) penalty_bits: f32,
    pub(super) core_deleted: usize,
}

#[inline]
fn site_3d_info_attenuation(site: Indel3dAtomSite, msa: MsaFusionContext, beta: f32) -> f32 {
    let m_tm = if site.reliability.membrane.is_transmembrane() {
        INDEL_3D_TM_ATTENUATION
    } else {
        1.0
    };
    let m_iface = if site.reliability.membrane.is_oligomer_interface() {
        1.0 - (1.0 - INDEL_3D_OLIGOMER_IFACE_ATTENUATION) * msa.reliability() * (1.0 - beta)
    } else {
        1.0
    };
    m_tm * m_iface
}

/// Zero-allocation read-only view over projected per-column construct residues.
#[derive(Copy, Clone)]
enum ConstructColView<'a> {
    /// Explicit per-column residue slice from a general alignment (`evaluator.rs`).
    Projected(&'a [Option<Residue>]),
    /// Single-edit WT overlay: `None` strictly inside `[del_start..del_end)` and
    /// `Some(wt_residues[c])` everywhere else (zero heap allocation).
    SingleEdit {
        wt_residues: &'a [Residue],
        del_start: usize,
        del_end: usize,
    },
}

impl ConstructColView<'_> {
    #[inline]
    const fn len(self) -> usize {
        match self {
            Self::Projected(s) => s.len(),
            Self::SingleEdit { wt_residues, .. } => wt_residues.len(),
        }
    }

    #[inline]
    fn get(self, idx: usize) -> Option<Residue> {
        match self {
            Self::Projected(s) => s.get(idx).copied().flatten(),
            Self::SingleEdit {
                wt_residues,
                del_start,
                del_end,
            } => {
                if idx >= del_start && idx < del_end {
                    None
                } else {
                    wt_residues.get(idx).copied()
                }
            }
        }
    }
}

/// Cohesive parameter bundle for scoring one deletion run `[scored_start..=scored_end]` with
/// universal Boltzmann Log-Mean-Exp register marginalization and optional 3D structural physics.
#[derive(Copy, Clone)]
pub(super) struct DeletionScoreRequest<'a> {
    pub(super) profiles: &'a [ColumnIndelProfile],
    pub(super) centroid_residues: &'a [Residue],
    pub(super) parent_at_col: Option<&'a [Option<Residue>]>,
    pub(super) construct_at_col: &'a [Option<Residue>],
    pub(super) insertions: &'a [IndelRunSpan],
    pub(super) run_start: usize,
    pub(super) run_end: usize,
    pub(super) scored_start: usize,
    pub(super) scored_end: usize,
    pub(super) env_bounds: Span0<CentroidCol>,
    pub(super) active_self_glocal: bool,
    pub(super) policy: BatchDeletionPolicy,
    pub(super) indel_3d: Option<Indel3dContext<'a>>,
}

impl DeletionScoreRequest<'_> {
    #[inline]
    fn ref_res_at(&self, col_idx: usize) -> Residue {
        self.parent_at_col
            .and_then(|p| p.get(col_idx).copied().flatten())
            .unwrap_or(self.centroid_residues[col_idx])
    }

    #[cfg(test)]
    #[inline]
    fn compute_deletion_register_range(&self) -> (usize, usize) {
        self.compute_deletion_register_range_with_view(ConstructColView::Projected(
            self.construct_at_col,
        ))
    }

    /// Computes exact symmetric pure-deletion Boltzmann shift bounds `[r_min..=r_max]` (`INV-INDEL-5`).
    fn compute_deletion_register_range_with_view(
        &self,
        construct_col: ConstructColView<'_>,
    ) -> (usize, usize) {
        let s = self.scored_start;
        let e = self.scored_end;
        let c_len = self
            .centroid_residues
            .len()
            .min(construct_col.len())
            .min(self.profiles.len());
        if s > e || e >= c_len {
            return (s, s);
        }
        // Halt immediately on envelope-clipped overhang deletions so clipped fragments cannot
        // slide inward, fabricate Term A bridges, or bypass RW-3 terminal attenuation.
        if self.run_start != s || self.run_end != e {
            return (s, s);
        }
        let has_ins = !self.insertions.is_empty();
        // Halt immediately on co-occurring delins spans covering (s - 1, e + 1).
        if has_ins
            && s > 0
            && self
                .insertions
                .iter()
                .any(|span| span.left_col == s - 1 && span.right_col == e + 1)
        {
            return (s, s);
        }

        let env_lo = self.env_bounds.start_usize();
        let env_hi = self.env_bounds.end_usize().saturating_sub(1);
        let (shift_lo, shift_hi) = if self.active_self_glocal {
            (env_lo.saturating_add(1), env_hi.saturating_sub(1))
        } else {
            (env_lo, env_hi)
        };
        if s < shift_lo || e > shift_hi {
            return (s, s);
        }

        let k = e - s + 1;
        let mut s_min = s;
        while s_min > shift_lo {
            let new_del = s_min - 1;
            let restored = s_min + k - 1;
            let r_new = self.ref_res_at(new_del);
            let r_rest = self.ref_res_at(restored);
            if r_new != r_rest
                || r_new != self.centroid_residues[new_del]
                || r_rest != self.centroid_residues[restored]
                || construct_col.get(new_del) != Some(r_new)
                || (s_min >= 2 && construct_col.get(s_min - 2).is_none())
                || (has_ins
                    && self
                        .insertions
                        .iter()
                        .any(|span| span.left_col == new_del || span.right_col == new_del))
            {
                break;
            }
            s_min -= 1;
        }

        let mut e_max = e;
        while e_max < shift_hi {
            let new_del = e_max + 1;
            let restored = e_max + 1 - k;
            let r_new = self.ref_res_at(new_del);
            let r_rest = self.ref_res_at(restored);
            if r_new != r_rest
                || r_new != self.centroid_residues[new_del]
                || r_rest != self.centroid_residues[restored]
                || construct_col.get(new_del) != Some(r_new)
                || (e_max + 2 < c_len && construct_col.get(e_max + 2).is_none())
                || (has_ins
                    && self
                        .insertions
                        .iter()
                        .any(|span| span.left_col == new_del || span.right_col == new_del))
            {
                break;
            }
            e_max += 1;
        }

        (s_min, e_max + 1 - k)
    }

    fn score_boltzmann_with_view_detail(
        &self,
        construct_col: ConstructColView<'_>,
    ) -> DeletionRunScore {
        if self.scored_start > self.scored_end || self.scored_end >= self.profiles.len() {
            return DeletionRunScore::default();
        }
        let (r_min, r_max) = self.compute_deletion_register_range_with_view(construct_col);
        if r_min == r_max {
            return match self.indel_3d {
                None => score_batch_deletion_run_with_policy_detail(
                    self.profiles,
                    self.scored_start,
                    self.scored_end,
                    self.env_bounds,
                    self.policy,
                ),
                Some(_) => DeletionRunScore {
                    penalty_bits: self.score_single_register(self.scored_start, self.scored_end),
                    terminal_attenuated: is_terminal_idr_attenuated(
                        self.scored_start,
                        self.scored_end,
                        self.env_bounds,
                        self.policy.parent_folded_core_cols,
                    ),
                },
            };
        }
        let k = self.scored_end - self.scored_start + 1;
        let mut reg_starts = [0usize; MAX_BOLTZMANN_REGISTERS];
        let n_regs = sample_register_range(r_min, r_max, &mut reg_starts);
        let mut scores = [0.0_f32; MAX_BOLTZMANN_REGISTERS];
        for (slot, &rs) in scores.iter_mut().zip(reg_starts.iter()).take(n_regs) {
            *slot = self.score_single_register(rs, rs + k - 1);
        }
        DeletionRunScore {
            penalty_bits: boltzmann_log_mean_exp_bits(&scores[..n_regs]),
            terminal_attenuated: is_terminal_idr_attenuated(
                self.scored_start,
                self.scored_end,
                self.env_bounds,
                self.policy.parent_folded_core_cols,
            ),
        }
    }

    fn score_boltzmann_with_view(&self, construct_col: ConstructColView<'_>) -> f32 {
        self.score_boltzmann_with_view_detail(construct_col)
            .penalty_bits
    }

    /// Evaluates one concrete deletion register `[r_start..=r_end]` including single-count
    /// per-column 3D fusion (`INV-INDEL-1..4`) and per-register `RW-3` terminal IDR attenuation.
    fn score_single_register(&self, r_start: usize, r_end: usize) -> f32 {
        let raw = match self.indel_3d {
            None => score_deletion_run(self.profiles, r_start, r_end),
            Some(ctx) => self.score_single_register_fused_3d(r_start, r_end, ctx),
        };
        apply_terminal_idr_policy(
            raw,
            r_start,
            r_end,
            self.env_bounds,
            self.policy.parent_folded_core_cols,
        )
        .penalty_bits
    }

    fn score_single_register_fused_3d(
        &self,
        r_start: usize,
        r_end: usize,
        ctx: Indel3dContext<'_>,
    ) -> f32 {
        if r_start > r_end || r_end >= self.profiles.len() {
            return 0.0;
        }
        let r_msa = ctx.msa_context.reliability();
        let w_msa_mapped = indel_msa_fusion_weight(r_msa);

        // Check fast-path all-unmapped abstention (guarantees 0 ULP exact match with score_deletion_run).
        let mut w_msa_max = 0.0_f32;
        let mut w_msa_min = 1.0_f32;
        let mut any_mapped_col = false;
        let mut p_ss_sum = 0.0_f32;
        let mut p_ss_min = 0.0_f32;
        let mut col_body_sum = 0.0_f32;

        for col in r_start..=r_end {
            let site_opt = ctx.site_at_col(col);
            let w_msa = if site_opt.is_some() {
                any_mapped_col = true;
                w_msa_mapped
            } else {
                1.0
            };
            w_msa_max = w_msa_max.max(w_msa);
            w_msa_min = w_msa_min.min(w_msa);

            let prof = self.profiles[col];
            let msa_ext = prof.del_extend_bits - prof.match_occupancy * prof.match_info_bits;
            col_body_sum += w_msa * msa_ext;

            if let Some(site) = site_opt {
                let c_3d = site.reliability.confidence.confidence_factor();
                let w_3d = indel_3d_fusion_weight(c_3d, r_msa);
                if w_3d > 0.0 {
                    let p_ss = w_3d * site.ss_class.deletion_penalty_bits();
                    p_ss_sum += p_ss;
                    if p_ss < p_ss_min {
                        p_ss_min = p_ss;
                    }
                    let beta = site.reliability.burial_fraction();
                    let vol = normalized_residue_volume(self.ref_res_at(col));
                    let info_scale = site_3d_info_attenuation(site, ctx.msa_context, beta);
                    let s3d_bits = site.struct3d_info_bits().unwrap_or(0.0);
                    let e_cav_s3d = -(INDEL_3D_DEL_CAVITY_BITS * (beta * beta) * vol
                        + INDEL_3D_DEL_STRUCT3D_INFO_WEIGHT * info_scale * s3d_bits);
                    col_body_sum += w_3d * e_cav_s3d;
                }
            }
        }

        let bridge = compute_deletion_bridge_3d(r_start, r_end, self.env_bounds, ctx);
        if !any_mapped_col && bridge.confidence <= 0.0 {
            return score_deletion_run(self.profiles, r_start, r_end);
        }

        let delta_open =
            self.profiles[r_start].del_open_bits - self.profiles[r_start].del_extend_bits;
        let msa_open_excess = if delta_open <= 0.0 {
            w_msa_max * delta_open
        } else {
            w_msa_min * delta_open
        };
        let ss_del = p_ss_min + INDEL_3D_SS_DEL_EXTEND_FACTOR * (p_ss_sum - p_ss_min);
        let msa_close = if r_end + 1 < self.profiles.len() {
            self.profiles[r_end + 1].del_close_bits
        } else {
            0.0
        };
        let w_3d_bridge = indel_3d_fusion_weight(bridge.confidence, r_msa);
        let bridge_term = w_msa_max * msa_close + w_3d_bridge * bridge.closure_bits;
        (ss_del + msa_open_excess + col_body_sum + bridge_term).min(0.0)
    }
}

#[inline]
pub(super) fn is_terminal_idr_attenuated<S>(
    scored_start: usize,
    scored_end: usize,
    env_bounds: Span0<S>,
    core_span: Option<Span0<S>>,
) -> bool {
    let Some(core) = core_span else {
        return false;
    };
    let env_lo = env_bounds.start_usize();
    let env_hi = env_bounds.end_usize().saturating_sub(1);
    let core_lo = core.start_usize();
    let core_hi = core.end_usize().saturating_sub(1);
    let is_outside_n = scored_start == env_lo && scored_end < core_lo;
    let is_outside_c = scored_end == env_hi && scored_start > core_hi;
    is_outside_n || is_outside_c
}

#[inline]
fn apply_terminal_idr_policy<S>(
    raw: f32,
    scored_start: usize,
    scored_end: usize,
    env_bounds: Span0<S>,
    core_span: Option<Span0<S>>,
) -> DeletionRunScore {
    if is_terminal_idr_attenuated(scored_start, scored_end, env_bounds, core_span) {
        DeletionRunScore {
            penalty_bits: attenuate_terminal_idr_deletion(raw),
            terminal_attenuated: true,
        }
    } else {
        DeletionRunScore {
            penalty_bits: raw,
            terminal_attenuated: false,
        }
    }
}

/// Evaluates Term A un-damped backbone closure strain (`<= 0.0` bits) and flanking bridge
/// confidence strictly inside `env_bounds` across unbroken `chain_seg_id` segments
/// (*Engh & Huber 1991*, `INV-INDEL-2`).
#[inline]
fn compute_deletion_bridge_3d<S>(
    r_start: usize,
    r_end: usize,
    env_bounds: Span0<S>,
    ctx: Indel3dContext<'_>,
) -> DeletionBridge3d {
    let env_lo = env_bounds.start_usize();
    let env_hi = env_bounds.end_usize().saturating_sub(1);
    if r_start <= env_lo || r_end >= env_hi || r_end + 1 >= ctx.col_to_atom.len() {
        return DeletionBridge3d::ZERO;
    }
    let (Some(a_prev), Some(a_next)) = (
        ctx.atom_idx_at_col(r_start - 1),
        ctx.atom_idx_at_col(r_end + 1),
    ) else {
        return DeletionBridge3d::ZERO;
    };
    if a_prev >= a_next {
        return DeletionBridge3d::ZERO;
    }
    let prev = ctx.sites[a_prev];
    let next = ctx.sites[a_next];
    if prev.chain_seg_id != next.chain_seg_id || !prev.has_finite_ca() || !next.has_finite_ca() {
        return DeletionBridge3d::ZERO;
    }
    let confidence = prev
        .reliability
        .confidence
        .confidence_factor()
        .min(next.reliability.confidence.confidence_factor());
    if confidence <= 0.0 {
        return DeletionBridge3d::ZERO;
    }
    let dist_a = ca_distance(prev.ca_xyz, next.ca_xyz);
    if !dist_a.is_finite() {
        return DeletionBridge3d::ZERO;
    }
    let excess_a = (dist_a - TRANS_PEPTIDE_CA_CONTOUR_A).max(0.0);
    DeletionBridge3d {
        confidence,
        excess_a,
        closure_bits: -(INDEL_3D_CLOSURE_BITS_PER_A * excess_a),
    }
}

/// Evaluates a deletion run with universal Boltzmann Log-Mean-Exp register marginalization and
/// optional 3D structural physics (`INV-INDEL-3D-PHYSICS-1`), returning both the score and
/// whether terminal-IDR attenuation applied to the canonical register.
#[inline]
#[must_use]
pub(super) fn score_deletion_run_boltzmann_with_3d_detail(
    req: &DeletionScoreRequest<'_>,
) -> DeletionRunScore {
    req.score_boltzmann_with_view_detail(ConstructColView::Projected(req.construct_at_col))
}

/// Evaluates a deletion run with universal Boltzmann Log-Mean-Exp register marginalization and
/// optional 3D structural physics (`INV-INDEL-3D-PHYSICS-1`).
#[cfg(test)]
#[inline]
#[must_use]
pub(super) fn score_deletion_run_boltzmann_with_3d(req: &DeletionScoreRequest<'_>) -> f32 {
    score_deletion_run_boltzmann_with_3d_detail(req).penalty_bits
}

/// Cohesive parameter bundle for scoring one internal insertion span with universal Boltzmann
/// Log-Mean-Exp register marginalization and optional 3D structural physics.
#[derive(Copy, Clone)]
pub(super) struct InsertionScoreRequest<'a> {
    pub(super) profiles: &'a [ColumnIndelProfile],
    pub(super) centroid_residues: &'a [Residue],
    pub(super) parent_at_col: Option<&'a [Option<Residue>]>,
    pub(super) construct_at_col: &'a [Option<Residue>],
    pub(super) construct_residues: &'a [Residue],
    pub(super) all_insertions: &'a [IndelRunSpan],
    pub(super) span: IndelRunSpan,
    pub(super) indel_3d: Option<Indel3dContext<'a>>,
}

impl InsertionScoreRequest<'_> {
    #[inline]
    fn ref_res_at(&self, col_idx: usize) -> Residue {
        self.parent_at_col
            .and_then(|p| p.get(col_idx).copied().flatten())
            .unwrap_or(self.centroid_residues[col_idx])
    }

    #[inline]
    fn inserted_slice(&self) -> &[Residue] {
        let start = usize::from(self.span.ins_start_q0);
        let len = usize::from(self.span.inserted_len);
        let end = start.saturating_add(len);
        if len > 0 && end <= self.construct_residues.len() {
            &self.construct_residues[start..end]
        } else {
            &[]
        }
    }

    /// Computes symmetric full-table pure-insertion Boltzmann shift bounds `(left_min, left_max)`
    /// across `0..c_len` using `O(1)`-memory modular cyclic indexing (`INV-INDEL-5`).
    fn compute_insertion_register_range_with_view(
        &self,
        construct_col: ConstructColView<'_>,
    ) -> (usize, usize) {
        let orig_left = self.span.left_col;
        let orig_right = self.span.right_col;
        let c_len = self
            .centroid_residues
            .len()
            .min(construct_col.len())
            .min(self.profiles.len());
        if orig_right != orig_left + 1 || orig_right >= c_len {
            return (orig_left, orig_left);
        }
        let ins_slice = self.inserted_slice();
        let k = ins_slice.len();
        if k == 0 {
            return (orig_left, orig_left);
        }

        let has_other_ins = self.all_insertions.len() > 1;
        // Left expansion: (c, c + 1) -> (c - 1, c).
        let mut left_min = orig_left;
        let mut left_steps = 0usize;
        while left_min > 0 {
            let crossed = left_min;
            let new_left = left_min - 1;
            let expected_aa = self.ref_res_at(crossed);
            // After `left_steps` left shifts, trailing element of rotated slice sits at
            // `(k - 1 - (left_steps % k)) % k`.
            let tail_idx = (k - 1 + k - (left_steps % k)) % k;
            if ins_slice[tail_idx] != expected_aa
                || construct_col.get(crossed) != Some(expected_aa)
                || construct_col.get(new_left).is_none()
                || (has_other_ins
                    && self
                        .all_insertions
                        .iter()
                        .any(|other| other.left_col == new_left && other.right_col == crossed))
            {
                break;
            }
            left_min = new_left;
            left_steps += 1;
        }

        // Right expansion: (c - 1, c) -> (c, c + 1).
        let mut left_max = orig_left;
        let mut right_steps = 0usize;
        while left_max + 2 < c_len {
            let crossed = left_max + 1;
            let new_right = left_max + 2;
            let expected_aa = self.ref_res_at(crossed);
            let head_idx = right_steps % k;
            if ins_slice[head_idx] != expected_aa
                || construct_col.get(crossed) != Some(expected_aa)
                || construct_col.get(new_right).is_none()
                || (has_other_ins
                    && self
                        .all_insertions
                        .iter()
                        .any(|other| other.left_col == crossed && other.right_col == new_right))
            {
                break;
            }
            left_max = crossed;
            right_steps += 1;
        }

        (left_min, left_max)
    }

    fn score_boltzmann_with_view(&self, construct_col: ConstructColView<'_>) -> f32 {
        if self.span.inserted_len == 0
            || self.span.left_col >= self.span.right_col
            || self.span.right_col >= self.profiles.len()
        {
            return 0.0;
        }
        let (left_min, left_max) = self.compute_insertion_register_range_with_view(construct_col);
        if left_min == left_max {
            return self.score_single_register(self.span.left_col, self.span.right_col, 0);
        }
        let k = self.inserted_slice().len().max(1);
        let orig_left = self.span.left_col;
        let mut reg_lefts = [0usize; MAX_BOLTZMANN_REGISTERS];
        let n_regs = sample_register_range(left_min, left_max, &mut reg_lefts);
        let mut scores = [0.0_f32; MAX_BOLTZMANN_REGISTERS];
        for (slot, &rl) in scores.iter_mut().zip(reg_lefts.iter()).take(n_regs) {
            let shift = if rl >= orig_left {
                (rl - orig_left) % k
            } else {
                let steps = (orig_left - rl) % k;
                (k - steps) % k
            };
            *slot = self.score_single_register(rl, rl + 1, shift);
        }
        boltzmann_log_mean_exp_bits(&scores[..n_regs])
    }

    fn score_single_register(&self, reg_left: usize, reg_right: usize, cyclic_shift: usize) -> f32 {
        let reg_span = IndelRunSpan {
            left_col: reg_left,
            right_col: reg_right,
            inserted_len: self.span.inserted_len,
            ins_start_q0: self.span.ins_start_q0,
            after_construct_pos: self.span.after_construct_pos,
        };
        let msa_bits = score_internal_insertion(self.profiles, reg_span);
        let Some(ctx) = self.indel_3d else {
            return msa_bits;
        };
        let junc = score_un_damped_insertion_3d(
            reg_left,
            reg_right,
            self.inserted_slice(),
            usize::from(self.span.inserted_len),
            cyclic_shift,
            ctx,
        );
        if !junc.mapped {
            return msa_bits;
        }
        let r_msa = ctx.msa_context.reliability();
        let w_msa = indel_msa_fusion_weight(r_msa);
        let w_3d = indel_3d_fusion_weight(junc.confidence, r_msa);
        (w_msa * msa_bits + w_3d * junc.energy_bits).min(0.0)
    }
}

/// Evaluates un-damped Term B + Term C 3D insertion energy (`<= 0.0` bits) and junction confidence
/// across unbroken `chain_seg_id` flanks with `O(1)`-memory cyclic indexing.
#[inline]
fn score_un_damped_insertion_3d(
    left_col: usize,
    right_col: usize,
    ins_slice: &[Residue],
    inserted_len: usize,
    cyclic_shift: usize,
    ctx: Indel3dContext<'_>,
) -> InsertionJunction3d {
    if inserted_len == 0 {
        return InsertionJunction3d::UNMAPPED;
    }
    let (Some(a_left), Some(a_right)) = (
        ctx.atom_idx_at_col(left_col),
        ctx.atom_idx_at_col(right_col),
    ) else {
        return InsertionJunction3d::UNMAPPED;
    };
    if a_left >= a_right {
        return InsertionJunction3d::UNMAPPED;
    }
    let left_site = ctx.sites[a_left];
    let right_site = ctx.sites[a_right];
    if left_site.chain_seg_id != right_site.chain_seg_id {
        return InsertionJunction3d::UNMAPPED;
    }
    let c_junc = left_site
        .reliability
        .confidence
        .confidence_factor()
        .min(right_site.reliability.confidence.confidence_factor());
    if c_junc <= 0.0 {
        return InsertionJunction3d {
            mapped: true,
            confidence: 0.0,
            energy_bits: 0.0,
        };
    }

    // Term B: less severe (maximum, closest to 0.0) flanking SS penalty so helix-cap/loop
    // boundary insertions are not penalized as helix interiors.
    let s_junc = left_site
        .ss_class
        .insertion_penalty_bits()
        .max(right_site.ss_class.insertion_penalty_bits());
    let ss_bits = s_junc * (1.0 + INDEL_3D_SS_INS_EXTEND_FACTOR * ((inserted_len - 1) as f32));

    // Term C: steric burial volume + buried charge desolvation + Pace & Scholtz (1998) SS breakers.
    let beta_junc = f32::midpoint(
        left_site.reliability.burial_fraction(),
        right_site.reliability.burial_fraction(),
    );
    let beta_sq = beta_junc * beta_junc;
    let helix_junc_weight = match (left_site.ss_class, right_site.ss_class) {
        (IndelSsClass::HelixInterior, IndelSsClass::HelixInterior) => 1.0_f32,
        (l, r) if l.is_helix() && r.is_helix() => 0.45_f32,
        _ => 0.0_f32,
    };
    let is_sheet_interior_junc = left_site.ss_class == IndelSsClass::SheetInterior
        && right_site.ss_class == IndelSsClass::SheetInterior;

    let mut chem_bits = 0.0_f32;
    let k = ins_slice.len();
    if k > 0 {
        for m in 0..k {
            let res = ins_slice[(m + cyclic_shift) % k];
            let vol = normalized_residue_volume(res);
            chem_bits -= INDEL_3D_INS_STERIC_BITS * beta_sq * vol;
            if is_charged_residue(res) {
                chem_bits -= INDEL_3D_INS_CHARGE_BURIAL_BITS * beta_sq;
            }
            if helix_junc_weight > 0.0
                && let Some(aa_idx) = canonical_aa_index(res)
            {
                chem_bits -= INDEL_3D_INS_HELIX_BREAKER_BITS_PER_KCAL
                    * helix_junc_weight
                    * PACE_SCHOLTZ_HELIX_PROPENSITY_KCAL[aa_idx];
            } else if is_sheet_interior_junc && res == Residue::P {
                chem_bits -= INDEL_3D_INS_SHEET_PRO_BITS;
            }
        }
    } else {
        chem_bits -= INDEL_3D_INS_STERIC_BITS
            * beta_sq
            * NEUTRAL_RESIDUE_VOLUME_NORM
            * (inserted_len as f32);
    }

    InsertionJunction3d {
        mapped: true,
        confidence: c_junc,
        energy_bits: (ss_bits + chem_bits).min(0.0),
    }
}

/// Evaluates an internal insertion span with universal Boltzmann Log-Mean-Exp register
/// marginalization and optional 3D structural physics (`INV-INDEL-3D-PHYSICS-1`).
#[inline]
#[must_use]
pub(super) fn score_insertion_run_boltzmann_with_3d(req: &InsertionScoreRequest<'_>) -> f32 {
    req.score_boltzmann_with_view(ConstructColView::Projected(req.construct_at_col))
}

/// Cohesive parameter bundle for 3D-only analytical deletion scoring (`INV-INDEL-7`).
#[derive(Copy, Clone)]
pub(super) struct Struct3dDeletionRequest<'a> {
    pub(super) ref_residues: &'a [Residue],
    pub(super) ref_to_atom: &'a [Option<usize>],
    pub(super) sites: &'a [Indel3dAtomSite],
    pub(super) buried_core_atom_mask: Option<&'a [bool]>,
    pub(super) start_r: usize,
    pub(super) end_r_exclusive: usize,
    pub(super) env_bounds: Span0<Construct>,
    pub(super) parent_folded_core_span: Option<Span0<Construct>>,
}

/// Scores a single deletion run `[start_r..end_r_exclusive)` in 3D-only mode (`r_MSA = 0`).
#[must_use]
pub(super) fn score_struct3d_deletion_run(
    req: &Struct3dDeletionRequest<'_>,
) -> Struct3dDeletionScore {
    if req.start_r >= req.end_r_exclusive
        || req.end_r_exclusive > req.ref_residues.len()
        || !(req.start_r..req.end_r_exclusive)
            .any(|r| req.ref_to_atom.get(r).copied().flatten().is_some())
    {
        return Struct3dDeletionScore::default();
    }
    let ctx = Indel3dContext {
        sites: req.sites,
        col_to_atom: req.ref_to_atom,
        msa_context: MsaFusionContext::ZERO,
    };
    let r_start = req.start_r;
    let r_end = req.end_r_exclusive - 1;
    let mut core_deleted = 0usize;
    let mut w_fallback_max = 0.0_f32;
    let mut p_ss_sum = 0.0_f32;
    let mut p_ss_min = 0.0_f32;
    let mut body_sum = 0.0_f32;

    for r in r_start..=r_end {
        let atom_opt = req.ref_to_atom.get(r).copied().flatten();
        if let Some(a_idx) = atom_opt
            && req
                .buried_core_atom_mask
                .and_then(|m| m.get(a_idx).copied())
                .unwrap_or(false)
        {
            core_deleted += 1;
        }
        let site_opt = ctx.site_at_col(r);
        let w_fb = if site_opt.is_some() {
            INDEL_MSA_WEIGHT_FLOOR
        } else {
            1.0
        };
        w_fallback_max = w_fallback_max.max(w_fb);
        body_sum += w_fb * INDEL_3D_COIL_EXTEND_BITS;

        if let Some(site) = site_opt {
            let c_3d = site.reliability.confidence.confidence_factor();
            let w_3d = indel_3d_fusion_weight(c_3d, 0.0);
            if w_3d > 0.0 {
                let p_ss = w_3d * site.ss_class.deletion_penalty_bits();
                p_ss_sum += p_ss;
                if p_ss < p_ss_min {
                    p_ss_min = p_ss;
                }
                let beta = site.reliability.burial_fraction();
                let vol = normalized_residue_volume(req.ref_residues[r]);
                let info_scale = site_3d_info_attenuation(site, MsaFusionContext::ZERO, beta);
                let s3d_bits = site.struct3d_info_bits().unwrap_or(0.0);
                let e_cav_s3d = -(INDEL_3D_DEL_CAVITY_BITS * (beta * beta) * vol
                    + INDEL_3D_DEL_STRUCT3D_INFO_WEIGHT * info_scale * s3d_bits);
                body_sum += w_3d * e_cav_s3d;
            }
        }
    }

    let ss_del = p_ss_min + INDEL_3D_SS_DEL_EXTEND_FACTOR * (p_ss_sum - p_ss_min);
    let fb_open = w_fallback_max * INDEL_3D_GAP_OPEN_BITS;
    let bridge = compute_deletion_bridge_3d(r_start, r_end, req.env_bounds, ctx);
    let w_3d_bridge = indel_3d_fusion_weight(bridge.confidence, 0.0);
    let raw = (ss_del + fb_open + body_sum + w_3d_bridge * bridge.closure_bits).min(0.0);

    let penalty_bits = if core_deleted == 0 {
        apply_terminal_idr_policy(
            raw,
            r_start,
            r_end,
            req.env_bounds,
            req.parent_folded_core_span,
        )
        .penalty_bits
    } else {
        raw
    };
    Struct3dDeletionScore {
        penalty_bits,
        core_deleted,
    }
}

/// Scores a single internal insertion in 3D-only mode (`r_MSA = 0`).
#[must_use]
pub(super) fn score_struct3d_insertion_run(
    left_r: usize,
    right_r: usize,
    ins_slice: &[Residue],
    ref_to_atom: &[Option<usize>],
    sites: &[Indel3dAtomSite],
) -> f32 {
    if ins_slice.is_empty() {
        return 0.0;
    }
    let ctx = Indel3dContext {
        sites,
        col_to_atom: ref_to_atom,
        msa_context: MsaFusionContext::ZERO,
    };
    let fb = INDEL_3D_GAP_OPEN_BITS + INDEL_3D_COIL_EXTEND_BITS * (ins_slice.len() as f32);
    let junc = score_un_damped_insertion_3d(left_r, right_r, ins_slice, ins_slice.len(), 0, ctx);
    if !junc.mapped {
        return fb;
    }
    let w_3d = indel_3d_fusion_weight(junc.confidence, 0.0);
    (INDEL_MSA_WEIGHT_FLOOR * fb + w_3d * junc.energy_bits).min(0.0)
}

/// Borrowed window-scoped 3D structural geometry for zero-allocation analytical indel edit
/// scoring (`INV-VEP-INDEL-HYBRID-1`).
#[derive(Copy, Clone, Debug)]
pub struct Indel3dBundle<'a> {
    /// Hoisted per-template-atom 3D indel geometry descriptors (`len == n_atoms`).
    pub sites: &'a [Indel3dAtomSite],
    /// Mapping from `0..wt_residues.len()` window residue index -> `Option<atom_idx0>` in `sites`.
    pub wt_to_atom: &'a [Option<usize>],
}

#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Effective depth mapped cleanly into finite f32 for MsaFusionContext::reliability()"
)]
fn msa_context_from_reliability(r_msa: f64) -> MsaFusionContext {
    if !r_msa.is_finite() || r_msa <= 0.0 {
        return MsaFusionContext::ZERO;
    }
    let r = r_msa.clamp(0.0, 1.0);
    if r >= 1.0 - 1e-6 {
        return MsaFusionContext::new_sanitized(1e9_f32, 1.0);
    }
    let neff = (f64::from(ADAPTIVE_FUSION_NEFF_HALF_SAT) * r / (1.0 - r)) as f32;
    MsaFusionContext::new_sanitized(neff, 1.0)
}

fn score_analytical_indel_with_msa(
    wt_residues: &[Residue],
    del_span: (usize, usize),
    inserted_residues: &[Residue],
    profiles: &[ColumnIndelProfile],
    cov_bounds: (usize, usize),
    r_msa: f64,
    valid_3d: Option<&Indel3dBundle<'_>>,
) -> f64 {
    let (del_start, del_end) = del_span;
    let (cov_start, cov_end) = cov_bounds;
    let del_len = del_end - del_start;
    let ins_len = inserted_residues.len();
    let span_len = cov_end - cov_start;
    let span_wt = &wt_residues[cov_start..cov_end];
    let rel_del_start = del_start - cov_start;
    let rel_del_end = del_end - cov_start;
    let col_view = ConstructColView::SingleEdit {
        wt_residues: span_wt,
        del_start: rel_del_start,
        del_end: rel_del_end,
    };
    let msa_context = msa_context_from_reliability(r_msa);
    let indel_3d_ctx = valid_3d.map(|b| Indel3dContext {
        sites: b.sites,
        col_to_atom: &b.wt_to_atom[cov_start..cov_end],
        msa_context,
    });

    let ins_span_opt =
        (ins_len > 0 && del_start > cov_start && del_end < cov_end).then(|| IndelRunSpan {
            left_col: rel_del_start - 1,
            right_col: rel_del_end,
            inserted_len: u16::try_from(ins_len).unwrap_or(u16::MAX),
            ins_start_q0: 0,
            after_construct_pos: None,
        });
    let ins_slice_spans: &[IndelRunSpan] = ins_span_opt.as_slice();

    let mut total_bits = 0.0_f64;
    if del_len > 0 {
        let Some(env_bounds) = Span0::<CentroidCol>::from_half_open_usize(0, span_len) else {
            return 0.0;
        };
        let rel_del_end_incl = rel_del_end - 1;
        let del_req = DeletionScoreRequest {
            profiles,
            centroid_residues: span_wt,
            parent_at_col: None,
            construct_at_col: &[],
            insertions: ins_slice_spans,
            run_start: rel_del_start,
            run_end: rel_del_end_incl,
            scored_start: rel_del_start,
            scored_end: rel_del_end_incl,
            env_bounds,
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: indel_3d_ctx,
        };
        total_bits += f64::from(del_req.score_boltzmann_with_view(col_view));
    }
    if let Some(span) = ins_span_opt {
        let ins_req = InsertionScoreRequest {
            profiles,
            centroid_residues: span_wt,
            parent_at_col: None,
            construct_at_col: &[],
            construct_residues: inserted_residues,
            all_insertions: ins_slice_spans,
            span,
            indel_3d: indel_3d_ctx,
        };
        total_bits += f64::from(ins_req.score_boltzmann_with_view(col_view));
    }
    if total_bits.is_finite() {
        total_bits.min(0.0)
    } else {
        0.0
    }
}

/// Scores pure 3D structural folding free energy (`<= 0.0` in exact `nats = ΔG / RT`) for an
/// internal deletion or insertion inside folded secondary-structure cores, gated per-site by
/// `alpha_3d[i]` (`0.0` on unmodeled sites, floating AF2 disordered tails, exposed loops/turns,
/// chain termini, and equal-length substitutions; zero MSA HMM double-counting;
/// `INV-V70-INDEL-PHYS3D-1`).
///
/// Supplies strictly the 3D folding mechanics that a wild-type-backbone MSA-gap-trained neural
/// head cannot observe:
/// 1. Ordered secondary-structure interior/cap disruption (`Helix/Sheet` only; `Turn`/`CoilLoop`
///    pay `0.0`).
/// 2. Hydrophobic core cavity creation on deletions (`-β² · vol`) and backbone `Cα(i-1)–Cα(i+1)`
///    loop-closure strain (`compute_deletion_bridge_3d`).
/// 3. Inserted-residue steric volume clash, buried charge desolvation, and exact `1 / RT`
///    Pace & Scholtz (1998) `α`-helix propensity (plus `SheetInterior` Proline disruption) on
///    internal insertions.
#[inline]
fn pure_3d_site_weight(alpha_3d: &[f32], pos: usize, c_3d: f32) -> f64 {
    // Gate modeled vs unmodeled residues on `alpha_3d > 0.0` (exact 0.0 on unmodeled tails),
    // but weight modeled residues by physical 3D structural confidence `c_3d` rather than
    // attenuating 3D backbone physics by MSA-depth fusion weight `alpha_3d` (`INV-V72-PHYS3D-CONF-1`).
    let a = alpha_3d.get(pos).copied().unwrap_or(c_3d);
    if a.is_finite() && a > 0.0 && c_3d.is_finite() && c_3d > 0.0 {
        f64::from(c_3d.clamp(0.0, 1.0))
    } else {
        0.0
    }
}

fn score_pure_3d_del_phys_nats(
    wt_residues: &[Residue],
    del_start: usize,
    del_end: usize,
    ctx: Indel3dContext<'_>,
    alpha_3d: &[f32],
    mode: Pvvep08IndelPhysMode,
) -> f64 {
    let l = wt_residues.len();
    let ln2 = core::f64::consts::LN_2;
    let is_c2 = matches!(mode, Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos);
    let mut p_ss_sum = 0.0_f64;
    let mut p_ss_min = 0.0_f64;
    let mut cav_nats = 0.0_f64;
    for (r, &wt_res) in wt_residues.iter().enumerate().take(del_end).skip(del_start) {
        let Some(site) = ctx.site_at_col(r) else {
            continue;
        };
        let w = pure_3d_site_weight(alpha_3d, r, site.reliability.confidence.confidence_factor());
        if w <= 0.0 {
            continue;
        }
        let p_ss = if is_c2 {
            w * site.ss_class.lit_hbond_kcal() * INV_RT_NATS_PER_KCAL
        } else {
            let ss_bits = match site.ss_class {
                IndelSsClass::Turn | IndelSsClass::CoilLoop => 0.0_f64,
                cls => f64::from(cls.deletion_penalty_bits()),
            };
            w * ss_bits * ln2
        };
        p_ss_sum += p_ss;
        if p_ss < p_ss_min {
            p_ss_min = p_ss;
        }
        let beta = f64::from(site.reliability.burial_fraction());
        if is_c2 {
            let vol_ex = canonical_aa_index(wt_res).map_or(C2_DEL_UNKNOWN_VOL_EX_A3, |idx| {
                (f64::from(ZAMYATNIN_RESIDUE_VOLUMES_A3[idx]) - GLY_ZAMYATNIN_VOLUME_A3).max(0.0)
            });
            cav_nats -=
                w * LIT_ERIKSSON_CAVITY_KCAL_PER_A3 * INV_RT_NATS_PER_KCAL * (beta * beta) * vol_ex;
        } else {
            let vol = f64::from(normalized_residue_volume(wt_res));
            cav_nats -= w * f64::from(INDEL_3D_DEL_CAVITY_BITS) * ln2 * (beta * beta) * vol;
        }
    }
    let ss_nats = p_ss_min + f64::from(INDEL_3D_SS_DEL_EXTEND_FACTOR) * (p_ss_sum - p_ss_min);
    let bridge_nats = if let Some(env_bounds) = Span0::<Construct>::from_half_open_usize(0, l) {
        let bridge = compute_deletion_bridge_3d(del_start, del_end - 1, env_bounds, ctx);
        if bridge.excess_a > 0.0 && del_start > 0 && del_end < l {
            let w_l = alpha_3d
                .get(del_start - 1)
                .copied()
                .unwrap_or(bridge.confidence);
            let w_r = alpha_3d.get(del_end).copied().unwrap_or(bridge.confidence);
            let w_b = if w_l.is_finite() && w_l > 0.0 && w_r.is_finite() && w_r > 0.0 {
                f64::from(bridge.confidence.clamp(0.0, 1.0))
            } else {
                0.0
            };
            if is_c2 {
                let dd = f64::from(bridge.excess_a).min(LIT_WLC_MAX_EXCESS_A);
                -w_b * 0.5 * C2_ANM_CLOSURE_K_KCAL_PER_A2 * INV_RT_NATS_PER_KCAL * (dd * dd)
            } else {
                w_b * f64::from(bridge.closure_bits) * ln2
            }
        } else {
            0.0
        }
    } else {
        0.0
    };
    (ss_nats + cav_nats + bridge_nats).min(0.0)
}

fn score_inserted_residue_chem_nats(
    res: Residue,
    beta_sq: f64,
    helix_w: f64,
    is_sheet_int: bool,
    is_c2: bool,
) -> f64 {
    let ln2 = core::f64::consts::LN_2;
    let mut chem = if is_c2 {
        let vol_full = canonical_aa_index(res).map_or(C2_INS_UNKNOWN_VOL_A3, |idx| {
            f64::from(ZAMYATNIN_RESIDUE_VOLUMES_A3[idx])
        });
        let mut c = -LIT_ERIKSSON_CAVITY_KCAL_PER_A3 * INV_RT_NATS_PER_KCAL * beta_sq * vol_full;
        if is_charged_residue(res) {
            c -= LIT_BURIED_CHARGE_KCAL * INV_RT_NATS_PER_KCAL * beta_sq;
        }
        c
    } else {
        let vol = f64::from(normalized_residue_volume(res));
        let mut c = -f64::from(INDEL_3D_INS_STERIC_BITS) * ln2 * beta_sq * vol;
        if is_charged_residue(res) {
            c -= f64::from(INDEL_3D_INS_CHARGE_BURIAL_BITS) * ln2 * beta_sq;
        }
        c
    };
    if helix_w > 0.0
        && let Some(aa_idx) = canonical_aa_index(res)
    {
        chem -=
            INV_RT_NATS_PER_KCAL * helix_w * f64::from(PACE_SCHOLTZ_HELIX_PROPENSITY_KCAL[aa_idx]);
    } else if is_sheet_int && res == Residue::P {
        chem -= if is_c2 {
            LIT_SHEET_PRO_KCAL * INV_RT_NATS_PER_KCAL
        } else {
            f64::from(INDEL_3D_INS_SHEET_PRO_BITS) * ln2
        };
    }
    chem
}

fn score_pure_3d_ins_phys_nats(
    left_r: usize,
    right_r: usize,
    inserted_residues: &[Residue],
    ctx: Indel3dContext<'_>,
    alpha_3d: &[f32],
    mode: Pvvep08IndelPhysMode,
) -> f64 {
    let ln2 = core::f64::consts::LN_2;
    let is_c2 = matches!(mode, Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos);
    let (Some(a_left), Some(a_right)) = (ctx.atom_idx_at_col(left_r), ctx.atom_idx_at_col(right_r))
    else {
        return 0.0;
    };
    if a_left >= a_right {
        return 0.0;
    }
    let left_site = ctx.sites[a_left];
    let right_site = ctx.sites[a_right];
    if left_site.chain_seg_id != right_site.chain_seg_id {
        return 0.0;
    }
    let w_l = pure_3d_site_weight(
        alpha_3d,
        left_r,
        left_site.reliability.confidence.confidence_factor(),
    );
    let w_r = pure_3d_site_weight(
        alpha_3d,
        right_r,
        right_site.reliability.confidence.confidence_factor(),
    );
    let w_junc = w_l.min(w_r);
    if w_junc <= 0.0 {
        return 0.0;
    }
    let ss_nats = if is_c2 {
        left_site
            .ss_class
            .lit_hbond_kcal()
            .max(right_site.ss_class.lit_hbond_kcal())
            * INV_RT_NATS_PER_KCAL
    } else {
        let s_l = match left_site.ss_class {
            IndelSsClass::Turn | IndelSsClass::CoilLoop => 0.0_f64,
            cls => f64::from(cls.insertion_penalty_bits()),
        };
        let s_r = match right_site.ss_class {
            IndelSsClass::Turn | IndelSsClass::CoilLoop => 0.0_f64,
            cls => f64::from(cls.insertion_penalty_bits()),
        };
        let ins_len = inserted_residues.len();
        #[expect(
            clippy::cast_precision_loss,
            reason = "Inserted span length <= MAX_VEP_SEQ_LEN (4096) fits exact in f64"
        )]
        let extend_span = (ins_len - 1) as f64;
        s_l.max(s_r) * (1.0 + f64::from(INDEL_3D_SS_INS_EXTEND_FACTOR) * extend_span) * ln2
    };
    let beta_junc = f64::midpoint(
        f64::from(left_site.reliability.burial_fraction()),
        f64::from(right_site.reliability.burial_fraction()),
    );
    let beta_sq = beta_junc * beta_junc;
    let helix_w = match (left_site.ss_class, right_site.ss_class) {
        (IndelSsClass::HelixInterior, IndelSsClass::HelixInterior) => 1.0_f64,
        (a, b) if a.is_helix() && b.is_helix() => 0.45_f64,
        _ => 0.0_f64,
    };
    let is_sheet_int = left_site.ss_class == IndelSsClass::SheetInterior
        && right_site.ss_class == IndelSsClass::SheetInterior;
    let mut chem_nats = 0.0_f64;
    for &res in inserted_residues {
        chem_nats += score_inserted_residue_chem_nats(res, beta_sq, helix_w, is_sheet_int, is_c2);
    }
    w_junc * (ss_nats + chem_nats).min(0.0)
}

/// Evaluates the pure-3D structural indel prior in natural log units (`<= 0.0`) under the
/// requested [`Pvvep08IndelPhysMode`] (`C1V721` or `C2FixInsBbvolAnmclos`).
///
/// Abstains (`0.0`) on WT identity, equal-length substitutions, and pure terminal insertions.
#[must_use]
pub fn score_pure_3d_indel_phys_nats_with_mode(
    wt_residues: &[Residue],
    del_span: (usize, usize),
    inserted_residues: &[Residue],
    bundle: &Indel3dBundle<'_>,
    alpha_3d: &[f32],
    mode: Pvvep08IndelPhysMode,
) -> f64 {
    let l = wt_residues.len();
    let (del_start, del_end) = del_span;
    if l == 0
        || del_start > del_end
        || del_end > l
        || bundle.sites.is_empty()
        || bundle.wt_to_atom.len() != l
    {
        return 0.0;
    }
    let del_len = del_end - del_start;
    let ins_len = inserted_residues.len();
    // Identity, equal-length substitutions, and pure terminal insertions pay strictly 0.0.
    if del_len == ins_len || (del_len == 0 && (del_start == 0 || del_start == l)) {
        return 0.0;
    }
    let ctx = Indel3dContext {
        sites: bundle.sites,
        col_to_atom: bundle.wt_to_atom,
        msa_context: MsaFusionContext::ZERO,
    };
    let mut total_nats = 0.0_f64;
    if del_len > 0 {
        total_nats +=
            score_pure_3d_del_phys_nats(wt_residues, del_start, del_end, ctx, alpha_3d, mode);
    }
    if ins_len > 0 && del_start > 0 && del_end < l {
        total_nats += score_pure_3d_ins_phys_nats(
            del_start - 1,
            del_end,
            inserted_residues,
            ctx,
            alpha_3d,
            mode,
        );
    }
    if total_nats.is_finite() {
        total_nats.min(0.0)
    } else {
        0.0
    }
}

/// Evaluates the legacy `C1V721` 3D biophysical structural indel prior in natural log units (`<= 0.0`).
///
/// Preserved for full backwards compatibility (`PVVEP07` and `PVVEP08` `config_pad[0] == 0`);
/// delegates directly to [`score_pure_3d_indel_phys_nats_with_mode`].
#[must_use]
pub fn score_pure_3d_indel_phys_nats(
    wt_residues: &[Residue],
    del_span: (usize, usize),
    inserted_residues: &[Residue],
    bundle: &Indel3dBundle<'_>,
    alpha_3d: &[f32],
) -> f64 {
    score_pure_3d_indel_phys_nats_with_mode(
        wt_residues,
        del_span,
        inserted_residues,
        bundle,
        alpha_3d,
        Pvvep08IndelPhysMode::C1V721,
    )
}

fn score_analytical_indel_3d_only(
    wt_residues: &[Residue],
    del_span: (usize, usize),
    inserted_residues: &[Residue],
    bundle: &Indel3dBundle<'_>,
) -> f64 {
    let l = wt_residues.len();
    let (del_start, del_end) = del_span;
    let del_len = del_end - del_start;
    let ins_len = inserted_residues.len();
    let mut total_bits = 0.0_f64;
    if del_len > 0 {
        let Some(env_bounds) = Span0::<Construct>::from_half_open_usize(0, l) else {
            return 0.0;
        };
        let del_score = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: wt_residues,
            ref_to_atom: bundle.wt_to_atom,
            sites: bundle.sites,
            buried_core_atom_mask: None,
            start_r: del_start,
            end_r_exclusive: del_end,
            env_bounds,
            parent_folded_core_span: None,
        });
        total_bits += f64::from(del_score.penalty_bits);
    }
    if ins_len > 0 && del_start > 0 && del_end < l {
        let ins_bits = score_struct3d_insertion_run(
            del_start - 1,
            del_end,
            inserted_residues,
            bundle.wt_to_atom,
            bundle.sites,
        );
        total_bits += f64::from(ins_bits);
    }
    if total_bits.is_finite() {
        total_bits.min(0.0)
    } else {
        0.0
    }
}

/// Zero-allocation, regime-exact analytical indel edit scorer returning log₂-odds in base-2 bits
/// (`<= 0.0`, higher = more benign, `INV-VEP-INDEL-HYBRID-1`).
///
/// Dispatches strictly by available modalities and explicit window-frame MSA coverage bounds:
/// - **Identity (`mut == wt`) or equal-length substitution (`del_len == ins_len`)**: returns `0.0`.
/// - **Dual / MSA-only** (`msa_profiles = Some((profiles, cov_start, cov_end))` AND edit covered
///   by `[cov_start..cov_end)`): rebases column coordinates onto `profiles` and delegates directly
///   to canonical [`score_deletion_run_boltzmann_with_3d`] and/or
///   [`score_insertion_run_boltzmann_with_3d`] (handling deletions, insertions, delins
///   co-occurrence, terminal insertion boundaries, cavity volume, inserted steric/charge/breaker
///   chemistry, and Boltzmann repeat-register marginalization identically to `Prod`).
/// - **3D-only / Uncovered-MSA-flank fallback** (`msa_profiles = None` OR edit falls outside
///   `[cov_start..cov_end)`, with `indel_3d = Some(bundle)`): delegates directly to canonical
///   [`score_struct3d_deletion_run`] and/or [`score_struct3d_insertion_run`] without fabricating
///   Dirichlet-prior MSA penalties on unaligned flanks.
/// - **Zero analytical modality**: returns `0.0`.
#[must_use]
pub fn score_analytical_indel_edit_bits(
    wt_residues: &[Residue],
    del_span: (usize, usize),
    inserted_residues: &[Residue],
    msa_profiles: Option<(&[ColumnIndelProfile], usize, usize)>,
    r_msa: f64,
    indel_3d: Option<&Indel3dBundle<'_>>,
) -> f64 {
    let l = wt_residues.len();
    let (del_start, del_end) = del_span;
    if l == 0 || del_start > del_end || del_end > l {
        return 0.0;
    }
    let del_len = del_end - del_start;
    let ins_len = inserted_residues.len();
    // Identity (0 == 0) and equal-length substitutions bypass analytical indel penalties completely.
    if del_len == ins_len {
        return 0.0;
    }
    // Pure terminal insertion (no internal flanking residues on both sides): matches Prod (`0.0`).
    if del_len == 0 && (del_start == 0 || del_start == l) {
        return 0.0;
    }

    let valid_3d = indel_3d.filter(|b| !b.sites.is_empty() && b.wt_to_atom.len() == l);
    let valid_msa = msa_profiles.filter(|&(profiles, cov_start, cov_end)| {
        cov_start < cov_end && cov_end <= l && profiles.len() == cov_end - cov_start
    });

    if let Some((profiles, cov_start, cov_end)) = valid_msa {
        let msa_covers_edit = if del_len == 0 {
            del_start > cov_start && del_start < cov_end
        } else {
            del_start >= cov_start && del_end <= cov_end
        };
        if msa_covers_edit {
            return score_analytical_indel_with_msa(
                wt_residues,
                del_span,
                inserted_residues,
                profiles,
                (cov_start, cov_end),
                r_msa,
                valid_3d,
            );
        }
    }

    // 3D-only or uncovered-MSA-flank fallback: delegate directly to canonical `score_struct3d_*`
    // without fabricating Dirichlet-prior MSA penalties on unaligned flanks.
    valid_3d.map_or(0.0, |bundle| {
        score_analytical_indel_3d_only(wt_residues, del_span, inserted_residues, bundle)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epistasis::evaluator::{
        AlignmentFrameMode, BatchEvalOptions, BatchParentPolicy, HoistedClusterEpistasisTable,
    };
    use crate::epistasis::site_reliability::{SiteMembraneContext, SiteStructuralConfidence};

    use super::super::types::span0_from_inclusive;
    use crate::test_helpers::parse_seq;

    fn col_span(lo: usize, hi: usize) -> Span0<CentroidCol> {
        span0_from_inclusive(lo, hi).expect("valid centroid span")
    }

    fn con_span(lo: usize, hi: usize) -> Span0<Construct> {
        span0_from_inclusive(lo, hi).expect("valid construct span")
    }

    fn uniform_profile(
        del_open: f32,
        del_ext: f32,
        del_close: f32,
        info: f32,
    ) -> ColumnIndelProfile {
        ColumnIndelProfile {
            match_occupancy: 0.95,
            del_open_bits: del_open,
            del_extend_bits: del_ext,
            del_close_bits: del_close,
            junction_co_occ: 0.95,
            match_info_bits: info,
            ins_open_bits: -6.0,
            ins_extend_bits: -1.0,
            ins_close_bits: -1.0,
        }
    }

    fn make_site(
        x: f32,
        seg: u32,
        ss: IndelSsClass,
        hse_up: u8,
        conf: SiteStructuralConfidence,
        struct3d_info: OptionalUnitQ8,
    ) -> Indel3dAtomSite {
        Indel3dAtomSite {
            ca_xyz: [x, 0.0, 0.0],
            chain_seg_id: seg,
            reliability: SiteFusionReliability {
                hse_up,
                confidence: conf,
                membrane: SiteMembraneContext::SOLUBLE,
                circular_variance: OptionalUnitQ8::NONE,
                patch_conservation: OptionalUnitQ8::NONE,
            },
            ss_class: ss,
            struct3d_info_unit: struct3d_info,
        }
    }

    fn make_synthetic_table(centroid_str: &str, eff_neff: f32) -> HoistedClusterEpistasisTable {
        use crate::epistasis::evaluator::{
            ApcMiInitMode, ColumnEpistasisReport, EpistasisCoordinateFrame,
            HoistedEpistasisBuildInput,
        };
        use crate::types::ClusterId;
        let centroid = parse_seq(centroid_str);
        let len = centroid.len();
        let mut dms_delta_e = vec![[-1.5_f32; 20]; len];
        for (c, &aa) in centroid.iter().enumerate() {
            if let Some(idx) = canonical_aa_index(aa) {
                dms_delta_e[c][idx] = 0.0;
            }
        }
        HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
            centroid_residues: centroid.clone(),
            sampled_rows: 0,
            effective_neff: eff_neff,
            col_residue_masks: Vec::new(),
            dms_delta_e,
            ultraconserved_flags: vec![false; len],
            dominant_residues: centroid,
            epistasis_report: ColumnEpistasisReport {
                cluster_id: ClusterId::new(1).expect("nonzero"),
                evaluated_seqs: 0,
                active_columns: 0,
                coordinate_frame: EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            },
            apc_init: ApcMiInitMode::ComputeIfDeep,
        })
    }

    #[test]
    fn boltzmann_homopolymer_shift_invariance_and_cap_preference() {
        // Parent: A L L L G (0..5), where col 1 = HelixInterior, col 2 = HelixInterior, col 3 = HelixCap.
        let cent = parse_seq("ALLLG");
        let profiles = vec![uniform_profile(-4.2, -0.55, -1.4, 1.0); 5];
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let sites = vec![
            make_site(
                0.0,
                0,
                IndelSsClass::HelixInterior,
                18,
                ord,
                OptionalUnitQ8::NONE,
            ),
            make_site(
                3.8,
                0,
                IndelSsClass::HelixInterior,
                18,
                ord,
                OptionalUnitQ8::NONE,
            ),
            make_site(
                7.6,
                0,
                IndelSsClass::HelixInterior,
                18,
                ord,
                OptionalUnitQ8::NONE,
            ),
            make_site(
                11.4,
                0,
                IndelSsClass::HelixCap,
                4,
                ord,
                OptionalUnitQ8::NONE,
            ),
            make_site(15.2, 0, IndelSsClass::Turn, 2, ord, OptionalUnitQ8::NONE),
        ];
        let col_to_atom: Vec<Option<usize>> = (0..5).map(Some).collect();
        let ctx = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::new_sanitized(10.0, 1.0),
        };

        let mut scores = Vec::new();
        for del_col in 1..=3 {
            let mut at_col: Vec<Option<Residue>> = cent.iter().copied().map(Some).collect();
            at_col[del_col] = None;
            let s = score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
                profiles: &profiles,
                centroid_residues: &cent,
                parent_at_col: None,
                construct_at_col: &at_col,
                insertions: &[],
                run_start: del_col,
                run_end: del_col,
                scored_start: del_col,
                scored_end: del_col,
                env_bounds: col_span(0, 4),
                active_self_glocal: false,
                policy: BatchDeletionPolicy::default(),
                indel_3d: Some(ctx),
            });
            scores.push(s);
        }
        assert!((scores[0] - scores[1]).abs() < 1e-6, "scores={scores:?}");
        assert!((scores[1] - scores[2]).abs() < 1e-6, "scores={scores:?}");

        let pure_interior_req = DeletionScoreRequest {
            profiles: &profiles,
            centroid_residues: &cent,
            parent_at_col: None,
            construct_at_col: &[
                Some(Residue::A),
                None,
                Some(Residue::L),
                Some(Residue::L),
                Some(Residue::G),
            ],
            insertions: &[],
            run_start: 1,
            run_end: 1,
            scored_start: 1,
            scored_end: 1,
            env_bounds: col_span(0, 4),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: Some(ctx),
        };
        let interior_only = pure_interior_req.score_single_register(1, 1);
        assert!(scores[0] > interior_only);
    }

    #[test]
    fn boltzmann_tandem_repeat_deletion_shift_invariance() {
        let tandem = parse_seq("AGSGSK");
        let t_prof = vec![uniform_profile(-4.2, -0.55, -1.4, 1.0); 6];
        let mut t_scores = Vec::new();
        for s_del in 1..=3 {
            let mut at_col: Vec<Option<Residue>> = tandem.iter().copied().map(Some).collect();
            at_col[s_del] = None;
            at_col[s_del + 1] = None;
            let sc = score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
                profiles: &t_prof,
                centroid_residues: &tandem,
                parent_at_col: None,
                construct_at_col: &at_col,
                insertions: &[],
                run_start: s_del,
                run_end: s_del + 1,
                scored_start: s_del,
                scored_end: s_del + 1,
                env_bounds: col_span(0, 5),
                active_self_glocal: false,
                policy: BatchDeletionPolicy::default(),
                indel_3d: None,
            });
            t_scores.push(sc);
        }
        assert!((t_scores[0] - t_scores[1]).abs() < 1e-6);
        assert!((t_scores[1] - t_scores[2]).abs() < 1e-6);
    }

    #[test]
    fn insertion_boltzmann_long_tandem_gt32_and_straddling_envelope_shift_invariance() {
        // 36-aa repeating motif (k > 32) verifying O(1)-memory modular cyclic indexing shift invariance.
        let unit = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS"; // 36 aa
        assert_eq!(unit.len(), 36);
        let ref_str = format!("G{unit}K");
        let cent = parse_seq(&ref_str);
        let n = cent.len();
        let profiles: Vec<ColumnIndelProfile> = (0..n)
            .map(|i| ColumnIndelProfile {
                ins_open_bits: -4.0 - 0.05 * (i as f32),
                ..uniform_profile(-4.2, -0.55, -1.4, 1.0)
            })
            .collect();
        let ins_seq = format!("G{unit}{unit}K");
        let construct = parse_seq(&ins_seq);
        let at_col: Vec<Option<Residue>> = cent.iter().copied().map(Some).collect();

        let span_left = IndelRunSpan {
            left_col: 0,
            right_col: 1,
            inserted_len: 36,
            ins_start_q0: 1,
            after_construct_pos: None,
        };
        let span_right = IndelRunSpan {
            left_col: 36,
            right_col: 37,
            inserted_len: 36,
            ins_start_q0: 37,
            after_construct_pos: None,
        };
        let s_left = score_insertion_run_boltzmann_with_3d(&InsertionScoreRequest {
            profiles: &profiles,
            centroid_residues: &cent,
            parent_at_col: None,
            construct_at_col: &at_col,
            construct_residues: &construct,
            all_insertions: &[span_left],
            span: span_left,
            indel_3d: None,
        });
        let s_right = score_insertion_run_boltzmann_with_3d(&InsertionScoreRequest {
            profiles: &profiles,
            centroid_residues: &cent,
            parent_at_col: None,
            construct_at_col: &at_col,
            construct_residues: &construct,
            all_insertions: &[span_right],
            span: span_right,
            indel_3d: None,
        });
        assert!(
            (s_left - s_right).abs() < 1e-5,
            "s_left={s_left} vs s_right={s_right}"
        );
    }

    #[test]
    fn delins_anchor_and_adjacent_deletion_guards_hold() {
        let profiles = vec![uniform_profile(-4.2, -0.55, -1.4, 1.0); 6];
        // 1. Co-occurring delins: ref "ALLLLB", construct "ALLXB" -> deletion [3..=4] + ins(2, 5) halts at R=1.
        let cent = parse_seq("ALLLLB");
        let at_col_delins = [
            Some(Residue::A),
            Some(Residue::L),
            Some(Residue::L),
            None,
            None,
            Some(Residue::B),
        ];
        let delins_span = IndelRunSpan {
            left_col: 2,
            right_col: 5,
            inserted_len: 1,
            ins_start_q0: 3,
            after_construct_pos: None,
        };
        let req_delins = DeletionScoreRequest {
            profiles: &profiles,
            centroid_residues: &cent,
            parent_at_col: None,
            construct_at_col: &at_col_delins,
            insertions: &[delins_span],
            run_start: 3,
            run_end: 4,
            scored_start: 3,
            scored_end: 4,
            env_bounds: col_span(0, 5),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: None,
        };
        assert_eq!(req_delins.compute_deletion_register_range(), (3, 3));

        // 2. Adjacent pure insertion anchor: ref "ALLB", construct "AXLB" (ins(0, 1) + del [2..=2]).
        let cent4 = parse_seq("ALLB");
        let at_col_adj_ins = [Some(Residue::A), Some(Residue::L), None, Some(Residue::B)];
        let adj_ins_span = IndelRunSpan {
            left_col: 0,
            right_col: 1,
            inserted_len: 1,
            ins_start_q0: 1,
            after_construct_pos: None,
        };
        let req_adj_ins = DeletionScoreRequest {
            profiles: &profiles[..4],
            centroid_residues: &cent4,
            parent_at_col: None,
            construct_at_col: &at_col_adj_ins,
            insertions: &[adj_ins_span],
            run_start: 2,
            run_end: 2,
            scored_start: 2,
            scored_end: 2,
            env_bounds: col_span(0, 3),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: None,
        };
        assert_eq!(req_adj_ins.compute_deletion_register_range(), (2, 2));

        // 3. Two deletions separated by one matching homopolymer residue never collide.
        let cent5 = parse_seq("ALLLB");
        let at_col_two_dels = [
            Some(Residue::A),
            None,
            Some(Residue::L),
            None,
            Some(Residue::B),
        ];
        let req_two_dels = DeletionScoreRequest {
            profiles: &profiles[..5],
            centroid_residues: &cent5,
            parent_at_col: None,
            construct_at_col: &at_col_two_dels,
            insertions: &[],
            run_start: 3,
            run_end: 3,
            scored_start: 3,
            scored_end: 3,
            env_bounds: col_span(0, 4),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: None,
        };
        assert_eq!(req_two_dels.compute_deletion_register_range(), (3, 3));
    }

    #[test]
    fn overhang_clipping_rw3_and_short_self_glocal_shift_invariance_hold() {
        let profiles = vec![uniform_profile(-4.2, -0.55, -1.4, 1.0); 6];
        // 1. Envelope-clipped overhang deletion crossing FixedReferenceEnvelope(2, 5) halts at R=1.
        let cent_ov = parse_seq("GGAAAK");
        let at_col_ov = [
            None,
            None,
            None,
            Some(Residue::A),
            Some(Residue::A),
            Some(Residue::K),
        ];
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let sites_ov: Vec<Indel3dAtomSite> = (0..6)
            .map(|i| {
                make_site(
                    (i as f32) * 5.0,
                    0,
                    IndelSsClass::SheetInterior,
                    18,
                    ord,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let c2a_ov: Vec<Option<usize>> = (0..6).map(Some).collect();
        let ctx_ov = Indel3dContext {
            sites: &sites_ov,
            col_to_atom: &c2a_ov,
            msa_context: MsaFusionContext::ZERO,
        };
        let req_ov = DeletionScoreRequest {
            profiles: &profiles,
            centroid_residues: &cent_ov,
            parent_at_col: None,
            construct_at_col: &at_col_ov,
            insertions: &[],
            run_start: 0,
            run_end: 2,
            scored_start: 2,
            scored_end: 2,
            env_bounds: col_span(2, 5),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: Some(ctx_ov),
        };
        assert_eq!(req_ov.compute_deletion_register_range(), (2, 2));
        assert_eq!(
            compute_deletion_bridge_3d(2, 2, col_span(2, 5), ctx_ov),
            DeletionBridge3d::ZERO
        );

        // 2. RW-3 terminal homopolymer & short-domain SelfGlocal shift invariance across cols 0 and 1.
        let cent_rw3 = parse_seq("AAKKKK");
        let eval_del = |del_col: usize, policy: BatchDeletionPolicy| {
            let mut at: Vec<Option<Residue>> = cent_rw3.iter().copied().map(Some).collect();
            at[del_col] = None;
            score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
                profiles: &profiles,
                centroid_residues: &cent_rw3,
                parent_at_col: None,
                construct_at_col: &at,
                insertions: &[],
                run_start: del_col,
                run_end: del_col,
                scored_start: del_col,
                scored_end: del_col,
                env_bounds: col_span(0, 5),
                active_self_glocal: false,
                policy,
                indel_3d: None,
            })
        };
        let policy_rw3 = BatchDeletionPolicy {
            parent_folded_core_cols: Some(col_span(2, 5)),
        };
        assert!((eval_del(0, policy_rw3) - eval_del(1, policy_rw3)).abs() < 1e-6);
        assert!(
            (eval_del(0, BatchDeletionPolicy::default())
                - eval_del(1, BatchDeletionPolicy::default()))
            .abs()
                < 1e-6
        );
    }

    #[test]
    fn unmapped_columns_abstain_zero_ulp_to_msa_only() {
        let cent = parse_seq("ACDEFGH");
        let profiles = vec![uniform_profile(-4.25, -0.55, -1.4, 1.0); 7];
        let mut at_col: Vec<Option<Residue>> = cent.iter().copied().map(Some).collect();
        at_col[3] = None;
        let score_none = score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
            profiles: &profiles,
            centroid_residues: &cent,
            parent_at_col: None,
            construct_at_col: &at_col,
            insertions: &[],
            run_start: 3,
            run_end: 3,
            scored_start: 3,
            scored_end: 3,
            env_bounds: col_span(0, 6),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: None,
        });
        let unmapped_cols = [None; 7];
        let dummy_sites = vec![
            make_site(
                0.0,
                0,
                IndelSsClass::Turn,
                2,
                SiteStructuralConfidence::ExperimentalOrdered,
                OptionalUnitQ8::NONE,
            );
            7
        ];
        let score_unmapped = score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
            profiles: &profiles,
            centroid_residues: &cent,
            parent_at_col: None,
            construct_at_col: &at_col,
            insertions: &[],
            run_start: 3,
            run_end: 3,
            scored_start: 3,
            scored_end: 3,
            env_bounds: col_span(0, 6),
            active_self_glocal: false,
            policy: BatchDeletionPolicy::default(),
            indel_3d: Some(Indel3dContext {
                sites: &dummy_sites,
                col_to_atom: &unmapped_cols,
                msa_context: MsaFusionContext::ZERO,
            }),
        });
        assert_eq!(score_unmapped.to_bits(), score_none.to_bits());
    }

    #[test]
    fn continuity_and_anti_annihilation_at_zero_msa_and_plddt_sweep() {
        let cent = parse_seq("ACDEFGH");
        let profiles = vec![uniform_profile(-4.25, -0.55, -1.4, 1.0); 7];
        let mut at_col: Vec<Option<Residue>> = cent.iter().copied().map(Some).collect();
        at_col[3] = None;
        let col_to_atom: Vec<Option<usize>> = (0..7).map(Some).collect();

        let eval_at_q = |raw_q: u8| -> f32 {
            let sites: Vec<Indel3dAtomSite> = (0..7)
                .map(|i| {
                    make_site(
                        (i as f32) * 3.8,
                        0,
                        IndelSsClass::Turn,
                        2,
                        SiteStructuralConfidence::PredictedPlddt(raw_q),
                        OptionalUnitQ8::NONE,
                    )
                })
                .collect();
            let ctx = Indel3dContext {
                sites: &sites,
                col_to_atom: &col_to_atom,
                msa_context: MsaFusionContext::ZERO,
            };
            score_deletion_run_boltzmann_with_3d(&DeletionScoreRequest {
                profiles: &profiles,
                centroid_residues: &cent,
                parent_at_col: None,
                construct_at_col: &at_col,
                insertions: &[],
                run_start: 3,
                run_end: 3,
                scored_start: 3,
                scored_end: 3,
                env_bounds: col_span(0, 6),
                active_self_glocal: false,
                policy: BatchDeletionPolicy::default(),
                indel_3d: Some(ctx),
            })
        };

        // Continuity and strict monotonicity across pLDDT = 0, 1, 10, 30, 50, 70, 90, 100 with
        // zero penalty annihilation (`pLDDT == 0` and sentinel `255` identical, smooth into `1`).
        let s0 = eval_at_q(0);
        assert_eq!(eval_at_q(255).to_bits(), s0.to_bits());
        let s1 = eval_at_q(1);
        assert!(
            (s1 - s0).abs() < 0.05,
            "jump at pLDDT=0->1: s0={s0} vs s1={s1}"
        );
        let mut prev = s0;
        for q in [1u8, 10, 30, 50, 70, 90, 100] {
            let sq = eval_at_q(q);
            assert!(sq < -0.1, "penalty annihilated at pLDDT={q}: {sq}");
            assert!(
                sq <= prev + 1e-6,
                "pLDDT monotonicity inverted at q={q}: sq={sq} > prev={prev}"
            );
            prev = sq;
        }
    }

    fn build_symmetric_test_sites() -> Vec<Indel3dAtomSite> {
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let zero = SiteStructuralConfidence::PredictedPlddt(0);
        vec![
            make_site(0.0, 0, IndelSsClass::Turn, 1, ord, OptionalUnitQ8::NONE),
            make_site(3.8, 0, IndelSsClass::Turn, 1, ord, OptionalUnitQ8::NONE),
            make_site(
                7.6,
                0,
                IndelSsClass::HelixInterior,
                18,
                zero,
                OptionalUnitQ8::NONE,
            ),
            make_site(
                11.4,
                0,
                IndelSsClass::HelixInterior,
                18,
                ord,
                OptionalUnitQ8::NONE,
            ),
            make_site(15.2, 0, IndelSsClass::Turn, 1, ord, OptionalUnitQ8::NONE),
            make_site(
                19.0,
                0,
                IndelSsClass::HelixInterior,
                18,
                ord,
                OptionalUnitQ8::NONE,
            ),
            make_site(
                22.8,
                0,
                IndelSsClass::HelixInterior,
                18,
                zero,
                OptionalUnitQ8::NONE,
            ),
            make_site(26.6, 0, IndelSsClass::Turn, 1, ord, OptionalUnitQ8::NONE),
            make_site(30.4, 0, IndelSsClass::Turn, 1, ord, OptionalUnitQ8::NONE),
        ]
    }

    #[test]
    fn deletion_stationary_monotonicity_and_nc_mirror_symmetry() {
        let cent = parse_seq("ACDEFGHIK");
        let cent_sym = parse_seq("AAAAAAAAA");
        let sites = build_symmetric_test_sites();
        let col_to_atom: Vec<Option<usize>> = (0..9).map(Some).collect();
        let ctx = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::ZERO,
        };
        let eval_reg = |profiles: &[ColumnIndelProfile], ref_s: &[Residue], s: usize, e: usize| {
            DeletionScoreRequest {
                profiles,
                centroid_residues: ref_s,
                parent_at_col: None,
                construct_at_col: &[None; 9],
                insertions: &[],
                run_start: s,
                run_end: e,
                scored_start: s,
                scored_end: e,
                env_bounds: col_span(s, e),
                active_self_glocal: false,
                policy: BatchDeletionPolicy::default(),
                indel_3d: Some(ctx),
            }
            .score_single_register(s, e)
        };
        for (del_open, del_ext) in [(-4.25_f32, -0.55_f32), (-0.50_f32, -2.00_f32)] {
            let profiles = vec![uniform_profile(del_open, del_ext, 0.0, 0.0); 9];
            let s_2 = eval_reg(&profiles, &cent, 2, 2);
            let s_12 = eval_reg(&profiles, &cent, 1, 2);
            let s_23 = eval_reg(&profiles, &cent, 2, 3);
            assert!(s_12 <= s_2 + 1e-6);
            assert!(s_23 <= s_2 + 1e-6);
            let fwd = eval_reg(&profiles, &cent_sym, 1, 2);
            let rev = eval_reg(&profiles, &cent_sym, 6, 7);
            assert!((fwd - rev).abs() < 1e-6);
        }
    }

    #[test]
    fn deletion_non_uniform_right_extension_monotonicity() {
        let cent = parse_seq("ACDEFGHIK");
        let sites = build_symmetric_test_sites();
        let col_to_atom: Vec<Option<usize>> = (0..9).map(Some).collect();
        let ctx = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::ZERO,
        };
        let mut non_uniform = vec![uniform_profile(-4.0, -0.5, 0.0, 0.5); 9];
        non_uniform[2].del_open_bits = -0.3;
        non_uniform[2].del_extend_bits = -1.8;
        let eval_reg = |e: usize| {
            DeletionScoreRequest {
                profiles: &non_uniform,
                centroid_residues: &cent,
                parent_at_col: None,
                construct_at_col: &[None; 9],
                insertions: &[],
                run_start: 2,
                run_end: e,
                scored_start: 2,
                scored_end: e,
                env_bounds: col_span(2, 8),
                active_self_glocal: false,
                policy: BatchDeletionPolicy::default(),
                indel_3d: Some(ctx),
            }
            .score_single_register(2, e)
        };
        assert!(eval_reg(3) <= eval_reg(2) + 1e-6);
    }

    #[test]
    fn biophysics_term_a_closure_and_polymer_break_abstention() {
        let col_to_atom: Vec<Option<usize>> = (0..5).map(Some).collect();
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let bridge_at_dist = |d: f32, broken: bool| -> f32 {
            let seg2 = u32::from(broken);
            let sites = vec![
                make_site(0.0, 0, IndelSsClass::CoilLoop, 4, ord, OptionalUnitQ8::NONE),
                make_site(0.0, 0, IndelSsClass::CoilLoop, 4, ord, OptionalUnitQ8::NONE),
                make_site(
                    d * 0.5,
                    0,
                    IndelSsClass::CoilLoop,
                    4,
                    ord,
                    OptionalUnitQ8::NONE,
                ),
                make_site(
                    d,
                    seg2,
                    IndelSsClass::CoilLoop,
                    4,
                    ord,
                    OptionalUnitQ8::NONE,
                ),
                make_site(
                    d + 3.8,
                    seg2,
                    IndelSsClass::CoilLoop,
                    4,
                    ord,
                    OptionalUnitQ8::NONE,
                ),
            ];
            let ctx = Indel3dContext {
                sites: &sites,
                col_to_atom: &col_to_atom,
                msa_context: MsaFusionContext::ZERO,
            };
            compute_deletion_bridge_3d(2, 2, col_span(0, 4), ctx).closure_bits
        };
        let b_turn = bridge_at_dist(4.8, false);
        let b_strand = bridge_at_dist(6.8, false);
        let b_cut = bridge_at_dist(12.0, false);
        assert!(b_cut < b_strand && b_strand < b_turn && b_turn < 0.0);
        assert_eq!(bridge_at_dist(12.0, true), 0.0);
    }

    #[test]
    fn biophysics_terms_b_and_c_volume_breaker_and_charge_ordering() {
        let profiles = vec![uniform_profile(-4.2, -0.55, -1.4, 0.5); 5];
        let col_to_atom: Vec<Option<usize>> = (0..5).map(Some).collect();
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let sites_core: Vec<Indel3dAtomSite> = (0..5)
            .map(|i| {
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::HelixInterior,
                    18,
                    ord,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let ctx_core = Indel3dContext {
            sites: &sites_core,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::ZERO,
        };
        let score_del = |seq: &str| {
            DeletionScoreRequest {
                profiles: &profiles,
                centroid_residues: &parse_seq(seq),
                parent_at_col: None,
                construct_at_col: &[
                    Some(Residue::A),
                    Some(Residue::A),
                    None,
                    Some(Residue::A),
                    Some(Residue::A),
                ],
                insertions: &[],
                run_start: 2,
                run_end: 2,
                scored_start: 2,
                scored_end: 2,
                env_bounds: col_span(0, 4),
                active_self_glocal: false,
                policy: BatchDeletionPolicy::default(),
                indel_3d: Some(ctx_core),
            }
            .score_single_register(2, 2)
        };
        assert!(score_del("AAWAA") < score_del("AAGAA"));

        let sites_turn =
            vec![make_site(0.0, 0, IndelSsClass::Turn, 2, ord, OptionalUnitQ8::NONE); 5];
        let ctx_turn = Indel3dContext {
            sites: &sites_turn,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::ZERO,
        };
        let e_pro_h = score_un_damped_insertion_3d(1, 2, &[Residue::P], 1, 0, ctx_core).energy_bits;
        let e_gly_h = score_un_damped_insertion_3d(1, 2, &[Residue::G], 1, 0, ctx_core).energy_bits;
        let e_ala_h = score_un_damped_insertion_3d(1, 2, &[Residue::A], 1, 0, ctx_core).energy_bits;
        let e_pro_t = score_un_damped_insertion_3d(1, 2, &[Residue::P], 1, 0, ctx_turn).energy_bits;
        assert!(e_pro_h < e_gly_h && e_gly_h < e_ala_h && e_ala_h < e_pro_t);

        let e_asp_core =
            score_un_damped_insertion_3d(1, 2, &[Residue::D], 1, 0, ctx_core).energy_bits;
        let e_asp_turn =
            score_un_damped_insertion_3d(1, 2, &[Residue::D], 1, 0, ctx_turn).energy_bits;
        assert!(e_asp_core < e_asp_turn);
    }

    #[test]
    fn disordered_low_plddt_coil_never_out_penalizes_confident_helix_at_any_msa_depth() {
        let cent = parse_seq("ACDEFGHIK");
        let profiles = vec![uniform_profile(-4.2, -0.55, -1.4, 1.0); 9];
        let mut sites = vec![
            make_site(
                0.0,
                0,
                IndelSsClass::CoilLoop,
                2,
                SiteStructuralConfidence::PredictedPlddt(45),
                OptionalUnitQ8::NONE,
            );
            9
        ];
        for (i, s) in sites.iter_mut().enumerate() {
            s.ca_xyz = [(i as f32) * 3.8, 0.0, 0.0];
        }
        // Positions 5..8 are a confident α-helix interior (`pLDDT = 95`).
        for s in &mut sites[5..8] {
            s.ss_class = IndelSsClass::HelixInterior;
            s.reliability.hse_up = 16;
            s.reliability.confidence = SiteStructuralConfidence::PredictedPlddt(95);
        }
        let col_to_atom: Vec<Option<usize>> = (0..9).map(Some).collect();
        for neff in [1.0_f32, 5.0, 25.0, 200.0] {
            let ctx = Indel3dContext {
                sites: &sites,
                col_to_atom: &col_to_atom,
                msa_context: MsaFusionContext::new_sanitized(neff, 1.0),
            };
            let score_at = |c: usize| {
                DeletionScoreRequest {
                    profiles: &profiles,
                    centroid_residues: &cent,
                    parent_at_col: None,
                    construct_at_col: &[None; 9],
                    insertions: &[],
                    run_start: c,
                    run_end: c,
                    scored_start: c,
                    scored_end: c,
                    env_bounds: col_span(0, 8),
                    active_self_glocal: false,
                    policy: BatchDeletionPolicy::default(),
                    indel_3d: Some(ctx),
                }
                .score_single_register(c, c)
            };
            let s_disordered = score_at(2);
            let s_helix = score_at(6);
            assert!(
                s_helix < s_disordered - 1.0,
                "neff={neff}: confident helix ({s_helix}) must be strictly worse than disordered pLDDT=45 coil ({s_disordered})"
            );
        }
    }

    #[test]
    fn exact_zero_ulp_substitution_parity_and_wt_zero_point_with_parent_gaps() {
        let cent_str = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN";
        let table = make_synthetic_table(cent_str, 50.0);
        let n = table.centroid_residues.len();
        let sites: Vec<Indel3dAtomSite> = (0..n)
            .map(|i| {
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::HelixInterior,
                    16,
                    SiteStructuralConfidence::ExperimentalOrdered,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let col_to_atom: Vec<Option<usize>> = (0..n).map(Some).collect();
        let ctx = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::new_sanitized(50.0, 1.0),
        };

        // 1. Exact 0 ULP substitution-only parity.
        let sub_str = format!("MCDEFGHIKLMNPQRSTVWY{}", &cent_str[20..]);
        let batch = vec![cent_str.to_owned(), sub_str];
        let lb_none = table
            .evaluate_construct_batch_with_options(
                &batch,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&table.centroid_residues),
                    indel_3d_context: None,
                    ..BatchEvalOptions::default()
                },
            )
            .expect("lb_none");
        let lb_3d = table
            .evaluate_construct_batch_with_options(
                &batch,
                BatchEvalOptions {
                    parent_policy: BatchParentPolicy::ForcedVariantParent(&table.centroid_residues),
                    indel_3d_context: Some(ctx),
                    ..BatchEvalOptions::default()
                },
            )
            .expect("lb_3d");
        for (a, b) in lb_none.entries.iter().zip(lb_3d.entries.iter()) {
            assert_eq!(
                a.composite_score.expect("a score").to_bits(),
                b.composite_score.expect("b score").to_bits()
            );
        }

        // 2. Exact 0.0 WT zero-point when parent != centroid AND parent has a gap relative to centroid.
        let parent_str = format!("{}{}", &cent_str[..25], &cent_str[26..]);
        let parent_res = parse_seq(&parent_str);
        let eval = table.prepare_batch_evaluator(BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_res),
            indel_3d_context: Some(ctx),
            ..BatchEvalOptions::default()
        });
        assert!(eval.is_forced_parent_active());
        let mut streamed = Vec::new();
        eval.evaluate_forced_parent_scores_into(std::slice::from_ref(&parent_str), &mut streamed)
            .expect("streamed");
        assert_eq!(streamed[0], 0.0);
        let ranked = eval.evaluate_batch(&[parent_str]).expect("ranked").entries;
        assert_eq!(ranked[0].composite_score, Some(0.0));
    }

    #[test]
    fn struct3d_only_indel_continuity_and_monotonicity() {
        let ref_seq = parse_seq("ACDEFGHIKL");
        let ref_to_atom: Vec<Option<usize>> = (0..10).map(Some).collect();
        let sites: Vec<Indel3dAtomSite> = (0..10)
            .map(|i| {
                let conf = if i == 4 {
                    SiteStructuralConfidence::PredictedPlddt(0)
                } else {
                    SiteStructuralConfidence::ExperimentalOrdered
                };
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::HelixInterior,
                    16,
                    conf,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let p4 = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &ref_seq,
            ref_to_atom: &ref_to_atom,
            sites: &sites,
            buried_core_atom_mask: None,
            start_r: 4,
            end_r_exclusive: 5,
            env_bounds: con_span(4, 4),
            parent_folded_core_span: None,
        })
        .penalty_bits;
        let p34 = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &ref_seq,
            ref_to_atom: &ref_to_atom,
            sites: &sites,
            buried_core_atom_mask: None,
            start_r: 3,
            end_r_exclusive: 5,
            env_bounds: con_span(3, 4),
            parent_folded_core_span: None,
        })
        .penalty_bits;
        assert!(
            p4 < 0.0,
            "modeled zero-conf disordered site must stay strictly negative: {p4}"
        );
        assert!(
            p34 < p4 - 1.0,
            "left-extension into confident helix must be strictly worse than disordered site: {p34} vs {p4}"
        );

        let query_del = parse_seq("ACDEGHIKL");
        // Smoke-check single-construct evaluate_construct_residues_with_mode_and_3d API.
        let table = make_synthetic_table("ACDEFGHIKL", 20.0);
        let fit = table.evaluate_construct_residues_with_mode_and_3d(
            &query_del,
            AlignmentFrameMode::Global,
            Some(Indel3dContext {
                sites: &sites,
                col_to_atom: &ref_to_atom,
                msa_context: MsaFusionContext::new_sanitized(20.0, 1.0),
            }),
        );
        assert!(fit.delta_e_total < 0.0);
    }

    #[test]
    fn mixed_unmapped_and_zero_plddt_deletion_monotonicity_and_zero_bridge_abstention() {
        let cent = parse_seq("ACDEFGHIK");
        let profiles = vec![uniform_profile(-4.2, -0.55, -1.4, 1.0); 9];
        let zero = SiteStructuralConfidence::PredictedPlddt(0);
        let sites: Vec<Indel3dAtomSite> = (0..9)
            .map(|i| {
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::Turn,
                    2,
                    zero,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();

        // Counterexample 1: unmapped col 2 abutting mapped pLDDT=0 col 3 with del_close = -1.4.
        let col_to_atom_mixed = [
            Some(0),
            Some(1),
            None,
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(7),
            Some(8),
        ];
        let ctx_mixed = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom_mixed,
            msa_context: MsaFusionContext::ZERO,
        };
        let eval_with = |ctx: Indel3dContext<'_>, s: usize, e: usize, env: (usize, usize)| {
            DeletionScoreRequest {
                profiles: &profiles,
                centroid_residues: &cent,
                parent_at_col: None,
                construct_at_col: &[None; 9],
                insertions: &[],
                run_start: s,
                run_end: e,
                scored_start: s,
                scored_end: e,
                env_bounds: col_span(env.0, env.1),
                active_self_glocal: false,
                policy: BatchDeletionPolicy::default(),
                indel_3d: Some(ctx),
            }
            .score_single_register(s, e)
        };
        let s_2 = eval_with(ctx_mixed, 2, 2, (2, 8));
        let s_23 = eval_with(ctx_mixed, 2, 3, (2, 8));
        let s_12 = eval_with(ctx_mixed, 1, 2, (0, 8));
        assert!(
            s_23 <= s_2 + 1e-6,
            "right-ext inverted: s_23={s_23} > s_2={s_2}"
        );
        assert!(
            s_12 <= s_2 + 1e-6,
            "left-ext inverted: s_12={s_12} > s_2={s_2}"
        );

        // Counterexample 2: unmapped [2..=3] flanked by mapped pLDDT=0 cols 1 and 4 must abstain
        // 0 ULP to `score_deletion_run` and remain monotonic from [2..=2] -> [2..=3].
        let col_to_atom_gap = [
            Some(0),
            Some(1),
            None,
            None,
            Some(4),
            Some(5),
            Some(6),
            Some(7),
            Some(8),
        ];
        let ctx_gap = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom_gap,
            msa_context: MsaFusionContext::ZERO,
        };
        let g_2 = eval_with(ctx_gap, 2, 2, (0, 8));
        let g_23 = eval_with(ctx_gap, 2, 3, (0, 8));
        let msa_23 = score_deletion_run(&profiles, 2, 3);
        assert_eq!(g_23.to_bits(), msa_23.to_bits());
        assert!(
            g_23 <= g_2 + 1e-6,
            "unmapped bridge inverted: g_23={g_23} > g_2={g_2}"
        );
    }

    fn build_synthetic_hoisted_profiles(wt: &[Residue]) -> Vec<ColumnIndelProfile> {
        use crate::epistasis::indel_hmm::{
            ColumnInsertionCounts, FlatMsaInsertionInput, hoist_column_indel_profiles_from_flat_msa,
        };
        let l = wt.len();
        let n_rows = 24usize;
        let mut flat_msa = Vec::with_capacity(n_rows * l);
        for r in 0..n_rows {
            for (c, &aa) in wt.iter().enumerate() {
                if r > 0 && r % 4 == 0 && c == 2 {
                    flat_msa.push(20);
                } else {
                    flat_msa.push(aa.as_u8());
                }
            }
        }
        let mut row_ins_offsets = vec![0u32; n_rows + 1];
        let mut row_ins_events: Vec<(u16, u32)> = Vec::new();
        let mut col_ins_counts = vec![ColumnInsertionCounts::default(); l];
        for r in 0..n_rows {
            if r > 0 && r % 3 == 0 {
                row_ins_events.push((2, 2));
                col_ins_counts[2].record_event(2);
            }
            row_ins_offsets[r + 1] = u32::try_from(row_ins_events.len()).unwrap_or(u32::MAX);
        }
        let prof_csr = hoist_column_indel_profiles_from_flat_msa(
            wt,
            &flat_msa,
            n_rows,
            FlatMsaInsertionInput::RowCsr {
                row_ins_offsets: &row_ins_offsets,
                row_ins_events: &row_ins_events,
            },
            18.0,
        );
        let prof_cnt = hoist_column_indel_profiles_from_flat_msa(
            wt,
            &flat_msa,
            n_rows,
            FlatMsaInsertionInput::ColumnCounts(&col_ins_counts),
            18.0,
        );
        assert_eq!(prof_csr, prof_cnt);
        assert_eq!(prof_csr.len(), l);
        prof_csr
    }

    #[test]
    fn analytical_indel_edit_identity_sub_bypass_and_zero_modality() {
        let wt = parse_seq("ACDEFGHIKL");
        let l = wt.len();
        let prof = build_synthetic_hoisted_profiles(&wt);
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let sites: Vec<Indel3dAtomSite> = (0..l)
            .map(|i| {
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::HelixInterior,
                    18,
                    ord,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let wt_to_atom: Vec<Option<usize>> = (0..l).map(Some).collect();
        let bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: &wt_to_atom,
        };
        let r_msa = f64::from(MsaFusionContext::new_sanitized(18.0, 1.0).reliability());

        // Identity (mut == wt) -> exact 0.0.
        assert_eq!(
            score_analytical_indel_edit_bits(
                &wt,
                (3, 3),
                &[],
                Some((&prof, 0, l)),
                r_msa,
                Some(&bundle),
            ),
            0.0
        );
        // Equal-length substitution (del_len == ins_len > 0) -> exact 0.0 bypass.
        assert_eq!(
            score_analytical_indel_edit_bits(
                &wt,
                (3, 5),
                &[Residue::A, Residue::V],
                Some((&prof, 0, l)),
                r_msa,
                Some(&bundle),
            ),
            0.0
        );
        // Zero analytical modality -> exact 0.0.
        assert_eq!(
            score_analytical_indel_edit_bits(&wt, (4, 5), &[], None, 0.0, None),
            0.0
        );
        // Pure terminal insertions -> exact 0.0.
        for pos in [0usize, l] {
            assert_eq!(
                score_analytical_indel_edit_bits(
                    &wt,
                    (pos, pos),
                    &[Residue::G],
                    Some((&prof, 0, l)),
                    r_msa,
                    Some(&bundle),
                ),
                0.0
            );
        }
    }

    #[test]
    fn analytical_indel_edit_regime_exact_dispatch_and_delins() {
        let wt = parse_seq("ACDEFGHIKL");
        let l = wt.len();
        let prof = build_synthetic_hoisted_profiles(&wt);
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let sites: Vec<Indel3dAtomSite> = (0..l)
            .map(|i| {
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::HelixInterior,
                    18,
                    ord,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let wt_to_atom: Vec<Option<usize>> = (0..l).map(Some).collect();
        let bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: &wt_to_atom,
        };
        let r_msa = f64::from(MsaFusionContext::new_sanitized(18.0, 1.0).reliability());

        let s_msa =
            score_analytical_indel_edit_bits(&wt, (5, 6), &[], Some((&prof, 0, l)), r_msa, None);
        let s_dual = score_analytical_indel_edit_bits(
            &wt,
            (5, 6),
            &[],
            Some((&prof, 0, l)),
            r_msa,
            Some(&bundle),
        );
        let s_3d = score_analytical_indel_edit_bits(&wt, (5, 6), &[], None, 0.0, Some(&bundle));
        assert!(s_msa < 0.0 && s_dual < 0.0 && s_3d < 0.0);

        let expected_3d = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &wt,
            ref_to_atom: &wt_to_atom,
            sites: &sites,
            buried_core_atom_mask: None,
            start_r: 5,
            end_r_exclusive: 6,
            env_bounds: con_span(0, l - 1),
            parent_folded_core_span: None,
        })
        .penalty_bits;
        assert!((s_3d - f64::from(expected_3d)).abs() < 1e-6);

        let ins_3d =
            score_analytical_indel_edit_bits(&wt, (5, 5), &[Residue::P], None, 0.0, Some(&bundle));
        let expected_ins_3d =
            score_struct3d_insertion_run(4, 5, &[Residue::P], &wt_to_atom, &sites);
        assert!((ins_3d - f64::from(expected_ins_3d)).abs() < 1e-6);

        let delins_dual = score_analytical_indel_edit_bits(
            &wt,
            (4, 6),
            &[Residue::P],
            Some((&prof, 0, l)),
            r_msa,
            Some(&bundle),
        );
        let del_only_dual = score_analytical_indel_edit_bits(
            &wt,
            (4, 6),
            &[],
            Some((&prof, 0, l)),
            r_msa,
            Some(&bundle),
        );
        assert!(delins_dual < del_only_dual);
    }

    #[test]
    fn partial_span_msa_uncovered_flank_abstains_to_3d_only_and_rebases_covered_edits() {
        let wt = parse_seq("ACDEFGHIKL");
        let l = wt.len();
        // Partial-span MSA covering ONLY columns [3..8) (length 5).
        let partial_profiles = vec![uniform_profile(-4.2, -0.55, -1.4, 1.5); 5];
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let sites: Vec<Indel3dAtomSite> = (0..l)
            .map(|i| {
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::HelixInterior,
                    16,
                    ord,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let wt_to_atom: Vec<Option<usize>> = (0..l).map(Some).collect();
        let bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: &wt_to_atom,
        };

        // 1. Deletion on uncovered N-flank [1..2) MUST abstain from MSA:
        //    - With no 3D -> exact 0.0 (never fabricating Dirichlet-prior penalties!).
        assert_eq!(
            score_analytical_indel_edit_bits(
                &wt,
                (1, 2),
                &[],
                Some((&partial_profiles, 3, 8)),
                0.7,
                None,
            ),
            0.0
        );
        //    - With 3D -> exact 3D-only fallback matching `msa_profiles = None`.
        let flank_with_partial_msa = score_analytical_indel_edit_bits(
            &wt,
            (1, 2),
            &[],
            Some((&partial_profiles, 3, 8)),
            0.7,
            Some(&bundle),
        );
        let flank_3d_only =
            score_analytical_indel_edit_bits(&wt, (1, 2), &[], None, 0.0, Some(&bundle));
        assert_eq!(flank_with_partial_msa.to_bits(), flank_3d_only.to_bits());
        assert!(flank_with_partial_msa < 0.0);

        // 2. Insertion straddling boundary `del_start = 3` (left flank col 2 uncovered) abstains to 3D-only.
        let boundary_ins = score_analytical_indel_edit_bits(
            &wt,
            (3, 3),
            &[Residue::G],
            Some((&partial_profiles, 3, 8)),
            0.7,
            Some(&bundle),
        );
        let boundary_ins_3d =
            score_analytical_indel_edit_bits(&wt, (3, 3), &[Residue::G], None, 0.0, Some(&bundle));
        assert_eq!(boundary_ins.to_bits(), boundary_ins_3d.to_bits());

        // 3. Covered deletion [5..6) rebases onto `partial_profiles[2]` identically to full-frame slice.
        let rebased_cov = score_analytical_indel_edit_bits(
            &wt,
            (5, 6),
            &[],
            Some((&partial_profiles, 3, 8)),
            0.7,
            Some(&bundle),
        );
        let sub_wt = &wt[3..8];
        let sub_w2a = &wt_to_atom[3..8];
        let sub_bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: sub_w2a,
        };
        let direct_sub = score_analytical_indel_edit_bits(
            sub_wt,
            (2, 3),
            &[],
            Some((&partial_profiles, 0, 5)),
            0.7,
            Some(&sub_bundle),
        );
        assert_eq!(rebased_cov.to_bits(), direct_sub.to_bits());
    }

    #[test]
    fn inv_v70_indel_phys3d_1_pure_3d_prior_invariants() {
        let l = 12;
        let wt = parse_seq("AAALLLFFFAAA");
        let wt_to_atom: Vec<Option<usize>> = (0..l).map(Some).collect();
        let all_one = vec![1.0_f32; l];
        let all_zero = vec![0.0_f32; l];

        // Build a buried helix bundle (sites 0..12, buried contact_count = 16).
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let helix_sites: Vec<Indel3dAtomSite> = (0..l)
            .map(|i| {
                make_site(
                    (i as f32) * 3.8,
                    0,
                    IndelSsClass::HelixInterior,
                    16,
                    ord,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let helix_bundle = Indel3dBundle {
            sites: &helix_sites,
            wt_to_atom: &wt_to_atom,
        };

        // Build a solvent-exposed coil/loop bundle (`contact_count = 0`, tight loop with Cα(i-1)–Cα(i+1) = 3.6 Å <= 3.8 Å):
        // must score exact 0.0 on deletions, insertions, and terminal trims.
        let exposed_coil_sites: Vec<Indel3dAtomSite> = (0..l)
            .map(|i| {
                make_site(
                    (i as f32) * 1.8,
                    0,
                    IndelSsClass::CoilLoop,
                    0,
                    ord,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        let exposed_coil_bundle = Indel3dBundle {
            sites: &exposed_coil_sites,
            wt_to_atom: &wt_to_atom,
        };

        // 1. Substitutions (del_len == ins_len) -> exact 0.0.
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (5, 6), &[Residue::P], &helix_bundle, &all_one),
            0.0
        );

        // 2. Pure terminal insertions & unmodeled (alpha_3d == 0) indels -> exact 0.0.
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (0, 0), &[Residue::P], &helix_bundle, &all_one),
            0.0
        );
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (l, l), &[Residue::P], &helix_bundle, &all_one),
            0.0
        );
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (5, 6), &[], &helix_bundle, &all_zero),
            0.0
        );
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (5, 5), &[Residue::P], &helix_bundle, &all_zero),
            0.0
        );

        // 3. Solvent-exposed coils/turns/tails -> exact 0.0 on internal & terminal deletions and insertions.
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (5, 6), &[], &exposed_coil_bundle, &all_one),
            0.0
        );
        assert_eq!(
            score_pure_3d_indel_phys_nats(
                &wt,
                (5, 5),
                &[Residue::P],
                &exposed_coil_bundle,
                &all_one
            ),
            0.0
        );
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (0, 2), &[], &exposed_coil_bundle, &all_one),
            0.0
        );
        assert_eq!(
            score_pure_3d_indel_phys_nats(&wt, (l - 2, l), &[], &exposed_coil_bundle, &all_one),
            0.0
        );

        // 4. Buried helix interior deletion and insertion are strictly negative.
        let del_core = score_pure_3d_indel_phys_nats(&wt, (6, 7), &[], &helix_bundle, &all_one);
        assert!(
            del_core < -1.0,
            "buried helix core del={del_core} must be strongly negative"
        );

        // 5. Exact 1/RT Pace-Scholtz helix breaker chemistry: Proline insertion << Alanine insertion.
        let ins_ala =
            score_pure_3d_indel_phys_nats(&wt, (6, 6), &[Residue::A], &helix_bundle, &all_one);
        let ins_pro =
            score_pure_3d_indel_phys_nats(&wt, (6, 6), &[Residue::P], &helix_bundle, &all_one);
        assert!(
            ins_ala < 0.0 && ins_pro < ins_ala - 4.0,
            "ins_pro={ins_pro} vs ins_ala={ins_ala}"
        );
    }

    #[test]
    fn pace_scholtz_helix_breaker_dimensional_consistency_between_bits_and_phys_nats() {
        let ord = SiteStructuralConfidence::ExperimentalOrdered;
        let sites = vec![
            make_site(
                0.0,
                14,
                IndelSsClass::HelixInterior,
                3,
                ord,
                OptionalUnitQ8::NONE
            );
            8
        ];
        let col_to_atom: Vec<Option<usize>> = (0..8).map(Some).collect();
        let ctx = Indel3dContext {
            sites: &sites,
            col_to_atom: &col_to_atom,
            msa_context: MsaFusionContext::ZERO,
        };
        let alpha_one = vec![1.0_f32; 8];

        // Verify constant matches exact 1 / (RT ln 2) at T = 298.15 K.
        let expected_bits_per_kcal = INV_RT_NATS_PER_KCAL * core::f64::consts::LOG2_E;
        assert!(
            (f64::from(INDEL_3D_INS_HELIX_BREAKER_BITS_PER_KCAL) - expected_bits_per_kcal).abs()
                < 1e-5
        );

        // Compare Proline (+3.16 kcal/mol) vs Alanine (0.0 kcal/mol) inside HelixInterior across
        // both `score_un_damped_insertion_3d` (bits) and `score_pure_3d_ins_phys_nats` (nats * LOG2_E).
        let junc_pro = score_un_damped_insertion_3d(3, 4, &[Residue::P], 1, 0, ctx);
        let junc_ala = score_un_damped_insertion_3d(3, 4, &[Residue::A], 1, 0, ctx);
        let bits_pro = f64::from(junc_pro.energy_bits);
        let bits_ala = f64::from(junc_ala.energy_bits);
        let phys_pro_bits = score_pure_3d_ins_phys_nats(
            3,
            4,
            &[Residue::P],
            ctx,
            &alpha_one,
            Pvvep08IndelPhysMode::C1V721,
        ) * core::f64::consts::LOG2_E;
        let phys_ala_bits = score_pure_3d_ins_phys_nats(
            3,
            4,
            &[Residue::A],
            ctx,
            &alpha_one,
            Pvvep08IndelPhysMode::C1V721,
        ) * core::f64::consts::LOG2_E;
        let c_junc = f64::from(junc_pro.confidence);
        let delta_undamped = bits_pro - bits_ala;
        let delta_phys = (phys_pro_bits - phys_ala_bits) / c_junc;
        assert!(
            (delta_undamped - delta_phys).abs() < 1e-4,
            "Pro vs Ala HelixInterior insertion delta must agree in bits: undamped={delta_undamped:.6} vs phys={delta_phys:.6}"
        );
        // Factor out identical steric volume delta to verify exact Proline Pace-Scholtz term (-3.16 / (RT ln 2)).
        let beta = f64::from(sites[3].reliability.burial_fraction());
        let steric_delta = -f64::from(INDEL_3D_INS_STERIC_BITS)
            * beta
            * beta
            * f64::from(
                normalized_residue_volume(Residue::P) - normalized_residue_volume(Residue::A),
            );
        let helix_delta = delta_undamped - steric_delta;
        let expected_pro_helix_bits = -3.16_f64 * expected_bits_per_kcal;
        assert!(
            (helix_delta - expected_pro_helix_bits).abs() < 1e-4,
            "Proline Pace-Scholtz helix breaker must equal {expected_pro_helix_bits:.5} bits, got {helix_delta:.5}"
        );
    }

    struct GoldenIndelCase {
        name: &'static str,
        del_start: usize,
        del_end: usize,
        ins: &'static [Residue],
        exp_c1: f64,
        exp_c2: f64,
    }

    fn build_golden_c1_c2_track() -> ([Residue; 16], Vec<Indel3dAtomSite>) {
        let wt_base: [Residue; 16] = [
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::E,
            Residue::F,
            Residue::G,
            Residue::H,
            Residue::I,
            Residue::K,
            Residue::L,
            Residue::M,
            Residue::N,
            Residue::P,
            Residue::Q,
            Residue::R,
            Residue::W,
        ];
        let ss_classes: [IndelSsClass; 16] = [
            IndelSsClass::CoilLoop,
            IndelSsClass::CoilLoop,
            IndelSsClass::CoilLoop,
            IndelSsClass::HelixCap,
            IndelSsClass::HelixInterior,
            IndelSsClass::HelixInterior,
            IndelSsClass::HelixInterior,
            IndelSsClass::HelixInterior,
            IndelSsClass::SheetCap,
            IndelSsClass::SheetInterior,
            IndelSsClass::SheetInterior,
            IndelSsClass::SheetInterior,
            IndelSsClass::SheetInterior,
            IndelSsClass::SheetInterior,
            IndelSsClass::Turn,
            IndelSsClass::Turn,
        ];
        let hse_up: [u8; 16] = [0, 1, 2, 6, 12, 12, 10, 11, 8, 14, 14, 12, 12, 12, 1, 1];
        let conf = SiteStructuralConfidence::PredictedPlddt(85);
        let sites = (0..16)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "i < 16")]
                let x = if i < 11 {
                    (i as f32) * 3.8
                } else {
                    10.0 * 3.8 + ((i - 10) as f32) * 6.5
                };
                make_site(
                    x,
                    u32::from(i >= 14),
                    ss_classes[i],
                    hse_up[i],
                    conf,
                    OptionalUnitQ8::NONE,
                )
            })
            .collect();
        (wt_base, sites)
    }

    const GOLDEN_C1_C2_CASES: &[GoldenIndelCase] = &[
        GoldenIndelCase {
            name: "del_helix_gly",
            del_start: 5,
            del_end: 6,
            ins: &[],
            exp_c1: -3.309_055_845_2,
            exp_c2: -5.511_132_506_5,
        },
        GoldenIndelCase {
            name: "del_helix_phe",
            del_start: 4,
            del_end: 5,
            ins: &[],
            exp_c1: -3.942_548_821_9,
            exp_c2: -8.884_530_648_9,
        },
        GoldenIndelCase {
            name: "del_helix_multi_2",
            del_start: 4,
            del_end: 6,
            ins: &[],
            exp_c1: -6.478_339_049_8,
            exp_c2: -14.236_340_008_0,
        },
        GoldenIndelCase {
            name: "del_sheet_long_bridge_cap",
            del_start: 11,
            del_end: 13,
            ins: &[],
            exp_c1: -9.764_505_338_8,
            exp_c2: -13.633_390_571_2,
        },
        GoldenIndelCase {
            name: "del_sheet_x",
            del_start: 10,
            del_end: 11,
            ins: &[],
            exp_c1: -4.965_667_585_4,
            exp_c2: -10.831_876_100_0,
        },
        GoldenIndelCase {
            name: "ins_helix_ala",
            del_start: 5,
            del_end: 5,
            ins: &[Residue::A],
            exp_c1: -2.016_279_463_3,
            exp_c2: -5.199_427_605_5,
        },
        GoldenIndelCase {
            name: "ins_helix_pro",
            del_start: 5,
            del_end: 5,
            ins: &[Residue::P],
            exp_c1: -6.696_705_279_4,
            exp_c2: -10.402_686_828_3,
        },
        GoldenIndelCase {
            name: "ins_helix_multi_dp",
            del_start: 5,
            del_end: 5,
            ins: &[Residue::D, Residue::P],
            exp_c1: -9.368_369_323_1,
            exp_c2: -15.913_802_576_4,
        },
        GoldenIndelCase {
            name: "ins_helix_cap_int",
            del_start: 4,
            del_end: 4,
            ins: &[Residue::K],
            exp_c1: -1.832_642_411_2,
            exp_c2: -6.117_272_668_7,
        },
        GoldenIndelCase {
            name: "ins_sheet_pro",
            del_start: 10,
            del_end: 10,
            ins: &[Residue::P],
            exp_c1: -3.620_997_753_7,
            exp_c2: -10.436_615_136_8,
        },
        GoldenIndelCase {
            name: "ins_sheet_x",
            del_start: 10,
            del_end: 10,
            ins: &[Residue::X],
            exp_c1: -2.424_727_037_7,
            exp_c2: -6.014_902_760_5,
        },
        GoldenIndelCase {
            name: "delins_helix_2to1",
            del_start: 4,
            del_end: 6,
            ins: &[Residue::P],
            exp_c1: -9.529_385_225_3,
            exp_c2: -19.784_399_056_5,
        },
        GoldenIndelCase {
            name: "delins_sheet_1to2",
            del_start: 10,
            del_end: 11,
            ins: &[Residue::E, Residue::W],
            exp_c1: -9.808_126_985_4,
            exp_c2: -26.866_737_925_8,
        },
        GoldenIndelCase {
            name: "ins_across_chain_break",
            del_start: 14,
            del_end: 14,
            ins: &[Residue::P],
            exp_c1: 0.0,
            exp_c2: 0.0,
        },
        GoldenIndelCase {
            name: "del_coil_exposed",
            del_start: 1,
            del_end: 2,
            ins: &[],
            exp_c1: -1.485_897_178_8,
            exp_c2: -2.653_999_813_8,
        },
    ];

    #[test]
    fn pure_3d_indel_c1_and_c2_python_golden_parity_and_invariants() {
        let (wt_base, sites) = build_golden_c1_c2_track();
        let wt_to_atom: Vec<Option<usize>> = (0..16).map(Some).collect();
        let bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: &wt_to_atom,
        };
        let alpha_one = vec![1.0_f32; 16];

        for case in GOLDEN_C1_C2_CASES {
            let mut wt_use = wt_base;
            if case.name == "del_sheet_x" {
                wt_use[10] = Residue::X;
            }
            let span = (case.del_start, case.del_end);
            let got_c1_legacy =
                score_pure_3d_indel_phys_nats(&wt_use, span, case.ins, &bundle, &alpha_one);
            let got_c1 = score_pure_3d_indel_phys_nats_with_mode(
                &wt_use,
                span,
                case.ins,
                &bundle,
                &alpha_one,
                Pvvep08IndelPhysMode::C1V721,
            );
            let got_c2 = score_pure_3d_indel_phys_nats_with_mode(
                &wt_use,
                span,
                case.ins,
                &bundle,
                &alpha_one,
                Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
            );
            assert!((got_c1 - got_c1_legacy).abs() < 1e-12);
            assert!(
                (got_c1 - case.exp_c1).abs() < 1e-5,
                "{} C1 mismatch: got={got_c1:.8} exp={:.8}",
                case.name,
                case.exp_c1
            );
            assert!(
                (got_c2 - case.exp_c2).abs() < 1e-5,
                "{} C2 mismatch: got={got_c2:.8} exp={:.8}",
                case.name,
                case.exp_c2
            );
            assert!(got_c1 <= 0.0 && got_c2 <= 0.0);
        }

        let c2 = Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos;
        assert!(
            score_pure_3d_indel_phys_nats_with_mode(
                &wt_base,
                (5, 6),
                &[Residue::W],
                &bundle,
                &alpha_one,
                c2
            )
            .abs()
                < 1e-12
        );
        assert!(
            score_pure_3d_indel_phys_nats_with_mode(
                &wt_base,
                (0, 0),
                &[Residue::P],
                &bundle,
                &alpha_one,
                c2
            )
            .abs()
                < 1e-12
        );
        let alpha_zero = vec![0.0_f32; 16];
        assert!(
            score_pure_3d_indel_phys_nats_with_mode(
                &wt_base,
                (4, 5),
                &[],
                &bundle,
                &alpha_zero,
                c2
            )
            .abs()
                < 1e-12
        );
    }
}
