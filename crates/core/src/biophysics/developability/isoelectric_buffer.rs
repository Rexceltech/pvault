//! Canonical Centi-pH Bjellqvist Isoelectric Buffer & Complex Co-Lysis Band-Exclusion Evaluators
//! (`INV-W3B-BUFFER-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-PI-BINARY-CYS-MASK-1`).

use super::super::{
    C_TERM_PKA_COUNT, N_TERM_PKA_COUNT, PKA_ARG, PKA_ASP, PKA_C_TERM_F64_LUT, PKA_C_TERM_LUT,
    PKA_CYS, PKA_GLU, PKA_HIS, PKA_LYS, PKA_N_TERM_F64_LUT, PKA_N_TERM_LUT, PKA_SEC, PKA_TYR,
    c_term_pka_slot, n_term_pka_slot,
};
use super::{AaComposition, round_2dp};
use crate::types::Residue;
use serde::Serialize;

/// Minimum pH (`x100`) of the 51-point buffer/titration grid (`pH 6.00`).
pub const PH_GRID_MIN_X100: u16 = 600;
/// Step size (`x100`) of the 51-point buffer/titration grid (`0.05 pH`).
pub const PH_GRID_STEP_X100: u16 = 5;
/// Number of grid points in `pH 6.00..=8.50` at `0.05 pH` resolution (`m in 0..51`).
pub const PH_GRID_POINTS: usize = 51;
/// Grid index for `MES pH 6.00` (`m = 0`).
pub const PH_GRID_IDX_MES_60: usize = 0;
/// Grid index for `MOPS pH 6.80` (`m = 16`).
pub const PH_GRID_IDX_MOPS_68: usize = 16;
/// Grid index for physiological `HEPES pH 7.40` (`m = 28`).
pub const PH_GRID_IDX_HEPES_74: usize = 28;
/// Grid index for `EPPS pH 8.00` (`m = 40`).
pub const PH_GRID_IDX_EPPS_80: usize = 40;
/// Grid index for `EPPS pH 8.50` (`m = 50`).
pub const PH_GRID_IDX_EPPS_85: usize = 50;
/// Lower bound (`pH 6.00`) of the physiological co-lysis pH range in exact integer centi-pH units.
pub const PH_COLYSIS_MIN_X100: i32 = 600;
/// Upper bound (`pH 8.50`) of the physiological co-lysis pH range in exact integer centi-pH units.
pub const PH_COLYSIS_MAX_X100: i32 = 850;
/// Reference physiological lysis/IMAC pH (`7.40`) in exact integer centi-pH units.
pub const PH74_X100: i32 = 740;
/// Canonical Bjellqvist isoelectric proximity half-width (`±0.50 pH`, closed `[pI - 0.50, pI + 0.50]`)
/// in exact integer centi-pH units (`INV-W3B-BUFFER-SSOT-1`).
pub const ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100: i32 = 50;
/// Reflection-symmetric extreme pH 7.40 isoelectric crash half-width (`±0.30 pH`, closed `[7.10, 7.70]`)
/// in exact integer centi-pH units for cytosolic monomer `Warning` escalation.
pub const EXTREME_ISOELECTRIC_HALF_WIDTH_X100: i32 = 30;
/// Minimum practically usable contiguous safe closed interval width (`safe_hi - safe_lo >= 20`
/// centi-pH = `>= 0.20 pH`, guaranteeing `>= 0.10 pH` operational clearance on both sides of the
/// midpoint) for cytosolic heteromer co-lysis (`INV-W3B-COMPLEX-BUFFER-BANDS-2`).
pub const MIN_COMPLEX_SAFE_WINDOW_WIDTH_X100: i32 = 20;

/// Returns `true` iff `res` has an undefined Bjellqvist ionization / `pKa` state and must fail
/// closed in `buffer_audit`, `cleavage_profile.{expressed,mature}_{pi,charge_ph74}`, and
/// `CovalentChainChargeInput` (`INV-W2-BUFFER-FAIL-CLOSED-4`).
///
/// - Fails closed on: `B` (Asp/Asn), `Z` (Glu/Gln), `X` (unknown), and `O` (pyrrolysine).
/// - Remains valid on: all 20 canonical amino acids, `U` (Selenocysteine, Huber & Criddle 1967
///   `pKa = 5.20`), and `J` (Leu/Ile, strictly charge-neutral).
#[inline]
#[must_use]
pub const fn is_ionizable_ambiguous_residue(res: Residue) -> bool {
    matches!(res, Residue::B | Residue::Z | Residue::X | Residue::O)
}

/// Returns `true` iff `residues` contains any ionizable-ambiguous symbol (`B`, `Z`, `X`, or `O`)
/// (`INV-W2-BUFFER-FAIL-CLOSED-4`).
#[inline]
#[must_use]
pub fn has_ionizable_ambiguous_residue(residues: &[Residue]) -> bool {
    residues.iter().copied().any(is_ionizable_ambiguous_residue)
}

/// Compact 1-byte bitmask recording which ionizable-ambiguous residues (`B`, `Z`, `X`, `O`) occur
/// in a polypeptide slice (`size_of == 1`, zero heap allocation, permutation-invariant canonical
/// symbol formatting, `INV-W2-BUFFER-FAIL-CLOSED-4`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct IonizableAmbiguousMask(u8);

const _: () = assert!(core::mem::size_of::<IonizableAmbiguousMask>() == 1);

impl IonizableAmbiguousMask {
    pub const EMPTY: Self = Self(0);
    const BIT_B: u8 = 1 << 0;
    const BIT_Z: u8 = 1 << 1;
    const BIT_X: u8 = 1 << 2;
    const BIT_O: u8 = 1 << 3;

    /// Single-pass $O(L)$ zero-allocation scan recording all present `{B, Z, X, O}` symbols.
    #[inline]
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Self {
        let mut bits = 0u8;
        for &r in residues {
            match r {
                Residue::B => bits |= Self::BIT_B,
                Residue::Z => bits |= Self::BIT_Z,
                Residue::X => bits |= Self::BIT_X,
                Residue::O => bits |= Self::BIT_O,
                _ => {}
            }
        }
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Formats present symbols in canonical permutation-invariant order (`"B, Z, X, O"`).
    #[must_use]
    pub fn format_symbols(self) -> String {
        let mut out = String::new();
        for (bit, ch) in [
            (Self::BIT_B, 'B'),
            (Self::BIT_Z, 'Z'),
            (Self::BIT_X, 'X'),
            (Self::BIT_O, 'O'),
        ] {
            if self.0 & bit != 0 {
                if !out.is_empty() {
                    out.push_str(", ");
                }
                out.push(ch);
            }
        }
        out
    }
}

/// Closed 1-byte niche classification of physiological `pH 7.40` Bjellqvist isoelectric proximity
/// (`size_of::<BufferZoneVerdict>() == 1`, `size_of::<Option<BufferZoneVerdict>>() == 1`,
/// `INV-W3B-BUFFER-SSOT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BufferZoneVerdict {
    /// Strictly outside the physiological `pH 7.40` Bjellqvist isoelectric proximity zone
    /// (`|740 - pi_x100| > 50`).
    Safe = 0,
    /// Inside the closed physiological `pH 7.40` Bjellqvist isoelectric proximity zone
    /// (`|740 - pi_x100| <= 50`), or non-finite (`NaN`/`±Inf`) fail-closed.
    IsoelectricCrash = 1,
}

const _: () = assert!(core::mem::size_of::<BufferZoneVerdict>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BufferZoneVerdict>>() == 1);

/// Quantizes a finite `active_pi` to exact integer centi-pH (`round(clamp(pI, 0.0, 14.0) * 100)`),
/// returning `None` for non-finite (`NaN`/`±Inf`) inputs.
///
/// Matches JS `Math.round(Math.max(0, Math.min(14, pi)) * 100)` bit-for-bit because all clamped
/// inputs are non-negative (`INV-W3B-BUFFER-SSOT-1`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped physiological polypeptide pI in [0.00, 14.00] scaled by 100 fits exactly in i32 [0, 1400]"
)]
pub fn quantize_pi_centi_ph(active_pi: f32) -> Option<i32> {
    if !active_pi.is_finite() {
        return None;
    }
    let clamped = f64::from(active_pi).clamp(0.0, 14.0);
    Some((clamped * 100.0).round() as i32)
}

/// Canonical Bjellqvist isoelectric-proximity precipitation predicate at target buffer `ph_x100`
/// (`|ph_x100 - quantize_pi_centi_ph(active_pi)| <= 50`, closed `[pI - 0.50, pI + 0.50]`), failing
/// closed (`true`) on non-finite `active_pi` (`INV-W3B-BUFFER-SSOT-1`).
#[inline]
#[must_use]
pub fn is_in_isoelectric_zone_at_ph_centi(active_pi: f32, ph_x100: i32) -> bool {
    quantize_pi_centi_ph(active_pi)
        .is_none_or(|pi_x100| (ph_x100 - pi_x100).abs() <= ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100)
}

/// Canonical physiological `pH 7.40` Bjellqvist isoelectric-proximity predicate
/// (`|740 - pi_x100| <= 50`, symmetric across `6.90` and `7.90`, failing closed on non-finite
/// `active_pi`, `INV-W3B-BUFFER-SSOT-1`).
#[inline]
#[must_use]
pub fn is_in_ph74_isoelectric_zone(active_pi: f32) -> bool {
    is_in_isoelectric_zone_at_ph_centi(active_pi, PH74_X100)
}

/// Canonical reflection-symmetric extreme `pH 7.40` isoelectric crash threshold
/// (`|740 - pi_x100| <= 30`, closed `[7.10, 7.70]`), failing closed on non-finite `active_pi`.
#[inline]
#[must_use]
pub fn is_extreme_ph74_isoelectric_crash(active_pi: f32) -> bool {
    quantize_pi_centi_ph(active_pi)
        .is_none_or(|pi_x100| (PH74_X100 - pi_x100).abs() <= EXTREME_ISOELECTRIC_HALF_WIDTH_X100)
}

/// Classifies a polypeptide's physiological `pH 7.40` Bjellqvist `active_pi` into its canonical
/// [`BufferZoneVerdict`] (`INV-W3B-BUFFER-SSOT-1`).
#[inline]
#[must_use]
pub fn classify_buffer_zone_ph74(active_pi: f32) -> BufferZoneVerdict {
    if is_in_ph74_isoelectric_zone(active_pi) {
        BufferZoneVerdict::IsoelectricCrash
    } else {
        BufferZoneVerdict::Safe
    }
}

/// Converts grid index `m` (`0..=50`) into exact integer centi-pH (`600 + 5 * m`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "clamped <= 50 gives 600 + 5 * clamped <= 850, fitting losslessly in i32"
)]
pub fn ph_x100_at_grid_index(m: usize) -> i32 {
    let clamped = m.min(PH_GRID_POINTS - 1);
    i32::from(PH_GRID_MIN_X100) + (clamped as i32) * i32::from(PH_GRID_STEP_X100)
}

/// Evaluates piecewise-linear IEEE-754 `f64` knot interpolation over `charge_curve_ph55_95`
/// (`pH 5.50..=9.50`, `step = 0.25 pH`) at grid index `m` (`pH 6.00..=8.50`, `step = 0.05 pH`).
#[inline]
#[must_use]
pub fn interpolate_charge_curve_at_grid(curve: &[f32; 17], m: usize) -> f64 {
    let clamped = m.min(PH_GRID_POINTS - 1);
    let offset_5 = clamped + 10;
    let k = offset_5 / 5;
    let rem = offset_5 % 5;
    if rem == 0 || k >= 16 {
        f64::from(curve[k.min(16)])
    } else {
        let z0 = f64::from(curve[k]);
        let z1 = f64::from(curve[k + 1]);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rem in 1..5 fits losslessly in u8"
        )]
        let alpha = f64::from(rem as u8) / 5.0_f64;
        z0 + alpha * (z1 - z0)
    }
}

#[inline]
fn is_zero_f32(z: f32) -> bool {
    z.to_bits().trailing_zeros() >= 31
}

#[inline]
fn is_zero_charge_curve(curve: &[f32; 17]) -> bool {
    curve.iter().all(|&z| is_zero_f32(z))
}

/// Isoelectric precipitation dead-zone check at standard pH 7.4 with crash-checked Good's
/// alkanesulfonate escape buffer recommendations (`MES`/`MOPS`/`HEPES`/`EPPS`) and 17-knot Bjellqvist
/// titration curves (`pH 5.50..=9.50`, rounded to 2 decimal places, strictly reduced sequence state;
/// `INV-W3B-BUFFER-SSOT-1`, `INV-W15A-REDUCED-TIER1-PHYSICS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct IsoelectricBufferAuditDto {
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub in_precipitation_zone: bool,
    pub active_pi: f32,
    pub net_charge_ph74: f32,
    pub charge_mes_ph60: f32,
    pub charge_epps_ph85: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_acidic_buffer: Option<&'static str>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_acidic_charge: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_basic_buffer: Option<&'static str>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_basic_charge: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge_curve_ph55_95: Option<[f32; 17]>,
}

impl IsoelectricBufferAuditDto {
    /// Strips the 17-point titration curve array (`charge_curve_ph55_95`) for compact wire emission
    /// when `include_curves == false` (`INV-AUDIT-WIRE-NORM-1`).
    #[inline]
    pub const fn strip_titration_curves(&mut self) {
        self.charge_curve_ph55_95 = None;
    }

    /// Returns `true` iff this audit represents a degenerate zero-length ($L = 0$) polypeptide slice
    /// or default empty record.
    ///
    /// Checks `self.active_pi.is_finite()` FIRST so non-finite (`NaN`/`±Inf`) records ALWAYS fail
    /// closed (`false`) identically both before and after [`Self::strip_titration_curves`]
    /// (`INV-W3B-BUFFER-SSOT-1`). Any non-empty polypeptide ($L \ge 1$) has both N- and C-terminal
    /// titratable groups ($Z(\text{pH } 6.0) - Z(\text{pH } 8.5) > 0.85$), so scalar charges
    /// cannot all vanish.
    #[inline]
    #[must_use]
    pub fn is_empty_slice(&self) -> bool {
        if !self.active_pi.is_finite() {
            return false;
        }
        match self.charge_curve_ph55_95.as_ref() {
            Some(curve) => is_zero_charge_curve(curve),
            None => {
                is_zero_f32(self.charge_mes_ph60)
                    && is_zero_f32(self.net_charge_ph74)
                    && is_zero_f32(self.charge_epps_ph85)
                    && !self.in_precipitation_zone
            }
        }
    }

    /// Evaluates the canonical Bjellqvist centi-pH isoelectric-proximity predicate at grid index
    /// `m` (`pH 6.00..=8.50`, `step = 0.05 pH`, `INV-W3B-BUFFER-SSOT-1`).
    ///
    /// Curve-independent on both empty and non-empty slices: invariant under
    /// [`Self::strip_titration_curves`] for all `m in 0..PH_GRID_POINTS`.
    #[inline]
    #[must_use]
    pub fn crashes_1d_at_grid(&self, m: usize) -> bool {
        if self.is_empty_slice() {
            return false;
        }
        is_in_isoelectric_zone_at_ph_centi(self.active_pi, ph_x100_at_grid_index(m))
    }

    /// Unified precipitation predicate at grid index `m` (`m = 28` is `pH 7.40`).
    #[inline]
    #[must_use]
    pub fn crashes_at_grid(&self, m: usize) -> bool {
        self.crashes_1d_at_grid(m)
    }

    /// Returns the net charge at grid index `m` (exact Henderson-Hasselbalch `net_charge_ph74` at
    /// `m == PH_GRID_IDX_HEPES_74`, piecewise-linear knot interpolation elsewhere).
    #[inline]
    #[must_use]
    pub fn active_charge_at_grid_f64(&self, m: usize) -> f64 {
        if m == PH_GRID_IDX_HEPES_74 {
            return if self.is_empty_slice() {
                0.0
            } else {
                f64::from(self.net_charge_ph74)
            };
        }
        self.charge_curve_ph55_95
            .as_ref()
            .map_or(0.0, |curve| interpolate_charge_curve_at_grid(curve, m))
    }

    /// Returns `true` iff this polypeptide falls inside the canonical physiological `pH 7.40`
    /// Bjellqvist isoelectric proximity zone (`|740 - pi_x100| <= 50`, failing closed on non-finite
    /// `active_pi`, returning `false` on empty/degenerate slices, `INV-W3B-BUFFER-SSOT-1`).
    #[inline]
    #[must_use]
    pub fn crashes_1d_at_ph74(&self) -> bool {
        self.crashes_1d_at_grid(PH_GRID_IDX_HEPES_74)
    }

    /// Returns the canonical [`BufferZoneVerdict`] at physiological `pH 7.40` from `self.active_pi`.
    #[inline]
    #[must_use]
    pub fn buffer_zone_verdict(&self) -> BufferZoneVerdict {
        classify_buffer_zone_ph74(self.active_pi)
    }

    /// Recomputes `in_precipitation_zone` (`m = 28`) and crash-checks single-chain Good's
    /// alkanesulfonate acidic (`MES pH 6.0` / `MOPS pH 6.8`) and basic (`EPPS pH 8.5` / `EPPS pH 8.0`)
    /// escape buffers under the canonical centi-pH Bjellqvist predicate (`INV-W3B-BUFFER-SSOT-1`)
    /// with strict biophysical pI polarity (`buffer_pH < active_pi` for acidic positive-charge
    /// escapes; `buffer_pH > active_pi` for basic negative-charge escapes).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
    )]
    pub fn refresh_precipitation_and_escape_buffers(&mut self) {
        const ACIDIC_CANDIDATES: [(&str, usize); 2] = [
            ("MES pH 6.0", PH_GRID_IDX_MES_60),
            ("MOPS pH 6.8", PH_GRID_IDX_MOPS_68),
        ];
        const BASIC_CANDIDATES: [(&str, usize); 2] = [
            ("EPPS pH 8.5", PH_GRID_IDX_EPPS_85),
            ("EPPS pH 8.0", PH_GRID_IDX_EPPS_80),
        ];

        if self.is_empty_slice() {
            self.in_precipitation_zone = false;
            self.recommended_acidic_buffer = None;
            self.recommended_acidic_charge = None;
            self.recommended_basic_buffer = None;
            self.recommended_basic_charge = None;
            return;
        }
        self.in_precipitation_zone = self.crashes_1d_at_ph74();

        self.recommended_acidic_buffer = None;
        self.recommended_acidic_charge = None;
        self.recommended_basic_buffer = None;
        self.recommended_basic_charge = None;
        let Some(pi_x100) = quantize_pi_centi_ph(self.active_pi) else {
            return;
        };

        for (label, idx) in ACIDIC_CANDIDATES {
            if ph_x100_at_grid_index(idx) < pi_x100 && !self.crashes_at_grid(idx) {
                self.recommended_acidic_buffer = Some(label);
                self.recommended_acidic_charge =
                    Some(round_2dp(self.active_charge_at_grid_f64(idx) as f32));
                break;
            }
        }

        for (label, idx) in BASIC_CANDIDATES {
            if ph_x100_at_grid_index(idx) > pi_x100 && !self.crashes_at_grid(idx) {
                self.recommended_basic_buffer = Some(label);
                self.recommended_basic_charge =
                    Some(round_2dp(self.active_charge_at_grid_f64(idx) as f32));
                break;
            }
        }
    }
}

/// Evaluates canonical pH 7.40 Bjellqvist isoelectric precipitation risk (`|740 - pi_x100| <= 50`),
/// 17-knot unrounded `f64 -> f32` titration curves (`pH 5.50..=9.50`), and crash-checked
/// non-chelating Good's alkanesulfonate escape buffers strictly in the reduced (all-free-thiol)
/// sequence state (`INV-W3B-BUFFER-SSOT-1`, `INV-W15A-REDUCED-TIER1-PHYSICS-1`,
/// `INV-W2-BUFFER-FAIL-CLOSED-4`).
///
/// Fails closed (`None`) when `mature_residues` is empty or contains any ionizable-ambiguous
/// symbol (`B`, `Z`, `X`, or `O`). Canonical 20-AA, `U` (Sec, `pKa = 5.20`), and charge-neutral
/// `J` (Leu/Ile) sequences evaluate with `0 ULP` parity.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
)]
pub fn evaluate_isoelectric_buffer_audit(
    mature_residues: &[Residue],
) -> Option<IsoelectricBufferAuditDto> {
    if mature_residues.is_empty() || has_ionizable_ambiguous_residue(mature_residues) {
        return None;
    }
    let comp = AaComposition::from_residues(mature_residues);
    let pi = round_2dp(comp.isoelectric_point());
    let mut charge_curve_ph55_95 = comp.compute_charge_curve_ph55_95();
    let z74 = round_2dp(comp.net_charge_at_ph_f64(7.40) as f32);
    let z60 = round_2dp(comp.net_charge_at_ph_f64(6.00) as f32);
    let z85 = round_2dp(comp.net_charge_at_ph_f64(8.50) as f32);

    let mut dto = IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: pi,
        net_charge_ph74: z74,
        charge_mes_ph60: z60,
        charge_epps_ph85: z85,
        recommended_acidic_buffer: None,
        recommended_acidic_charge: None,
        recommended_basic_buffer: None,
        recommended_basic_charge: None,
        charge_curve_ph55_95: Some(charge_curve_ph55_95),
    };
    dto.refresh_precipitation_and_escape_buffers();
    for knot in &mut charge_curve_ph55_95 {
        *knot = round_2dp(*knot);
    }
    dto.charge_curve_ph55_95 = Some(charge_curve_ph55_95);
    Some(dto)
}

#[inline]
const fn empty_buffer_audit_placeholder() -> IsoelectricBufferAuditDto {
    IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 7.0,
        net_charge_ph74: 0.0,
        charge_mes_ph60: 0.0,
        charge_epps_ph85: 0.0,
        recommended_acidic_buffer: None,
        recommended_acidic_charge: None,
        recommended_basic_buffer: None,
        recommended_basic_charge: None,
        charge_curve_ph55_95: Some([0.0; 17]),
    }
}

/// Per-chain finalized mature ionizable residue counts and terminal chemistry for exact
/// multi-chain Bjellqvist complex pI evaluation in the strictly reduced sequence state
/// (`INV-SCI-1D-BJELLQVIST-BLAST11-1`, `INV-W15A-REDUCED-TIER1-PHYSICS-1`).
///
/// Explicitly carries Selenocysteine `U` (`pKa = 5.20`, Huber & Criddle 1967).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CovalentChainChargeInput {
    pub k_count: u32,
    pub r_count: u32,
    pub h_count: u32,
    pub d_count: u32,
    pub e_count: u32,
    pub u_count: u32,
    pub free_cys_count: u32,
    pub y_count: u32,
    pub n_term: Option<Residue>,
    pub c_term: Option<Residue>,
    pub copy_weight: u32,
}

impl CovalentChainChargeInput {
    /// Builds a unit-weight (`copy_weight = 1`) reduced charge input from a finalized mature
    /// polypeptide slice (`None` when `mature_residues` is empty or contains ionizable-ambiguous
    /// `B`, `Z`, `X`, or `O`, `INV-W2-BUFFER-FAIL-CLOSED-4`).
    #[must_use]
    pub fn from_mature_residues(mature_residues: &[Residue]) -> Option<Self> {
        if mature_residues.is_empty() || has_ionizable_ambiguous_residue(mature_residues) {
            return None;
        }
        let comp = AaComposition::from_residues(mature_residues);
        Some(Self {
            k_count: u32::from(comp.counts[Residue::K.as_usize()]),
            r_count: u32::from(comp.counts[Residue::R.as_usize()]),
            h_count: u32::from(comp.counts[Residue::H.as_usize()]),
            d_count: u32::from(comp.counts[Residue::D.as_usize()]),
            e_count: u32::from(comp.counts[Residue::E.as_usize()]),
            u_count: u32::from(comp.sec_count),
            free_cys_count: u32::from(comp.counts[Residue::C.as_usize()]),
            y_count: u32::from(comp.counts[Residue::Y.as_usize()]),
            n_term: comp.n_term,
            c_term: comp.c_term,
            copy_weight: 1,
        })
    }

    /// Returns a copy with stoichiometry `copy_weight` (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_copy_weight(mut self, copy_weight: u32) -> Self {
        self.copy_weight = copy_weight;
        self
    }
}

#[derive(Copy, Clone, Default)]
struct CovalentComplexIonizableCounts {
    /// Exact integer sidechain tallies in `[K, R, H, D, E, U, C_free, Y]` order.
    sidechain: [u32; 8],
    n_term_slots: [u32; N_TERM_PKA_COUNT],
    c_term_slots: [u32; C_TERM_PKA_COUNT],
    any_chain: bool,
}

impl CovalentComplexIonizableCounts {
    fn from_chains(chains: &[CovalentChainChargeInput]) -> Self {
        let mut agg = Self::default();
        for c in chains {
            let w = c.copy_weight;
            if w == 0 {
                continue;
            }
            agg.any_chain = true;
            let adds = [
                c.k_count,
                c.r_count,
                c.h_count,
                c.d_count,
                c.e_count,
                c.u_count,
                c.free_cys_count,
                c.y_count,
            ];
            for (slot, val) in agg.sidechain.iter_mut().zip(adds) {
                *slot = slot.saturating_add(val.saturating_mul(w));
            }
            let n_idx = n_term_pka_slot(c.n_term);
            let c_idx = c_term_pka_slot(c.c_term);
            agg.n_term_slots[n_idx] = agg.n_term_slots[n_idx].saturating_add(w);
            agg.c_term_slots[c_idx] = agg.c_term_slots[c_idx].saturating_add(w);
        }
        agg
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Polypeptide complex sidechain/chain counts (<= 1e6) are exact in IEEE-754 f32 mantissa"
    )]
    fn net_charge_at_ph_f32(&self, ph: f32) -> f32 {
        let mut pos_term = 0.0_f32;
        for (slot, &cnt) in self.n_term_slots.iter().enumerate() {
            if cnt > 0 {
                pos_term += (cnt as f32) / (1.0 + 10.0_f32.powf(ph - PKA_N_TERM_LUT[slot]));
            }
        }
        let mut neg_term = 0.0_f32;
        for (slot, &cnt) in self.c_term_slots.iter().enumerate() {
            if cnt > 0 {
                neg_term += (cnt as f32) / (1.0 + 10.0_f32.powf(PKA_C_TERM_LUT[slot] - ph));
            }
        }
        let [n_k, n_r, n_h, n_d, n_e, n_u, n_c, n_y] = self.sidechain.map(|v| v as f32);
        let pos = pos_term
            + n_k / (1.0 + 10.0_f32.powf(ph - PKA_LYS))
            + n_r / (1.0 + 10.0_f32.powf(ph - PKA_ARG))
            + n_h / (1.0 + 10.0_f32.powf(ph - PKA_HIS));
        let neg = neg_term
            + n_d / (1.0 + 10.0_f32.powf(PKA_ASP - ph))
            + n_e / (1.0 + 10.0_f32.powf(PKA_GLU - ph))
            + n_u / (1.0 + 10.0_f32.powf(PKA_SEC - ph))
            + n_c / (1.0 + 10.0_f32.powf(PKA_CYS - ph))
            + n_y / (1.0 + 10.0_f32.powf(PKA_TYR - ph));
        pos - neg
    }

    fn isoelectric_point(&self) -> f32 {
        let mut lo = 0.0_f32;
        let mut hi = 14.0_f32;
        for _ in 0..12 {
            let mid = f32::midpoint(lo, hi);
            if self.net_charge_at_ph_f32(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f32::midpoint(lo, hi)
    }

    fn net_charge_at_ph_f64(&self, ph: f64) -> f64 {
        const INV_TEN_N_TERM: [f64; N_TERM_PKA_COUNT] = [
            3.162_277_660_168_379e-8,
            1.0e-7,
            3.162_277_660_168_379e-8,
            2.570_395_782_768_865e-8,
            1.174_897_554_939_53e-7,
            1.513_561_248_436_207e-7,
            4.365_158_322_401_665e-9,
            3.630_780_547_701_01e-8,
            1.995_262_314_968_879e-8,
        ];
        const INV_TEN_LYS: f64 = 1.0e-10;
        const INV_TEN_ARG: f64 = 1.0e-12;
        const INV_TEN_HIS: f64 = 1.047_128_548_050_899_6e-6;
        const TEN_C_TERM: [f64; C_TERM_PKA_COUNT] = [
            3.548_133_892_335_753e3,
            3.548_133_892_335_753e4,
            5.623_413_251_903_491e4,
        ];
        const TEN_ASP: f64 = 1.122_018_454_301_963_3e4;
        const TEN_GLU: f64 = 2.818_382_931_264_455e4;
        const TEN_SEC: f64 = 1.584_893_192_461_114e5;
        const TEN_CYS: f64 = 1.0e9;
        const TEN_TYR: f64 = 1.0e10;

        let ten_ph = 10.0_f64.powf(ph);
        let inv_ten_ph = 1.0 / ten_ph;
        let mut pos_term = 0.0_f64;
        for (slot, &cnt) in self.n_term_slots.iter().enumerate() {
            if cnt > 0 {
                pos_term += f64::from(cnt) / (1.0 + ten_ph * INV_TEN_N_TERM[slot]);
            }
        }
        let mut neg_term = 0.0_f64;
        for (slot, &cnt) in self.c_term_slots.iter().enumerate() {
            if cnt > 0 {
                neg_term += f64::from(cnt) / (1.0 + inv_ten_ph * TEN_C_TERM[slot]);
            }
        }
        let [n_k, n_r, n_h, n_d, n_e, n_u, n_c, n_y] = self.sidechain.map(f64::from);
        let pos = pos_term
            + n_k / (1.0 + ten_ph * INV_TEN_LYS)
            + n_r / (1.0 + ten_ph * INV_TEN_ARG)
            + n_h / (1.0 + ten_ph * INV_TEN_HIS);
        let neg = neg_term
            + n_d / (1.0 + inv_ten_ph * TEN_ASP)
            + n_e / (1.0 + inv_ten_ph * TEN_GLU)
            + n_u / (1.0 + inv_ten_ph * TEN_SEC)
            + n_c / (1.0 + inv_ten_ph * TEN_CYS)
            + n_y / (1.0 + inv_ten_ph * TEN_TYR);
        pos - neg
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded covalent complex net charge fits finite IEEE-754 f32"
    )]
    fn compute_charge_curve_ph55_95(&self) -> [f32; 17] {
        let [n_k, n_r, n_h, n_d, n_e, n_u, n_c, n_y] = self.sidechain.map(f64::from);
        core::array::from_fn(|k| {
            let ph_k = 5.50_f64 + 0.25_f64 * f64::from(k as u8);
            let mut pos_term = 0.0_f64;
            for (slot, &cnt) in self.n_term_slots.iter().enumerate() {
                if cnt > 0 {
                    pos_term +=
                        f64::from(cnt) / (1.0 + 10.0_f64.powf(ph_k - PKA_N_TERM_F64_LUT[slot]));
                }
            }
            let mut neg_term = 0.0_f64;
            for (slot, &cnt) in self.c_term_slots.iter().enumerate() {
                if cnt > 0 {
                    neg_term +=
                        f64::from(cnt) / (1.0 + 10.0_f64.powf(PKA_C_TERM_F64_LUT[slot] - ph_k));
                }
            }
            let pos = pos_term
                + n_k / (1.0 + 10.0_f64.powf(ph_k - 10.00))
                + n_r / (1.0 + 10.0_f64.powf(ph_k - 12.00))
                + n_h / (1.0 + 10.0_f64.powf(ph_k - 5.98));
            let neg = neg_term
                + n_d / (1.0 + 10.0_f64.powf(4.05 - ph_k))
                + n_e / (1.0 + 10.0_f64.powf(4.45 - ph_k))
                + n_c / (1.0 + 10.0_f64.powf(9.00 - ph_k))
                + n_y / (1.0 + 10.0_f64.powf(10.00 - ph_k))
                + n_u / (1.0 + 10.0_f64.powf(5.20 - ph_k));
            (pos - neg) as f32
        })
    }
}

/// Evaluates the exact Bjellqvist (1993, 1994) + Huber–Criddle (`U`, `pKa = 5.20`) isoelectric
/// point, physiological `pH 7.40` net charge, 17-knot titration curve, and crash-checked Good's
/// escape buffers for a covalently disulfide-linked multi-chain complex (e.g., mature Insulin `B:A`
/// or antibody `Fab H:L`).
///
/// Accumulates exact integer sidechain and terminal-slot tallies prior to floating-point bisection,
/// guaranteeing `0.0 ULP` permutation invariance across all `n!` chain orderings and bit-identity
/// with [`evaluate_isoelectric_buffer_audit`] when `chains.len() == 1 && copy_weight == 1`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide complex net charge fits finite IEEE-754 f32"
)]
pub fn evaluate_covalent_complex_buffer_audit(
    chains: &[CovalentChainChargeInput],
) -> IsoelectricBufferAuditDto {
    let agg = CovalentComplexIonizableCounts::from_chains(chains);
    if !agg.any_chain {
        return empty_buffer_audit_placeholder();
    }
    let pi = round_2dp(agg.isoelectric_point());
    let mut charge_curve_ph55_95 = agg.compute_charge_curve_ph55_95();
    let z74 = round_2dp(agg.net_charge_at_ph_f64(7.40) as f32);
    let z60 = round_2dp(agg.net_charge_at_ph_f64(6.00) as f32);
    let z85 = round_2dp(agg.net_charge_at_ph_f64(8.50) as f32);

    let mut dto = IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: pi,
        net_charge_ph74: z74,
        charge_mes_ph60: z60,
        charge_epps_ph85: z85,
        recommended_acidic_buffer: None,
        recommended_acidic_charge: None,
        recommended_basic_buffer: None,
        recommended_basic_charge: None,
        charge_curve_ph55_95: Some(charge_curve_ph55_95),
    };
    dto.refresh_precipitation_and_escape_buffers();
    for knot in &mut charge_curve_ph55_95 {
        *knot = round_2dp(*knot);
    }
    dto.charge_curve_ph55_95 = Some(charge_curve_ph55_95);
    dto
}

/// Evaluates the 2-decimal-place rounded Bjellqvist (1993, 1994) + Huber–Criddle (`U`, `pKa = 5.20`)
/// isoelectric point and physiological `pH 7.40` net charge for one or more covalently linked chains
/// after masking `aggregate_masked_cys` non-titratable disulfide cysteines directly on the
/// post-stoichiometry integer cysteine tally (`INV-CRIT6-REDOX-ISOELECTRIC-1`).
///
/// Returns `None` when `chains` contains no active chain (`copy_weight > 0`).
/// Guarantees `0.0 ULP` bit-identity with [`AaComposition::masked_ph74_pi_and_charge`] for any
/// single unit-weight chain (`chains.len() == 1 && copy_weight == 1`) and `0.0 ULP` permutation
/// invariance across all `n!` chain orderings and coprime stoichiometries (`A2B`, `A2B3`, etc.).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide complex net charge at pH 7.40 fits finite IEEE-754 f32 with exact 2dp display rounding"
)]
pub fn evaluate_covalent_complex_masked_pi_and_charge_ph74(
    chains: &[CovalentChainChargeInput],
    aggregate_masked_cys: u32,
) -> Option<(f32, f32)> {
    const CYS_SLOT: usize = 6;
    let mut agg = CovalentComplexIonizableCounts::from_chains(chains);
    if !agg.any_chain {
        return None;
    }
    agg.sidechain[CYS_SLOT] = agg.sidechain[CYS_SLOT].saturating_sub(aggregate_masked_cys);
    let pi = round_2dp(agg.isoelectric_point());
    let z74 = round_2dp(agg.net_charge_at_ph_f64(7.40) as f32);
    Some((pi, z74))
}

/// Maps a target lysis/IMAC buffer pH in exact integer centi-pH units strictly to non-chelating
/// zwitterionic Good's alkanesulfonate buffers (`MES`, `MOPS`, `HEPES`, `EPPS`), avoiding
/// divalent-metal chelation (`Bicine`, `Tricine`, `Bis-Tris`, `Tris`) on $\text{Zn}^{2+}$,
/// $\text{Mg}^{2+}$, and Fe-S complexes.
#[inline]
#[must_use]
pub const fn recommend_goods_buffer_for_ph_x100(ph_x100: i32) -> &'static str {
    if ph_x100 < 645 {
        "MES"
    } else if ph_x100 < 715 {
        "MOPS"
    } else if ph_x100 < 775 {
        "HEPES"
    } else {
        "EPPS"
    }
}

/// Subunit input for canonical centi-pH complex co-lysis band-exclusion evaluation
/// (`INV-W3B-COMPLEX-BUFFER-BANDS-2`).
#[derive(Copy, Clone, Debug)]
pub struct ComplexSubunitPiInput {
    pub chain_id: u32,
    pub buffer_audit: IsoelectricBufferAuditDto,
}

impl ComplexSubunitPiInput {
    #[inline]
    #[must_use]
    pub const fn from_buffer_audit(chain_id: u32, buffer_audit: IsoelectricBufferAuditDto) -> Self {
        Self {
            chain_id,
            buffer_audit,
        }
    }
}

/// Deterministic safe co-lysis Good's alkanesulfonate buffer window in exact centi-pH units
/// (`INV-W3B-COMPLEX-BUFFER-BANDS-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ComplexSafePhWindow {
    pub ph_min_x100: i32,
    pub ph_max_x100: i32,
    pub optimal_ph_x100: i32,
    pub min_margin_x100: i32,
    pub recommended_buffer: &'static str,
}

/// Canonical exact-integer centi-pH evaluation of cytosolic heteromer co-lysis buffer compatibility
/// across `[6.00, 8.50]` (`INV-W3B-COMPLEX-BUFFER-BANDS-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComplexColysisBandEvaluation {
    /// Fewer than 2 non-empty distinct subunits.
    NotApplicable,
    /// Zero non-empty subunits fall inside the `pH 7.40` Bjellqvist isoelectric proximity zone
    /// (`|740 - pi_x100| <= 50`).
    AllSafeAtPh74 {
        min_pi_x100: i32,
        max_pi_x100: i32,
        subunit_count: usize,
    },
    /// At least one subunit crashes at `pH 7.40`, and at least one contiguous closed safe window
    /// `[ph_min_x100, ph_max_x100] ⊆ [600, 850]` outside `⋃ [pi_i - 50, pi_i + 50]` achieves
    /// usable width `ph_max_x100 - ph_min_x100 >= MIN_COMPLEX_SAFE_WINDOW_WIDTH_X100` (`20` centi-pH).
    ShiftRequiredJointSafeWindow {
        window: ComplexSafePhWindow,
        min_pi_x100: i32,
        max_pi_x100: i32,
        subunit_count: usize,
        crashed_ph74_chain_ids: Vec<u32>,
    },
    /// At least one subunit crashes at `pH 7.40` (or carries a non-finite `active_pi`) and no
    /// contiguous safe window in `[600, 850]` achieves usable width `>= 20` centi-pH.
    NoJointSafeWindow {
        widest_gap_x100: i32,
        min_pi_x100: Option<i32>,
        max_pi_x100: Option<i32>,
        subunit_count: usize,
        crashed_ph74_chain_ids: Vec<u32>,
        has_non_finite_pi: bool,
    },
}

fn merge_clamped_exclusion_bands(finite_pis: &[i32]) -> Vec<(i32, i32)> {
    let mut bands: Vec<(i32, i32)> = finite_pis
        .iter()
        .filter_map(|&pi| {
            let lo = (pi - ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100).max(PH_COLYSIS_MIN_X100);
            let hi = (pi + ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100).min(PH_COLYSIS_MAX_X100);
            (lo <= hi).then_some((lo, hi))
        })
        .collect();
    bands.sort_unstable();
    let mut merged: Vec<(i32, i32)> = Vec::with_capacity(bands.len());
    for (lo, hi) in bands {
        if let Some(last) = merged.last_mut()
            && lo <= last.1 + 1
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
}

fn build_safe_complement_intervals(merged_excluded: &[(i32, i32)]) -> Vec<(i32, i32)> {
    if merged_excluded.is_empty() {
        return vec![(PH_COLYSIS_MIN_X100, PH_COLYSIS_MAX_X100)];
    }
    let mut safe = Vec::with_capacity(merged_excluded.len() + 1);
    let mut cursor = PH_COLYSIS_MIN_X100;
    for &(e_lo, e_hi) in merged_excluded {
        if e_lo > cursor {
            safe.push((cursor, e_lo - 1));
        }
        cursor = e_hi + 1;
    }
    if cursor <= PH_COLYSIS_MAX_X100 {
        safe.push((cursor, PH_COLYSIS_MAX_X100));
    }
    safe
}

fn better_safe_window(cand: ComplexSafePhWindow, best: ComplexSafePhWindow) -> bool {
    let cand_w = cand.ph_max_x100 - cand.ph_min_x100;
    let best_w = best.ph_max_x100 - best.ph_min_x100;
    if cand_w != best_w {
        return cand_w > best_w;
    }
    let cand_dist74 = (cand.optimal_ph_x100 - PH74_X100).abs();
    let best_dist74 = (best.optimal_ph_x100 - PH74_X100).abs();
    if cand_dist74 != best_dist74 {
        return cand_dist74 < best_dist74;
    }
    if cand.min_margin_x100 != best.min_margin_x100 {
        return cand.min_margin_x100 > best.min_margin_x100;
    }
    cand.optimal_ph_x100 < best.optimal_ph_x100
}

/// Evaluates cytosolic heteromer co-lysis buffer compatibility strictly from the exact closed-integer
/// union of each non-empty subunit's canonical Bjellqvist `[pi_x100 - 50, pi_x100 + 50]` exclusion
/// band over `[600, 850]` (`pH 6.00..=8.50`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`).
///
/// Permutation-invariant and bit-identical to `evaluateComplexColysisBandsTs` in TypeScript.
#[must_use]
pub fn evaluate_complex_colysis_bands(
    subunits: &[ComplexSubunitPiInput],
) -> ComplexColysisBandEvaluation {
    let mut subunit_count = 0usize;
    let mut has_non_finite_pi = false;
    let mut finite_pis: Vec<i32> = Vec::with_capacity(subunits.len());
    let mut crashed_ph74_chain_ids: Vec<u32> = Vec::new();
    let mut min_pi_x100 = i32::MAX;
    let mut max_pi_x100 = i32::MIN;

    for sub in subunits {
        if sub.buffer_audit.is_empty_slice() {
            continue;
        }
        subunit_count += 1;
        if let Some(pi_x100) = quantize_pi_centi_ph(sub.buffer_audit.active_pi) {
            min_pi_x100 = min_pi_x100.min(pi_x100);
            max_pi_x100 = max_pi_x100.max(pi_x100);
            finite_pis.push(pi_x100);
            if (PH74_X100 - pi_x100).abs() <= ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100 {
                crashed_ph74_chain_ids.push(sub.chain_id);
            }
        } else {
            has_non_finite_pi = true;
            crashed_ph74_chain_ids.push(sub.chain_id);
        }
    }

    if subunit_count < 2 {
        return ComplexColysisBandEvaluation::NotApplicable;
    }
    crashed_ph74_chain_ids.sort_unstable();
    crashed_ph74_chain_ids.dedup();

    let (min_opt, max_opt) = if finite_pis.is_empty() {
        (None, None)
    } else {
        (Some(min_pi_x100), Some(max_pi_x100))
    };

    if has_non_finite_pi {
        return ComplexColysisBandEvaluation::NoJointSafeWindow {
            widest_gap_x100: 0,
            min_pi_x100: min_opt,
            max_pi_x100: max_opt,
            subunit_count,
            crashed_ph74_chain_ids,
            has_non_finite_pi: true,
        };
    }

    if crashed_ph74_chain_ids.is_empty() {
        return ComplexColysisBandEvaluation::AllSafeAtPh74 {
            min_pi_x100,
            max_pi_x100,
            subunit_count,
        };
    }

    let merged_excluded = merge_clamped_exclusion_bands(&finite_pis);
    let safe_intervals = build_safe_complement_intervals(&merged_excluded);
    let mut widest_gap_x100 = 0i32;
    let mut best_window: Option<ComplexSafePhWindow> = None;

    for (safe_lo, safe_hi) in safe_intervals {
        let width_x100 = safe_hi - safe_lo;
        widest_gap_x100 = widest_gap_x100.max(width_x100);
        if width_x100 < MIN_COMPLEX_SAFE_WINDOW_WIDTH_X100 {
            continue;
        }
        let optimal_ph_x100 = i32::midpoint(safe_lo, safe_hi);
        let min_margin_x100 = finite_pis
            .iter()
            .map(|&pi| (optimal_ph_x100 - pi).abs())
            .min()
            .unwrap_or(0);
        let cand = ComplexSafePhWindow {
            ph_min_x100: safe_lo,
            ph_max_x100: safe_hi,
            optimal_ph_x100,
            min_margin_x100,
            recommended_buffer: recommend_goods_buffer_for_ph_x100(optimal_ph_x100),
        };
        if best_window.is_none_or(|prev| better_safe_window(cand, prev)) {
            best_window = Some(cand);
        }
    }

    if let Some(window) = best_window {
        ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow {
            window,
            min_pi_x100,
            max_pi_x100,
            subunit_count,
            crashed_ph74_chain_ids,
        }
    } else {
        ComplexColysisBandEvaluation::NoJointSafeWindow {
            widest_gap_x100,
            min_pi_x100: Some(min_pi_x100),
            max_pi_x100: Some(max_pi_x100),
            subunit_count,
            crashed_ph74_chain_ids,
            has_non_finite_pi: false,
        }
    }
}

#[cfg(test)]
mod buffer_zone_verdict_tests {
    use super::*;

    fn mk_pi_dto(pi: f32, z74: f32) -> IsoelectricBufferAuditDto {
        let mut dto = IsoelectricBufferAuditDto {
            active_pi: pi,
            net_charge_ph74: z74,
            charge_mes_ph60: z74 + 3.0,
            charge_epps_ph85: z74 - 3.0,
            charge_curve_ph55_95: Some([z74.max(1.0); 17]),
            ..IsoelectricBufferAuditDto::default()
        };
        dto.refresh_precipitation_and_escape_buffers();
        dto
    }

    #[test]
    fn canonical_centi_ph_boundary_matrix_cah2_and_nan_fail_closed() {
        // Closed [6.90, 7.90] inclusive boundaries & center 7.40 -> IsoelectricCrash.
        for pi in [6.90_f32, 7.10, 7.40, 7.70, 7.90] {
            assert_eq!(
                classify_buffer_zone_ph74(pi),
                BufferZoneVerdict::IsoelectricCrash
            );
            assert!(is_in_ph74_isoelectric_zone(pi));
            let dto = mk_pi_dto(pi, 5.0);
            assert!(dto.in_precipitation_zone);
            assert!(dto.crashes_1d_at_ph74());
        }

        // Strictly outside [6.90, 7.90]: CAH2 (pI=6.87, Z=-1.49), 6.89, 7.91, 8.75 -> Safe
        // regardless of unnormalized |Z(7.40)| < 1.50.
        for (pi, z) in [
            (6.87_f32, -1.49_f32),
            (6.89, -0.10),
            (7.91, 0.25),
            (8.75, 1.49),
        ] {
            assert_eq!(classify_buffer_zone_ph74(pi), BufferZoneVerdict::Safe);
            assert!(!is_in_ph74_isoelectric_zone(pi));
            let dto = mk_pi_dto(pi, z);
            assert!(
                !dto.in_precipitation_zone,
                "pI={pi}, Z={z} outside [6.90, 7.90] must not trigger in_precipitation_zone"
            );
            assert!(!dto.crashes_1d_at_ph74());
        }

        // Reflection-symmetric extreme threshold [7.10, 7.70].
        assert!(!is_extreme_ph74_isoelectric_crash(7.09));
        assert!(is_extreme_ph74_isoelectric_crash(7.10));
        assert!(is_extreme_ph74_isoelectric_crash(7.40));
        assert!(is_extreme_ph74_isoelectric_crash(7.70));
        assert!(!is_extreme_ph74_isoelectric_crash(7.71));

        // Exact reflection symmetry at escape-buffer grid points (MOPS 6.80, EPPS 8.00, etc.).
        assert!(is_in_isoelectric_zone_at_ph_centi(6.30_f32, 680));
        assert!(is_in_isoelectric_zone_at_ph_centi(7.30_f32, 680));
        assert!(!is_in_isoelectric_zone_at_ph_centi(6.29_f32, 680));
        assert!(!is_in_isoelectric_zone_at_ph_centi(7.31_f32, 680));
        assert!(is_in_isoelectric_zone_at_ph_centi(7.50_f32, 800));
        assert!(is_in_isoelectric_zone_at_ph_centi(8.50_f32, 800));

        // Non-finite inputs fail closed everywhere.
        for pi in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                classify_buffer_zone_ph74(pi),
                BufferZoneVerdict::IsoelectricCrash
            );
            assert!(is_in_ph74_isoelectric_zone(pi));
            assert!(is_extreme_ph74_isoelectric_crash(pi));
        }
    }

    #[test]
    fn strip_titration_curves_invariance_empty_nonempty_and_curve_bearing_nan() {
        // 1. Populated crashing & safe polypeptides stay identical across all 51 grid points before/after strip.
        for seq_bytes in [
            &b"AAAAAAAAAAAAKDKDKDKDAAAAAAAAAAAA"[..],
            &b"DDDDDDDDDDDDAAAAAAAAAAAAAAAAAAAA"[..],
        ] {
            let seq: Vec<Residue> = seq_bytes
                .iter()
                .filter_map(|&b| Residue::from_ascii(b))
                .collect();
            let mut dto = evaluate_isoelectric_buffer_audit(&seq).expect("canonical seq");
            assert!(!dto.is_empty_slice());
            let before_grid: Vec<bool> = (0..PH_GRID_POINTS)
                .map(|m| dto.crashes_1d_at_grid(m))
                .collect();
            assert_eq!(dto.in_precipitation_zone, before_grid[PH_GRID_IDX_HEPES_74]);
            dto.strip_titration_curves();
            assert!(!dto.is_empty_slice());
            let after_grid: Vec<bool> = (0..PH_GRID_POINTS)
                .map(|m| dto.crashes_1d_at_grid(m))
                .collect();
            assert_eq!(before_grid, after_grid);
        }

        // 2. Empty slice fails closed to None; placeholder & Default stay empty and non-crashing before & after strip.
        assert!(evaluate_isoelectric_buffer_audit(&[]).is_none());
        let mut empty_dto = empty_buffer_audit_placeholder();
        assert!(empty_dto.is_empty_slice());
        assert!(!empty_dto.crashes_1d_at_ph74());
        assert!(!empty_dto.crashes_1d_at_grid(PH_GRID_IDX_MES_60));
        empty_dto.strip_titration_curves();
        assert!(empty_dto.is_empty_slice());
        assert!(!empty_dto.crashes_1d_at_ph74());

        let def_dto = IsoelectricBufferAuditDto::default();
        assert!(def_dto.is_empty_slice());
        assert!(!def_dto.crashes_1d_at_ph74());

        // 3. Curve-bearing non-finite active_pi with zero curve MUST fail closed both before & after strip.
        for bad_pi in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut nan_curve = IsoelectricBufferAuditDto {
                active_pi: bad_pi,
                charge_curve_ph55_95: Some([0.0; 17]),
                ..IsoelectricBufferAuditDto::default()
            };
            assert!(!nan_curve.is_empty_slice());
            assert!(nan_curve.crashes_1d_at_ph74());
            assert!(nan_curve.crashes_1d_at_grid(PH_GRID_IDX_MES_60));
            nan_curve.strip_titration_curves();
            assert!(!nan_curve.is_empty_slice());
            assert!(nan_curve.crashes_1d_at_ph74());
            assert!(nan_curve.crashes_1d_at_grid(PH_GRID_IDX_MES_60));
        }
    }

    #[test]
    fn reduced_buffer_audit_charge_conservation_and_in_precipitation_parity() {
        let seq: Vec<Residue> = b"CCCCCCCCCCCCCCCCCCCCAAAAAAAAAAAAAAAAAAAA"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let reduced = evaluate_isoelectric_buffer_audit(&seq).expect("canonical cys seq");
        assert_eq!(reduced.in_precipitation_zone, reduced.crashes_1d_at_ph74());
        assert!(reduced.active_pi.is_finite());
        assert!(!reduced.is_empty_slice());
    }

    #[test]
    fn complex_colysis_bands_arath_sliver_and_width_thresholds() {
        let sub =
            |id: u32, pi: f32| ComplexSubunitPiInput::from_buffer_audit(id, mk_pi_dto(pi, -1.0));

        // 1. 6-chain Arabidopsis raw pIs (0.03 pH sliver [747, 750]) -> NoJointSafeWindow.
        let arath_raw = [
            sub(1, 6.96), // TPS11 crashes at 7.40
            sub(2, 5.17), // KINB2
            sub(3, 5.89), // KINB3
            sub(4, 8.01), // KIN10
            sub(5, 6.53), // FLZ1
            sub(6, 8.36), // FLZ13
        ];
        assert_eq!(
            evaluate_complex_colysis_bands(&arath_raw),
            ComplexColysisBandEvaluation::NoJointSafeWindow {
                widest_gap_x100: 3,
                min_pi_x100: Some(517),
                max_pi_x100: Some(836),
                subunit_count: 6,
                crashed_ph74_chain_ids: vec![1],
                has_non_finite_pi: false,
            }
        );

        // 2. Cropped Arabidopsis / HBA+HBB (zero subunits in [6.90, 7.90]) -> AllSafeAtPh74.
        let arath_crop = [
            sub(1, 6.44),
            sub(2, 5.79),
            sub(3, 5.10),
            sub(4, 8.01),
            sub(5, 5.58),
            sub(6, 8.18),
        ];
        assert_eq!(
            evaluate_complex_colysis_bands(&arath_crop),
            ComplexColysisBandEvaluation::AllSafeAtPh74 {
                min_pi_x100: 510,
                max_pi_x100: 818,
                subunit_count: 6,
            }
        );

        // 3. Exact threshold: gap [700, 719] (width 19 < 20) -> NoJointSafeWindow;
        // gap [700, 720] (width 20 >= 20) -> ShiftRequiredJointSafeWindow (optimal 710, MOPS).
        let gap19 = [sub(1, 6.49), sub(2, 7.70), sub(3, 8.30)];
        assert_eq!(
            evaluate_complex_colysis_bands(&gap19),
            ComplexColysisBandEvaluation::NoJointSafeWindow {
                widest_gap_x100: 19,
                min_pi_x100: Some(649),
                max_pi_x100: Some(830),
                subunit_count: 3,
                crashed_ph74_chain_ids: vec![2],
                has_non_finite_pi: false,
            }
        );
        let exact_gap20 = [sub(1, 6.49), sub(2, 7.71), sub(3, 8.40)];
        assert_eq!(
            evaluate_complex_colysis_bands(&exact_gap20),
            ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow {
                window: ComplexSafePhWindow {
                    ph_min_x100: 700,
                    ph_max_x100: 720,
                    optimal_ph_x100: 710,
                    min_margin_x100: 61,
                    recommended_buffer: "MOPS",
                },
                min_pi_x100: 649,
                max_pi_x100: 840,
                subunit_count: 3,
                crashed_ph74_chain_ids: vec![2],
            }
        );
    }

    #[test]
    fn complex_colysis_bands_tiebreak_total_coverage_nan_and_empty() {
        let sub =
            |id: u32, pi: f32| ComplexSubunitPiInput::from_buffer_audit(id, mk_pi_dto(pi, -1.0));

        // 4. Symmetric equal-width tie-break: pI=7.25 excludes [675, 775] -> [600, 674] (w=74, opt=637, |637-740|=103)
        // vs [776, 850] (w=74, opt=813, |813-740|=73) -> selects [776, 850] EPPS 8.13 regardless of order.
        let tie_fwd = [sub(2, 7.25), sub(1, 5.00)];
        let tie_rev = [sub(1, 5.00), sub(2, 7.25)];
        let expected_tie = ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow {
            window: ComplexSafePhWindow {
                ph_min_x100: 776,
                ph_max_x100: 850,
                optimal_ph_x100: 813,
                min_margin_x100: 88,
                recommended_buffer: "EPPS",
            },
            min_pi_x100: 500,
            max_pi_x100: 725,
            subunit_count: 2,
            crashed_ph74_chain_ids: vec![2],
        };
        assert_eq!(evaluate_complex_colysis_bands(&tie_fwd), expected_tie);
        assert_eq!(evaluate_complex_colysis_bands(&tie_rev), expected_tie);

        // 5. Total coverage (widest_gap_x100 == 0) and non-finite fail-closed.
        let total_cov = [sub(1, 6.50), sub(2, 7.50), sub(3, 8.50)];
        assert_eq!(
            evaluate_complex_colysis_bands(&total_cov),
            ComplexColysisBandEvaluation::NoJointSafeWindow {
                widest_gap_x100: 0,
                min_pi_x100: Some(650),
                max_pi_x100: Some(850),
                subunit_count: 3,
                crashed_ph74_chain_ids: vec![2],
                has_non_finite_pi: false,
            }
        );

        let nan_sub = ComplexSubunitPiInput::from_buffer_audit(
            3,
            IsoelectricBufferAuditDto {
                active_pi: f32::NAN,
                charge_curve_ph55_95: Some([0.0; 17]),
                ..IsoelectricBufferAuditDto::default()
            },
        );
        assert_eq!(
            evaluate_complex_colysis_bands(&[sub(1, 5.00), sub(2, 9.50), nan_sub]),
            ComplexColysisBandEvaluation::NoJointSafeWindow {
                widest_gap_x100: 0,
                min_pi_x100: Some(500),
                max_pi_x100: Some(950),
                subunit_count: 3,
                crashed_ph74_chain_ids: vec![3],
                has_non_finite_pi: true,
            }
        );

        // 6. < 2 non-empty subunits -> NotApplicable.
        let empty = ComplexSubunitPiInput::from_buffer_audit(2, empty_buffer_audit_placeholder());
        assert_eq!(
            evaluate_complex_colysis_bands(&[sub(1, 7.40), empty]),
            ComplexColysisBandEvaluation::NotApplicable
        );
    }

    #[test]
    fn wave5a_req5_covalent_complex_bjellqvist_insulin_sec_u_and_permutation_invariance() {
        let parse = |s: &str| -> Vec<Residue> {
            s.bytes()
                .map(|b| Residue::from_ascii(b).expect("valid aa"))
                .collect()
        };
        // Human mature Insulin Chain B (30 aa, 2 Cys) & Chain A (21 aa, 4 Cys) evaluated strictly
        // in the reduced sequence state (`INV-W15A-REDUCED-TIER1-PHYSICS-1`).
        let ins_b = parse("FVNQHLCGSHLVEALYLVCGERGFFYTPKT");
        let ins_a = parse("GIVEQCCTSICSLYQLENYCN");

        // 1. Single-chain bit-identity (`0.0 ULP`) with `evaluate_isoelectric_buffer_audit`.
        let single_b_ref = evaluate_isoelectric_buffer_audit(&ins_b).expect("B ref");
        let input_b = CovalentChainChargeInput::from_mature_residues(&ins_b).expect("B");
        let single_b_cov = evaluate_covalent_complex_buffer_audit(&[input_b]);
        assert_eq!(
            single_b_cov.active_pi.to_bits(),
            single_b_ref.active_pi.to_bits(),
            "1-chain covalent solver must be 0.0 ULP bit-identical to single-chain active_pi"
        );
        assert_eq!(
            single_b_cov.net_charge_ph74.to_bits(),
            single_b_ref.net_charge_ph74.to_bits(),
            "1-chain covalent solver must be 0.0 ULP bit-identical to single-chain net_charge_ph74"
        );
        assert_eq!(single_b_cov, single_b_ref);

        // 2. Mature Insulin B:A reduced complex pI (~5.3, safe outside pH 7.40 +/- 0.50).
        let input_a = CovalentChainChargeInput::from_mature_residues(&ins_a).expect("A");
        let ba = evaluate_covalent_complex_buffer_audit(&[input_b, input_a]);
        let ab = evaluate_covalent_complex_buffer_audit(&[input_a, input_b]);
        assert!(
            (ba.active_pi - 5.30).abs() < 0.30,
            "Insulin B:A covalent complex pI expected ~5.3, got {}",
            ba.active_pi
        );
        assert!(
            !ba.in_precipitation_zone,
            "Insulin B:A covalent complex must NOT trigger ISOELECTRIC_CRASH_PH74"
        );
        assert_eq!(
            ba.active_pi.to_bits(),
            ab.active_pi.to_bits(),
            "0.0 ULP permutation invariance for B:A vs A:B"
        );
        assert_eq!(
            ba.net_charge_ph74.to_bits(),
            ab.net_charge_ph74.to_bits(),
            "0.0 ULP permutation invariance for net_charge_ph74"
        );

        // 3. Selenocysteine `U` (pKa = 5.20, Huber & Criddle 1967) parity + 3-chain 3! permutation invariance.
        let sec_chain = parse("MKKKUUUAAA");
        let single_u_ref = evaluate_isoelectric_buffer_audit(&sec_chain).expect("U ref");
        let input_u = CovalentChainChargeInput::from_mature_residues(&sec_chain).expect("U");
        let single_u_cov = evaluate_covalent_complex_buffer_audit(&[input_u]);
        assert_eq!(single_u_cov, single_u_ref);
        assert_eq!(input_u.u_count, 3);
        let perms = [
            [input_b, input_a, input_u],
            [input_b, input_u, input_a],
            [input_a, input_b, input_u],
            [input_a, input_u, input_b],
            [input_u, input_b, input_a],
            [input_u, input_a, input_b],
        ];
        let base = evaluate_covalent_complex_buffer_audit(&perms[0]);
        for perm in &perms[1..] {
            let got = evaluate_covalent_complex_buffer_audit(perm);
            assert_eq!(got.active_pi.to_bits(), base.active_pi.to_bits());
            assert_eq!(
                got.net_charge_ph74.to_bits(),
                base.net_charge_ph74.to_bits()
            );
            assert_eq!(got, base);
        }
    }

    #[test]
    fn rca10b_ionizable_ambiguous_bzxo_fail_closed_and_ju_canonical_exact() {
        for r in Residue::ALL {
            let expected = matches!(r, Residue::B | Residue::Z | Residue::X | Residue::O);
            assert_eq!(is_ionizable_ambiguous_residue(r), expected, "residue {r:?}");
        }

        // B, Z, X, O fail closed in single-chain and covalent complex buffer audits.
        for (sym, res) in [
            ("B", Residue::B),
            ("Z", Residue::Z),
            ("X", Residue::X),
            ("O", Residue::O),
        ] {
            let seq = [Residue::M, Residue::A, res, Residue::K, Residue::D];
            assert!(has_ionizable_ambiguous_residue(&seq));
            let mask = IonizableAmbiguousMask::from_residues(&seq);
            assert!(!mask.is_empty());
            assert_eq!(mask.format_symbols(), sym);
            assert!(evaluate_isoelectric_buffer_audit(&seq).is_none());
            assert!(CovalentChainChargeInput::from_mature_residues(&seq).is_none());
        }

        // Permutation-invariant symbol ordering on combined mask.
        let mixed = [Residue::O, Residue::X, Residue::Z, Residue::B, Residue::O];
        assert_eq!(
            IonizableAmbiguousMask::from_residues(&mixed).format_symbols(),
            "B, Z, X, O"
        );

        // J (Leu/Ile) is strictly charge-neutral (0 ULP identical to L/I) and U (Sec) stays valid.
        let seq_l = [Residue::M, Residue::K, Residue::L, Residue::D, Residue::A];
        let seq_j = [Residue::M, Residue::K, Residue::J, Residue::D, Residue::A];
        let seq_u = [Residue::M, Residue::K, Residue::U, Residue::D, Residue::A];
        assert!(!has_ionizable_ambiguous_residue(&seq_j));
        assert!(!has_ionizable_ambiguous_residue(&seq_u));
        assert!(IonizableAmbiguousMask::from_residues(&seq_j).is_empty());
        assert!(IonizableAmbiguousMask::from_residues(&seq_u).is_empty());

        let buf_l = evaluate_isoelectric_buffer_audit(&seq_l).expect("L");
        let buf_j = evaluate_isoelectric_buffer_audit(&seq_j).expect("J");
        let buf_u = evaluate_isoelectric_buffer_audit(&seq_u).expect("U");
        assert_eq!(buf_j.active_pi.to_bits(), buf_l.active_pi.to_bits());
        assert_eq!(
            buf_j.net_charge_ph74.to_bits(),
            buf_l.net_charge_ph74.to_bits()
        );
        assert_eq!(buf_j, buf_l);
        assert!(CovalentChainChargeInput::from_mature_residues(&seq_j).is_some());
        assert!(CovalentChainChargeInput::from_mature_residues(&seq_u).is_some());
        assert!(buf_u.active_pi.is_finite());
        assert_ne!(buf_u.active_pi.to_bits(), buf_l.active_pi.to_bits());
    }
}
