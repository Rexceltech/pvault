//! Canonical Centi-pH Bjellqvist Isoelectric Buffer & Complex Co-Lysis Band-Exclusion Evaluators
//! (`INV-W3B-BUFFER-SSOT-1`, `INV-W3B-COMPLEX-BUFFER-BANDS-2`, `INV-PI-BINARY-CYS-MASK-1`).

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
/// Isoelectric proximity half-width (`|pH - pI| <= 0.50`) in floating-point pH units.
pub const ISOELECTRIC_CRASH_PI_MARGIN: f64 = 0.50;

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

/// Converts grid index `m` (`0..=50`) into exact IEEE-754 `f64` pH (`(600 + 5 * m) / 100.0`).
#[inline]
#[must_use]
pub fn ph_at_grid_index(m: usize) -> f64 {
    f64::from(ph_x100_at_grid_index(m)) / 100.0_f64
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

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires fn(&T) -> bool signature"
)]
const fn is_zero_u16(val: &u16) -> bool {
    *val == 0
}

/// Isoelectric precipitation dead-zone check at standard pH 7.4 with crash-checked Good's
/// alkanesulfonate escape buffer recommendations (`MES`/`MOPS`/`HEPES`/`EPPS`), 17-knot Bjellqvist
/// titration curves (`pH 5.50..=9.50`, excluding verified non-titratable disulfide/metal-coordinated
/// cysteines), and 1D N-to-C charge dipole asymmetry (`INV-W3B-BUFFER-SSOT-1`, `INV-PI-BINARY-CYS-MASK-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct IsoelectricBufferAuditDto {
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub in_precipitation_zone: bool,
    pub active_pi: f32,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub non_titratable_cys_masked: u16,
    pub net_charge_ph74: f32,
    pub charge_mes_ph60: f32,
    pub charge_epps_ph85: f32,
    #[serde(default)]
    pub n_to_c_charge_dipole_1d: f32,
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
    /// escape buffers under the canonical centi-pH Bjellqvist predicate (`INV-W3B-BUFFER-SSOT-1`).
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
        for (label, idx) in ACIDIC_CANDIDATES {
            if !self.crashes_at_grid(idx) {
                self.recommended_acidic_buffer = Some(label);
                self.recommended_acidic_charge =
                    Some(round_2dp(self.active_charge_at_grid_f64(idx) as f32));
                break;
            }
        }

        self.recommended_basic_buffer = None;
        self.recommended_basic_charge = None;
        for (label, idx) in BASIC_CANDIDATES {
            if !self.crashes_at_grid(idx) {
                self.recommended_basic_buffer = Some(label);
                self.recommended_basic_charge =
                    Some(round_2dp(self.active_charge_at_grid_f64(idx) as f32));
                break;
            }
        }
    }
}

/// Evaluates canonical pH 7.40 Bjellqvist isoelectric precipitation risk (`|740 - pi_x100| <= 50`),
/// 17-knot unrounded `f64 -> f32` titration curves (`pH 5.50..=9.50`), N-to-C 1D charge dipole
/// asymmetry, and crash-checked non-chelating Good's alkanesulfonate escape buffers.
#[must_use]
pub fn evaluate_isoelectric_buffer_audit(mature_residues: &[Residue]) -> IsoelectricBufferAuditDto {
    evaluate_isoelectric_buffer_audit_with_masked_cys(mature_residues, 0)
}

/// Evaluates the Bjellqvist isoelectric point, 17-knot titration curve (`pH 5.50..=9.50`), and
/// crash-checked Good's escape buffers after excluding `non_titratable_cys_masked` verified
/// disulfide-bonded or metal-coordinated cysteines (`INV-PI-BINARY-CYS-MASK-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
)]
pub fn evaluate_isoelectric_buffer_audit_with_masked_cys(
    mature_residues: &[Residue],
    non_titratable_cys_masked: u16,
) -> IsoelectricBufferAuditDto {
    if mature_residues.is_empty() {
        return IsoelectricBufferAuditDto {
            in_precipitation_zone: false,
            active_pi: 7.0,
            non_titratable_cys_masked: 0,
            net_charge_ph74: 0.0,
            charge_mes_ph60: 0.0,
            charge_epps_ph85: 0.0,
            n_to_c_charge_dipole_1d: 0.0,
            recommended_acidic_buffer: None,
            recommended_acidic_charge: None,
            recommended_basic_buffer: None,
            recommended_basic_charge: None,
            charge_curve_ph55_95: Some([0.0; 17]),
        };
    }
    let (comp, clamped_masked) = AaComposition::from_residues(mature_residues)
        .without_titratable_cys(non_titratable_cys_masked);
    let pi = round_2dp(comp.isoelectric_point());
    let charge_curve_ph55_95 = comp.compute_charge_curve_ph55_95();
    let z74 = round_2dp(comp.net_charge_at_ph_f64(7.40) as f32);
    let z60 = round_2dp(comp.net_charge_at_ph_f64(6.00) as f32);
    let z85 = round_2dp(comp.net_charge_at_ph_f64(8.50) as f32);

    let n_to_c_charge_dipole_1d = if mature_residues.len() < 10 {
        0.0
    } else {
        let mid = mature_residues.len() / 2;
        let n_comp = AaComposition::from_residues(&mature_residues[..mid]);
        let c_comp = AaComposition::from_residues(&mature_residues[mid..]);
        let n_cys = u32::from(n_comp.cys_count());
        let c_cys = u32::from(c_comp.cys_count());
        let total_cys = n_cys + c_cys;
        let mask_frac = if total_cys > 0 && clamped_masked > 0 {
            f64::from(clamped_masked) / f64::from(total_cys)
        } else {
            0.0
        };
        let cys_q74 = f64::from(crate::biophysics::Q74_CYS);
        let z_n = f64::from(n_comp.net_charge_ph74_with_termini(true, false))
            - mask_frac * f64::from(n_cys) * cys_q74;
        let z_c = f64::from(c_comp.net_charge_ph74_with_termini(false, true))
            - mask_frac * f64::from(c_cys) * cys_q74;
        round_2dp((z_n - z_c).abs() as f32)
    };

    let mut dto = IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: pi,
        non_titratable_cys_masked: clamped_masked,
        net_charge_ph74: z74,
        charge_mes_ph60: z60,
        charge_epps_ph85: z85,
        n_to_c_charge_dipole_1d,
        recommended_acidic_buffer: None,
        recommended_acidic_charge: None,
        recommended_basic_buffer: None,
        recommended_basic_charge: None,
        charge_curve_ph55_95: Some(charge_curve_ph55_95),
    };
    dto.refresh_precipitation_and_escape_buffers();
    dto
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

/// Maps a target lysis/IMAC buffer pH in `[5.50, 8.50]` strictly to non-chelating zwitterionic
/// Good's alkanesulfonate buffers (`MES`, `MOPS`, `HEPES`, `EPPS`).
#[inline]
#[must_use]
pub fn recommend_goods_buffer_for_ph(ph: f32) -> &'static str {
    if ph < 6.45 {
        "MES"
    } else if ph < 7.15 {
        "MOPS"
    } else if ph < 7.75 {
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
            let mut dto = evaluate_isoelectric_buffer_audit(&seq);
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

        // 2. Empty slice (active_pi = 7.0) and Default stay empty and non-crashing before & after strip.
        let mut empty_dto = evaluate_isoelectric_buffer_audit(&[]);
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
    fn cys_masked_dipole_conservation_and_in_precipitation_parity() {
        let seq: Vec<Residue> = b"CCCCCCCCCCCCCCCCCCCCAAAAAAAAAAAAAAAAAAAA"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let unmasked = evaluate_isoelectric_buffer_audit_with_masked_cys(&seq, 0);
        let fully_masked = evaluate_isoelectric_buffer_audit_with_masked_cys(&seq, 20);
        assert_eq!(fully_masked.non_titratable_cys_masked, 20);
        assert!(
            (fully_masked.n_to_c_charge_dipole_1d - unmasked.n_to_c_charge_dipole_1d).abs() > 0.25
        );
        let expected_masked_dipole =
            round_2dp((crate::biophysics::Q74_N_TERM - crate::biophysics::Q74_C_TERM).abs());
        assert_eq!(fully_masked.n_to_c_charge_dipole_1d, expected_masked_dipole);
        let half_masked = evaluate_isoelectric_buffer_audit_with_masked_cys(&seq, 10);
        assert_eq!(
            half_masked.in_precipitation_zone,
            half_masked.crashes_1d_at_ph74()
        );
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
        let empty =
            ComplexSubunitPiInput::from_buffer_audit(2, evaluate_isoelectric_buffer_audit(&[]));
        assert_eq!(
            evaluate_complex_colysis_bands(&[sub(1, 7.40), empty]),
            ComplexColysisBandEvaluation::NotApplicable
        );
    }
}
