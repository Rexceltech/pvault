//! Isoelectric Buffer Crash & Complex Co-Lysis pH Sweep Evaluators (`INV-WAVE5-COMPLEX-PH-WINDOW-1`).

use super::{AaComposition, round_2dp};
use crate::types::Residue;
use serde::Serialize;

/// Minimum pH (`x100`) of the 51-point unified precipitation/co-lysis sweep (`pH 6.00`).
pub const PH_GRID_MIN_X100: u16 = 600;
/// Step size (`x100`) of the 51-point unified precipitation/co-lysis sweep (`0.05 pH`).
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
/// Minimum contiguous safe points (`>= 0.40 pH` width) required for a complex co-lysis window.
pub const MIN_SAFE_PH_WINDOW_POINTS: usize = 9;
/// Minimum contiguous safe points (`>= 0.20 pH` width, `< 0.40 pH`) required for a narrow complex
/// co-lysis window (`INV-W1B-BUFFER-ORTHOLOG-8`).
pub const MIN_NARROW_SAFE_PH_WINDOW_POINTS: usize = 5;
/// Isoelectric proximity half-width (`|pH - pI| <= 0.50`) triggering precipitation risk.
pub const ISOELECTRIC_CRASH_PI_MARGIN: f64 = 0.50;
/// Minimum net electrostatic repulsion (`|Z(pH)| >= 1.50`) required to avoid low-charge aggregation.
pub const ISOELECTRIC_CRASH_ABS_Z_FLOOR: f64 = 1.50;
/// Minimum Hebditch et al. (2017) Protein-Sol scaled solubility required for conservative DLVO
/// low-charge downgrade outside `|7.40 - pI| > 0.50` (`INV-W1B-BUFFER-ORTHOLOG-8`).
pub const DLVO_LOW_CHARGE_HYDROPHILIC_SOL_FLOOR: f32 = 0.55;
/// Maximum Kyte-Doolittle GRAVY (strictly `< -0.20`) required for conservative DLVO low-charge
/// downgrade outside `|7.40 - pI| > 0.50` (`INV-W1B-BUFFER-ORTHOLOG-8`).
pub const DLVO_LOW_CHARGE_HYDROPHILIC_GRAVY_CEILING: f32 = -0.20;

/// Closed 1-byte niche classification of physiological `pH 7.40` Bjellqvist buffer zone
/// (`size_of::<Option<BufferZoneVerdict>>() == 1`), aligned identically with
/// [`IsoelectricBufferAuditDto::crashes_1d_at_ph74`] and [`Ph74BufferRiskTier`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BufferZoneVerdict {
    /// Outside the isoelectric proximity window (`|7.40 - pI| > 0.50`) with sufficient electrostatic
    /// repulsion (`|Z(7.40)| >= 1.50`).
    Safe = 0,
    /// Outside the isoelectric proximity window (`|7.40 - pI| > 0.50`) but low net electrostatic
    /// charge (`|Z(7.40)| < 1.50`).
    LowNetChargeOnly = 1,
    /// Inside the isoelectric proximity window (`|7.40 - pI| <= 0.50`, unconditionally regardless
    /// of `|Z(7.40)|`), or non-finite (`NaN`/`±Inf`) fail-closed.
    IsoelectricCrash = 2,
}

const _: () = assert!(core::mem::size_of::<BufferZoneVerdict>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BufferZoneVerdict>>() == 1);

/// Reference physiological buffer pH (`7.40`) matching `PH_GRID_IDX_HEPES_74` in `f32` precision
/// so `6.90_f32` and `7.90_f32` have exact bit-symmetric distance `0.50` from `7.40_f32`.
const PH74_REFERENCE_F32: f32 = 7.40;

/// Classifies a polypeptide's physiological `pH 7.40` Bjellqvist `(active_pi, net_charge_ph74)`
/// pair into its canonical [`BufferZoneVerdict`] using [`ISOELECTRIC_CRASH_PI_MARGIN`] (`0.50`)
/// and [`ISOELECTRIC_CRASH_ABS_Z_FLOOR`] (`1.50`):
/// - Non-finite `active_pi` or `net_charge_ph74` fails closed to [`BufferZoneVerdict::IsoelectricCrash`].
/// - `|7.40 - active_pi| <= 0.50` -> [`BufferZoneVerdict::IsoelectricCrash`] unconditionally.
/// - `|7.40 - active_pi| > 0.50` and `|net_charge_ph74| < 1.50` -> [`BufferZoneVerdict::LowNetChargeOnly`].
/// - `|7.40 - active_pi| > 0.50` and `|net_charge_ph74| >= 1.50` -> [`BufferZoneVerdict::Safe`].
#[inline]
#[must_use]
pub fn classify_buffer_zone_ph74(active_pi: f32, net_charge_ph74: f32) -> BufferZoneVerdict {
    if !active_pi.is_finite() || !net_charge_ph74.is_finite() {
        return BufferZoneVerdict::IsoelectricCrash;
    }
    if f64::from((PH74_REFERENCE_F32 - active_pi).abs()) <= ISOELECTRIC_CRASH_PI_MARGIN {
        BufferZoneVerdict::IsoelectricCrash
    } else if f64::from(net_charge_ph74.abs()) < ISOELECTRIC_CRASH_ABS_Z_FLOOR {
        BufferZoneVerdict::LowNetChargeOnly
    } else {
        BufferZoneVerdict::Safe
    }
}

/// Closed 1-byte niche classification of pH 7.40 single-chain colloidal buffer risk
/// (`INV-W1B-BUFFER-ORTHOLOG-8`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Ph74BufferRiskTier {
    /// Outside precipitation zone (`|7.40 - pI| > 0.50` and `|Z(7.40)| >= 1.50`).
    Safe = 0,
    /// Outside `|7.40 - pI| > 0.50` with `|Z(7.40)| < 1.50`, but demonstrably hydrophilic and
    /// soluble (`protein_sol_score >= 0.55` and `gravy < -0.20`): emit `Info` (`LOW_NET_CHARGE_PH74`).
    LowChargeHydrophilicInfo = 1,
    /// Inside `|7.40 - pI| <= 0.50` (always `Warning`) or low net charge without high hydrophilic
    /// solubility: emit `Warning` (`ISOELECTRIC_CRASH_PH74`).
    IsoelectricCrashWarning = 2,
}

const _: () = assert!(core::mem::size_of::<Ph74BufferRiskTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Ph74BufferRiskTier>>() == 1);

/// Converts grid index `m` (`0..=50`) into exact IEEE-754 `f64` pH (`(600 + 5 * m) / 100.0`).
#[inline]
#[must_use]
pub fn ph_at_grid_index(m: usize) -> f64 {
    let clamped = m.min(PH_GRID_POINTS - 1);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped <= 50 fits losslessly in u32"
    )]
    let ph_x100 = u32::from(PH_GRID_MIN_X100) + (clamped as u32) * u32::from(PH_GRID_STEP_X100);
    f64::from(ph_x100) / 100.0_f64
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

/// Isoelectric precipitation dead-zone check at standard pH 7.4 with crash-checked Good's alkanesulfonate
/// escape buffer recommendations (`MES`/`MOPS`/`HEPES`/`EPPS`), 17-knot Bjellqvist titration curves
/// (`pH 5.50..=9.50`, excluding verified non-titratable disulfide/metal-coordinated cysteines),
/// and 1D N-to-C charge dipole asymmetry (`INV-WAVE5-COMPLEX-PH-WINDOW-1`, `INV-PI-BINARY-CYS-MASK-1`).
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
    /// or default empty record. Remains invariant under [`Self::strip_titration_curves`] (`M1`):
    /// any non-empty polypeptide ($L \ge 1$) has both N- and C-terminal titratable groups
    /// ($Z(\text{pH } 6.0) - Z(\text{pH } 8.5) > 0.85$), so scalar charges cannot all vanish, and
    /// non-finite `active_pi` or scalar charges fail closed (`false`).
    #[inline]
    #[must_use]
    pub fn is_empty_slice(&self) -> bool {
        match self.charge_curve_ph55_95.as_ref() {
            Some(curve) => is_zero_charge_curve(curve),
            None => {
                self.active_pi.is_finite()
                    && is_zero_f32(self.charge_mes_ph60)
                    && is_zero_f32(self.net_charge_ph74)
                    && is_zero_f32(self.charge_epps_ph85)
                    && !self.in_precipitation_zone
            }
        }
    }

    /// Evaluates the 1D Bjellqvist (binary Cys-masked) precipitation predicate at grid index `m`
    /// (`pH 6.00..=8.50`, `step = 0.05 pH`). At `m == PH_GRID_IDX_HEPES_74` (`pH 7.40`), delegates
    /// to exact Henderson-Hasselbalch [`Self::crashes_1d_at_ph74`].
    #[inline]
    #[must_use]
    pub fn crashes_1d_at_grid(&self, m: usize) -> bool {
        if m == PH_GRID_IDX_HEPES_74 {
            return self.crashes_1d_at_ph74();
        }
        let Some(ref curve) = self.charge_curve_ph55_95 else {
            return false;
        };
        if is_zero_charge_curve(curve) {
            return false;
        }
        let ph = ph_at_grid_index(m);
        let z_hat = interpolate_charge_curve_at_grid(curve, m);
        (ph - f64::from(self.active_pi)).abs() <= ISOELECTRIC_CRASH_PI_MARGIN
            || z_hat.abs() < ISOELECTRIC_CRASH_ABS_Z_FLOOR
    }

    /// Unified single-chain and complex precipitation predicate at grid index `m` (`m = 28` is `pH 7.40`).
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

    /// Returns `true` when the polypeptide falls inside the physiological `pH 7.40` precipitation zone
    /// using exact Henderson-Hasselbalch `(active_pi, net_charge_ph74)` via [`classify_buffer_zone_ph74`]
    /// ($|7.40 - \text{pI}| \le 0.50$ or $|Z(7.40)| < 1.50$, failing closed on non-finite values;
    /// returns `false` on empty/degenerate slices).
    #[inline]
    #[must_use]
    pub fn crashes_1d_at_ph74(&self) -> bool {
        if self.is_empty_slice() {
            return false;
        }
        self.buffer_zone_verdict() != BufferZoneVerdict::Safe
    }

    /// Returns the canonical 3-way [`BufferZoneVerdict`] at physiological `pH 7.40` from
    /// `(self.active_pi, self.net_charge_ph74)`.
    #[inline]
    #[must_use]
    pub fn buffer_zone_verdict(&self) -> BufferZoneVerdict {
        classify_buffer_zone_ph74(self.active_pi, self.net_charge_ph74)
    }

    /// Classifies single-chain pH 7.40 colloidal buffer risk under the conservative DLVO
    /// small-protein policy (`INV-W1B-BUFFER-ORTHOLOG-8`):
    /// - Inside `|7.40 - pI| <= 0.50` or non-finite `(active_pi, net_charge_ph74)`: ALWAYS
    ///   [`Ph74BufferRiskTier::IsoelectricCrashWarning`] via [`Self::buffer_zone_verdict`].
    /// - Outside `|7.40 - pI| > 0.50` with `|Z(7.40)| < 1.50`: downgrades to
    ///   [`Ph74BufferRiskTier::LowChargeHydrophilicInfo`] iff `protein_sol_score >= 0.55` and
    ///   `gravy < -0.20` (both finite); otherwise stays [`Ph74BufferRiskTier::IsoelectricCrashWarning`].
    #[inline]
    #[must_use]
    pub fn classify_ph74_buffer_risk(
        &self,
        protein_sol_score: Option<f32>,
        gravy: f32,
    ) -> Ph74BufferRiskTier {
        if !self.in_precipitation_zone {
            return Ph74BufferRiskTier::Safe;
        }
        if self.buffer_zone_verdict() == BufferZoneVerdict::IsoelectricCrash {
            return Ph74BufferRiskTier::IsoelectricCrashWarning;
        }
        let hydrophilic_soluble = protein_sol_score
            .is_some_and(|s| s.is_finite() && s >= DLVO_LOW_CHARGE_HYDROPHILIC_SOL_FLOOR)
            && gravy.is_finite()
            && gravy < DLVO_LOW_CHARGE_HYDROPHILIC_GRAVY_CEILING;
        if hydrophilic_soluble {
            Ph74BufferRiskTier::LowChargeHydrophilicInfo
        } else {
            Ph74BufferRiskTier::IsoelectricCrashWarning
        }
    }

    /// Recomputes `in_precipitation_zone` (`m = 28`) and crash-checks single-chain Good's alkanesulfonate
    /// acidic (`MES pH 6.0` / `MOPS pH 6.8`) and basic (`EPPS pH 8.5` / `EPPS pH 8.0`) escape buffers.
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
        self.in_precipitation_zone = self.crashes_at_grid(PH_GRID_IDX_HEPES_74);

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

/// Evaluates pH 7.40 isoelectric precipitation risk ($|\text{pI} - 7.40| \le 0.50$ or $|\hat{Z}(7.40)| < 1.50$),
/// 17-knot unrounded `f64 -> f32` titration curves (`pH 5.50..=9.50`), N-to-C 1D charge dipole asymmetry,
/// and crash-checked non-chelating Good's alkanesulfonate escape buffers (`MES pH 6.0`/`MOPS pH 6.8` and `EPPS pH 8.5`/`EPPS pH 8.0`).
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

/// Mature subunit titration input for complex-wide co-lysis buffer pH sweep (`INV-WAVE5-COMPLEX-PH-WINDOW-1`),
/// backed directly by [`IsoelectricBufferAuditDto`] (`[f32; 17]` curves) so Rust and TypeScript client-side
/// $2^N$ interactive toggles evaluate bit-for-bit identical IEEE-754 `f64` math.
#[derive(Copy, Clone, Debug)]
pub struct ComplexSubunitTitrationInput {
    pub chain_index: usize,
    pub buffer_audit: IsoelectricBufferAuditDto,
}

impl ComplexSubunitTitrationInput {
    /// Wraps an already-computed [`IsoelectricBufferAuditDto`] (`MatureRaw` or `CroppedCore`) for `chain_index`.
    #[inline]
    #[must_use]
    pub const fn from_buffer_audit(
        chain_index: usize,
        buffer_audit: IsoelectricBufferAuditDto,
    ) -> Self {
        Self {
            chain_index,
            buffer_audit,
        }
    }

    /// Builds a titration input from mature subunit `residues` and `non_titratable_cys_masked` count.
    #[must_use]
    pub fn from_mature_residues(
        chain_index: usize,
        mature_residues: &[Residue],
        non_titratable_cys_masked: u16,
    ) -> Self {
        let buffer_audit = evaluate_isoelectric_buffer_audit_with_masked_cys(
            mature_residues,
            non_titratable_cys_masked,
        );
        Self {
            chain_index,
            buffer_audit,
        }
    }

    #[inline]
    #[must_use]
    pub fn active_pi(&self) -> f32 {
        self.buffer_audit.active_pi
    }

    #[inline]
    #[must_use]
    pub fn crashes_1d_at_ph74(&self) -> bool {
        self.buffer_audit.crashes_1d_at_ph74()
    }

    #[inline]
    #[must_use]
    pub fn crashes_at_ph74(&self) -> bool {
        self.buffer_audit.crashes_at_grid(PH_GRID_IDX_HEPES_74)
    }
}

/// Outcome of the 51-point (`pH 6.00..=8.50`, step `0.05 pH`) complex-wide co-lysis pH sweep
/// (`INV-WAVE5-COMPLEX-PH-WINDOW-1`), enforcing universal non-chelating Good's alkanesulfonate buffers
/// and abstaining when no contiguous `>= 0.40 pH` (`>= 9` grid points) crash-free window exists.
#[derive(Clone, Debug, PartialEq)]
pub enum ComplexPhWindowEvaluation {
    /// Standard physiological lysis buffer (`HEPES pH 7.40`) avoids the precipitation zone across all subunits.
    AllSafeAtPh74,
    /// Standard `pH 7.40` crashes `>= 1` subunit, and a contiguous `>= 0.40 pH` joint safe Good's alkanesulfonate window exists.
    JointSafeWindow {
        ph_min: f32,
        ph_max: f32,
        optimal_ph: f32,
        recommended_buffer: &'static str,
        min_margin_ph: f32,
        min_abs_charge: f32,
        crashed_ph74_chains: Vec<usize>,
    },
    /// Standard `pH 7.40` crashes `>= 1` subunit, and no contiguous `>= 0.40 pH` crash-free window exists in `pH 6.00..=8.50`
    /// (recommend separate subunit lysis + post-IMAC reconstitution or soluble core cropping).
    NoJointSafeWindow {
        min_crashed_subunits: usize,
        crashed_ph74_chains: Vec<usize>,
    },
}

/// Maps a target lysis/IMAC buffer pH in `[5.50, 8.50]` strictly to non-chelating zwitterionic
/// Good's alkanesulfonate buffers (`MES`, `MOPS`, `HEPES`, `EPPS`), avoiding divalent-metal chelation
/// (`Bicine`, `Tricine`, `Bis-Tris`, `Tris`) on $\text{Zn}^{2+}$, $\text{Mg}^{2+}$, and Fe-S complexes.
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

#[inline]
fn evaluate_ph_grid_point(
    subunits: &[ComplexSubunitTitrationInput],
    m: usize,
) -> (usize, f64, f64) {
    let ph = ph_at_grid_index(m);
    let mut crashed = 0usize;
    let mut min_margin = f64::INFINITY;
    let mut min_abs_z = f64::INFINITY;
    let mut any_non_empty = false;
    for sub in subunits {
        let audit = &sub.buffer_audit;
        let Some(ref curve) = audit.charge_curve_ph55_95 else {
            continue;
        };
        if is_zero_charge_curve(curve) {
            continue;
        }
        any_non_empty = true;
        let (margin, abs_z) = if m == PH_GRID_IDX_HEPES_74 {
            (
                f64::from((PH74_REFERENCE_F32 - audit.active_pi).abs()),
                f64::from(audit.net_charge_ph74).abs(),
            )
        } else {
            (
                (ph - f64::from(audit.active_pi)).abs(),
                interpolate_charge_curve_at_grid(curve, m).abs(),
            )
        };
        if audit.crashes_at_grid(m) {
            crashed += 1;
        }
        min_margin = min_margin.min(margin);
        min_abs_z = min_abs_z.min(abs_z);
    }
    if !any_non_empty {
        return (0, 0.0, 0.0);
    }
    (crashed, min_margin, min_abs_z)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Window width <= 51 fits losslessly in IEEE-754 f64"
)]
fn select_best_safe_ph_run_with_min_points(
    safe_grid: &[bool; PH_GRID_POINTS],
    min_charges: &[f64; PH_GRID_POINTS],
    min_points: usize,
) -> Option<(usize, usize)> {
    let mut best_run: Option<(usize, usize, f64)> = None;
    let mut m = 0usize;
    while m < PH_GRID_POINTS {
        if !safe_grid[m] {
            m += 1;
            continue;
        }
        let start = m;
        while m + 1 < PH_GRID_POINTS && safe_grid[m + 1] {
            m += 1;
        }
        let end = m;
        let width = end - start + 1;
        if width >= min_points {
            let mid_ph = f64::midpoint(ph_at_grid_index(start), ph_at_grid_index(end));
            let peak_z = min_charges[start..=end]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let run_rank = (width as f64) * 10.0_f64 + peak_z - 0.5_f64 * (mid_ph - 7.40_f64).abs();
            if best_run.is_none_or(|(_, _, prev_rank)| run_rank > prev_rank) {
                best_run = Some((start, end, run_rank));
            }
        }
        m += 1;
    }
    best_run.map(|(s, e, _)| (s, e))
}

/// Additive summary of a narrow (`0.20..0.40 pH`, `5..=8` contiguous grid points) crash-free
/// complex co-lysis Good's alkanesulfonate window (`INV-W1B-BUFFER-ORTHOLOG-8`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NarrowSafePhWindowDto {
    pub ph_min: f32,
    pub ph_max: f32,
    pub optimal_ph: f32,
    pub recommended_buffer: &'static str,
    pub min_margin_ph: f32,
    pub min_abs_charge: f32,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded pH in [6.00, 8.50], margins, and net charges fit finite IEEE-754 f32"
)]
fn summarize_safe_ph_run(
    start: usize,
    end: usize,
    min_margins: &[f64; PH_GRID_POINTS],
    min_charges: &[f64; PH_GRID_POINTS],
) -> NarrowSafePhWindowDto {
    let mut opt_m = usize::midpoint(start, end);
    let mut best_safety = f64::NEG_INFINITY;
    for idx in start..=end {
        let ph = ph_at_grid_index(idx);
        let safety = (min_margins[idx] / ISOELECTRIC_CRASH_PI_MARGIN)
            .min(min_charges[idx] / ISOELECTRIC_CRASH_ABS_Z_FLOOR)
            - 0.08_f64 * (ph - 7.40_f64).abs();
        if safety > best_safety {
            best_safety = safety;
            opt_m = idx;
        }
    }
    let ph_min = round_2dp(ph_at_grid_index(start) as f32);
    let ph_max = round_2dp(ph_at_grid_index(end) as f32);
    let optimal_ph = round_2dp(ph_at_grid_index(opt_m) as f32);
    NarrowSafePhWindowDto {
        ph_min,
        ph_max,
        optimal_ph,
        recommended_buffer: recommend_goods_buffer_for_ph(optimal_ph),
        min_margin_ph: round_2dp(min_margins[opt_m] as f32),
        min_abs_charge: round_2dp(min_charges[opt_m] as f32),
    }
}

fn sweep_complex_ph_grid(
    subunits: &[ComplexSubunitTitrationInput],
    initial_crashed_ph74: usize,
) -> (
    [bool; PH_GRID_POINTS],
    [f64; PH_GRID_POINTS],
    [f64; PH_GRID_POINTS],
    usize,
) {
    let mut safe_grid = [false; PH_GRID_POINTS];
    let mut min_margins = [0.0_f64; PH_GRID_POINTS];
    let mut min_charges = [0.0_f64; PH_GRID_POINTS];
    let mut min_crashed_subunits = initial_crashed_ph74;
    for m in 0..PH_GRID_POINTS {
        let (crashed, margin, abs_z) = evaluate_ph_grid_point(subunits, m);
        safe_grid[m] = crashed == 0;
        min_margins[m] = margin;
        min_charges[m] = abs_z;
        if m != PH_GRID_IDX_HEPES_74 {
            min_crashed_subunits = min_crashed_subunits.min(crashed);
        }
    }
    (safe_grid, min_margins, min_charges, min_crashed_subunits)
}

/// Sweeps candidate lysis/purification buffer pH values across `6.00..=8.50` (`0.05` step, 51 stack points)
/// in exact IEEE-754 `f64` over `[f32; 17]` subunit curves (`subunits.len() >= 2`, `INV-WAVE5-COMPLEX-PH-WINDOW-1`).
#[must_use]
pub fn evaluate_complex_colysis_ph_window(
    subunits: &[ComplexSubunitTitrationInput],
) -> ComplexPhWindowEvaluation {
    if subunits.len() < 2 {
        return ComplexPhWindowEvaluation::AllSafeAtPh74;
    }
    let crashed_ph74_chains: Vec<usize> = subunits
        .iter()
        .filter(|s| s.crashes_at_ph74())
        .map(|s| s.chain_index)
        .collect();
    if crashed_ph74_chains.is_empty() {
        return ComplexPhWindowEvaluation::AllSafeAtPh74;
    }

    let (safe_grid, min_margins, min_charges, min_crashed_subunits) =
        sweep_complex_ph_grid(subunits, crashed_ph74_chains.len());

    if let Some((start, end)) =
        select_best_safe_ph_run_with_min_points(&safe_grid, &min_charges, MIN_SAFE_PH_WINDOW_POINTS)
    {
        let summary = summarize_safe_ph_run(start, end, &min_margins, &min_charges);
        ComplexPhWindowEvaluation::JointSafeWindow {
            ph_min: summary.ph_min,
            ph_max: summary.ph_max,
            optimal_ph: summary.optimal_ph,
            recommended_buffer: summary.recommended_buffer,
            min_margin_ph: summary.min_margin_ph,
            min_abs_charge: summary.min_abs_charge,
            crashed_ph74_chains,
        }
    } else {
        ComplexPhWindowEvaluation::NoJointSafeWindow {
            min_crashed_subunits,
            crashed_ph74_chains,
        }
    }
}

/// Additive companion evaluator identifying a working narrow (`0.20..0.40 pH`, `5..=8` contiguous
/// points) crash-free co-lysis Good's buffer window strictly when `evaluate_complex_colysis_ph_window`
/// finds `>= 1` pH 7.40 crash, `min_crashed_subunits == 0`, and no `>= 0.40 pH` wide window
/// (`INV-W1B-BUFFER-ORTHOLOG-8`).
#[must_use]
pub fn evaluate_complex_narrow_colysis_ph_window(
    subunits: &[ComplexSubunitTitrationInput],
) -> Option<NarrowSafePhWindowDto> {
    if subunits.len() < 2 {
        return None;
    }
    let crashed_ph74 = subunits.iter().filter(|s| s.crashes_at_ph74()).count();
    if crashed_ph74 == 0 {
        return None;
    }
    let (safe_grid, min_margins, min_charges, min_crashed_subunits) =
        sweep_complex_ph_grid(subunits, crashed_ph74);
    if min_crashed_subunits != 0
        || select_best_safe_ph_run_with_min_points(
            &safe_grid,
            &min_charges,
            MIN_SAFE_PH_WINDOW_POINTS,
        )
        .is_some()
    {
        return None;
    }
    let (start, end) = select_best_safe_ph_run_with_min_points(
        &safe_grid,
        &min_charges,
        MIN_NARROW_SAFE_PH_WINDOW_POINTS,
    )?;
    Some(summarize_safe_ph_run(
        start,
        end,
        &min_margins,
        &min_charges,
    ))
}

#[cfg(test)]
mod buffer_zone_verdict_tests {
    use super::*;

    #[test]
    fn classify_buffer_zone_ph74_boundary_matrix_and_nan_fail_closed() {
        // Inside |7.40 - pI| <= 0.50 (symmetric inclusive boundaries 6.90 and 7.90, center 7.40):
        // ALWAYS IsoelectricCrash regardless of |Z| (matching crashes_1d_at_ph74 / classify_ph74_buffer_risk).
        for pi in [6.90_f32, 7.40_f32, 7.90_f32] {
            for z in [-5.0_f32, -1.50, -1.49, -0.5, 0.0, 0.5, 1.49, 1.50, 5.0] {
                assert_eq!(
                    classify_buffer_zone_ph74(pi, z),
                    BufferZoneVerdict::IsoelectricCrash,
                    "pI={pi}, Z={z} inside [6.90, 7.90] must classify as IsoelectricCrash"
                );
            }
        }

        // Outside |7.40 - pI| > 0.50 (6.89, 7.91, 8.75):
        // |Z| < 1.50 -> LowNetChargeOnly; |Z| >= 1.50 -> Safe.
        for pi in [6.89_f32, 7.91_f32, 8.75_f32] {
            for z in [-1.49_f32, -0.5, 0.0, 0.5, 1.49] {
                assert_eq!(
                    classify_buffer_zone_ph74(pi, z),
                    BufferZoneVerdict::LowNetChargeOnly,
                    "pI={pi}, Z={z} outside [6.90, 7.90] with |Z| < 1.50 must be LowNetChargeOnly"
                );
            }
            for z in [-5.0_f32, -1.50, 1.50, 5.0] {
                assert_eq!(
                    classify_buffer_zone_ph74(pi, z),
                    BufferZoneVerdict::Safe,
                    "pI={pi}, Z={z} outside [6.90, 7.90] with |Z| >= 1.50 must be Safe"
                );
            }
        }

        // Non-finite inputs fail closed to IsoelectricCrash.
        for (pi, z) in [
            (f32::NAN, 4.0),
            (8.75, f32::NAN),
            (f32::NAN, f32::NAN),
            (f32::INFINITY, 4.0),
            (f32::NEG_INFINITY, -4.0),
            (8.75, f32::INFINITY),
            (8.75, f32::NEG_INFINITY),
        ] {
            assert_eq!(
                classify_buffer_zone_ph74(pi, z),
                BufferZoneVerdict::IsoelectricCrash,
                "non-finite (pI={pi}, Z={z}) must fail closed to IsoelectricCrash"
            );
        }

        // IsoelectricBufferAuditDto::buffer_zone_verdict delegates identically.
        let dto_safe = IsoelectricBufferAuditDto {
            active_pi: 8.75,
            net_charge_ph74: 1.50,
            ..IsoelectricBufferAuditDto::default()
        };
        assert_eq!(dto_safe.buffer_zone_verdict(), BufferZoneVerdict::Safe);

        let dto_low_z = IsoelectricBufferAuditDto {
            active_pi: 8.75,
            net_charge_ph74: 1.49,
            ..IsoelectricBufferAuditDto::default()
        };
        assert_eq!(
            dto_low_z.buffer_zone_verdict(),
            BufferZoneVerdict::LowNetChargeOnly
        );

        let dto_crash = IsoelectricBufferAuditDto {
            active_pi: 7.40,
            net_charge_ph74: -0.5,
            ..IsoelectricBufferAuditDto::default()
        };
        assert_eq!(
            dto_crash.buffer_zone_verdict(),
            BufferZoneVerdict::IsoelectricCrash
        );
    }

    #[test]
    fn exact_ph74_verdict_symmetry_fail_closed_and_cys_masked_dipole_conservation() {
        // 1. Exact Henderson-Hasselbalch net_charge_ph74 takes precedence over piecewise-linear
        // interpolation at m == PH_GRID_IDX_HEPES_74: construct a synthetic audit where the
        // 7.25/7.50 curve knots interpolate to -1.55 (safe), while exact net_charge_ph74 = -1.45 (crash).
        let mut curve = [-2.5_f32; 17];
        curve[7] = -1.52; // pH 7.25
        curve[8] = -1.57; // pH 7.50 -> linear interp at 7.40 is -1.55 (|Z| >= 1.50)
        let dto_exact_crash = IsoelectricBufferAuditDto {
            in_precipitation_zone: true,
            active_pi: 5.50,
            net_charge_ph74: -1.45,
            charge_curve_ph55_95: Some(curve),
            ..IsoelectricBufferAuditDto::default()
        };
        assert!(dto_exact_crash.crashes_1d_at_ph74());
        assert!(dto_exact_crash.crashes_at_grid(PH_GRID_IDX_HEPES_74));
        assert!(
            (dto_exact_crash.active_charge_at_grid_f64(PH_GRID_IDX_HEPES_74)
                - f64::from(-1.45_f32))
            .abs()
                < 1e-6
        );

        // 2. Symmetric f32-precision boundary at active_pi == 7.90_f32 (|Z| >= 1.50) and non-finite
        // net_charge_ph74 MUST NEVER downgrade to LowChargeHydrophilicInfo in classify_ph74_buffer_risk.
        let dto_pi_790 = IsoelectricBufferAuditDto {
            in_precipitation_zone: true,
            active_pi: 7.90_f32,
            net_charge_ph74: 3.00_f32,
            charge_curve_ph55_95: Some([3.0_f32; 17]),
            ..IsoelectricBufferAuditDto::default()
        };
        assert!(dto_pi_790.crashes_1d_at_ph74());
        assert_eq!(
            dto_pi_790.classify_ph74_buffer_risk(Some(0.75), -0.50),
            Ph74BufferRiskTier::IsoelectricCrashWarning
        );
        let sub_790 = [ComplexSubunitTitrationInput::from_buffer_audit(
            1, dto_pi_790,
        )];
        let (crashed_790, margin_790, abs_z_790) =
            evaluate_ph_grid_point(&sub_790, PH_GRID_IDX_HEPES_74);
        assert_eq!(crashed_790, 1);
        assert!(
            margin_790 <= ISOELECTRIC_CRASH_PI_MARGIN,
            "margin at active_pi=7.90_f32 must be <= 0.50, got {margin_790}"
        );
        assert!((abs_z_790 - 3.0).abs() < 1e-6);

        let dto_nan_z = IsoelectricBufferAuditDto {
            in_precipitation_zone: true,
            active_pi: 8.75_f32,
            net_charge_ph74: f32::NAN,
            charge_curve_ph55_95: Some([3.0_f32; 17]),
            ..IsoelectricBufferAuditDto::default()
        };
        assert!(dto_nan_z.crashes_1d_at_ph74());
        assert_eq!(
            dto_nan_z.classify_ph74_buffer_risk(Some(0.75), -0.50),
            Ph74BufferRiskTier::IsoelectricCrashWarning
        );

        // 3. Cys-masked n_to_c_charge_dipole_1d shifts when asymmetric Cys are masked and conserves
        // total masked charge (`z_n_masked + z_c_masked == Z_total_masked`).
        let seq: Vec<Residue> = b"CCCCCCCCCCCCCCCCCCCCAAAAAAAAAAAAAAAAAAAA"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let unmasked = evaluate_isoelectric_buffer_audit_with_masked_cys(&seq, 0);
        let fully_masked = evaluate_isoelectric_buffer_audit_with_masked_cys(&seq, 20);
        assert_eq!(fully_masked.non_titratable_cys_masked, 20);
        assert!(
            (fully_masked.n_to_c_charge_dipole_1d - unmasked.n_to_c_charge_dipole_1d).abs() > 0.25,
            "masking 20 N-half Cys must shift n_to_c_charge_dipole_1d (unmasked={}, masked={})",
            unmasked.n_to_c_charge_dipole_1d,
            fully_masked.n_to_c_charge_dipole_1d
        );
        // When all 20 Cys are masked, sidechain charge is 0 on both halves, leaving only backbone
        // termini: |Q74_N_TERM - Q74_C_TERM| = |0.5573 - (-0.9999)| = 1.56.
        let expected_masked_dipole =
            round_2dp((crate::biophysics::Q74_N_TERM - crate::biophysics::Q74_C_TERM).abs());
        assert_eq!(fully_masked.n_to_c_charge_dipole_1d, expected_masked_dipole);

        // Verify exact charge conservation on a partial mask (`masked = 10` of `20` Cys):
        let mid = seq.len() / 2;
        let n_comp = AaComposition::from_residues(&seq[..mid]);
        let c_comp = AaComposition::from_residues(&seq[mid..]);
        let half_masked = evaluate_isoelectric_buffer_audit_with_masked_cys(&seq, 10);
        let z_n_m = f64::from(n_comp.net_charge_ph74_with_termini(true, false))
            - 0.5 * f64::from(n_comp.cys_count()) * f64::from(crate::biophysics::Q74_CYS);
        let z_c_m = f64::from(c_comp.net_charge_ph74_with_termini(false, true))
            - 0.5 * f64::from(c_comp.cys_count()) * f64::from(crate::biophysics::Q74_CYS);
        let (full_comp_m, _) = AaComposition::from_residues(&seq).without_titratable_cys(10);
        assert!(
            ((z_n_m + z_c_m) - full_comp_m.net_charge_at_ph_f64(7.40)).abs() < 1e-4,
            "Cys-masked half charges must conserve exact total masked charge"
        );
        let expected_half_dipole = ((z_n_m - z_c_m).abs() * 100.0).round() / 100.0;
        assert!(
            (f64::from(half_masked.n_to_c_charge_dipole_1d) - expected_half_dipole).abs() < 1e-4,
            "half-masked dipole {} != expected {expected_half_dipole}",
            half_masked.n_to_c_charge_dipole_1d
        );
        assert_eq!(
            half_masked.in_precipitation_zone,
            half_masked.crashes_1d_at_ph74()
        );
    }

    #[test]
    fn strip_titration_curves_preserves_crashes_1d_at_ph74_and_fails_closed_on_nan() {
        // 1. Populated crashing polypeptide (`pI ~ 7.4` / low `|Z(7.4)|`) stays crashing after stripping curves.
        let crash_seq: Vec<Residue> = b"AAAAAAAAAAAAKDKDKDKDAAAAAAAAAAAA"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut crash_dto = evaluate_isoelectric_buffer_audit(&crash_seq);
        assert!(crash_dto.crashes_1d_at_ph74());
        assert!(!crash_dto.is_empty_slice());
        let before_crash = crash_dto.crashes_1d_at_ph74();
        crash_dto.strip_titration_curves();
        assert!(crash_dto.charge_curve_ph55_95.is_none());
        assert!(!crash_dto.is_empty_slice());
        assert_eq!(crash_dto.crashes_1d_at_ph74(), before_crash);
        assert!(crash_dto.crashes_1d_at_ph74());

        // 2. Populated safe acidic polypeptide stays safe and non-empty after stripping curves.
        let safe_seq: Vec<Residue> = b"DDDDDDDDDDDDAAAAAAAAAAAAAAAAAAAA"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut safe_dto = evaluate_isoelectric_buffer_audit(&safe_seq);
        assert!(!safe_dto.crashes_1d_at_ph74());
        assert!(!safe_dto.is_empty_slice());
        safe_dto.strip_titration_curves();
        assert!(!safe_dto.is_empty_slice());
        assert!(!safe_dto.crashes_1d_at_ph74());

        // 3. Empty slice and Default::default() remain empty and non-crashing before & after stripping.
        let mut empty_dto = evaluate_isoelectric_buffer_audit(&[]);
        assert!(empty_dto.is_empty_slice());
        assert!(!empty_dto.crashes_1d_at_ph74());
        empty_dto.strip_titration_curves();
        assert!(empty_dto.is_empty_slice());
        assert!(!empty_dto.crashes_1d_at_ph74());

        let def_dto = IsoelectricBufferAuditDto::default();
        assert!(def_dto.is_empty_slice());
        assert!(!def_dto.crashes_1d_at_ph74());

        // 4. Corrupted stripped DTO with non-finite active_pi must fail closed (not empty, crashes = true).
        let nan_pi_dto = IsoelectricBufferAuditDto {
            active_pi: f32::NAN,
            ..IsoelectricBufferAuditDto::default()
        };
        assert!(!nan_pi_dto.is_empty_slice());
        assert!(nan_pi_dto.crashes_1d_at_ph74());
    }
}
