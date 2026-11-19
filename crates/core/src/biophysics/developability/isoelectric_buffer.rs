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
/// Isoelectric proximity half-width (`|pH - pI| <= 0.50`) triggering precipitation risk.
pub const ISOELECTRIC_CRASH_PI_MARGIN: f64 = 0.50;
/// Minimum net electrostatic repulsion (`|Z(pH)| >= 1.50`) required to avoid low-charge aggregation.
pub const ISOELECTRIC_CRASH_ABS_Z_FLOOR: f64 = 1.50;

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
fn is_zero_charge_curve(curve: &[f32; 17]) -> bool {
    curve.iter().all(|&z| z.to_bits().trailing_zeros() >= 31)
}

fn shift_17_point_curve_linear(base: &[f32; 17], delta_pi: f64) -> [f32; 17] {
    if is_zero_charge_curve(base) {
        return [0.0; 17];
    }
    core::array::from_fn(|k| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "k in 0..17 fits in u8; clamped pos in 0.0..=16.0 maps into 0..=16 and bounded net charge fits f32"
        )]
        {
            let target_ph = 5.50_f64 + 0.25_f64 * f64::from(k as u8) - delta_pi;
            let pos = ((target_ph - 5.50_f64) / 0.25_f64).clamp(0.0_f64, 16.0_f64);
            let idx = (pos.floor() as usize).min(16);
            let frac = pos - (idx as f64);
            let val = if idx >= 16 || frac == 0.0 {
                f64::from(base[idx])
            } else {
                let z0 = f64::from(base[idx]);
                let z1 = f64::from(base[idx + 1]);
                z0 + frac * (z1 - z0)
            };
            val as f32
        }
    })
}

/// Isoelectric precipitation dead-zone check at standard pH 7.4 with crash-checked Good's alkanesulfonate
/// escape buffer recommendations (`MES`/`MOPS`/`HEPES`/`EPPS`), 17-knot titration curves (`pH 5.50..=9.50`),
/// 1D N-to-C charge dipole asymmetry, and optional 3D `PROPKA-lite` $\text{pI}_{\text{3D}}$ (`RM-116`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize)]
pub struct IsoelectricBufferAuditDto {
    pub in_precipitation_zone: bool,
    pub active_pi: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isoelectric_point_3d: Option<f32>,
    #[serde(skip)]
    pub effective_charge_3d_ph74: Option<f32>,
    pub net_charge_ph74: f32,
    pub charge_mes_ph60: f32,
    pub charge_epps_ph85: f32,
    pub n_to_c_charge_dipole_1d: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_acidic_buffer: Option<&'static str>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_acidic_charge: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_basic_buffer: Option<&'static str>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_basic_charge: Option<f32>,
    pub charge_curve_ph55_95: [f32; 17],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge_curve_3d_ph55_95: Option<[f32; 17]>,
}

impl IsoelectricBufferAuditDto {
    /// Returns `true` iff this audit represents a degenerate zero-length ($L = 0$) polypeptide slice.
    #[inline]
    #[must_use]
    pub fn is_empty_slice(&self) -> bool {
        is_zero_charge_curve(&self.charge_curve_ph55_95)
    }

    /// Evaluates the 1D precipitation predicate at grid index `m` (`pH 6.00..=8.50`, `step = 0.05 pH`).
    #[inline]
    #[must_use]
    pub fn crashes_1d_at_grid(&self, m: usize) -> bool {
        if self.is_empty_slice() {
            return false;
        }
        let ph = ph_at_grid_index(m);
        let z_hat = interpolate_charge_curve_at_grid(&self.charge_curve_ph55_95, m);
        (ph - f64::from(self.active_pi)).abs() <= ISOELECTRIC_CRASH_PI_MARGIN
            || z_hat.abs() < ISOELECTRIC_CRASH_ABS_Z_FLOOR
    }

    /// Evaluates the 3D `PROPKA-lite` precipitation predicate at grid index `m` (`pH 6.00..=8.50`).
    #[inline]
    #[must_use]
    pub fn crashes_3d_at_grid(&self, m: usize) -> bool {
        if self.is_empty_slice() {
            return false;
        }
        let Some(p3) = self.isoelectric_point_3d else {
            return false;
        };
        let ph = ph_at_grid_index(m);
        let low_z = self.charge_curve_3d_ph55_95.as_ref().is_some_and(|c3| {
            interpolate_charge_curve_at_grid(c3, m).abs() < ISOELECTRIC_CRASH_ABS_Z_FLOOR
        });
        (ph - f64::from(p3)).abs() <= ISOELECTRIC_CRASH_PI_MARGIN || low_z
    }

    /// Unified single-chain and complex precipitation predicate at grid index `m` (`m = 28` is `pH 7.40`).
    #[inline]
    #[must_use]
    pub fn crashes_at_grid(&self, m: usize) -> bool {
        self.crashes_1d_at_grid(m) || self.crashes_3d_at_grid(m)
    }

    /// Returns the active (3D-shifted if available, otherwise 1D) interpolated net charge at grid index `m`.
    #[inline]
    #[must_use]
    pub fn active_charge_at_grid_f64(&self, m: usize) -> f64 {
        if let Some(c3) = &self.charge_curve_3d_ph55_95 {
            interpolate_charge_curve_at_grid(c3, m)
        } else {
            interpolate_charge_curve_at_grid(&self.charge_curve_ph55_95, m)
        }
    }

    /// Returns `true` when the 1D sequence baseline falls inside the pH 7.40 precipitation zone
    /// ($|\text{pI}_{1\text{D}} - 7.40| \le 0.50$ or $|\hat{Z}_{1\text{D}}(7.40)| < 1.50$).
    #[inline]
    #[must_use]
    pub fn crashes_1d_at_ph74(&self) -> bool {
        self.crashes_1d_at_grid(PH_GRID_IDX_HEPES_74)
    }

    /// Returns `Some((pi_3d, effective_charge_3d_ph74))` when a 3D `PROPKA-lite` shifted isoelectric point
    /// puts the folded state inside the pH 7.40 precipitation zone
    /// ($|\text{pI}_{3\text{D}} - 7.40| \le 0.50$ or $|\hat{Z}_{3\text{D}}(7.40)| < 1.50$).
    #[inline]
    #[must_use]
    pub fn crashes_3d_at_ph74(&self) -> Option<(f32, Option<f32>)> {
        let p3 = self.isoelectric_point_3d?;
        if self.crashes_3d_at_grid(PH_GRID_IDX_HEPES_74) {
            Some((p3, self.effective_charge_3d_ph74))
        } else {
            None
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

    /// Attaches an optional 3D `PROPKA-lite` isoelectric point (`pi_3d`) and exact per-residue
    /// 17-knot 3D Henderson-Hasselbalch titration curve (`curve_3d`, `pH 5.50..=9.50`), refreshing
    /// `effective_charge_3d_ph74`, `in_precipitation_zone`, and crash-checked escape buffers
    /// (`INV-PROPKA-EXACT-3D-CURVE-1`, `INV-WAVE5-COMPLEX-PH-WINDOW-1`).
    ///
    /// When `pi_3d` is `Some` and `curve_3d` is `None` (standalone scalar callers without 3D
    /// coordinates), falls back to shifting `self.charge_curve_ph55_95` by `pi_3d - active_pi`.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
    )]
    pub fn attach_3d_titration(&mut self, pi_3d: Option<f32>, curve_3d: Option<[f32; 17]>) {
        if self.is_empty_slice() {
            self.isoelectric_point_3d = None;
            self.effective_charge_3d_ph74 = None;
            self.charge_curve_3d_ph55_95 = None;
            self.refresh_precipitation_and_escape_buffers();
            return;
        }
        self.isoelectric_point_3d = pi_3d.map(round_2dp);
        if let Some(p3) = self.isoelectric_point_3d {
            let resolved_curve = curve_3d.unwrap_or_else(|| {
                let delta_pi = f64::from(p3) - f64::from(self.active_pi);
                shift_17_point_curve_linear(&self.charge_curve_ph55_95, delta_pi)
            });
            let z74_3d =
                interpolate_charge_curve_at_grid(&resolved_curve, PH_GRID_IDX_HEPES_74) as f32;
            self.effective_charge_3d_ph74 = Some(round_2dp(z74_3d));
            self.charge_curve_3d_ph55_95 = Some(resolved_curve);
        } else {
            self.effective_charge_3d_ph74 = None;
            self.charge_curve_3d_ph55_95 = None;
        }
        self.refresh_precipitation_and_escape_buffers();
    }

    /// Attaches an optional 3D structure-shifted `PROPKA-lite` isoelectric point (`pi_3d`)
    /// without a precomputed 3D titration curve, synthesizing a shifted 17-knot 3D curve and
    /// refreshing `in_precipitation_zone` and crash-checked escape buffers.
    #[inline]
    pub fn attach_3d_pi(&mut self, pi_3d: Option<f32>) {
        self.attach_3d_titration(pi_3d, None);
    }

    /// Attaches an optional 3D `PROPKA-lite` isoelectric point (`pi_3d`) alongside `mature_residues`,
    /// evaluating exact `f64 -> f32` `charge_curve_3d_ph55_95` and refreshing crash-checked escape buffers
    /// so monomer diagnostics and multimer co-lysis sweeps share bit-exact parity (`INV-WAVE5-COMPLEX-PH-WINDOW-1`).
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
    )]
    pub fn attach_3d_pi_for_residues(&mut self, mature_residues: &[Residue], pi_3d: Option<f32>) {
        if mature_residues.is_empty() || self.is_empty_slice() {
            self.isoelectric_point_3d = None;
            self.effective_charge_3d_ph74 = None;
            self.charge_curve_3d_ph55_95 = None;
            self.refresh_precipitation_and_escape_buffers();
            return;
        }
        self.isoelectric_point_3d = pi_3d.map(round_2dp);
        if let Some(p3) = self.isoelectric_point_3d {
            let comp = AaComposition::from_residues(mature_residues);
            let curve_3d = comp.compute_shifted_charge_curve_ph55_95(self.active_pi, p3);
            let z74_3d = interpolate_charge_curve_at_grid(&curve_3d, PH_GRID_IDX_HEPES_74) as f32;
            self.effective_charge_3d_ph74 = Some(round_2dp(z74_3d));
            self.charge_curve_3d_ph55_95 = Some(curve_3d);
        } else {
            self.effective_charge_3d_ph74 = None;
            self.charge_curve_3d_ph55_95 = None;
        }
        self.refresh_precipitation_and_escape_buffers();
    }
}

/// Evaluates pH 7.40 isoelectric precipitation risk ($|\text{pI} - 7.40| \le 0.50$ or $|\hat{Z}(7.40)| < 1.50$),
/// 17-knot unrounded `f64 -> f32` titration curves (`pH 5.50..=9.50`), N-to-C 1D charge dipole asymmetry,
/// and crash-checked non-chelating Good's alkanesulfonate escape buffers (`MES pH 6.0`/`MOPS pH 6.8` and `EPPS pH 8.5`/`EPPS pH 8.0`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
)]
pub fn evaluate_isoelectric_buffer_audit(mature_residues: &[Residue]) -> IsoelectricBufferAuditDto {
    if mature_residues.is_empty() {
        return IsoelectricBufferAuditDto {
            in_precipitation_zone: false,
            active_pi: 7.0,
            isoelectric_point_3d: None,
            effective_charge_3d_ph74: None,
            net_charge_ph74: 0.0,
            charge_mes_ph60: 0.0,
            charge_epps_ph85: 0.0,
            n_to_c_charge_dipole_1d: 0.0,
            recommended_acidic_buffer: None,
            recommended_acidic_charge: None,
            recommended_basic_buffer: None,
            recommended_basic_charge: None,
            charge_curve_ph55_95: [0.0; 17],
            charge_curve_3d_ph55_95: None,
        };
    }
    let comp = AaComposition::from_residues(mature_residues);
    let pi = round_2dp(comp.isoelectric_point());
    let charge_curve_ph55_95 = comp.compute_charge_curve_ph55_95();
    let z74 = round_2dp(comp.net_charge_at_ph_f64(7.40) as f32);
    let z60 = round_2dp(comp.net_charge_at_ph_f64(6.00) as f32);
    let z85 = round_2dp(comp.net_charge_at_ph_f64(8.50) as f32);

    let n_to_c_charge_dipole_1d = if mature_residues.len() < 10 {
        0.0
    } else {
        let mid = mature_residues.len() / 2;
        let z_n = AaComposition::from_residues(&mature_residues[..mid])
            .net_charge_ph74_with_termini(true, false);
        let z_c = AaComposition::from_residues(&mature_residues[mid..])
            .net_charge_ph74_with_termini(false, true);
        round_2dp((z_n - z_c).abs())
    };

    let mut dto = IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: pi,
        isoelectric_point_3d: None,
        effective_charge_3d_ph74: None,
        net_charge_ph74: z74,
        charge_mes_ph60: z60,
        charge_epps_ph85: z85,
        n_to_c_charge_dipole_1d,
        recommended_acidic_buffer: None,
        recommended_acidic_charge: None,
        recommended_basic_buffer: None,
        recommended_basic_charge: None,
        charge_curve_ph55_95,
        charge_curve_3d_ph55_95: None,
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

    /// Builds a titration input from mature subunit `residues` and optional 3D shifted `pi_3d`.
    #[must_use]
    pub fn from_mature_residues(
        chain_index: usize,
        mature_residues: &[Residue],
        pi_3d: Option<f32>,
    ) -> Self {
        let mut buffer_audit = evaluate_isoelectric_buffer_audit(mature_residues);
        if pi_3d.is_some() {
            buffer_audit.attach_3d_pi_for_residues(mature_residues, pi_3d);
        }
        Self {
            chain_index,
            buffer_audit,
        }
    }

    #[inline]
    #[must_use]
    pub fn active_pi(&self) -> f32 {
        self.buffer_audit
            .isoelectric_point_3d
            .unwrap_or(self.buffer_audit.active_pi)
    }

    #[inline]
    #[must_use]
    pub fn crashes_1d_at_ph74(&self) -> bool {
        self.buffer_audit.crashes_1d_at_ph74()
    }

    #[inline]
    #[must_use]
    pub fn crashes_3d_at_ph74(&self) -> bool {
        self.buffer_audit.crashes_3d_at_ph74().is_some()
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
        if audit.is_empty_slice() {
            continue;
        }
        any_non_empty = true;
        let margin_1d = (ph - f64::from(audit.active_pi)).abs();
        let abs_z_1d = interpolate_charge_curve_at_grid(&audit.charge_curve_ph55_95, m).abs();
        let (margin, abs_z) = if let Some(p3) = audit.isoelectric_point_3d {
            let abs_z_3d = audit
                .charge_curve_3d_ph55_95
                .as_ref()
                .map_or(abs_z_1d, |c3| interpolate_charge_curve_at_grid(c3, m).abs());
            (
                margin_1d.min((ph - f64::from(p3)).abs()),
                abs_z_1d.min(abs_z_3d),
            )
        } else {
            (margin_1d, abs_z_1d)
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
fn select_best_safe_ph_run(
    safe_grid: &[bool; PH_GRID_POINTS],
    min_charges: &[f64; PH_GRID_POINTS],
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
        if width >= MIN_SAFE_PH_WINDOW_POINTS {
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

/// Sweeps candidate lysis/purification buffer pH values across `6.00..=8.50` (`0.05` step, 51 stack points)
/// in exact IEEE-754 `f64` over `[f32; 17]` subunit curves (`subunits.len() >= 2`, `INV-WAVE5-COMPLEX-PH-WINDOW-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded pH in [6.00, 8.50], margins, and net charges fit finite IEEE-754 f32"
)]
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

    let mut safe_grid = [false; PH_GRID_POINTS];
    let mut min_margins = [0.0_f64; PH_GRID_POINTS];
    let mut min_charges = [0.0_f64; PH_GRID_POINTS];
    let mut min_crashed_subunits = crashed_ph74_chains.len();

    for m in 0..PH_GRID_POINTS {
        let (crashed, margin, abs_z) = evaluate_ph_grid_point(subunits, m);
        safe_grid[m] = crashed == 0;
        min_margins[m] = margin;
        min_charges[m] = abs_z;
        if m != PH_GRID_IDX_HEPES_74 {
            min_crashed_subunits = min_crashed_subunits.min(crashed);
        }
    }

    if let Some((start, end)) = select_best_safe_ph_run(&safe_grid, &min_charges) {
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
        ComplexPhWindowEvaluation::JointSafeWindow {
            ph_min,
            ph_max,
            optimal_ph,
            recommended_buffer: recommend_goods_buffer_for_ph(optimal_ph),
            min_margin_ph: round_2dp(min_margins[opt_m] as f32),
            min_abs_charge: round_2dp(min_charges[opt_m] as f32),
            crashed_ph74_chains,
        }
    } else {
        ComplexPhWindowEvaluation::NoJointSafeWindow {
            min_crashed_subunits,
            crashed_ph74_chains,
        }
    }
}
