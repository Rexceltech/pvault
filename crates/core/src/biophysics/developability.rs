//! Wet-Lab Construct Cleavage, Isoelectric Buffer Crash, Coil-Gated Chemical Liability,
//! and Terminal Cap Boundary Evaluators (`pvault_core::biophysics::developability`).

use super::{
    AaComposition, NDegronAuditDto, evaluate_n_degron_audit, scan_terminal_engineering_cassettes,
    signal_peptide_cleavage_pos,
};
use crate::types::{Canonical, Construct, ConstructPos1, ConstructSpan1, FrameProjection, Residue};
use serde::{Deserialize, Serialize};

/// Minimum mature core length (`12 aa`) required before stripping terminal affinity tags or signal peptides.
pub const MIN_MATURE_CORE_LEN: usize = 12;

/// Maximum chemical degradation liability sites reported per chain (`16`).
pub const MAX_CHEMICAL_LIABILITY_SITES: usize = 16;

/// Closed 5-tier severity for construct audit diagnostics (`Option<ConstructDiagnosticSeverity>` is 1 byte,
/// `INV-AUDIT-5TIER-SEVERITY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstructDiagnosticSeverity {
    /// Applicable wet-lab, structural, or evolutionary check that was bypassed because its precondition was not met (`"skipped"`).
    Skipped = 1,
    /// Verified wet-lab, structural, or evolutionary check that passed cleanly (`"pass"`).
    Pass = 2,
    /// Non-blocking biophysical telemetry, buffer hygiene, template availability, or optional upgrade (`"info"`).
    Info = 3,
    /// Actionable wet-lab expression, CMC stability, or folding risk (`"warning"`).
    Warning = 4,
    /// Syntactic or biological blocker contradicting design intent (`"error"`).
    Error = 5,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructDiagnosticSeverity>>() == 1);

impl ConstructDiagnosticSeverity {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Skipped => "skipped",
            Self::Pass => "pass",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Closed 3-tier overall pre-flight status for a construct audit (`Option<ConstructPreFlightStatus>` is 1 byte).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ConstructPreFlightStatus {
    /// Zero errors and zero warnings (`"pass"`).
    #[default]
    Pass = 1,
    /// At least one warning and zero errors (`"warning"`).
    Warning = 2,
    /// At least one error (`"error"`).
    Error = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructPreFlightStatus>>() == 1);

impl ConstructPreFlightStatus {
    #[inline]
    #[must_use]
    pub const fn from_counts(error_count: usize, warning_count: usize) -> Self {
        if error_count > 0 {
            Self::Error
        } else if warning_count > 0 {
            Self::Warning
        } else {
            Self::Pass
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Closed 3-variant expression compartment / design intent (`Option<ConstructCompartmentIntent>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstructCompartmentIntent {
    /// Reducing cytoplasm (e.g., *E. coli* BL21, cytosolic soluble expression).
    #[default]
    Cytosolic = 1,
    /// Oxidizing secretory or periplasmic pathway (e.g., HEK293, CHO, insect, periplasm).
    Secreted = 2,
    /// Detergent, micelle, or nanodisc membrane protein expression.
    Membrane = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructCompartmentIntent>>() == 1);

impl ConstructCompartmentIntent {
    #[inline]
    #[must_use]
    pub fn parse_str(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s)
                if s.eq_ignore_ascii_case("secreted")
                    || s.eq_ignore_ascii_case("extracellular")
                    || s.eq_ignore_ascii_case("periplasmic") =>
            {
                Self::Secreted
            }
            Some(s)
                if s.eq_ignore_ascii_case("membrane")
                    || s.eq_ignore_ascii_case("transmembrane")
                    || s.eq_ignore_ascii_case("detergent") =>
            {
                Self::Membrane
            }
            _ => Self::Cytosolic,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cytosolic => "cytosolic",
            Self::Secreted => "secreted",
            Self::Membrane => "membrane",
        }
    }
}

/// Closed 9-variant category for construct audit diagnostic rows (`Option<ConstructDiagnosticCategory>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstructDiagnosticCategory {
    InputValidation = 1,
    CleavageAndTermini = 2,
    TopologyAndIntent = 3,
    BufferAndIsoelectric = 4,
    ChemicalLiability = 5,
    SurfaceAndDisulfide = 6,
    EvolutionaryEpistasis = 7,
    MultimerCoEvolution = 8,
    StructuralNovelty = 9,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructDiagnosticCategory>>() == 1);

impl ConstructDiagnosticCategory {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputValidation => "input_validation",
            Self::CleavageAndTermini => "cleavage_and_termini",
            Self::TopologyAndIntent => "topology_and_intent",
            Self::BufferAndIsoelectric => "buffer_and_isoelectric",
            Self::ChemicalLiability => "chemical_liability",
            Self::SurfaceAndDisulfide => "surface_and_disulfide",
            Self::EvolutionaryEpistasis => "evolutionary_epistasis",
            Self::MultimerCoEvolution => "multimer_co_evolution",
            Self::StructuralNovelty => "structural_novelty",
        }
    }
}

/// Pre-cleavage (tagged/expressed) vs. post-cleavage (mature) biophysical and N-degron dual audit.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CleavageMatureProfileDto {
    pub detected_tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protease_site: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_core_span: Option<ConstructSpan1>,
    pub expressed_len: u16,
    pub expressed_mw_da: f32,
    pub expressed_pi: f32,
    pub expressed_charge_ph74: f32,
    pub expressed_a280_molar: u32,
    pub mature_len: u16,
    pub mature_mw_da: f32,
    pub mature_pi: f32,
    pub mature_charge_ph74: f32,
    pub mature_a280_molar: u32,
    pub neo_n_terminus: char,
    pub nt_pyroglutamate_risk: bool,
    pub mature_n_degron: NDegronAuditDto,
}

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

    /// Attaches an optional 3D structure-shifted `PROPKA-lite` isoelectric point (`pi_3d`)
    /// without mature residue titration context, synthesizing a shifted 17-knot 3D curve and
    /// refreshing `in_precipitation_zone` and crash-checked escape buffers.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
    )]
    pub fn attach_3d_pi(&mut self, pi_3d: Option<f32>) {
        if self.is_empty_slice() {
            self.isoelectric_point_3d = None;
            self.effective_charge_3d_ph74 = None;
            self.charge_curve_3d_ph55_95 = None;
            self.refresh_precipitation_and_escape_buffers();
            return;
        }
        self.isoelectric_point_3d = pi_3d.map(round_2dp);
        if let Some(p3) = self.isoelectric_point_3d {
            let delta_pi = f64::from(p3) - f64::from(self.active_pi);
            let curve_3d = shift_17_point_curve_linear(&self.charge_curve_ph55_95, delta_pi);
            let z74_3d = interpolate_charge_curve_at_grid(&curve_3d, PH_GRID_IDX_HEPES_74) as f32;
            self.effective_charge_3d_ph74 = Some(round_2dp(z74_3d));
            self.charge_curve_3d_ph55_95 = Some(curve_3d);
        } else {
            self.effective_charge_3d_ph74 = None;
            self.charge_curve_3d_ph55_95 = None;
        }
        self.refresh_precipitation_and_escape_buffers();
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

/// Robinson & Robinson (*PNAS* 2001) empirical $\text{Asn-Xaa}$ deamidation half-lives $t_{1/2}$ (in days)
/// at $\text{pH } 7.4$, $37^\circ\text{C}$ in unstructured pentapeptides (`Gly-Xaa-Asn-Yaa-Gly`),
/// indexed by canonical `Residue` (`0..20`, `A..=Y`, `80 B` in `.rodata`, `RM-116`).
pub const ROBINSON_ASN_XAA_HALF_LIFE_DAYS: [f32; 20] = [
    22.5,  // A (0): Asn-Ala
    14.0,  // C (1): Asn-Cys
    32.0,  // D (2): Asn-Asp
    38.0,  // E (3): Asn-Glu
    62.0,  // F (4): Asn-Phe
    1.15,  // G (5): Asn-Gly (fastest succinimide ring closure)
    9.8,   // H (6): Asn-His (imidazole general-base catalysis)
    295.0, // I (7): Asn-Ile (beta-branched steric shield)
    56.0,  // K (8): Asn-Lys
    118.0, // L (9): Asn-Leu
    52.0,  // M (10): Asn-Met
    36.0,  // N (11): Asn-Asn
    450.0, // P (12): Asn-Pro (lacks backbone amide NH)
    58.0,  // Q (13): Asn-Gln
    44.0,  // R (14): Asn-Arg
    15.8,  // S (15): Asn-Ser (beta-hydroxyl nucleophilic assistance)
    47.0,  // T (16): Asn-Thr
    245.0, // V (17): Asn-Val (beta-branched steric shield)
    84.0,  // W (18): Asn-Trp
    74.0,  // Y (19): Asn-Tyr
];

/// Coil/exposure-gated chemical degradation hotspot (`Asn-Xaa` deamidation, `Asp-Xaa` isomerization, `DP` acid cleavage)
/// with Robinson & Robinson (*PNAS* 2001) quantitative half-life estimation at pH 7.4, 37°C (`RM-116`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChemicalDegradationSiteDto {
    pub pos_1based: ConstructPos1,
    pub motif: String,
    pub mechanism: &'static str,
    pub local_coil_score: f32,
    pub solvent_exposed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_half_life_days_ph74_37c: Option<f32>,
}

/// Multi-domain fusion linker geometry, protease susceptibility, and 3D Euclidean strain audit (`RM-116`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterDomainLinkerAuditDto {
    pub span: ConstructSpan1,
    pub sequence: String,
    pub linker_class: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protease_liability: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_to_end_distance_a: Option<f32>,
    pub is_geometrically_strained: bool,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum TerminalCapDefectLocus {
    #[default]
    None = 0,
    NTerminus = 1,
    CTerminus = 2,
    BothTermini = 3,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum TerminalCapNoteKind {
    #[default]
    None = 0,
    UncleavedSpAndProline = 1,
    UncleavedSp = 2,
    CProlineOverhang = 3,
    GenericCapOrOverhang = 4,
}

/// N/C-terminal boundary secondary-structure cap & hydrophobic overhang check.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalBoundaryCapAuditDto {
    pub cuts_structured_element: bool,
    pub hydrophobic_overhang: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapped_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_note: Option<String>,
    #[serde(skip)]
    defect_locus: TerminalCapDefectLocus,
    #[serde(skip)]
    note_kind: TerminalCapNoteKind,
    #[serde(skip)]
    eval_start_1based: u16,
    #[serde(skip)]
    eval_end_1based: u16,
}

impl TerminalBoundaryCapAuditDto {
    #[inline]
    #[must_use]
    pub const fn has_cap_defect(&self) -> bool {
        self.cuts_structured_element || self.hydrophobic_overhang
    }

    /// Atomically updates `snapped_span` and `boundary_note`
    /// (`INV-BOUNDARY-CAP-UNIFIED-SNAP-1`) so prose and remediation bounds never diverge.
    pub fn retarget_snap_bounds(&mut self, start_1based: u16, end_1based: u16) {
        self.snapped_span = ConstructSpan1::from_raw_1based(start_1based, end_1based);
        if self.has_cap_defect() {
            let kind = if self.note_kind == TerminalCapNoteKind::None {
                TerminalCapNoteKind::GenericCapOrOverhang
            } else {
                self.note_kind
            };
            self.boundary_note = format_terminal_boundary_note_from_kind(
                kind,
                usize::from(self.eval_start_1based.max(1)),
                usize::from(self.eval_end_1based.max(1)),
                usize::from(start_1based),
                usize::from(end_1based),
            );
        }
    }

    /// Returns `true` when `snapped_span` forms a valid, non-noop trim relative to
    /// the evaluated bounds (`fallback_eval_start..=fallback_eval_end`).
    #[inline]
    #[must_use]
    pub fn has_actionable_snap(&self, fallback_eval_start: u16, fallback_eval_end: u16) -> bool {
        let Some(snapped) = self.snapped_span.filter(|_| self.has_cap_defect()) else {
            return false;
        };
        let eval_s = if self.eval_start_1based > 0 {
            self.eval_start_1based
        } else {
            fallback_eval_start.max(1)
        };
        let eval_e = if self.eval_end_1based > 0 {
            self.eval_end_1based
        } else {
            fallback_eval_end.max(eval_s)
        };
        snapped.start_1based() != eval_s || snapped.end_1based() != eval_e
    }

    /// Returns the valid closed 1-based offending span (`ConstructSpan1`,
    /// `INV-DIAG-OFFENDING-SPAN-1`) for `TERMINAL_BOUNDARY_CAP` diagnostics.
    #[inline]
    #[must_use]
    pub fn offending_span(
        &self,
        fallback_eval_start: u16,
        fallback_eval_end: u16,
    ) -> Option<ConstructSpan1> {
        if !self.has_cap_defect() {
            return None;
        }
        let eval_s = if self.eval_start_1based > 0 {
            self.eval_start_1based
        } else {
            fallback_eval_start.max(1)
        };
        let eval_e = if self.eval_end_1based > 0 {
            self.eval_end_1based.max(eval_s)
        } else {
            fallback_eval_end.max(eval_s)
        };
        let snapped_s = self.snapped_span.map_or(eval_s, |s| s.start_1based());
        let snapped_e = self.snapped_span.map_or(eval_e, |s| s.end_1based());
        let locus = if self.defect_locus == TerminalCapDefectLocus::None {
            match (snapped_s > eval_s, snapped_e < eval_e) {
                (true, false) => TerminalCapDefectLocus::NTerminus,
                (false, true) => TerminalCapDefectLocus::CTerminus,
                _ => TerminalCapDefectLocus::BothTermini,
            }
        } else {
            self.defect_locus
        };
        let [s, e] = match locus {
            TerminalCapDefectLocus::BothTermini | TerminalCapDefectLocus::None => [eval_s, eval_e],
            TerminalCapDefectLocus::NTerminus => {
                if snapped_s > eval_s {
                    [eval_s, (snapped_s - 1).min(eval_e)]
                } else {
                    [eval_s, eval_s.saturating_add(1).min(eval_e)]
                }
            }
            TerminalCapDefectLocus::CTerminus => {
                if snapped_e < eval_e {
                    [(snapped_e + 1).max(eval_s), eval_e]
                } else {
                    [eval_e.saturating_sub(1).max(eval_s), eval_e]
                }
            }
        };
        ConstructSpan1::from_raw_1based(s, e)
    }
}

#[inline]
fn compute_molar_extinction_280(comp: &AaComposition, intent: ConstructCompartmentIntent) -> u32 {
    if intent == ConstructCompartmentIntent::Cytosolic {
        comp.extinction_coeff_280_reduced()
    } else {
        comp.extinction_coeff_280_oxidized()
    }
}

#[inline]
fn round_2dp(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn format_combined_protease_site(
    n_prot: Option<&'static str>,
    c_prot: Option<&'static str>,
) -> Option<String> {
    match (n_prot, c_prot) {
        (Some(n), Some(c)) => Some(format!("{n} + C-term {c}")),
        (Some(n), None) => Some(n.to_owned()),
        (None, Some(c)) => Some(format!("C-term {c}")),
        (None, None) => None,
    }
}

/// Evaluates the expressed construct (`1..=expressed_len`), the physically produced mature
/// polypeptide (`mature_span`), and the tag-free biological target
/// insert (`target_core_span`, `MIN_MATURE_CORE_LEN = 12`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices and lengths are explicitly clamped to <= u16::MAX"
)]
pub fn evaluate_cleavage_and_mature_profile(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
) -> CleavageMatureProfileDto {
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len == 0 {
        return CleavageMatureProfileDto {
            neo_n_terminus: '-',
            mature_n_degron: evaluate_n_degron_audit(&[]),
            ..CleavageMatureProfileDto::default()
        };
    }

    let slice = &residues[..seq_len];
    let outer_sp = polypeptide
        .subslice(0..seq_len)
        .and_then(signal_peptide_cleavage_pos);
    let cassette = scan_terminal_engineering_cassettes(slice, outer_sp);
    let mut detected_tags = cassette.detected_tags;

    let secreted_sp = outer_sp.filter(|&sp| {
        matches!(
            intent,
            ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
        ) && seq_len.saturating_sub(usize::from(sp)) >= MIN_MATURE_CORE_LEN
    });
    if let Some(sp_end) = secreted_sp {
        detected_tags.insert(0, format!("Signal peptide (1..{sp_end})"));
    }

    let (mature_start, cleavage_pos_1based, n_prot_label) = match (cassette.n_protease, secreted_sp)
    {
        (Some(np), sp_opt) if sp_opt.is_none_or(|sp| np.scissile_cut >= usize::from(sp)) => (
            np.scissile_cut,
            Some(np.scissile_cut as u16),
            Some(np.label),
        ),
        (_, Some(sp_end)) => (
            usize::from(sp_end),
            Some(sp_end),
            Some("Signal peptidase I"),
        ),
        _ => (0usize, None, None),
    };

    let (mature_end, c_cleavage_pos_1based, c_prot_label) = if let Some(cp) = cassette.c_protease
        && cp.scissile_cut >= mature_start + MIN_MATURE_CORE_LEN
        && cp.scissile_cut < seq_len
    {
        (
            cp.scissile_cut,
            Some(cp.scissile_cut as u16),
            Some(cp.label),
        )
    } else {
        (seq_len, None, None)
    };

    let protease_site = format_combined_protease_site(n_prot_label, c_prot_label);

    let mut core_s0 = cassette.n_synthetic_end.max(mature_start);
    let mut core_e0 = cassette.c_synthetic_start.min(mature_end);
    let min_core = MIN_MATURE_CORE_LEN.min(mature_end.saturating_sub(mature_start));
    if core_e0.saturating_sub(core_s0) < min_core {
        core_s0 = mature_start;
        core_e0 = mature_end;
    }

    let expressed_comp = AaComposition::from_residues(slice);
    let mature_slice = &slice[mature_start..mature_end];
    let mature_comp = AaComposition::from_residues(mature_slice);
    let neo_n = mature_slice.first().map_or('-', |r| r.to_char());
    let was_n_cleaved = cleavage_pos_1based.is_some();
    let nt_pyroglutamate_risk = was_n_cleaved && matches!(neo_n, 'Q' | 'E');

    CleavageMatureProfileDto {
        detected_tags,
        protease_site,
        cleavage_pos: cleavage_pos_1based.and_then(ConstructPos1::new),
        c_cleavage_pos: c_cleavage_pos_1based.and_then(ConstructPos1::new),
        mature_span: ConstructSpan1::from_raw_1based((mature_start + 1) as u16, mature_end as u16),
        target_core_span: ConstructSpan1::from_raw_1based((core_s0 + 1) as u16, core_e0 as u16),
        expressed_len: seq_len as u16,
        expressed_mw_da: round_2dp(expressed_comp.molecular_weight_da()),
        expressed_pi: round_2dp(expressed_comp.isoelectric_point()),
        expressed_charge_ph74: round_2dp(expressed_comp.net_charge_ph74()),
        expressed_a280_molar: compute_molar_extinction_280(&expressed_comp, intent),
        mature_len: mature_slice.len() as u16,
        mature_mw_da: round_2dp(mature_comp.molecular_weight_da()),
        mature_pi: round_2dp(mature_comp.isoelectric_point()),
        mature_charge_ph74: round_2dp(mature_comp.net_charge_ph74()),
        mature_a280_molar: compute_molar_extinction_280(&mature_comp, intent),
        neo_n_terminus: neo_n,
        nt_pyroglutamate_risk,
        mature_n_degron: evaluate_n_degron_audit(mature_slice),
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

/// Chou-Fasman coil/turn propensity weight (scaled $\times 100$) indexed by canonical `Residue` (`0..20`).
const COIL_TURN_PROPENSITY_X100: [u16; 20] = [
    66,  // A
    119, // C
    146, // D
    74,  // E
    60,  // F
    156, // G
    95,  // H
    47,  // I
    101, // K
    59,  // L
    60,  // M
    156, // N
    152, // P
    98,  // Q
    95,  // R
    143, // S
    96,  // T
    50,  // V
    96,  // W
    114, // Y
];

#[inline]
fn local_coil_score_7aa(residues: &[Residue], center_idx: usize) -> f32 {
    let lo = center_idx.saturating_sub(3);
    let hi = (center_idx + 3).min(residues.len().saturating_sub(1));
    if lo > hi {
        return 1.0;
    }
    let mut sum = 0u32;
    let mut count = 0u32;
    for &r in &residues[lo..=hi] {
        let idx = r.as_usize();
        let w = if idx < 20 {
            u32::from(COIL_TURN_PROPENSITY_X100[idx])
        } else {
            100
        };
        sum += w;
        count += 1;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "sum <= 1200 and count <= 7 fit exactly in f32"
    )]
    {
        round_2dp((sum as f32) / ((count * 100) as f32))
    }
}

#[inline]
fn estimate_robinson_half_life_days(
    r0: Residue,
    r1: Residue,
    coil_score: f32,
    is_exposed: bool,
    in_3d_secondary_struct: bool,
    hse_up: Option<u8>,
) -> Option<(&'static str, Option<f32>)> {
    if r0 == Residue::D && r1 == Residue::P {
        return Some(("Acid-labile Asp-Pro peptide bond cleavage", None));
    }
    if !matches!(r0, Residue::N | Residue::D) || r1 == Residue::P {
        return None;
    }
    let base_days = ROBINSON_ASN_XAA_HALF_LIFE_DAYS
        .get(r1.as_usize())
        .copied()
        .unwrap_or(45.0);
    let iso_mult = if r0 == Residue::D { 3.20 } else { 1.0 };
    let coil_norm = (coil_score / 1.28).clamp(0.0, 1.0);
    let f_conf = (2.20 * (1.0 - coil_norm)).exp();
    let f_ss_3d = if in_3d_secondary_struct { 10.0 } else { 1.0 };
    let f_burial = if !is_exposed {
        8.0
    } else if let Some(up) = hse_up
        && up >= 10
    {
        let clamped_up = f32::from(up.min(16));
        let ratio = 20.0 / (20.0 - clamped_up);
        ratio * ratio
    } else {
        1.0
    };
    let t_half = round_2dp(base_days * iso_mult * f_conf * f_ss_3d * f_burial);
    if t_half > 35.0 && !matches!((r0, r1), (Residue::N | Residue::D, Residue::G | Residue::S)) {
        return None;
    }
    let mech = match (r0, r1) {
        (Residue::N, Residue::G) => "Asn deamidation (fast succinimide hotspot)",
        (Residue::N, Residue::H) => "Asn deamidation (His imidazole general-base catalysis)",
        (Residue::N, Residue::S) => "Asn deamidation (polar Ser catalysis)",
        (Residue::N, _) => "Asn deamidation (Robinson sequence-modulated succinimide)",
        (Residue::D, Residue::G) => "Asp isomerization (isoAsp succinimide hotspot)",
        _ => "Asp isomerization (Robinson sequence-modulated isoAsp)",
    };
    Some((mech, Some(t_half)))
}

/// Scans `residues` for chemical degradation hotspots (`Asn-Xaa` deamidation, `Asp-Xaa` isomerization,
/// `DP` acid cleavage) gated by local coil/turn propensity ($\ge 1.08$), optional 3D solvent exposure,
/// and Robinson & Robinson (*PNAS* 2001) quantitative half-life estimation (`RM-116`).
#[must_use]
pub fn scan_coil_gated_chemical_liabilities(
    residues: &[Residue],
    exposed_mask: Option<&[bool]>,
) -> Vec<ChemicalDegradationSiteDto> {
    scan_coil_gated_chemical_liabilities_with_3d(residues, exposed_mask, None, None)
}

/// Scans `residues` for chemical degradation hotspots (`Asn-Xaa` deamidation, `Asp-Xaa` isomerization,
/// `DP` acid cleavage) incorporating 3D $\alpha$-helix / paired $\beta$-sheet secondary-structure
/// protection ($10\times$ multiplier) and continuous $\text{HSE}_{\text{up}}$ burial scaling
/// (`INV-DEAMIDATION-3D-PROTECTION-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Residue index is clamped to u16::MAX"
)]
pub fn scan_coil_gated_chemical_liabilities_with_3d(
    residues: &[Residue],
    exposed_mask: Option<&[bool]>,
    structured_3d_core_mask: Option<&[bool]>,
    hse_up_per_residue: Option<&[u8]>,
) -> Vec<ChemicalDegradationSiteDto> {
    let len = residues.len().min(usize::from(u16::MAX));
    if len < 2 {
        return Vec::new();
    }
    let mut sites = Vec::new();
    for i in 0..(len - 1) {
        let coil_score = local_coil_score_7aa(residues, i);
        if coil_score < 1.08 {
            continue;
        }
        let is_exposed = exposed_mask.is_none_or(|mask| {
            mask.get(i).copied().unwrap_or(true) || mask.get(i + 1).copied().unwrap_or(true)
        });
        if !is_exposed {
            continue;
        }
        let in_3d_ss = structured_3d_core_mask.is_some_and(|mask| {
            mask.get(i).copied().unwrap_or(false) || mask.get(i + 1).copied().unwrap_or(false)
        });
        let hse_up = hse_up_per_residue.and_then(|s| s.get(i).copied());
        let r0 = residues[i];
        let r1 = residues[i + 1];
        let Some((mech, half_life)) =
            estimate_robinson_half_life_days(r0, r1, coil_score, is_exposed, in_3d_ss, hse_up)
        else {
            continue;
        };
        if half_life.is_some_and(|t| t > 35.0) {
            continue;
        }
        let Some(pos_1based) = ConstructPos1::new((i + 1) as u16) else {
            continue;
        };
        sites.push(ChemicalDegradationSiteDto {
            pos_1based,
            motif: format!("{}{}", r0.to_char(), r1.to_char()),
            mechanism: mech,
            local_coil_score: coil_score,
            solvent_exposed: is_exposed,
            estimated_half_life_days_ph74_37c: half_life,
        });
        if sites.len() >= MAX_CHEMICAL_LIABILITY_SITES {
            break;
        }
    }
    sites
}

#[inline]
const fn is_coiled_coil_core_hydrophobic(r: Residue) -> bool {
    matches!(
        r,
        Residue::I | Residue::L | Residue::V | Residue::M | Residue::F | Residue::Y
    )
}

/// Identifies 1D Lupas/Harbury coiled-coil heptad repeat (`a-b-c-d-e-f-g`) windows (`>= 21 aa`)
/// and marks hydrophobic `a` and `d` core register positions (`I, L, V, M, F, Y`) in `mask` as `true`
/// so oligomerization interfaces are protected from `SAP-8Å` warnings and `PROSS`/`SERp` mutations (`RM-116`).
pub fn mark_coiled_coil_heptad_core_mask(residues: &[Residue], mask: &mut [bool]) {
    const WINDOW: usize = 21;
    let n = residues.len().min(mask.len());
    if n < WINDOW {
        return;
    }
    for start in 0..=(n - WINDOW) {
        let win = &residues[start..(start + WINDOW)];
        if win.contains(&Residue::P) {
            continue;
        }
        let charged_cnt = win
            .iter()
            .filter(|&&r| matches!(r, Residue::K | Residue::R | Residue::E | Residue::D))
            .count();
        if charged_cnt < 5 {
            continue;
        }
        let mut best_phase = None;
        let mut best_ad_hydro = 0usize;
        for phase in 0..7 {
            let mut ad_hydro = 0usize;
            for (offset, &res) in win.iter().enumerate() {
                let reg = (offset + phase) % 7;
                if (reg == 0 || reg == 3) && is_coiled_coil_core_hydrophobic(res) {
                    ad_hydro += 1;
                }
            }
            if ad_hydro >= 4 && ad_hydro > best_ad_hydro {
                best_ad_hydro = ad_hydro;
                best_phase = Some(phase);
            }
        }
        if let Some(phase) = best_phase {
            for (offset, &res) in win.iter().enumerate() {
                let reg = (offset + phase) % 7;
                if (reg == 0 || reg == 3) && is_coiled_coil_core_hydrophobic(res) {
                    mask[start + offset] = true;
                }
            }
        }
    }
}

const SYNTHETIC_LINKER_MOTIFS: [(&str, &[Residue]); 5] = [
    (
        "flexible_gs",
        &[Residue::G, Residue::G, Residue::G, Residue::G, Residue::S],
    ),
    (
        "rigid_helical_eaaak",
        &[Residue::E, Residue::A, Residue::A, Residue::A, Residue::K],
    ),
    (
        "flexible_gs",
        &[
            Residue::G,
            Residue::S,
            Residue::A,
            Residue::G,
            Residue::S,
            Residue::A,
        ],
    ),
    (
        "rigid_proline_papap",
        &[Residue::P, Residue::A, Residue::P, Residue::A, Residue::P],
    ),
    (
        "flexible_gs",
        &[
            Residue::K,
            Residue::E,
            Residue::S,
            Residue::G,
            Residue::S,
            Residue::V,
            Residue::S,
            Residue::S,
            Residue::E,
            Residue::Q,
            Residue::L,
            Residue::A,
            Residue::Q,
            Residue::F,
            Residue::R,
            Residue::S,
            Residue::L,
            Residue::D,
        ],
    ),
];

fn detect_linker_protease_liability(slice: &[Residue]) -> Option<String> {
    for i in 0..slice.len() {
        if i + 3 < slice.len()
            && slice[i] == Residue::R
            && matches!(slice[i + 2], Residue::K | Residue::R)
            && slice[i + 3] == Residue::R
        {
            return Some("Furin/Kex2 endoprotease cleavage site (R-X-K/R-R)".to_owned());
        }
        if i + 1 < slice.len()
            && matches!(
                (slice[i], slice[i + 1]),
                (Residue::R | Residue::K, Residue::R | Residue::K)
            )
        {
            return Some(format!(
                "Dibasic OmpT/Kex2 protease susceptibility ({}{})",
                slice[i].to_char(),
                slice[i + 1].to_char()
            ));
        }
    }
    None
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Linker coordinates and 1-based spans fit in u16 and f32"
)]
fn build_linker_audit_entry_resolved_anchors(
    residues: &[Residue],
    start_0: usize,
    end_0_excl: usize,
    base_class: &str,
    anchor_ca_pair: Option<([f32; 3], [f32; 3])>,
) -> Option<InterDomainLinkerAuditDto> {
    let slice = &residues[start_0..end_0_excl];
    let seq_str: String = slice.iter().map(|r| r.to_char()).collect();
    let comp = AaComposition::from_residues(slice);
    let linker_class = if slice.len() >= 8 && comp.gravy() > 0.50 {
        "hydrophobic_collapse_risk".to_owned()
    } else {
        base_class.to_owned()
    };
    let protease_liability = detect_linker_protease_liability(slice);
    let end_to_end_distance_a = anchor_ca_pair.map(|(ca_a, ca_b)| {
        let dx = ca_b[0] - ca_a[0];
        let dy = ca_b[1] - ca_a[1];
        let dz = ca_b[2] - ca_a[2];
        round_2dp((dx * dx + dy * dy + dz * dz).sqrt())
    });
    let max_relaxed_reach = 3.20 * (slice.len() as f32);
    let is_geometrically_strained =
        end_to_end_distance_a.is_some_and(|dist| dist > max_relaxed_reach);

    let span = ConstructSpan1::from_raw_1based((start_0 + 1) as u16, end_0_excl as u16)?;
    Some(InterDomainLinkerAuditDto {
        span,
        sequence: seq_str,
        linker_class,
        protease_liability,
        end_to_end_distance_a,
        is_geometrically_strained,
    })
}

#[inline]
fn resolve_dense_anchor_pair(
    ca_coords: Option<&[[f32; 3]]>,
    anchor_a: usize,
    anchor_b: usize,
) -> Option<([f32; 3], [f32; 3])> {
    let coords = ca_coords?;
    Some((*coords.get(anchor_a)?, *coords.get(anchor_b)?))
}

#[inline]
fn resolve_optional_anchor_pair(
    ca_coords: Option<&[Option<[f32; 3]>]>,
    anchor_a: usize,
    anchor_b: usize,
) -> Option<([f32; 3], [f32; 3])> {
    let coords = ca_coords?;
    Some(((*coords.get(anchor_a)?)?, (*coords.get(anchor_b)?)?))
}

fn scan_inter_domain_linkers_with_anchor_lookup<F>(
    residues: &[Residue],
    domain_spans: &[ConstructSpan1],
    lookup_anchors: F,
) -> Vec<InterDomainLinkerAuditDto>
where
    F: Fn(usize, usize) -> Option<([f32; 3], [f32; 3])>,
{
    let n = residues.len().min(usize::from(u16::MAX));
    if n < 10 {
        return Vec::new();
    }
    let mut results = Vec::new();

    if domain_spans.len() >= 2 {
        let mut sorted_spans = domain_spans.to_vec();
        sorted_spans.sort_unstable();
        for pair in sorted_spans.windows(2) {
            let prev_end_1 = usize::from(pair[0].end_1based());
            let next_start_1 = usize::from(pair[1].start_1based());
            if next_start_1 > prev_end_1 + 1 {
                let gap_start_0 = prev_end_1.min(n);
                let gap_end_0 = next_start_1.saturating_sub(1).min(n);
                let gap_len = gap_end_0.saturating_sub(gap_start_0);
                if (4..=60).contains(&gap_len) {
                    let anchor_a = gap_start_0.saturating_sub(1);
                    let anchor_b = gap_end_0.min(n.saturating_sub(1));
                    if let Some(entry) = build_linker_audit_entry_resolved_anchors(
                        residues,
                        gap_start_0,
                        gap_end_0,
                        "natural_interdomain",
                        lookup_anchors(anchor_a, anchor_b),
                    ) {
                        results.push(entry);
                    }
                }
            }
        }
    }

    let mut idx = 4usize;
    while idx + 5 <= n.saturating_sub(4) {
        let mut matched: Option<(&str, usize)> = None;
        for (cls, motif) in SYNTHETIC_LINKER_MOTIFS {
            if residues[idx..].starts_with(motif) {
                let mut end_idx = idx + motif.len();
                while end_idx + motif.len() <= n && residues[end_idx..].starts_with(motif) {
                    end_idx += motif.len();
                }
                matched = Some((cls, end_idx));
                break;
            }
        }
        if let Some((cls, mut end_idx)) = matched {
            while end_idx < n.saturating_sub(2)
                && matches!(
                    residues[end_idx],
                    Residue::R | Residue::K | Residue::G | Residue::S
                )
                && end_idx.saturating_sub(idx) < 35
            {
                end_idx += 1;
            }
            let start_1 = u16::try_from(idx + 1).unwrap_or(u16::MAX);
            let end_1 = u16::try_from(end_idx).unwrap_or(u16::MAX);
            if let Some(cand_span) = ConstructSpan1::from_raw_1based(start_1, end_1)
                && !results.iter().any(|r| r.span.overlaps(cand_span))
            {
                let anchor_a = idx.saturating_sub(1);
                let anchor_b = end_idx.min(n.saturating_sub(1));
                if let Some(entry) = build_linker_audit_entry_resolved_anchors(
                    residues,
                    idx,
                    end_idx,
                    cls,
                    lookup_anchors(anchor_a, anchor_b),
                ) {
                    results.push(entry);
                }
            }
            idx = end_idx;
        } else {
            idx += 1;
        }
    }

    results
}

/// Scans `residues` and optional multi-domain `domain_spans` + dense 3D `ca_coords` for synthetic
/// fusion linkers (`GGGGS`, `EAAAK`, `GSAGSA`, `PAPAP`) and natural inter-domain connectors (`4..=60 aa`),
/// auditing protease cleavage liabilities, hydrophobic collapse, and 3D Euclidean distance strain (`RM-116`).
#[must_use]
pub fn audit_inter_domain_linkers(
    residues: &[Residue],
    domain_spans: &[ConstructSpan1],
    ca_coords: Option<&[[f32; 3]]>,
) -> Vec<InterDomainLinkerAuditDto> {
    scan_inter_domain_linkers_with_anchor_lookup(residues, domain_spans, |a, b| {
        resolve_dense_anchor_pair(ca_coords, a, b)
    })
}

/// Scans `residues` and optional multi-domain `domain_spans` + per-residue optional `ca_coords`
/// (`None` on unmodeled terminal tags/loops, `Some([x, y, z])` on resolved 3D core residues) so 3D linker
/// Euclidean strain remains active across tagged constructs without fabricating `[0.0, 0.0, 0.0]` (`[CRITICAL-5]`).
#[must_use]
pub fn audit_inter_domain_linkers_with_optional_ca(
    residues: &[Residue],
    domain_spans: &[ConstructSpan1],
    ca_coords: Option<&[Option<[f32; 3]>]>,
) -> Vec<InterDomainLinkerAuditDto> {
    scan_inter_domain_linkers_with_anchor_lookup(residues, domain_spans, |a, b| {
        resolve_optional_anchor_pair(ca_coords, a, b)
    })
}

#[inline]
const fn is_bulky_hydrophobic(r: Residue) -> bool {
    matches!(
        r,
        Residue::L | Residue::I | Residue::V | Residue::F | Residue::W | Residue::Y | Residue::M
    )
}

#[inline]
const fn is_structured_helix_or_sheet_former(r: Residue) -> bool {
    matches!(
        r,
        Residue::A
            | Residue::L
            | Residue::I
            | Residue::V
            | Residue::F
            | Residue::W
            | Residue::Y
            | Residue::M
    )
}

fn classify_terminal_boundary_note_kind(
    has_uncleaved_sp: bool,
    c_proline_overhang: bool,
    has_hydro_or_ss_defect: bool,
) -> TerminalCapNoteKind {
    if has_uncleaved_sp && c_proline_overhang {
        TerminalCapNoteKind::UncleavedSpAndProline
    } else if has_uncleaved_sp {
        TerminalCapNoteKind::UncleavedSp
    } else if c_proline_overhang {
        TerminalCapNoteKind::CProlineOverhang
    } else if has_hydro_or_ss_defect {
        TerminalCapNoteKind::GenericCapOrOverhang
    } else {
        TerminalCapNoteKind::None
    }
}

fn format_terminal_boundary_note_from_kind(
    kind: TerminalCapNoteKind,
    eval_s_1based: usize,
    eval_e_1based: usize,
    snapped_s_1based: usize,
    snapped_e_1based: usize,
) -> Option<String> {
    let prefix = match kind {
        TerminalCapNoteKind::None => return None,
        TerminalCapNoteKind::UncleavedSpAndProline => {
            "Terminal boundaries retain an uncleaved N-terminal signal peptide leader and C-terminal proline-rich overhang"
        }
        TerminalCapNoteKind::UncleavedSp => {
            "N-terminal boundary retains an uncleaved hydrophobic signal peptide leader"
        }
        TerminalCapNoteKind::CProlineOverhang => {
            "C-terminal boundary exposes a proline-rich disordered tail overhang"
        }
        TerminalCapNoteKind::GenericCapOrOverhang => {
            "Terminal boundary exposes hydrophobic overhang or cuts secondary-structure cap"
        }
    };
    if snapped_s_1based == eval_s_1based && snapped_e_1based == eval_e_1based {
        Some(format!(
            "{prefix} (no clean loop snap within 4 residues; inspect terminal cap manually)."
        ))
    } else {
        Some(format!(
            "{prefix}; consider snapping crop to aa {snapped_s_1based}..={snapped_e_1based}."
        ))
    }
}

fn snap_terminal_cap_indices(
    residues: &[Residue],
    bounds: (usize, usize),
    uncleaved_sp_end: Option<usize>,
    defects: (bool, bool, bool),
) -> (usize, usize) {
    let (s_idx, e_idx) = bounds;
    let (n_defect, c_defect, c_proline_overhang) = defects;
    let mut snapped_s = s_idx;
    if let Some(sp_e) = uncleaved_sp_end {
        snapped_s = sp_e;
    } else if n_defect {
        for delta in 1..=4 {
            let cand = s_idx + delta;
            if cand + MIN_MATURE_CORE_LEN <= e_idx && !is_bulky_hydrophobic(residues[cand]) {
                snapped_s = cand;
                break;
            }
        }
    }

    let mut snapped_e = e_idx;
    if c_proline_overhang {
        while snapped_e > snapped_s + MIN_MATURE_CORE_LEN
            && matches!(
                residues[snapped_e],
                Residue::P | Residue::G | Residue::S | Residue::T | Residue::Y | Residue::V
            )
            && e_idx.saturating_sub(snapped_e) < 16
        {
            snapped_e -= 1;
        }
    } else if c_defect {
        for delta in 1..=4 {
            let cand = e_idx.saturating_sub(delta);
            if cand >= snapped_s + MIN_MATURE_CORE_LEN && !is_bulky_hydrophobic(residues[cand]) {
                snapped_e = cand;
                break;
            }
        }
    }
    (snapped_s, snapped_e)
}

/// Audits whether the construct's N/C-terminal boundaries (`start_1based..=end_1based`) slice into a
/// structured secondary-structure cap, retain an uncleaved N-terminal signal peptide leader, or leave a
/// terminal hydrophobic / proline-rich disordered overhang, proposing a 1-click snapped loop range.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices are bounded by u16::MAX"
)]
pub fn evaluate_terminal_boundary_caps(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    start_1based: u16,
    end_1based: u16,
) -> TerminalBoundaryCapAuditDto {
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len < 12 || start_1based == 0 || end_1based == 0 || start_1based > end_1based {
        return TerminalBoundaryCapAuditDto {
            snapped_span: ConstructSpan1::from_raw_1based(start_1based, end_1based),
            ..TerminalBoundaryCapAuditDto::default()
        };
    }
    let s_idx = usize::from(start_1based.saturating_sub(1)).min(seq_len - 1);
    let e_idx = usize::from(end_1based.saturating_sub(1)).min(seq_len - 1);
    let uncleaved_sp_end = (s_idx == 0)
        .then(|| {
            polypeptide
                .subslice(0..seq_len)
                .and_then(signal_peptide_cleavage_pos)
                .map(usize::from)
        })
        .flatten()
        .filter(|&sp_e| sp_e > 0 && sp_e + MIN_MATURE_CORE_LEN <= e_idx);

    let is_uncropped_full_length_met = s_idx == 0
        && e_idx + 1 == seq_len
        && polypeptide.termini().is_both_intact()
        && residues[0] == Residue::M;
    let n_hydro_overhang = uncleaved_sp_end.is_some()
        || (s_idx + 2 < seq_len
            && residues[s_idx] != Residue::M
            && is_bulky_hydrophobic(residues[s_idx])
            && is_bulky_hydrophobic(residues[s_idx + 1]));
    let c_hydro_overhang = !is_uncropped_full_length_met
        && e_idx >= 2
        && is_bulky_hydrophobic(residues[e_idx])
        && is_bulky_hydrophobic(residues[e_idx - 1]);
    let c_proline_overhang = e_idx >= 5
        && residues[e_idx.saturating_sub(5)..=e_idx]
            .iter()
            .filter(|&&r| r == Residue::P)
            .count()
            >= 4;
    let n_cuts_ss = s_idx > 0
        && s_idx + 3 < seq_len
        && (s_idx.saturating_sub(1)..=(s_idx + 2))
            .filter(|&k| is_structured_helix_or_sheet_former(residues[k]))
            .count()
            >= 4;
    let c_cuts_ss = (e_idx + 1 < seq_len
        && e_idx >= 3
        && ((e_idx - 2)..=(e_idx + 1).min(seq_len - 1))
            .filter(|&k| is_structured_helix_or_sheet_former(residues[k]))
            .count()
            >= 4)
        || c_proline_overhang;

    let n_defect = n_hydro_overhang || n_cuts_ss;
    let c_defect = c_hydro_overhang || c_cuts_ss;
    let (snapped_s, snapped_e) = snap_terminal_cap_indices(
        residues,
        (s_idx, e_idx),
        uncleaved_sp_end,
        (n_defect, c_defect, c_proline_overhang),
    );
    let defect_locus = match (n_defect, c_defect) {
        (true, true) => TerminalCapDefectLocus::BothTermini,
        (true, false) => TerminalCapDefectLocus::NTerminus,
        (false, true) => TerminalCapDefectLocus::CTerminus,
        (false, false) => TerminalCapDefectLocus::None,
    };
    let note_kind = classify_terminal_boundary_note_kind(
        uncleaved_sp_end.is_some(),
        c_proline_overhang,
        n_defect || c_defect,
    );
    let boundary_note = format_terminal_boundary_note_from_kind(
        note_kind,
        s_idx + 1,
        e_idx + 1,
        snapped_s + 1,
        snapped_e + 1,
    );

    TerminalBoundaryCapAuditDto {
        cuts_structured_element: n_cuts_ss || c_cuts_ss,
        hydrophobic_overhang: n_hydro_overhang || c_hydro_overhang,
        snapped_span: ConstructSpan1::from_raw_1based(
            (snapped_s + 1) as u16,
            (snapped_e + 1) as u16,
        ),
        boundary_note,
        defect_locus,
        note_kind,
        eval_start_1based: (s_idx + 1) as u16,
        eval_end_1based: (e_idx + 1) as u16,
    }
}

/// Evaluates N/C-terminal secondary-structure cap and hydrophobic overhang defects on the isolated
/// biological `target_core` slice when synthetic terminal tags or cleavage cassettes are present,
/// translating defective terminal coordinates back to 1-based full-construct space while preserving
/// undamaged opposite-terminus tags (`1` or `seq_len`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices and lengths are explicitly clamped to <= u16::MAX"
)]
pub fn evaluate_target_core_boundary_caps(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    cleavage: &CleavageMatureProfileDto,
) -> TerminalBoundaryCapAuditDto {
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len == 0 {
        return TerminalBoundaryCapAuditDto::default();
    }
    let full_end_1based = seq_len as u16;
    if cleavage.detected_tags.is_empty() && cleavage.protease_site.is_none() {
        return evaluate_terminal_boundary_caps(polypeptide, 1, full_end_1based);
    }

    let (core_s1, core_e1) = cleavage
        .target_core_span
        .map_or((1, full_end_1based), |s| (s.start_1based(), s.end_1based()));
    let core_s0 = usize::from(core_s1.saturating_sub(1)).min(seq_len);
    let core_e0 = usize::from(core_e1).min(seq_len).max(core_s0);
    let core_slice = &residues[core_s0..core_e0];
    if core_slice.len() < MIN_MATURE_CORE_LEN {
        return evaluate_terminal_boundary_caps(polypeptide, 1, full_end_1based);
    }

    let core_len_u16 = core_slice.len() as u16;
    let core_termini = crate::types::SequenceTermini::from_flags(
        polypeptide.termini().has_intact_n_term(),
        core_e0 == seq_len && polypeptide.termini().has_intact_c_term(),
    );
    let mut cap = evaluate_terminal_boundary_caps(
        crate::types::PolypeptideSlice::with_termini(core_slice, core_termini),
        1,
        core_len_u16,
    );
    let n_def = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::NTerminus | TerminalCapDefectLocus::BothTermini
    );
    let c_def = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::CTerminus | TerminalCapDefectLocus::BothTermini
    );
    let offset_u16 = core_s0 as u16;
    let cap_snapped_s = cap.snapped_span.map_or(1, |s| s.start_1based());
    let cap_snapped_e = cap.snapped_span.map_or(core_len_u16, |s| s.end_1based());
    let eval_s_full = if n_def { offset_u16 + 1 } else { 1 };
    let snapped_s_full = if n_def { offset_u16 + cap_snapped_s } else { 1 };
    let eval_e_full = if c_def {
        offset_u16 + core_len_u16
    } else {
        full_end_1based
    };
    let snapped_e_full = if c_def {
        offset_u16 + cap_snapped_e
    } else {
        full_end_1based
    };
    cap.eval_start_1based = eval_s_full;
    cap.eval_end_1based = eval_e_full;
    if cap.has_cap_defect() {
        cap.retarget_snap_bounds(snapped_s_full, snapped_e_full);
    } else {
        cap.snapped_span = ConstructSpan1::from_raw_1based(snapped_s_full, snapped_e_full);
    }
    cap
}

fn detect_reference_structured_truncation(
    core_slice: &[Residue],
    ref_seq: &[Residue],
    is_native_met1_initiator: bool,
) -> (bool, bool) {
    let proj = FrameProjection::<Construct, Canonical>::build(core_slice, ref_seq);
    let n_cuts_ref = !is_native_met1_initiator
        && proj
            .project_raw_0based(0)
            .map(crate::types::Pos0::as_usize)
            .is_some_and(|ref_n0| {
                ref_n0 > 0
                    && core_slice.len() >= 3
                    && is_structured_helix_or_sheet_former(ref_seq[ref_n0 - 1])
                    && is_structured_helix_or_sheet_former(core_slice[0])
                    && is_structured_helix_or_sheet_former(core_slice[1])
                    && is_structured_helix_or_sheet_former(core_slice[2])
            });
    let last_c = core_slice.len() - 1;
    let c_cuts_ref = proj
        .project_raw_0based(last_c)
        .map(crate::types::Pos0::as_usize)
        .is_some_and(|ref_c0| {
            ref_c0 + 1 < ref_seq.len()
                && core_slice.len() >= 3
                && is_structured_helix_or_sheet_former(core_slice[last_c - 2])
                && is_structured_helix_or_sheet_former(core_slice[last_c - 1])
                && is_structured_helix_or_sheet_former(core_slice[last_c])
                && is_structured_helix_or_sheet_former(ref_seq[ref_c0 + 1])
        });
    (n_cuts_ref, c_cuts_ref)
}

/// Evaluates N/C-terminal boundary caps with optional homologous biological reference context
/// (`reference_residues`, e.g., cluster centroid or canonical parent, `[MEDIUM-1]`).
///
/// - **Tag-Invariance Preserved**: Synthetic terminal tags/scars (`LEHHHHHH`, `ENLYFQG`) appended to
///   an uncropped biological core do **not** advance `reference_residues` beyond its true biological
///   terminus (`ref_idx == 0` or `ref_idx + 1 == ref_seq.len()`), so synthetic cloning scars never
///   trigger false-positive secondary-structure cut warnings.
/// - **Biological Mid-Element Truncation Detected**: When `target_core` genuinely truncates `reference_residues`
///   (`ref_n0 > 0` or `ref_c0 + 1 < ref_seq.len()`) inside a 4-residue structured helix/sheet run,
///   `cuts_structured_element` fires and snaps the affected terminus back into an adjacent loop residue.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence indices and lengths are explicitly clamped to <= u16::MAX"
)]
pub fn evaluate_target_core_boundary_caps_with_reference(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    cleavage: &CleavageMatureProfileDto,
    reference_residues: Option<&[Residue]>,
) -> TerminalBoundaryCapAuditDto {
    let mut cap = evaluate_target_core_boundary_caps(polypeptide, cleavage);
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    let Some(ref_seq) = reference_residues.filter(|r| r.len() >= MIN_MATURE_CORE_LEN) else {
        return cap;
    };
    if seq_len < MIN_MATURE_CORE_LEN {
        return cap;
    }

    let has_tags = !cleavage.detected_tags.is_empty() || cleavage.protease_site.is_some();
    let (core_s0, core_e0) = if has_tags {
        let (cs1, ce1) = cleavage
            .target_core_span
            .map_or((1, seq_len as u16), |s| (s.start_1based(), s.end_1based()));
        let s0 = usize::from(cs1.saturating_sub(1)).min(seq_len);
        let e0 = usize::from(ce1).min(seq_len).max(s0);
        (s0, e0)
    } else {
        (0, seq_len)
    };
    let core_slice = &residues[core_s0..core_e0];
    if core_slice.len() < MIN_MATURE_CORE_LEN {
        return cap;
    }

    let is_native_met1_initiator = core_s0 == 0
        && polypeptide.termini().has_intact_n_term()
        && residues.first() == Some(&Residue::M);
    let (n_cuts_ref, c_cuts_ref) =
        detect_reference_structured_truncation(core_slice, ref_seq, is_native_met1_initiator);
    let last_c = core_slice.len() - 1;

    if !n_cuts_ref && !c_cuts_ref {
        return cap;
    }

    let prev_n = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::NTerminus | TerminalCapDefectLocus::BothTermini
    );
    let prev_c = matches!(
        cap.defect_locus,
        TerminalCapDefectLocus::CTerminus | TerminalCapDefectLocus::BothTermini
    );
    let n_def = prev_n || n_cuts_ref;
    let c_def = prev_c || c_cuts_ref;
    let c_proline = cap.note_kind == TerminalCapNoteKind::CProlineOverhang
        || cap.note_kind == TerminalCapNoteKind::UncleavedSpAndProline;
    let (snapped_core_s, snapped_core_e) =
        snap_terminal_cap_indices(core_slice, (0, last_c), None, (n_def, c_def, c_proline));

    let full_end_1based = seq_len as u16;
    let offset_u16 = core_s0 as u16;
    let core_len_u16 = core_slice.len() as u16;
    let eval_s_full = if n_def { offset_u16 + 1 } else { 1 };
    let snapped_s_full = if n_def {
        offset_u16 + (snapped_core_s as u16) + 1
    } else {
        1
    };
    let eval_e_full = if c_def {
        offset_u16 + core_len_u16
    } else {
        full_end_1based
    };
    let snapped_e_full = if c_def {
        offset_u16 + (snapped_core_e as u16) + 1
    } else {
        full_end_1based
    };

    cap.cuts_structured_element = true;
    cap.defect_locus = match (n_def, c_def) {
        (true, true) => TerminalCapDefectLocus::BothTermini,
        (true, false) => TerminalCapDefectLocus::NTerminus,
        (false, true) => TerminalCapDefectLocus::CTerminus,
        (false, false) => TerminalCapDefectLocus::None,
    };
    if cap.note_kind == TerminalCapNoteKind::None {
        cap.note_kind = TerminalCapNoteKind::GenericCapOrOverhang;
    }
    cap.eval_start_1based = eval_s_full;
    cap.eval_end_1based = eval_e_full;
    cap.retarget_snap_bounds(snapped_s_full, snapped_e_full);
    cap
}

#[cfg(test)]
mod tests {
    use super::super::compute_soluble_core_crop;
    use super::*;
    use crate::types::PolypeptideSlice;

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    fn full(seq: &[Residue]) -> PolypeptideSlice<'_> {
        PolypeptideSlice::full_length(seq)
    }

    #[test]
    fn test_cleavage_mature_profile_his_tev_and_pyroglutamate() {
        // Kapust et al. (2002): ENLYFQ|Q cleaves efficiently and exposes neo-N-terminal Gln (pyroglutamate risk)
        let seq = parse_seq("MHHHHHHSSGENLYFQQACDEFGHIKLMNPQRSTVWY");
        let prof =
            evaluate_cleavage_and_mature_profile(full(&seq), ConstructCompartmentIntent::Cytosolic);
        assert!(prof.detected_tags.iter().any(|t| t.contains("His-tag")));
        assert_eq!(prof.protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
        assert_eq!(prof.cleavage_pos.map(ConstructPos1::get), Some(16));
        assert_eq!(prof.mature_span.map(|s| s.start_1based()), Some(17));
        assert_eq!(prof.target_core_span.map(|s| s.start_1based()), Some(17));
        assert_eq!(prof.neo_n_terminus, 'Q');
        assert!(prof.nt_pyroglutamate_risk);

        // ENLYFQ|P (P1' = Pro) is sterically blocked and must NOT cleave
        let seq_pro = parse_seq("MHHHHHHSSGENLYFQPACDEFGHIKLMNPQRSTVWY");
        let prof_pro = evaluate_cleavage_and_mature_profile(
            full(&seq_pro),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert!(prof_pro.detected_tags.iter().any(|t| t.contains("His-tag")));
        assert_eq!(prof_pro.protease_site, None);
        assert_eq!(prof_pro.cleavage_pos, None);
        assert_eq!(prof_pro.mature_span.map(|s| s.start_1based()), Some(1));
        assert!(!prof_pro.nt_pyroglutamate_risk);

        // Canonical TEV P1' = Gly: M-HHHHHH-SSG-ENLYFQ|G-QACDEFGIKLMNPQRSTVWY
        let seq_tev = parse_seq("MHHHHHHSSGENLYFQGQACDEFGIKLMNPQRSTVWY");
        let prof_tev = evaluate_cleavage_and_mature_profile(
            full(&seq_tev),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_tev.protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
        assert_eq!(prof_tev.neo_n_terminus, 'G');
        assert_eq!(prof_tev.mature_span.map(|s| s.start_1based()), Some(17));
        assert_eq!(
            prof_tev.target_core_span.map(|s| s.start_1based()),
            Some(18)
        );
        assert!(prof_tev.mature_len < prof_tev.expressed_len);
        assert!(prof_tev.mature_mw_da < prof_tev.expressed_mw_da);
        assert!((prof_tev.mature_pi - prof_tev.expressed_pi).abs() > 0.05);
    }

    #[test]
    fn test_isoelectric_buffer_crash_and_coil_chemical_liabilities() {
        assert_eq!(ConstructDiagnosticSeverity::Skipped.as_str(), "skipped");
        assert!(ConstructDiagnosticSeverity::Error > ConstructDiagnosticSeverity::Warning);
        assert!(ConstructDiagnosticSeverity::Warning > ConstructDiagnosticSeverity::Pass);
        assert!(ConstructDiagnosticSeverity::Pass > ConstructDiagnosticSeverity::Skipped);

        // Sequence with pI near 7.4 and coil-exposed NG + NH + NS + DG motifs
        let seq = parse_seq("MGSNGGNHGSNSGKDGSPNGKRED");
        let buf = evaluate_isoelectric_buffer_audit(&seq);
        assert!(buf.charge_mes_ph60 > buf.net_charge_ph74);
        assert!(buf.charge_epps_ph85 < buf.net_charge_ph74);

        let sites = scan_coil_gated_chemical_liabilities(&seq, None);
        assert!(!sites.is_empty());
        let ng = sites.iter().find(|s| s.motif == "NG").expect("NG site");
        let nh = sites.iter().find(|s| s.motif == "NH").expect("NH site");
        let ns = sites.iter().find(|s| s.motif == "NS").expect("NS site");
        let t_ng = ng.estimated_half_life_days_ph74_37c.expect("NG half life");
        let t_nh = nh.estimated_half_life_days_ph74_37c.expect("NH half life");
        let t_ns = ns.estimated_half_life_days_ph74_37c.expect("NS half life");
        assert!(
            t_ng < t_nh && t_nh < t_ns,
            "Robinson rank order NG ({t_ng} d) < NH ({t_nh} d) < NS ({t_ns} d) must hold"
        );
    }

    #[test]
    fn test_coiled_coil_heptad_core_mask_and_inter_domain_linker_audit() {
        // GCN4-like coiled-coil heptad repeat: L (a) E K V (d) E E L (3x)
        let cc_seq = parse_seq("LEKVEELLEKVEELLEKVEEL");
        let mut mask = vec![false; cc_seq.len()];
        mark_coiled_coil_heptad_core_mask(&cc_seq, &mut mask);
        assert!(mask[0], "Heptad a position (L1) must be masked");
        assert!(mask[3], "Heptad d position (V4) must be masked");
        assert!(!mask[1], "Heptad b position (E2) must not be masked");

        // Multi-domain construct with a 5-aa GGGGS linker + dibasic RR cleavage site strained over 28 A
        let linker_seq = parse_seq("ACDEFGHIKLGGGGSRRACDEFGHIKL");
        let mut coords = vec![[0.0f32, 0.0, 0.0]; linker_seq.len()];
        for c in &mut coords[17..] {
            c[0] = 28.0;
        }
        let linkers = audit_inter_domain_linkers(
            &linker_seq,
            &[
                ConstructSpan1::from_raw_1based(1, 10).unwrap(),
                ConstructSpan1::from_raw_1based(18, 27).unwrap(),
            ],
            Some(&coords),
        );
        assert_eq!(linkers.len(), 1);
        assert!(linkers[0].protease_liability.is_some());
        assert!(linkers[0].is_geometrically_strained);
        assert!(linkers[0].end_to_end_distance_a.unwrap_or(0.0) >= 27.9);
    }

    #[test]
    fn test_terminal_boundary_cap_hydrophobic_overhang() {
        let seq = parse_seq("LLGSAKRDEQSTNGHIKLMNPQVV");
        let audit =
            evaluate_terminal_boundary_caps(full(&seq), 1, u16::try_from(seq.len()).unwrap());
        assert!(audit.hydrophobic_overhang);
        assert!(audit.has_cap_defect());
        let snapped = audit.snapped_span.expect("snapped_span");
        assert!(snapped.start_1based() > 1);
        assert!(snapped.end_1based() < u16::try_from(seq.len()).unwrap());
    }

    #[test]
    fn test_dag1_human_soluble_core_crop_top_idp25_and_3d_protected_deamidation() {
        const DAG1_HUMAN: &str = concat!(
            "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEA",
            "VPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTLEGL",
            "PLDTDKGVHYISVSATRLGANGSHIPQTSSVFSIEVYPEDHSELQSVRTASPDPGEVVSS",
            "ACAADEPVTVLTVILDADLTKMTPKQRIDLLHRMRSFSEVELHNMKLVPVVNNRLFDMSA",
            "FMAGPGNAKKVVENGALLSWKLGCSLNQNSVPDIHGVEAPAREGAMSAQLGYPVVGWHIA",
            "NKKPPLPKRVRRQIHATPTPVTAIGPPTTAIQEPPSRIVPTPTSPAIAPPTETMAPPVRD",
            "PVPGKPTVTIRTRGAIIQTPTLGPIQPTRVSEAGTTVPGQIRPTMTIPGYVEPTAVATPP",
            "TTTTKKPRVSTPKPATPSTDSTTTTTRRPTKKPRTPRPVPRVTTKVSITRLETASPPTRI",
            "RTTTSGVPRGGEPNQRPELKNHIDRVDAWVGTYFEVKIPSDTFYDHEDTTTDKLKLTLKL",
            "REQQLVGEKSWVQFNSNSQLMYGLPDSSHVGKHEYFMHATDKGGLSAVDAFEIHVHRRPQ",
            "GDRAPARFKAKFVGDPALVLNDIHKKIALVKKLAFAFGDRNCSTITLQNITRGSIVVEWT",
            "NNTLPLEPCPKEQIAGLSRRIAEDDGKPRPAFSNALEPDFKATSITVTGSGSCRHLQFIP",
            "VVPPRRVPSEAPPTEVPDRDPEKSSEDDVYLHTVIPAVVVAAILLIAGIIAMICYRKKRK",
            "GKLTLEDQATFIKKGVPIIFADELDDSKPPPSSSMPLILQEEKAPLPPPEYPNQSVPETT",
            "PLNQDTMGEYTPLRDEDPNAPPYQPPPPFTAPMEGKGSRPKNMTPYRSPPPYVPP"
        );
        let dag1 = parse_seq(DAG1_HUMAN);
        assert_eq!(dag1.len(), 895);

        // Column 15 .pvault SoA RawSeqBiophys longest_idr (SEG20) remains unchanged at 23 aa
        let raw_soa = crate::types::RawSeqBiophys::from_polypeptide(full(&dag1));
        assert_eq!(raw_soa.longest_idr, 23);

        // SolubleCoreCropDto partitions around the internal TM helix (747..777) while abstaining on 1D IDR trimming (`30..=746`)
        let crop = compute_soluble_core_crop(full(&dag1));
        assert_eq!(
            crop.signal_peptide_cleavage_pos.map(ConstructPos1::get),
            Some(29)
        );
        assert_eq!(
            crop.recommended_span,
            ConstructSpan1::from_raw_1based(30, 746)
        );
        assert!(!crop.contains_transmembrane_helix());
        assert!(
            crop.max_idr_span_len() >= 150,
            "TOP-IDP25 must detect the >=150 aa high-entropy mucin stalk IDR: got {}",
            crop.max_idr_span_len()
        );

        let (surf_mask, dipole_mask) = crop.build_surface_and_dipole_exclusion_masks(dag1.len());
        assert!(surf_mask[0] && surf_mask[28], "Signal peptide 1..29 masked");
        assert!(!surf_mask[29], "Mature ectodomain res 30 unmasked");
        assert!(
            surf_mask[757] && surf_mask[769],
            "TM helix Ile758 and Cys770 masked"
        );
        assert!(
            dipole_mask[776],
            "Stop-transfer basic anchor Lys777 masked in dipole_exclude_mask"
        );

        // Terminal boundary cap audit flags uncleaved SP (1..29) and C-terminal PPPYVPP proline overhang
        let cap = evaluate_terminal_boundary_caps(full(&dag1), 1, 895);
        assert!(cap.hydrophobic_overhang);
        assert!(cap.cuts_structured_element);
        let cap_snapped = cap.snapped_span.expect("snapped_span");
        assert_eq!(cap_snapped.start_1based(), 30);
        assert!(cap_snapped.end_1based() < 895);

        // 3D secondary-structure protection suppresses false-positive rapid deamidation on beta-sheet NS509 and NC641
        let mut ss_mask = vec![false; dag1.len()];
        ss_mask[506] = true; // NS507
        ss_mask[508] = true; // NS509
        ss_mask[640] = true; // NC641
        let sites_3d =
            scan_coil_gated_chemical_liabilities_with_3d(&dag1, None, Some(&ss_mask), None);
        assert!(
            !sites_3d.iter().any(|s| s.pos_1based.get() == 641),
            "3D beta-strand NC641 must be suppressed when structured_3d_core_mask is true"
        );
        assert!(
            !sites_3d
                .iter()
                .any(|s| (s.pos_1based.get() == 507 || s.pos_1based.get() == 509)
                    && s.estimated_half_life_days_ph74_37c
                        .is_some_and(|t| t <= 7.0)),
            "3D beta-strand NS507/NS509 must not be flagged as <= 7 d rapid deamidation errors"
        );
    }

    #[test]
    fn test_wave2_canonical_coiled_coil_mask_and_tm_exempt() {
        const DAG1_HUMAN: &str = concat!(
            "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEA",
            "VPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTLEGL",
            "PLDTDKGVHYISVSATRLGANGSHIPQTSSVFSIEVYPEDHSELQSVRTASPDPGEVVSS",
            "ACAADEPVTVLTVILDADLTKMTPKQRIDLLHRMRSFSEVELHNMKLVPVVNNRLFDMSA",
            "FMAGPGNAKKVVENGALLSWKLGCSLNQNSVPDIHGVEAPAREGAMSAQLGYPVVGWHIA",
            "NKKPPLPKRVRRQIHATPTPVTAIGPPTTAIQEPPSRIVPTPTSPAIAPPTETMAPPVRD",
            "PVPGKPTVTIRTRGAIIQTPTLGPIQPTRVSEAGTTVPGQIRPTMTIPGYVEPTAVATPP",
            "TTTTKKPRVSTPKPATPSTDSTTTTTRRPTKKPRTPRPVPRVTTKVSITRLETASPPTRI",
            "RTTTSGVPRGGEPNQRPELKNHIDRVDAWVGTYFEVKIPSDTFYDHEDTTTDKLKLTLKL",
            "REQQLVGEKSWVQFNSNSQLMYGLPDSSHVGKHEYFMHATDKGGLSAVDAFEIHVHRRPQ",
            "GDRAPARFKAKFVGDPALVLNDIHKKIALVKKLAFAFGDRNCSTITLQNITRGSIVVEWT",
            "NNTLPLEPCPKEQIAGLSRRIAEDDGKPRPAFSNALEPDFKATSITVTGSGSCRHLQFIP",
            "VVPPRRVPSEAPPTEVPDRDPEKSSEDDVYLHTVIPAVVVAAILLIAGIIAMICYRKKRK",
            "GKLTLEDQATFIKKGVPIIFADELDDSKPPPSSSMPLILQEEKAPLPPPEYPNQSVPETT",
            "PLNQDTMGEYTPLRDEDPNAPPYQPPPPFTAPMEGKGSRPKNMTPYRSPPPYVPP"
        );
        let dag1 = parse_seq(DAG1_HUMAN);
        let bio = crate::biophysics::BiophysicsSummaryDto::from_polypeptide(full(&dag1));
        assert_eq!(bio.coiled_coils, 0);

        let crop = compute_soluble_core_crop(full(&dag1));
        let mut dag1_cc_mask = vec![false; dag1.len()];
        crop.mark_canonical_coiled_coil_heptad_mask(&dag1, &mut dag1_cc_mask);
        assert!(
            !dag1_cc_mask.iter().any(|&b| b),
            "coiled_coils == 0 must set zero 1D heptad mask bits (including cytosolic 776..796)"
        );
        assert!(!crop.has_excised_coiled_coil_span(dag1.len()));
        assert_eq!(
            crop.primary_tm_span(),
            ConstructSpan1::from_raw_1based(747, 777)
        );
        let idr_span = crop.longest_idr_span().expect("mucin stalk IDR span");
        assert_ne!(idr_span, ConstructSpan1::from_raw_1based(30, 718).unwrap());
        assert!(idr_span.start_1based() >= 300 && idr_span.end_1based() <= 530);

        // Soluble compartment masks exclude 1..=29 and 747..=895 (including Lys793, Ile799, Cys770)
        let (comp_surf, comp_dip) = crop.build_compartment_surface_and_dipole_masks(
            dag1.len(),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert!(comp_surf[0] && comp_surf[28] && !comp_surf[29] && !comp_surf[745]);
        assert!(
            comp_surf[746] && comp_surf[769] && comp_surf[792] && comp_surf[798] && comp_surf[894]
        );
        assert!(
            comp_dip[350],
            "Mucin stalk linker masked in dipole_exclude_mask"
        );

        // Soluble-intent TM +- 5 aa and SP exemption vs Membrane preservation
        assert!(crop.is_soluble_tm_or_leader_exempt(15, ConstructCompartmentIntent::Cytosolic));
        assert!(crop.is_soluble_tm_or_leader_exempt(776, ConstructCompartmentIntent::Cytosolic));
        assert!(!crop.is_soluble_tm_or_leader_exempt(776, ConstructCompartmentIntent::Membrane));

        // Canonical GCN4 leucine zipper coiled-coil positive preservation (>= 28 aa)
        let gcn4 = parse_seq("MKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNYHLENEVARLKKLVGER");
        let mut gcn4_crop = compute_soluble_core_crop(full(&gcn4));
        let mut gcn4_mask = vec![false; gcn4.len()];
        gcn4_crop.mark_canonical_coiled_coil_heptad_mask(&gcn4, &mut gcn4_mask);
        assert!(gcn4_mask.iter().filter(|&&b| b).count() >= 8);
        let gcn4_end = gcn4_crop.recommended_span.unwrap().end_1based();
        gcn4_crop.recommended_span = ConstructSpan1::from_raw_1based(20, gcn4_end);
        gcn4_crop.crop_applied = true;
        assert!(gcn4_crop.has_excised_coiled_coil_span(gcn4.len()));
    }

    #[test]
    fn test_wave2_boundary_cap_retarget_unsnappable_and_membrane_sp_cleavage() {
        let seq = parse_seq("LLGSAKRDEQSTNGHIKLMNPQVV");
        let seq_len_u16 = u16::try_from(seq.len()).unwrap();
        let mut cap = evaluate_terminal_boundary_caps(full(&seq), 1, seq_len_u16);
        assert!(cap.has_cap_defect());
        cap.retarget_snap_bounds(4, 18);
        assert_eq!(cap.snapped_span, ConstructSpan1::from_raw_1based(4, 18));
        assert!(
            cap.boundary_note
                .as_deref()
                .is_some_and(|n| n.contains("aa 4..=18")),
            "retarget_snap_bounds must synchronize boundary_note: {:?}",
            cap.boundary_note
        );
        assert!(cap.has_actionable_snap(1, seq_len_u16));

        // Unsnappable terminal overhang (all-proline/hydrophobic 14-aa peptide where no clean interior snap exists)
        let unsnappable = parse_seq("LLLLLLLLLLLLLL");
        let unsnap_len = u16::try_from(unsnappable.len()).unwrap();
        let unsnap_cap = evaluate_terminal_boundary_caps(full(&unsnappable), 1, unsnap_len);
        assert!(unsnap_cap.has_cap_defect());
        assert!(!unsnap_cap.has_actionable_snap(1, unsnap_len));
        let off = unsnap_cap
            .offending_span(1, unsnap_len)
            .expect("offending span on unsnappable peptide");
        assert!(usize::from(off.end_1based()) <= unsnappable.len());

        // Signal peptide cleavage occurs under both Secreted and Membrane intents
        let sp_protein = parse_seq(
            "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEAVPTVVGIPDGTAVVGRSFR",
        );
        let sec_prof = evaluate_cleavage_and_mature_profile(
            full(&sp_protein),
            ConstructCompartmentIntent::Secreted,
        );
        let mem_prof = evaluate_cleavage_and_mature_profile(
            full(&sp_protein),
            ConstructCompartmentIntent::Membrane,
        );
        let cyt_prof = evaluate_cleavage_and_mature_profile(
            full(&sp_protein),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(sec_prof.mature_span.map(|s| s.start_1based()), Some(30));
        assert_eq!(mem_prof.mature_span.map(|s| s.start_1based()), Some(30));
        assert_eq!(cyt_prof.mature_span.map(|s| s.start_1based()), Some(1));

        // Cropped fragment lacking intact N-terminus must NOT run signal peptide cleavage!
        let cropped_sec_prof = evaluate_cleavage_and_mature_profile(
            PolypeptideSlice::cropped(&sp_protein),
            ConstructCompartmentIntent::Secreted,
        );
        assert_eq!(
            cropped_sec_prof.mature_span.map(|s| s.start_1based()),
            Some(1)
        );
        assert_eq!(cropped_sec_prof.cleavage_pos, None);
    }

    #[test]
    fn test_wave5_severity_tier_tm_charged_guard_metalloclusters_and_complex_ph() {
        use crate::biophysics::{TopologySpanKind, compute_soluble_core_crop};

        assert!(ConstructDiagnosticSeverity::Error > ConstructDiagnosticSeverity::Warning);
        assert!(ConstructDiagnosticSeverity::Warning > ConstructDiagnosticSeverity::Info);
        assert!(ConstructDiagnosticSeverity::Info > ConstructDiagnosticSeverity::Pass);
        assert!(ConstructDiagnosticSeverity::Pass > ConstructDiagnosticSeverity::Skipped);
        assert_eq!(ConstructDiagnosticSeverity::Info.as_str(), "info");
        assert_eq!(
            ConstructPreFlightStatus::from_counts(0, 0),
            ConstructPreFlightStatus::Pass
        );

        // Uncropped Met1 full-length sequence ending in native hydrophobic dyad (-LV) passes cap check,
        // whereas an internal C-terminal crop (1..=N-1 ending in -LV) flags hydrophobic overhang.
        let wt_full = parse_seq("MGSAKRDEQSTNGHIKLMNPQRLVV");
        let wt_len = u16::try_from(wt_full.len()).unwrap();
        let wt_cap = evaluate_terminal_boundary_caps(full(&wt_full), 1, wt_len);
        assert!(
            !wt_cap.has_cap_defect(),
            "native Met1 full-length C-terminus must not false-warn"
        );
        let cropped_cap = evaluate_terminal_boundary_caps(full(&wt_full), 1, wt_len - 1);
        assert!(
            cropped_cap.has_cap_defect(),
            "cropped hydrophobic C-terminus must warn"
        );

        // Buried Rossmann/lumenal beta-strands with >= 2 interior charged residues must not fire TM
        let nife_strand = parse_seq("MKGAAIFVYATCVPAMIGDDIVAVKQR");
        let nife_crop = compute_soluble_core_crop(full(&nife_strand));
        assert!(
            !nife_crop
                .topology_spans
                .iter()
                .any(|s| s.kind == TopologySpanKind::TransmembraneHelix),
            "NifE buried DD Rossmann beta-strand must not fire TM"
        );
        let cis3_strand = parse_seq("MQSALPSIILKIDFFKYLILLVHGGVYK");
        let cis3_crop = compute_soluble_core_crop(full(&cis3_strand));
        assert!(
            !cis3_crop
                .topology_spans
                .iter()
                .any(|s| s.kind == TopologySpanKind::TransmembraneHelix),
            "P47124 buried K,D,K lumenal strand must not fire TM"
        );
        // Genuine Type-II Golgi TM anchor retains TM span
        let mnn9_tm = parse_seq("MSLSLVNPWVNIFLPVLAIFLIYIIFFQRDQSLLK");
        let mnn9_crop = compute_soluble_core_crop(full(&mnn9_tm));
        assert!(
            mnn9_crop
                .topology_spans
                .iter()
                .any(|s| s.kind == TopologySpanKind::TransmembraneHelix),
            "Genuine MNN9 Type-II TM helix must be retained"
        );

        // Radical-SAM CxxxCxxC and non-Pro 4Fe-4S CxxCxxCxxxC extract as structural metal clusters
        let nifb_seq = parse_seq("MAGVCNIQCNYCTGKLAACVGCAGCTGRCPV");
        let clusters = crate::prosite::extract_curated_structural_metal_clusters(&nifb_seq);
        assert!(
            clusters
                .iter()
                .any(|c| c.motif_id == "radical_sam_cxxxcyyc")
        );
        assert!(clusters.iter().any(|c| c.motif_id == "fe4s4_ferredoxin"));

        // NifQ [Mo-3Fe-4S] C-terminal cluster (C184..C194..C216) extracts and protects C216 from C-terminal IDR crop
        let nifq_seq = parse_seq(concat!(
            "METQGHIRTTCTSWSRSATNGRLTRPASIVQSMDLEPPLNCEVDFDRYVLTGVLLHAFEK",
            "GAARSMTARRSKGFSATELDDALCPSTPLSQAFAMPNLQTAESSVEEEDLLGLLLAHTRP",
            "DNAMSAFFAAIIAGTAMSHDHLWLAVGLYDWSELSHLLGAHVPTLAAGNTNSMRWKKYLY",
            "RKLCEADGHISMGCTKLPTAHGAPDLLRTRRRRKTCKKPVGERSPSLLPVNGRRERFGTY",
            "KEERQ"
        ));
        let nifq_clusters = crate::prosite::extract_curated_structural_metal_clusters(&nifq_seq);
        assert!(
            nifq_clusters
                .iter()
                .any(|c| c.motif_id == "nifq_mofes" && c.start_pos == 184 && c.end_pos == 216),
            "NifQ PF08892 [Mo-3Fe-4S] cluster (184..=216) must be extracted: {nifq_clusters:?}"
        );
        let nifq_crop = compute_soluble_core_crop(full(&nifq_seq));
        let nifq_rec = nifq_crop.recommended_span.expect("recommended_span");
        assert!(
            nifq_rec.end_1based() >= 216,
            "Soluble core crop must preserve NifQ C216 ligand (got {}..={})",
            nifq_rec.start_1based(),
            nifq_rec.end_1based()
        );
    }

    #[test]
    fn test_wave5_complex_colysis_ph_window() {
        // Complex-wide co-lysis pH sweep: Case A (joint MES acidic window via His protonation)
        // & Case B (opposing subunits crashing across the entire [5.5, 9.0] pH range)
        let sub_crash74 = ComplexSubunitTitrationInput::from_mature_residues(
            0,
            &parse_seq("MKKKKDDDDHHHHHHGGSSTTAALL"),
            None,
        );
        let sub_basic = ComplexSubunitTitrationInput::from_mature_residues(
            1,
            &parse_seq("MKKKKRRRRGGSSTTAALLDD"),
            None,
        );
        match evaluate_complex_colysis_ph_window(&[sub_crash74, sub_basic]) {
            ComplexPhWindowEvaluation::JointSafeWindow {
                optimal_ph,
                crashed_ph74_chains,
                ..
            } => {
                assert!(
                    (5.5..=6.6).contains(&optimal_ph),
                    "expected acidic MES safe window where His protonates, got {optimal_ph}"
                );
                assert_eq!(crashed_ph74_chains, vec![0]);
            }
            other => panic!("expected JointSafeWindow, got {other:?}"),
        }
        let sub_neutral_low_z = ComplexSubunitTitrationInput::from_mature_residues(
            0,
            &parse_seq("MGGSSTTAALLGGSSTTAALL"),
            None,
        );
        match evaluate_complex_colysis_ph_window(&[sub_neutral_low_z, sub_basic]) {
            ComplexPhWindowEvaluation::NoJointSafeWindow {
                min_crashed_subunits,
                ..
            } => assert!(
                min_crashed_subunits >= 1,
                "Neutral low-charge subunit must yield abstaining NoJointSafeWindow"
            ),
            other => panic!("expected NoJointSafeWindow, got {other:?}"),
        }
    }

    #[test]
    fn test_wave5_complex_colysis_ph74_exclusion_and_1d_3d_shift_guard() {
        // Case C: Subunit with 1D pI ~ 7.30 (crashes at pH 7.4) and 3D-shifted pI_3D = 6.10
        // paired with a high-pI basic subunit must NEVER recommend pH 7.4 or overlap pH 7.30 / 6.10.
        let mut audit_1d_crash_3d_shifted =
            evaluate_isoelectric_buffer_audit(&parse_seq("MHHHHHHHHHHKKKKKKKKDDDDDDDDDDGGSSTT"));
        audit_1d_crash_3d_shifted.active_pi = 7.30;
        audit_1d_crash_3d_shifted.attach_3d_pi(Some(6.10));
        let sub_1d_crash_3d_shifted =
            ComplexSubunitTitrationInput::from_buffer_audit(0, audit_1d_crash_3d_shifted);

        let mut audit_basic =
            evaluate_isoelectric_buffer_audit(&parse_seq("MKKKKKKKKKKKKRRRRRRRRRRDDDDGGSSTT"));
        audit_basic.active_pi = 9.05;
        audit_basic.refresh_precipitation_and_escape_buffers();
        let sub_basic = ComplexSubunitTitrationInput::from_buffer_audit(1, audit_basic);

        assert!(sub_1d_crash_3d_shifted.crashes_at_ph74());
        match evaluate_complex_colysis_ph_window(&[sub_1d_crash_3d_shifted, sub_basic]) {
            ComplexPhWindowEvaluation::JointSafeWindow {
                ph_min,
                ph_max,
                optimal_ph,
                recommended_buffer,
                ..
            } => {
                assert!(
                    !(ph_min <= 7.4 && 7.4 <= ph_max) && (optimal_ph - 7.4).abs() > 0.05,
                    "JointSafeWindow [{ph_min}, {ph_max}] (opt {optimal_ph}) must never contain pH 7.4"
                );
                assert!(
                    (optimal_ph - 7.30).abs() > 0.50 && (optimal_ph - 6.10).abs() > 0.50,
                    "optimal_ph {optimal_ph} must clear both pi_1d=7.30 and pi_3d=6.10 by > 0.50"
                );
                assert_eq!(recommended_buffer, "EPPS");
            }
            other => panic!("expected JointSafeWindow outside 6.10/7.30/7.40, got {other:?}"),
        }

        // Case D: Deadband boundary pair (pI = 6.95 and pI = 7.85, |pI - 7.4| = 0.45 <= 0.50)
        // opens a >= 0.40 pH safe acidic MES window in 6.00..=6.40 and never includes [6.45, 8.35].
        let mut audit_695 =
            evaluate_isoelectric_buffer_audit(&parse_seq("MHHHHHHHHKKKKKKKKDDDDDDDDDDDDEEEE"));
        audit_695.active_pi = 6.95;
        audit_695.refresh_precipitation_and_escape_buffers();
        let mut audit_785 =
            evaluate_isoelectric_buffer_audit(&parse_seq("MHHHHHHHHKKKKKKKKKKKKDDDDDDDDEEEE"));
        audit_785.active_pi = 7.85;
        audit_785.refresh_precipitation_and_escape_buffers();
        let sub_695 = ComplexSubunitTitrationInput::from_buffer_audit(0, audit_695);
        let sub_785 = ComplexSubunitTitrationInput::from_buffer_audit(1, audit_785);
        assert!(sub_695.crashes_at_ph74() && sub_785.crashes_at_ph74());
        match evaluate_complex_colysis_ph_window(&[sub_695, sub_785]) {
            ComplexPhWindowEvaluation::JointSafeWindow {
                ph_min,
                ph_max,
                optimal_ph,
                recommended_buffer,
                ..
            } => {
                assert!(
                    ph_max < 6.45 && (ph_max - ph_min) >= 0.399,
                    "Deadband pair (6.95, 7.85) safe window [{ph_min}, {ph_max}] (opt {optimal_ph}) must stay < 6.45 with >= 0.40 pH width"
                );
                assert_eq!(recommended_buffer, "MES");
            }
            other => panic!("expected JointSafeWindow outside [6.45, 8.35], got {other:?}"),
        }
    }

    #[test]
    fn test_wave5_no_joint_safe_window_excludes_ph74_and_matches_buffer_dto_parity() {
        let base_audit = evaluate_isoelectric_buffer_audit(&parse_seq(
            "MHHHHHHHHHHHHHHHHHHHHHHHHKKKKKKKKDDDDDDDDGGSSTT",
        ));
        let dense_subunits: Vec<ComplexSubunitTitrationInput> =
            [5.60f32, 6.20, 6.80, 7.40, 8.00, 8.60]
                .into_iter()
                .enumerate()
                .map(|(chain_index, pi_1d)| {
                    let mut aud = base_audit;
                    aud.active_pi = pi_1d;
                    aud.refresh_precipitation_and_escape_buffers();
                    ComplexSubunitTitrationInput::from_buffer_audit(chain_index, aud)
                })
                .collect();
        match evaluate_complex_colysis_ph_window(&dense_subunits) {
            ComplexPhWindowEvaluation::NoJointSafeWindow {
                min_crashed_subunits,
                ..
            } => assert!(min_crashed_subunits >= 1),
            other => panic!("expected NoJointSafeWindow, got {other:?}"),
        }

        // Exact monomer vs. multimer parity when pI_3D = 6.70 (|pI_3D - 7.4| = 0.70 > 0.50)
        // shifts folded effective charge into |Z_eff(7.4)| < 1.50 while 1D remains safe.
        let seq_3d_low_zeff = parse_seq("MDDDKAAGGSSAAGGSSAAGGSSAA");
        let mut buf = evaluate_isoelectric_buffer_audit(&seq_3d_low_zeff);
        assert!(!buf.crashes_1d_at_ph74() && !buf.in_precipitation_zone);
        buf.attach_3d_pi_for_residues(&seq_3d_low_zeff, Some(6.70));
        let sub =
            ComplexSubunitTitrationInput::from_mature_residues(0, &seq_3d_low_zeff, Some(6.70));
        assert!(!sub.crashes_1d_at_ph74() && sub.crashes_3d_at_ph74());
        assert_eq!(sub.crashes_at_ph74(), buf.in_precipitation_zone);
        assert!(buf.in_precipitation_zone && buf.crashes_3d_at_ph74().is_some());
    }

    #[test]
    fn test_step1_retained_tags_preserve_mature_mass_pi_and_a280_while_isolating_target_core() {
        let domain = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAK";
        // Retained C-terminal Strep-tag II (Trp adds +5500 M^-1 cm^-1 to physical mature A280)
        let strep_c = parse_seq(&format!("{domain}SAWSHPQFEK"));
        let prof_strep = evaluate_cleavage_and_mature_profile(
            full(&strep_c),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_strep.detected_tags, vec!["C-term Strep-tag II"]);
        assert_eq!(prof_strep.protease_site, None);
        assert_eq!(prof_strep.cleavage_pos, None);
        assert_eq!(prof_strep.c_cleavage_pos, None);
        assert_eq!(
            prof_strep.mature_span,
            ConstructSpan1::from_raw_1based(1, prof_strep.expressed_len)
        );
        assert_eq!(
            prof_strep.mature_a280_molar,
            prof_strep.expressed_a280_molar
        );
        assert_eq!(
            prof_strep.target_core_span,
            ConstructSpan1::from_raw_1based(1, u16::try_from(domain.len()).unwrap())
        );

        // Twin-Strep, 3xFLAG (not Enterokinase), AviTag, SpyTag003, and extreme C-tag (EPEA vs EPEAG)
        let twin = parse_seq(&format!("MSAWSHPQFEKGGGSGGGSGGSAWSHPQFEKGGS{domain}"));
        let prof_twin = evaluate_cleavage_and_mature_profile(
            full(&twin),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_twin.detected_tags, vec!["N-term Twin-Strep"]);
        assert_eq!(prof_twin.protease_site, None);
        assert_eq!(
            prof_twin.target_core_span.map(|s| s.start_1based()),
            Some(35)
        );

        let flag3x = parse_seq(&format!("MDYKDHDGDYKDHDIDYKDDDDK{domain}"));
        let prof_f3 = evaluate_cleavage_and_mature_profile(
            full(&flag3x),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_f3.detected_tags, vec!["N-term 3xFLAG"]);
        assert_eq!(prof_f3.protease_site, None);
        assert_eq!(prof_f3.mature_span.map(|s| s.start_1based()), Some(1));
        assert_eq!(prof_f3.target_core_span.map(|s| s.start_1based()), Some(24));

        let avi_spy_ctag = parse_seq(&format!(
            "MGLNDIFEAQKIEWHEGGS{domain}GGSRGVPHIVMVDAYKRYKGGSEPEA"
        ));
        let prof_multi = evaluate_cleavage_and_mature_profile(
            full(&avi_spy_ctag),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(
            prof_multi.detected_tags,
            vec!["N-term AviTag", "C-term SpyTag", "C-term C-tag"]
        );

        let blocked_ctag = parse_seq(&format!("{domain}EPEAG"));
        let prof_blocked = evaluate_cleavage_and_mature_profile(
            full(&blocked_ctag),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert!(prof_blocked.detected_tags.is_empty());
    }

    #[test]
    fn test_step1_c_terminal_protease_and_sortase_scars_and_specificity_guards() {
        let domain = "GSHWPKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        // Target - GGS - ENLYFQ|G - HHHHHH: mature retains -GGSENLYFQ scar, target_core strips full C-cassette
        let c_tev = parse_seq(&format!("{domain}GGSENLYFQGHHHHHH"));
        let prof_ctev = evaluate_cleavage_and_mature_profile(
            full(&c_tev),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_ctev.detected_tags, vec!["C-term His-tag"]);
        assert_eq!(
            prof_ctev.protease_site.as_deref(),
            Some("C-term TEV (ENLYFQ↓X)")
        );
        assert_eq!(prof_ctev.cleavage_pos, None);
        let ctev_mature_end = prof_ctev.mature_span.unwrap().end_1based();
        assert_eq!(usize::from(ctev_mature_end), domain.len() + 9);
        assert_eq!(
            prof_ctev.c_cleavage_pos.map(ConstructPos1::get),
            Some(ctev_mature_end)
        );
        assert_eq!(
            usize::from(prof_ctev.target_core_span.unwrap().end_1based()),
            domain.len()
        );

        // Sortase A LPET|G cleaves, whereas diproline LPPTG is sterically blocked
        let sortase_ok = parse_seq(&format!("{domain}GGSLPETGGHHHHHH"));
        let prof_srt = evaluate_cleavage_and_mature_profile(
            full(&sortase_ok),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(
            prof_srt.protease_site.as_deref(),
            Some("C-term Sortase A (LPXT↓G)")
        );
        assert_eq!(
            usize::from(prof_srt.mature_span.unwrap().end_1based()),
            domain.len() + 7
        );
        assert_eq!(
            usize::from(prof_srt.target_core_span.unwrap().end_1based()),
            domain.len()
        );

        let sortase_pro = parse_seq(&format!("{domain}GGSLPPTGGHHHHHH"));
        let prof_srt_pro = evaluate_cleavage_and_mature_profile(
            full(&sortase_pro),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_srt_pro.protease_site, None);

        // WELQut, Factor Xa, Enterokinase with N-tag vs internal globular negative control; G/S-initial domain invariance
        let welq = parse_seq(&format!("MHHHHHHSSGWELQ{domain}"));
        let prof_welq = evaluate_cleavage_and_mature_profile(
            full(&welq),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_welq.protease_site.as_deref(), Some("WELQut (WELQ↓X)"));
        assert_eq!(prof_welq.neo_n_terminus, 'G');
        assert_eq!(prof_welq.target_core_span.unwrap().start_1based(), 15);

        let ek = parse_seq(&format!("MHHHHHHSSGDDDDK{domain}"));
        let prof_ek =
            evaluate_cleavage_and_mature_profile(full(&ek), ConstructCompartmentIntent::Cytosolic);
        assert_eq!(
            prof_ek.protease_site.as_deref(),
            Some("Enterokinase (DDDDK↓X)")
        );
        assert_eq!(prof_ek.target_core_span.unwrap().start_1based(), 16);

        // Polylinker MHHHHHHSSGVDLGTENLYFQS followed by G/S-initial domain GSHWPK... must keep GSHWPK in target_core
        let polylinker_gs = parse_seq(&format!("MHHHHHHSSGVDLGTENLYFQS{domain}"));
        let prof_poly = evaluate_cleavage_and_mature_profile(
            full(&polylinker_gs),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(prof_poly.mature_span.unwrap().start_1based(), 22);
        assert_eq!(prof_poly.target_core_span.unwrap().start_1based(), 23);

        // N-terminal 6-mer Thrombin (LVPR↓GS) after T7-tag leader or un-tagged MK leader
        let t7_thrombin = parse_seq(&format!("MASMTGGQQMGRGSLVPRGS{domain}"));
        let prof_t7_thr = evaluate_cleavage_and_mature_profile(
            full(&t7_thrombin),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(
            prof_t7_thr.protease_site.as_deref(),
            Some("Thrombin (LVPR↓GS)")
        );
        assert_eq!(prof_t7_thr.cleavage_pos.map(ConstructPos1::get), Some(18));
        assert_eq!(prof_t7_thr.mature_span.map(|s| s.start_1based()), Some(19));

        let mk_thrombin = parse_seq(&format!("MKLVPRGS{domain}"));
        let prof_mk_thr = evaluate_cleavage_and_mature_profile(
            full(&mk_thrombin),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(
            prof_mk_thr.protease_site.as_deref(),
            Some("Thrombin (LVPR↓GS)")
        );
        assert_eq!(prof_mk_thr.cleavage_pos.map(ConstructPos1::get), Some(6));
        assert_eq!(prof_mk_thr.mature_span.map(|s| s.start_1based()), Some(7));

        // Internal WELQ / IEGR / LPETG inside untagged globular sequence must NOT false-fire
        let untagged_internal =
            parse_seq("MKTAYIAKQRQISFVKSHFSRQLEWELQIEGRLPETGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALP");
        let prof_internal = evaluate_cleavage_and_mature_profile(
            full(&untagged_internal),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert!(prof_internal.detected_tags.is_empty());
        assert_eq!(prof_internal.protease_site, None);
    }

    #[test]
    fn test_step1_cassette_crop_anchor_alignment_and_boundary_cap_invariance() {
        // Clean globular core with N-terminal C2H2 metal cluster (2 Cys + 2 His)
        let zn_domain = "MKCPICGKSFKQSNLKVHQRTHGGEKPYKCNECGKAFSQKSNLTEHQRIHTGEKPYECNECGKAFSQKSNL";
        // 52-aa leader: MHHHHHH-SS-SAWSHPQFEKGGGSGGGSGGSAWSHPQFEK-GGGGS-ENLYFQS (1+6+2+30+5+7+1 = 52 aa)
        let leader52 = "MHHHHHHSSSAWSHPQFEKGGGSGGGSGGSAWSHPQFEKGGGGSENLYFQS";
        assert_eq!(leader52.len(), 51);
        let tagged_zn = parse_seq(&format!("{leader52}G{zn_domain}"));
        let crop = compute_soluble_core_crop(full(&tagged_zn));
        assert!(
            !crop.crop_applied,
            "Clean folded core behind 52-aa His-TwinStrep-GGGGS-TEV leader must not be cropped: {crop:?}"
        );
        assert_eq!(
            crop.recommended_span,
            ConstructSpan1::from_raw_1based(1, u16::try_from(tagged_zn.len()).unwrap())
        );

        // Post-SP 3xFLAG-GGGS-HRV3C leader: SP (1..=16) trimmed, post-SP 3xFLAG-HRV3C preserved at aa 17..
        let post_sp = parse_seq(&format!(
            "MKTIIALSYIFCLVFADYKDHDGDYKDHDIDYKDDDDKGGGSLEVLFQGP{zn_domain}"
        ));
        let crop_post_sp = compute_soluble_core_crop(full(&post_sp));
        assert_eq!(
            crop_post_sp
                .signal_peptide_cleavage_pos
                .map(ConstructPos1::get),
            Some(16)
        );
        assert_eq!(
            crop_post_sp.recommended_span.map(|s| s.start_1based()),
            Some(17)
        );
        let prof_sec = evaluate_cleavage_and_mature_profile(
            full(&post_sp),
            ConstructCompartmentIntent::Secreted,
        );
        assert_eq!(
            prof_sec.protease_site.as_deref(),
            Some("HRV-3C (LEVLFQ↓GP)")
        );
        assert_eq!(
            prof_sec.detected_tags,
            vec!["Signal peptide (1..16)", "N-term 3xFLAG"]
        );

        // Masked signal peptide behind cytosolic His6-TEV leader (1..=17) -> SP span at [18, 33]
        let masked_sp = parse_seq(&format!("MHHHHHHSSGENLYFQGMKTIIALSYIFCLVFADDE{zn_domain}"));
        let crop_masked = compute_soluble_core_crop(full(&masked_sp));
        assert_eq!(
            crop_masked
                .signal_peptide_cleavage_pos
                .map(ConstructPos1::get),
            Some(33)
        );
        assert_eq!(
            crop_masked.recommended_span.map(|s| s.start_1based()),
            Some(34)
        );
        assert!(crop_masked.topology_spans.iter().any(|s| {
            s.kind == crate::biophysics::TopologySpanKind::SignalPeptide
                && s.span == ConstructSpan1::from_raw_1based(18, 33).unwrap()
        }));

        // Boundary cap tag-invariance: C-tagged clean domain keeps undamaged N/C caps and preserves tag on opposite defect
        let clean_dom = parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
        let c_his_dom =
            parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKLEHHHHHH");
        let prof_clean = evaluate_cleavage_and_mature_profile(
            full(&clean_dom),
            ConstructCompartmentIntent::Cytosolic,
        );
        let prof_chis = evaluate_cleavage_and_mature_profile(
            full(&c_his_dom),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert_eq!(
            evaluate_target_core_boundary_caps(full(&clean_dom), &prof_clean).defect_locus,
            evaluate_target_core_boundary_caps(full(&c_his_dom), &prof_chis).defect_locus
        );

        // Unpartitionable multi-pass TM + SP + tag (no >= 40 aa soluble domain) must reset to 1..=seq_len with crop_applied == false
        let multipass_tm_body =
            "KDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDK";
        let sp_tm_chis = parse_seq(&format!("MKTIIALSYIFCLVFA{multipass_tm_body}LEHHHHHH"));
        let crop_sp_tm_chis = compute_soluble_core_crop(full(&sp_tm_chis));
        assert!(
            !crop_sp_tm_chis.crop_applied,
            "Unpartitionable SP + MultiPassTM + C-His6 must not falsely report crop_applied: {crop_sp_tm_chis:?}"
        );
        assert_eq!(
            crop_sp_tm_chis.recommended_span,
            ConstructSpan1::from_raw_1based(1, u16::try_from(sp_tm_chis.len()).unwrap())
        );

        let sp_nhis_tm = parse_seq(&format!("MKTIIALSYIFCLVFAHHHHHHSSG{multipass_tm_body}"));
        let crop_sp_nhis_tm = compute_soluble_core_crop(full(&sp_nhis_tm));
        assert!(
            !crop_sp_nhis_tm.crop_applied,
            "Unpartitionable SP + N-His6 + MultiPassTM must not falsely report crop_applied: {crop_sp_nhis_tm:?}"
        );
        assert_eq!(
            crop_sp_nhis_tm.recommended_span,
            ConstructSpan1::from_raw_1based(1, u16::try_from(sp_nhis_tm.len()).unwrap())
        );
    }

    #[test]
    fn test_reference_boundary_caps_preserve_tag_invariance_and_detect_biological_truncation() {
        let ref_wt =
            parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALALVISRGK");
        // Full-length wild-type + LEHHHHHH C-tag: must NOT flag synthetic LE scar
        let wt_c_his = parse_seq(
            "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALALVISRGKLEHHHHHH",
        );
        let prof_wt_chis = evaluate_cleavage_and_mature_profile(
            full(&wt_c_his),
            ConstructCompartmentIntent::Cytosolic,
        );
        let cap_wt_chis = evaluate_target_core_boundary_caps_with_reference(
            full(&wt_c_his),
            &prof_wt_chis,
            Some(&ref_wt),
        );
        assert!(
            !cap_wt_chis.cuts_structured_element,
            "Full-length WT + LEHHHHHH must remain tag-invariant: {cap_wt_chis:?}"
        );

        // Mid-helix C-truncated construct (...KVKALA) + LEHHHHHH against ref_wt (...KVKALALVISRGK):
        // Ends with [A, L, A] followed by wild-type [L] in ref_wt -> cuts_structured_element!
        let trunc_c_his =
            parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALALEHHHHHH");
        let prof_trunc = evaluate_cleavage_and_mature_profile(
            full(&trunc_c_his),
            ConstructCompartmentIntent::Cytosolic,
        );
        let cap_trunc = evaluate_target_core_boundary_caps_with_reference(
            full(&trunc_c_his),
            &prof_trunc,
            Some(&ref_wt),
        );
        assert!(cap_trunc.cuts_structured_element);
    }

    #[test]
    fn test_audit_inter_domain_linkers_with_optional_ca_handles_unmodeled_tag_overhang() {
        // 8-aa N-tag (None in ca_coords) + Domain 1 (12 aa) + 5-aa GGGGS linker + Domain 2 (12 aa)
        let seq = parse_seq("MHHHHHHGACDEFGHIKLMNGGGGSACDEFGHIKLMN");
        let spans = [
            ConstructSpan1::from_raw_1based(9, 20).unwrap(),
            ConstructSpan1::from_raw_1based(26, 37).unwrap(),
        ];
        let mut opt_ca: Vec<Option<[f32; 3]>> = vec![None; seq.len()];
        // Unmodeled N-tag [0..8] stays None; Domain 1 end anchor [19] = (0,0,0), Domain 2 start anchor [25] = (25,0,0)
        for slot in &mut opt_ca[8..20] {
            *slot = Some([0.0, 0.0, 0.0]);
        }
        for slot in &mut opt_ca[25..37] {
            *slot = Some([25.0, 0.0, 0.0]);
        }
        let linkers = audit_inter_domain_linkers_with_optional_ca(&seq, &spans, Some(&opt_ca));
        assert_eq!(linkers.len(), 1);
        assert_eq!(
            linkers[0].span,
            ConstructSpan1::from_raw_1based(21, 25).unwrap()
        );
        assert_eq!(linkers[0].end_to_end_distance_a, Some(25.0));
        assert!(linkers[0].is_geometrically_strained);
    }
}
