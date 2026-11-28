//! `SantaLucia` (1998) & `Owczarzy` et al. (2004, 2008) Nearest-Neighbor PCR Primer Design &
//! Overhang Assembly (`pvault_core::dna::primers`).
//!
//! References:
//! - `SantaLucia`, J. Jr. (1998), *PNAS* 95(4):1460–1465, Table 1, Eq. 3 & Eq. 6
//! - `Owczarzy`, R., You, Y., Moreira, B. G., Manthey, J. A., Huang, L., Behlke, M. A., &
//!   Walder, J. A. (2004), *Biochemistry* 43(12):3537–3554, Eq. 22 (monovalent regime)
//! - `Owczarzy`, R., Moreira, B. G., You, Y., Behlke, M. A., & Walder, J. A. (2008),
//!   *Biochemistry* 47(19):5336–5353, Eqs. 16–22 (divalent $\text{Mg}^{2+}$ & mixed-ion regimes)
//! - von Ahsen, N., Wittwer, C. T., & Schütz, E. (2001), *Clin. Chem.* 47(11):1956–1961
//!   (`Mg2+:dNTP` chelation equilibrium, `K_a = 3.0e4 M^-1`)
//!
//! Enforces `INV-DNA-SCI-FIDELITY-4`.

use super::orf::reverse_complement_bytes;
use super::transl_tables::{BASE_ENC_LUT, complement_base_code, encode_base};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Minimum annealing primer length (`18 bp`).
pub const MIN_PRIMER_LEN: usize = 18;
/// Maximum annealing primer length (`30 bp`).
pub const MAX_PRIMER_LEN: usize = 30;
/// Maximum permitted user-supplied custom Gibson overhang length (`60 bp`).
pub const MAX_CUSTOM_OVERHANG_LEN: usize = 60;
/// Target PCR annealing melting temperature (`60.0 °C`).
pub const TARGET_PRIMER_TM_C: f64 = 60.0;
/// Standard PCR monovalent cation molarity (`50 mM = 0.050 M` K+/Na+).
pub const DEFAULT_NA_MOLAR: f64 = 0.050;
/// Standard PCR free divalent magnesium molarity (`1.5 mM = 0.0015 M` free Mg2+).
pub const DEFAULT_PCR_MG_MOLAR: f64 = 0.0015;
/// Standard PCR excess primer concentration (`250 nM = 2.5e-7 M`).
pub const DEFAULT_PRIMER_CONC_MOLAR: f64 = 250e-9;
/// Universal gas constant (`cal / (mol * K)`).
const GAS_CONSTANT_CAL: f64 = 1.987;
/// Association constant `K_a` for `Mg2+:dNTP` chelation (von Ahsen et al. 2001).
const MG_DNTP_KA_PER_MOLAR: f64 = 3.0e4;

/// `SantaLucia` (1998) Table 1 unified nearest-neighbor $\Delta H^\circ$ (`kcal/mol * 10`, `32 B`
/// `.rodata`) indexed by 4-bit TCAG dinucleotide `(b0 << 2) | b1` (`T=0, C=1, A=2, G=3`).
pub const SANTALUCIA_NN_DH_Q10: [i16; 16] = [
    -79,  //  0: TT (AA/TT)
    -82,  //  1: TC (GA/CT)
    -72,  //  2: TA (TA/AT)
    -85,  //  3: TG (CA/GT)
    -78,  //  4: CT (CT/GA)
    -80,  //  5: CC (GG/CC)
    -85,  //  6: CA (CA/GT)
    -106, //  7: CG (CG/GC)
    -72,  //  8: AT (AT/TA)
    -84,  //  9: AC (GT/CA)
    -79,  // 10: AA (AA/TT)
    -78,  // 11: AG (CT/GA)
    -84,  // 12: GT (GT/CA)
    -98,  // 13: GC (GC/CG)
    -82,  // 14: GA (GA/CT)
    -80,  // 15: GG (GG/CC)
];

/// `SantaLucia` (1998) Table 1 unified nearest-neighbor $\Delta S^\circ$ (`cal/(mol*K) * 10`, `32 B`
/// `.rodata`) indexed by 4-bit TCAG dinucleotide `(b0 << 2) | b1`.
pub const SANTALUCIA_NN_DS_Q10: [i16; 16] = [
    -222, //  0: TT
    -222, //  1: TC
    -213, //  2: TA
    -227, //  3: TG
    -210, //  4: CT
    -199, //  5: CC
    -227, //  6: CA
    -272, //  7: CG
    -204, //  8: AT
    -224, //  9: AC
    -222, // 10: AA
    -210, // 11: AG
    -224, // 12: GT
    -244, // 13: GC
    -222, // 14: GA
    -199, // 15: GG
];

// Compile-time verification of exact Watson-Crick reverse-complement symmetry for all 16 steps.
const _: () = {
    let mut d = 0usize;
    while d < 16 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Loop invariant d < 16 guarantees (d >> 2) and (d & 3) are in 0..4"
        )]
        let b0 = (d >> 2) as u8;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Loop invariant d < 16 guarantees (d & 3) is in 0..4"
        )]
        let b1 = (d & 3) as u8;
        let rc = ((complement_base_code(b1) as usize) << 2) | (complement_base_code(b0) as usize);
        assert!(SANTALUCIA_NN_DH_Q10[d] == SANTALUCIA_NN_DH_Q10[rc]);
        assert!(SANTALUCIA_NN_DS_Q10[d] == SANTALUCIA_NN_DS_Q10[rc]);
        d += 1;
    }
};

/// Closed 1-byte PCR primer direction (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PrimerDirection {
    Forward = 1,
    Reverse = 2,
}

const _: () = assert!(core::mem::size_of::<PrimerDirection>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PrimerDirection>>() == 1);

/// Closed 1-byte 5' cloning overhang preset (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PrimerOverhangPreset {
    #[default]
    None = 0,
    GoldenGateBsaI = 1,
    GoldenGateBsmBI = 2,
    GibsonCustom = 3,
}

const _: () = assert!(core::mem::size_of::<PrimerOverhangPreset>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PrimerOverhangPreset>>() == 1);

impl PrimerOverhangPreset {
    /// Strict parser accepting canonical wire tokens.
    #[must_use]
    pub fn from_str_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "none" => Some(Self::None),
            "golden_gate_bsa_i" | "golden_gate_bsai" | "bsai" => Some(Self::GoldenGateBsaI),
            "golden_gate_bsm_bi" | "golden_gate_bsmbi" | "bsmbi" => Some(Self::GoldenGateBsmBI),
            "gibson_custom" | "gibson" | "custom" => Some(Self::GibsonCustom),
            _ => None,
        }
    }
}

/// Closed 1-byte duplex stoichiometry & symmetry mode for [`owczarzy_2008_tm_c`]
/// (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DuplexAnnealingMode {
    /// Primer-template PCR heteroduplex annealing with excess primer (`primer_conc_molar` = $p$,
    /// `template_conc_molar` = $t$): effective strand factor $k = \max(p, t) - 0.5\min(p, t)$
    /// (reducing to $k = p$ when $t = 0$) and $\Delta S_{\text{sym}} = 0$ unconditionally (no
    /// homoduplex self-complementarity penalty even on palindromic primer cores).
    #[default]
    HeteroduplexExcessPrimer = 1,
    /// Equimolar non-self-complementary duplex (`primer_conc_molar` = total strand concentration
    /// `C_T`, matching [`santalucia_1998_tm_c`]; `template_conc_molar` ignored): `k = C_T / 4` and
    /// `dS_sym = 0`.
    EquimolarNonSelfComp = 2,
    /// Self-complementary homoduplex (`primer_conc_molar` = total strand concentration `C_T`;
    /// `template_conc_molar` ignored): `k = C_T` and `dS_sym = -1.4 cal/(mol*K)` applied
    /// unconditionally.
    HomoduplexSelfComp = 3,
}

const _: () = assert!(core::mem::size_of::<DuplexAnnealingMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DuplexAnnealingMode>>() == 1);

/// Cohesive buffer and strand-concentration parameters for [`owczarzy_2008_tm_c`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PcrBufferConditions {
    /// Monovalent cation molarity `[Mon+] = [Na+] + [K+] + 0.5*[Tris]`.
    pub monovalent_molar: f64,
    /// Total divalent magnesium molarity `[Mg2+]_total`.
    pub mg_molar: f64,
    /// Total dNTP molarity for von Ahsen et al. (2001) `Mg2+:dNTP` chelation
    /// (`0.0` when `mg_molar` already specifies free `[Mg2+]`).
    pub dntps_molar: f64,
    /// Primer molarity `p` (in `HeteroduplexExcessPrimer`) or total strand molarity `C_T` (in
    /// `EquimolarNonSelfComp` / `HomoduplexSelfComp`).
    pub primer_conc_molar: f64,
    /// Trace template molarity $t$ (used strictly in `HeteroduplexExcessPrimer`; `0.0` for PCR).
    pub template_conc_molar: f64,
    /// Duplex stoichiometry and symmetry mode.
    pub mode: DuplexAnnealingMode,
}

impl PcrBufferConditions {
    /// Standard PCR annealing buffer (`50 mM` monovalent K+/Na+, `1.5 mM` free Mg2+, `250 nM`
    /// excess primer, trace template `0 nM`, heteroduplex primer-template annealing).
    pub const DEFAULT_PCR: Self = Self {
        monovalent_molar: DEFAULT_NA_MOLAR,
        mg_molar: DEFAULT_PCR_MG_MOLAR,
        dntps_molar: 0.0,
        primer_conc_molar: DEFAULT_PRIMER_CONC_MOLAR,
        template_conc_molar: 0.0,
        mode: DuplexAnnealingMode::HeteroduplexExcessPrimer,
    };
}

impl Default for PcrBufferConditions {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT_PCR
    }
}

/// Deterministic PCR cloning primer with `Owczarzy` et al. (2008) + `SantaLucia` (1998)
/// nearest-neighbor `Tm` (`50 mM` monovalent, `1.5 mM` free Mg2+, `250 nM` excess primer,
/// heteroduplex annealing) on the annealing core and optional 5' Golden Gate / Gibson overhang
/// (`INV-DNA-SCI-FIDELITY-4`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CloningPrimerDto {
    pub direction: PrimerDirection,
    /// Template-annealing 3' core (`18..=30 bp`, uppercase `A/C/G/T`).
    pub annealing_seq: String,
    /// Optional 5' Golden Gate or custom Gibson overhang (`""` when none).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub overhang_seq: String,
    /// Full synthesis oligo (`overhang_seq + annealing_seq`).
    pub full_seq: String,
    pub length_bp: u16,
    pub annealing_length_bp: u16,
    /// `Owczarzy` (2008) + `SantaLucia` (1998) PCR heteroduplex `Tm` (°C, `50 mM K+/Na+`,
    /// `1.5 mM` free Mg2+, `250 nM` excess primer) of `annealing_seq`.
    pub tm_c: f32,
    /// GC percentage (`0.0..=100.0`) of `annealing_seq`.
    pub gc_pct: f32,
}

/// Evaluates whether an ACGT byte slice is strictly self-complementary (`seq == revcomp(seq)`).
#[must_use]
fn is_self_complementary(seq: &[u8]) -> bool {
    let n = seq.len();
    if n == 0 || !n.is_multiple_of(2) {
        return false;
    }
    for i in 0..(n / 2) {
        let a = BASE_ENC_LUT[seq[i] as usize];
        let b = BASE_ENC_LUT[seq[n - 1 - i] as usize];
        if a >= 4 || b >= 4 || complement_base_code(a) != b {
            return false;
        }
    }
    true
}

/// Computes exact `SantaLucia` (1998) unified nearest-neighbor melting temperature (`°C`) for a DNA
/// oligonucleotide at `na_molar` (`[Na+]_eq`, e.g. `0.050 M`) and `primer_conc_molar` (`C_T`, e.g.
/// `250e-9 M`), using exact Table 1 initiation parameters, self-complementarity symmetry
/// (`dS_sym = -1.4`, `x = 1` vs `x = 4` non-self-complementary), and Eq. 6 salt correction.
///
/// Returns `None` if `seq` has length `< 2` or contains non-ACGTU bases.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Primer lengths (2..=60 bp) convert losslessly to f64"
)]
pub fn santalucia_1998_tm_c(seq: &[u8], na_molar: f64, primer_conc_molar: f64) -> Option<f64> {
    let n = seq.len();
    if n < 2
        || !na_molar.is_finite()
        || na_molar <= 0.0
        || !primer_conc_molar.is_finite()
        || primer_conc_molar <= 0.0
    {
        return None;
    }
    let first = encode_base(seq[0])?;
    let last = encode_base(seq[n - 1])?;

    let mut dh_kcal = 0.0f64;
    let mut ds_cal = 0.0f64;

    // Terminal initiation parameters (SantaLucia 1998 Table 1):
    // G/C (code & 1 == 1): dH = +0.1, dS = -2.8
    // A/T (code & 1 == 0): dH = +2.3, dS = +4.1
    for term in [first, last] {
        if (term & 1) == 1 {
            dh_kcal += 0.1;
            ds_cal -= 2.8;
        } else {
            dh_kcal += 2.3;
            ds_cal += 4.1;
        }
    }

    let mut prev = first;
    for &b in &seq[1..] {
        let cur = encode_base(b)?;
        let step = ((prev as usize) << 2) | (cur as usize);
        dh_kcal += f64::from(SANTALUCIA_NN_DH_Q10[step]) * 0.1;
        ds_cal += f64::from(SANTALUCIA_NN_DS_Q10[step]) * 0.1;
        prev = cur;
    }

    let self_comp = is_self_complementary(seq);
    let x_denom = if self_comp {
        ds_cal -= 1.4;
        1.0
    } else {
        4.0
    };

    // SantaLucia (1998) Eq. 6 monovalent cation entropy correction.
    let ds_salt = ds_cal + 0.368 * ((n - 1) as f64) * na_molar.ln();
    let denom = ds_salt + GAS_CONSTANT_CAL * (primer_conc_molar / x_denom).ln();
    // Enforce physical thermodynamic sign bounds (dH < 0, dS_eff < 0 => T_m > 0 K).
    if dh_kcal >= 0.0 || !dh_kcal.is_finite() || denom >= -1e-9 || !denom.is_finite() {
        return None;
    }
    let tm = (1000.0 * dh_kcal) / denom - 273.15;
    tm.is_finite().then_some(tm)
}

/// Computes standard-state (`1 M Na+`) `SantaLucia` (1998) Table 1 nearest-neighbor enthalpy
/// (`kcal/mol`), entropy (`cal/(mol*K)`), and GC base count for `seq`.
fn santalucia_1m_dh_ds_gc(seq: &[u8]) -> Option<(f64, f64, usize)> {
    let n = seq.len();
    if n < 2 {
        return None;
    }
    let first = encode_base(seq[0])?;
    let last = encode_base(seq[n - 1])?;

    let mut dh_kcal = 0.0f64;
    let mut ds_cal = 0.0f64;
    for term in [first, last] {
        if (term & 1) == 1 {
            dh_kcal += 0.1;
            ds_cal -= 2.8;
        } else {
            dh_kcal += 2.3;
            ds_cal += 4.1;
        }
    }

    let mut gc_count = usize::from((first & 1) == 1);
    let mut prev = first;
    for &b in &seq[1..] {
        let cur = encode_base(b)?;
        gc_count += usize::from((cur & 1) == 1);
        let step = ((prev as usize) << 2) | (cur as usize);
        dh_kcal += f64::from(SANTALUCIA_NN_DH_Q10[step]) * 0.1;
        ds_cal += f64::from(SANTALUCIA_NN_DS_Q10[step]) * 0.1;
        prev = cur;
    }
    Some((dh_kcal, ds_cal, gc_count))
}

/// Solves free `[Mg2+]` under von Ahsen et al. (2001) `Mg2+:dNTP` chelation (`K_a = 3.0e4 M^-1`)
/// using the cancellation-free Citardauq root when `b >= 0`, guaranteeing strict positivity and
/// monotonicity for all `[Mg2+] > 0`.
#[inline]
fn free_mg_after_dntp_chelation(mg_total: f64, dntps: f64) -> f64 {
    if mg_total <= 0.0 || dntps <= 0.0 {
        return mg_total.max(0.0);
    }
    let b_quad = MG_DNTP_KA_PER_MOLAR * (dntps - mg_total) + 1.0;
    let disc = (b_quad * b_quad + 4.0 * MG_DNTP_KA_PER_MOLAR * mg_total).sqrt();
    if b_quad >= 0.0 {
        (2.0 * mg_total) / (b_quad + disc)
    } else {
        (-b_quad + disc) / (2.0 * MG_DNTP_KA_PER_MOLAR)
    }
}

/// Evaluates the Owczarzy et al. (2004, 2008) reciprocal melting temperature correction
/// `delta(1/T_m)` (`K^-1`) across all 3 ionic regimes:
/// - Regime 1 (`[Mon+] > 0` and (`[Mg2+]_free == 0` or `R < 0.22`)):
///   Owczarzy et al. (2004) Eq. 22 monovalent salt correction.
/// - Regime 2 (`[Mon+] > 0` and `0.22 <= R < 6.0`):
///   Owczarzy et al. (2008) Eqs. 16 & 18–20 competitive mixed-ion correction.
/// - Regime 3 (`[Mon+] == 0` or `R >= 6.0`):
///   Owczarzy et al. (2008) Eq. 16 pure divalent `Mg2+` correction.
#[expect(
    clippy::cast_precision_loss,
    reason = "Oligo length (2..=60 bp) converts losslessly to f64"
)]
fn owczarzy_2008_inv_tm_correction(
    mon_molar: f64,
    mg_free_molar: f64,
    f_gc: f64,
    n_bases: usize,
) -> Option<f64> {
    if mon_molar <= 0.0 && mg_free_molar <= 0.0 {
        return None;
    }
    let mut coef_a = 3.92f64;
    let coef_b = -0.911f64;
    let coef_c = 6.26f64;
    let mut coef_d = 1.42f64;
    let coef_e = -48.2f64;
    let coef_f = 52.5f64;
    let mut coef_g = 8.31f64;

    if mon_molar > 0.0 {
        let ratio = if mg_free_molar > 0.0 {
            mg_free_molar.sqrt() / mon_molar
        } else {
            0.0
        };
        if ratio < 0.22 {
            let ln_mon = mon_molar.ln();
            return Some((4.29 * f_gc - 3.95) * 1e-5 * ln_mon + 9.40e-6 * ln_mon * ln_mon);
        }
        if ratio < 6.0 {
            let ln_mon = mon_molar.ln();
            coef_a = 3.92 * (0.843 - 0.352 * mon_molar.sqrt() * ln_mon);
            coef_d = 1.42 * (1.279 - 4.03e-3 * ln_mon - 8.03e-3 * ln_mon * ln_mon);
            coef_g = 8.31 * (0.486 - 0.258 * ln_mon + 5.25e-3 * ln_mon * ln_mon * ln_mon);
        }
    }

    let ln_mg = mg_free_molar.ln();
    let len_term = 1.0 / (2.0 * ((n_bases - 1) as f64));
    let corr = (coef_a
        + coef_b * ln_mg
        + f_gc * (coef_c + coef_d * ln_mg)
        + len_term * (coef_e + coef_f * ln_mg + coef_g * ln_mg * ln_mg))
        * 1e-5;
    corr.is_finite().then_some(corr)
}

/// Computes canonical `Owczarzy` et al. (2008) divalent $\text{Mg}^{2+}$ + monovalent cation
/// nearest-neighbor melting temperature (`°C`) over `SantaLucia` (1998) Table 1 (`1 M Na+`)
/// parameters, handling all 3 ionic regimes (`R < 0.22`, `0.22 <= R < 6.0`, `R >= 6.0`),
/// optional von Ahsen et al. (2001) $\text{Mg}^{2+}\text{:dNTP}$ chelation, and explicit
/// [`DuplexAnnealingMode`] stoichiometry/symmetry (`INV-DNA-SCI-FIDELITY-4`).
///
/// Returns `None` if `seq.len() < 2`, contains non-ACGTU bases, or any buffer/thermodynamic bound
/// is unphysical.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Oligo length and GC base count (2..=60 bp) convert losslessly to f64"
)]
pub fn owczarzy_2008_tm_c(seq: &[u8], buf: PcrBufferConditions) -> Option<f64> {
    if !buf.monovalent_molar.is_finite()
        || buf.monovalent_molar < 0.0
        || !buf.mg_molar.is_finite()
        || buf.mg_molar < 0.0
        || !buf.dntps_molar.is_finite()
        || buf.dntps_molar < 0.0
        || !buf.primer_conc_molar.is_finite()
        || buf.primer_conc_molar <= 0.0
        || !buf.template_conc_molar.is_finite()
        || buf.template_conc_molar < 0.0
    {
        return None;
    }

    let (dh_kcal, mut ds_cal, gc_count) = santalucia_1m_dh_ds_gc(seq)?;
    let k_molar = match buf.mode {
        DuplexAnnealingMode::HeteroduplexExcessPrimer => {
            let c_hi = buf.primer_conc_molar.max(buf.template_conc_molar);
            let c_lo = buf.primer_conc_molar.min(buf.template_conc_molar);
            c_hi - 0.5 * c_lo
        }
        DuplexAnnealingMode::EquimolarNonSelfComp => buf.primer_conc_molar / 4.0,
        DuplexAnnealingMode::HomoduplexSelfComp => {
            ds_cal -= 1.4;
            buf.primer_conc_molar
        }
    };
    if !k_molar.is_finite() || k_molar <= 0.0 {
        return None;
    }

    let denom_1m = ds_cal + GAS_CONSTANT_CAL * k_molar.ln();
    if dh_kcal >= 0.0 || !dh_kcal.is_finite() || denom_1m >= -1e-9 || !denom_1m.is_finite() {
        return None;
    }
    let tm_1m_k = (1000.0 * dh_kcal) / denom_1m;
    if !tm_1m_k.is_finite() || tm_1m_k <= 0.0 {
        return None;
    }

    let mg_free = free_mg_after_dntp_chelation(buf.mg_molar, buf.dntps_molar);
    let f_gc = (gc_count as f64) / (seq.len() as f64);
    let corr = owczarzy_2008_inv_tm_correction(buf.monovalent_molar, mg_free, f_gc, seq.len())?;

    let inv_tm_k = (1.0 / tm_1m_k) + corr;
    if !inv_tm_k.is_finite() || inv_tm_k <= 0.0 {
        return None;
    }
    let tm_c = (1.0 / inv_tm_k) - 273.15;
    tm_c.is_finite().then_some(tm_c)
}

/// Validates and normalizes an optional custom 5' overhang strictly to uppercase `{A, C, G, T}`
/// with length `<= MAX_CUSTOM_OVERHANG_LEN` (`60 bp`).
///
/// # Errors
/// Returns an actionable error if `raw` contains non-ACGT characters or exceeds `60 bp`.
pub fn validate_custom_overhang(raw: &str, label: &str) -> Result<String, String> {
    let cleaned: String = raw
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if cleaned.len() > MAX_CUSTOM_OVERHANG_LEN {
        return Err(format!(
            "{label} overhang length {} bp exceeds maximum {MAX_CUSTOM_OVERHANG_LEN} bp",
            cleaned.len()
        ));
    }
    if let Some(bad) = cleaned
        .bytes()
        .find(|&b| !matches!(b, b'A' | b'C' | b'G' | b'T'))
    {
        return Err(format!(
            "{label} overhang contains invalid character '{}'; only A, C, G, T are permitted",
            bad as char
        ));
    }
    Ok(cleaned)
}

fn resolve_overhangs(
    preset: PrimerOverhangPreset,
    starts_with_atg: bool,
    custom_fwd: Option<&str>,
    custom_rev: Option<&str>,
) -> Result<(String, String), String> {
    match preset {
        PrimerOverhangPreset::None => Ok((String::new(), String::new())),
        // Standard 4-nt spacer (`GCTA`) + Type IIS site (`GGTCTC` / `CGTCTC`) + 1-nt spacer (`A`) + MoClo scar:
        // - Forward: `5'-AATG-3'` without duplicating an existing `ATG` start codon (`A` + CDS `ATG...` -> `AATG`).
        // - Reverse: `5'-AAGC-3'` on the bottom strand (`revcomp("GCTT") == "AAGC"`), yielding the canonical
        //   non-palindromic MoClo `5'-GCTT-3'` top-strand 3' sticky end immediately after the CDS stop codon.
        PrimerOverhangPreset::GoldenGateBsaI => {
            let fwd = if starts_with_atg {
                "GCTAGGTCTCAA"
            } else {
                "GCTAGGTCTCAAATG"
            };
            Ok((fwd.to_owned(), "GCTAGGTCTCAAAGC".to_owned()))
        }
        PrimerOverhangPreset::GoldenGateBsmBI => {
            let fwd = if starts_with_atg {
                "GCTACGTCTCAA"
            } else {
                "GCTACGTCTCAAATG"
            };
            Ok((fwd.to_owned(), "GCTACGTCTCAAAGC".to_owned()))
        }
        PrimerOverhangPreset::GibsonCustom => {
            let fwd = match custom_fwd {
                Some(s) => validate_custom_overhang(s, "Forward Gibson")?,
                None => String::new(),
            };
            let rev = match custom_rev {
                Some(s) => validate_custom_overhang(s, "Reverse Gibson")?,
                None => String::new(),
            };
            Ok((fwd, rev))
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Primer length (18..=30 bp) converts losslessly to f32"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Validated Tm and GC% are finite bounded scalars"
)]
fn select_best_annealing_primer(
    template_5_to_3: &[u8],
    direction: PrimerDirection,
    overhang: String,
) -> Option<CloningPrimerDto> {
    if template_5_to_3.len() < MIN_PRIMER_LEN {
        return None;
    }
    let max_len = template_5_to_3.len().min(MAX_PRIMER_LEN);
    let mut best: Option<(f64, usize, f64, f32)> = None;

    for len in MIN_PRIMER_LEN..=max_len {
        let cand = &template_5_to_3[..len];
        let Some(tm) = owczarzy_2008_tm_c(cand, PcrBufferConditions::DEFAULT_PCR) else {
            continue;
        };
        let gc_count = cand
            .iter()
            .filter(|&&b| matches!(b.to_ascii_uppercase(), b'G' | b'C'))
            .count();
        let gc_pct = (gc_count as f32) * 100.0 / (len as f32);

        // Penalty = |Tm - 60 C| with gentle 3' GC-clamp preference and penalty against >= 4 GC run at 3'.
        let mut score = (tm - TARGET_PRIMER_TM_C).abs();
        let last_gc = matches!(cand[len - 1].to_ascii_uppercase(), b'G' | b'C');
        let last4_gc = cand[len - 4..]
            .iter()
            .filter(|&&b| matches!(b.to_ascii_uppercase(), b'G' | b'C'))
            .count();
        if last_gc && last4_gc <= 3 {
            score -= 0.35;
        } else if last4_gc == 4 {
            score += 0.75;
        }
        if !(40.0..=60.0).contains(&gc_pct) {
            score += 0.25;
        }
        if best.is_none_or(|(best_score, _, _, _)| score < best_score - 1e-9) {
            best = Some((score, len, tm, gc_pct));
        }
    }

    let (_, best_len, best_tm, best_gc) = best?;
    let annealing_seq = String::from_utf8(template_5_to_3[..best_len].to_vec()).ok()?;
    let full_seq = format!("{overhang}{annealing_seq}");
    let length_bp = u16::try_from(full_seq.len()).unwrap_or(u16::MAX);
    let annealing_length_bp = u16::try_from(best_len).unwrap_or(u16::MAX);

    Some(CloningPrimerDto {
        direction,
        annealing_seq,
        overhang_seq: overhang,
        full_seq,
        length_bp,
        annealing_length_bp,
        tm_c: (best_tm * 10.0).round() as f32 / 10.0,
        gc_pct: (best_gc * 10.0).round() / 10.0,
    })
}

/// Normalizes input nucleotide bytes to uppercase DNA (`a/c/g/t -> A/C/G/T`, `U/u -> T`) with
/// a zero-allocation fast path when already uppercase without `U` (`INV-DNA-CASE-RNA-NORM-4`).
fn normalize_template_dna_upper(raw: &[u8]) -> Cow<'_, [u8]> {
    if raw.iter().any(|&b| b.is_ascii_lowercase() || b == b'U') {
        Cow::Owned(
            raw.iter()
                .map(|&b| {
                    let up = b.to_ascii_uppercase();
                    if up == b'U' { b'T' } else { up }
                })
                .collect(),
        )
    } else {
        Cow::Borrowed(raw)
    }
}

/// Designs deterministic forward & reverse PCR cloning primers (`18..=30 bp`, `Tm ~ 60 °C`) for
/// `dna` (`A/C/G/T`, case-insensitive, RNA `U` normalized to `T`) with optional Golden Gate or
/// custom Gibson 5' overhangs.
///
/// Returns `(None, None)` cleanly when `dna.len() < 18` (`MIN_PRIMER_LEN`).
///
/// # Errors
/// Returns a validation error if `GibsonCustom` overhangs contain non-ACGT bases or exceed `60 bp`.
pub fn design_cloning_primers(
    dna: &str,
    preset: PrimerOverhangPreset,
    custom_fwd_overhang: Option<&str>,
    custom_rev_overhang: Option<&str>,
) -> Result<(Option<CloningPrimerDto>, Option<CloningPrimerDto>), String> {
    let norm = normalize_template_dna_upper(dna.as_bytes());
    let bytes = norm.as_ref();
    let starts_with_atg = bytes.len() >= 3 && &bytes[..3] == b"ATG";
    let (fwd_oh, rev_oh) = resolve_overhangs(
        preset,
        starts_with_atg,
        custom_fwd_overhang,
        custom_rev_overhang,
    )?;
    if bytes.len() < MIN_PRIMER_LEN {
        return Ok((None, None));
    }
    let fwd = select_best_annealing_primer(bytes, PrimerDirection::Forward, fwd_oh);
    let tail_start = bytes.len().saturating_sub(MAX_PRIMER_LEN);
    let rev_template = reverse_complement_bytes(&bytes[tail_start..]);
    let rev = select_best_annealing_primer(&rev_template, PrimerDirection::Reverse, rev_oh);
    Ok((fwd, rev))
}
