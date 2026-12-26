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
/// Maximum annealing primer length (`32 bp`).
pub const MAX_PRIMER_LEN: usize = 32;
/// Maximum permitted user-supplied custom Gibson overhang length (`60 bp`).
pub const MAX_CUSTOM_OVERHANG_LEN: usize = 60;
/// Target PCR annealing melting temperature (`60.0 °C`).
pub const TARGET_PRIMER_TM_C: f64 = 60.0;
/// Preferred maximum `|Tm_fwd - Tm_rev|` mismatch (`2.5 °C`) for joint primer pairing.
pub const MAX_PRIMER_TM_DIFF_C: f64 = 2.5;
/// Maximum candidate annealing lengths enumerated per primer end (`32 - 18 + 1 = 15`).
const MAX_PRIMER_CANDIDATES: usize = MAX_PRIMER_LEN - MIN_PRIMER_LEN + 1;
/// Maximum full synthesized oligo length (`MAX_CUSTOM_OVERHANG_LEN + MAX_PRIMER_LEN = 92 bp`).
const MAX_FULL_PRIMER_LEN: usize = MAX_CUSTOM_OVERHANG_LEN + MAX_PRIMER_LEN;
/// Minimum contiguous Watson-Crick stem length (`2 bp`) evaluated for thermodynamic secondary structure.
const MIN_THERMO_STEM_BP: usize = 2;
/// Minimum physically feasible ssDNA intramolecular hairpin loop length (`3 nt`).
const MIN_HAIRPIN_LOOP_NT: usize = 3;
/// Reference temperature `37.0 °C` (`310.15 K`) for `SantaLucia` (1998/2004) $\Delta G^\circ_{37}$ scoring.
const THERMO_TEMP_37C_K: f64 = 310.15;
/// Universal gas constant in `kcal / (mol * K)` (`GAS_CONSTANT_CAL * 1e-3`).
const GAS_CONSTANT_KCAL: f64 = GAS_CONSTANT_CAL * 1e-3;
/// `SantaLucia` & Hicks (2004) Table 4 DNA hairpin loop initiation $\Delta G^\circ_{37}$ (`kcal/mol`)
/// for loop lengths `n = 3..=9` (`Annu. Rev. Biophys. Biomol. Struct.` 33:415–440).
const HAIRPIN_LOOP_DG37_KCAL: [f64; 7] = [3.5, 3.5, 3.3, 4.0, 4.2, 4.3, 4.5];
/// `SantaLucia` & Hicks (2004) Jacobson–Stockmayer DNA loop-entropy extrapolation factor (`2.44`).
const JACOBSON_STOCKMAYER_COEF: f64 = 2.44;
/// `SantaLucia` & Hicks (2004) A–T base-pair closing / terminal penalty (`+0.5 kcal/mol`).
const HAIRPIN_AT_TERMINAL_PENALTY_KCAL: f64 = 0.5;
/// Thermodynamic $\Delta G^\circ_{37}$ threshold (`kcal/mol`) below which 3' self-/cross-dimers incur penalty.
const DIMER_DG37_PENALTY_THRESHOLD_KCAL: f64 = -2.0;
/// Thermodynamic $\Delta G^\circ_{37}$ threshold (`kcal/mol`) below which 3' intramolecular hairpins incur penalty.
const HAIRPIN_DG37_PENALTY_THRESHOLD_KCAL: f64 = -1.0;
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
    /// Template-annealing 3' core (`18..=32 bp`, uppercase `A/C/G/T`).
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

/// Stack-allocated primer candidate (`18..=32 bp` annealing core + optional `<= 60 bp` 5'
/// overhang, `<= 92 bp` total) with precomputed `Owczarzy` (2008) `Tm`, GC%, single-primer
/// quality penalty, and 2-bit TCAG base codes for zero-allocation `SantaLucia` (1998/2004)
/// thermodynamic secondary-structure screening (`INV-W1A-PRIMER-JOINT-4`, `D6-H4`).
#[derive(Copy, Clone, Debug)]
struct PrimerCandidate {
    len: usize,
    overhang_len: usize,
    tm_c: f64,
    gc_pct: f32,
    single_penalty: f64,
    full_codes: [u8; MAX_FULL_PRIMER_LEN],
}

impl PrimerCandidate {
    const EMPTY: Self = Self {
        len: 0,
        overhang_len: 0,
        tm_c: 0.0,
        gc_pct: 0.0,
        single_penalty: 0.0,
        full_codes: [0xFF; MAX_FULL_PRIMER_LEN],
    };

    #[inline]
    fn full_code_slice(&self) -> &[u8] {
        &self.full_codes[..(self.overhang_len + self.len)]
    }
}

/// Fixed-capacity stack list of valid annealing-core candidates for one primer end (`<= 15`).
struct PrimerCandidateList {
    items: [PrimerCandidate; MAX_PRIMER_CANDIDATES],
    len: usize,
}

impl PrimerCandidateList {
    const fn new() -> Self {
        Self {
            items: [PrimerCandidate::EMPTY; MAX_PRIMER_CANDIDATES],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, cand: PrimerCandidate) {
        if self.len < MAX_PRIMER_CANDIDATES {
            self.items[self.len] = cand;
            self.len += 1;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[PrimerCandidate] {
        &self.items[..self.len]
    }
}

/// Ranked joint `(fwd, rev)` candidate pair under tiered `|Tm_fwd - Tm_rev| <= 2.5 °C` preference.
#[derive(Copy, Clone, Debug)]
struct JointPrimerSelection {
    within_tm_band: bool,
    pair_score: f64,
    tm_diff: f64,
    fwd_idx: usize,
    rev_idx: usize,
}

/// `SantaLucia` (1998) Table 1 terminal initiation `(\Delta H [kcal/mol], \Delta S [cal/(mol*K)])`
/// for a single base-pair duplex end (`G/C` when `code & 1 == 1`, `A/T` when `code & 1 == 0`).
#[inline]
const fn santalucia_1998_terminal_init(code: u8) -> (f64, f64) {
    if (code & 1) == 1 {
        (0.1, -2.8)
    } else {
        (2.3, 4.1)
    }
}

/// `SantaLucia` & Hicks (2004) Table 4 DNA hairpin loop initiation free energy $\Delta G^\circ_{37}$
/// (`kcal/mol`, $T = 310.15\text{ K}$) for loop length `n >= 3`, using the Jacobson–Stockmayer
/// extrapolation `4.5 + 2.44 * R_kcal * T * ln(n / 9.0)` (`R_kcal = 1.987e-3 kcal/(mol*K)`) for
/// `n > 9`.
#[inline]
#[must_use]
fn hairpin_loop_dg37_kcal(loop_len: usize) -> f64 {
    if loop_len < MIN_HAIRPIN_LOOP_NT {
        return f64::INFINITY;
    }
    if loop_len <= 9 {
        HAIRPIN_LOOP_DG37_KCAL[loop_len - 3]
    } else {
        HAIRPIN_LOOP_DG37_KCAL[6]
            + JACOBSON_STOCKMAYER_COEF
                * GAS_CONSTANT_KCAL
                * THERMO_TEMP_37C_K
                * ((loop_len as f64) / 9.0).ln()
    }
}

/// Computes the minimum (most stable / most negative) `SantaLucia` (1998) Table 1 + Eq. 6
/// (`50 mM` monovalent, `37 °C`) free energy $\Delta G^\circ_{37}$ (`kcal/mol`) across all
/// contiguous Watson-Crick complementary stems (`len >= 2 bp`) anchored at the 3' end of
/// `primer_a` aligned antiparallel against `primer_b`, along with whether the most stable stem
/// also pairs `primer_b`'s 3'-terminal base (extendable 3'-to-3' dimer).
#[must_use]
pub(crate) fn min_3prime_duplex_dg37_kcal(primer_a: &[u8], primer_b: &[u8]) -> (f64, bool) {
    let la = primer_a.len();
    let lb = primer_b.len();
    if la < MIN_THERMO_STEM_BP || lb < MIN_THERMO_STEM_BP {
        return (f64::INFINITY, false);
    }
    let ln_na = DEFAULT_NA_MOLAR.ln();
    let mut best_dg = f64::INFINITY;
    let mut best_both_3p = false;

    for j in 0..lb {
        let max_k = la.min(lb - j);
        if max_k < MIN_THERMO_STEM_BP {
            continue;
        }
        let mut dh_nn = 0.0f64;
        let mut ds_nn = 0.0f64;
        let mut prev_b = 0u8;
        let mut k = 0usize;
        while k < max_k {
            let b_cur = primer_b[j + k];
            if b_cur >= 4 || primer_a[la - 1 - k] != complement_base_code(b_cur) {
                break;
            }
            if k > 0 {
                let step = ((prev_b as usize) << 2) | (b_cur as usize);
                dh_nn += f64::from(SANTALUCIA_NN_DH_Q10[step]) * 0.1;
                ds_nn += f64::from(SANTALUCIA_NN_DS_Q10[step]) * 0.1;
                let (dh_i0, ds_i0) = santalucia_1998_terminal_init(primer_b[j]);
                let (dh_i1, ds_i1) = santalucia_1998_terminal_init(b_cur);
                let dh_tot = dh_nn + dh_i0 + dh_i1;
                let ds_salt = ds_nn + ds_i0 + ds_i1 + 0.368 * (k as f64) * ln_na;
                let dg37 = dh_tot - THERMO_TEMP_37C_K * (ds_salt * 1e-3);
                let both_3p = j + k + 1 == lb;
                if dg37 < best_dg - 1e-9 || ((dg37 - best_dg).abs() <= 1e-9 && both_3p) {
                    best_dg = dg37;
                    best_both_3p = both_3p;
                }
            }
            prev_b = b_cur;
            k += 1;
        }
    }
    (best_dg, best_both_3p)
}

/// Computes the minimum (most stable / most negative) `SantaLucia` (1998) + `SantaLucia` & Hicks
/// (2004) Table 4 (`50 mM` monovalent, `37 °C`) unimolecular free energy $\Delta G^\circ_{37}$
/// (`kcal/mol`) across all 3'-anchored intramolecular hairpin stems (`len >= 2 bp`, `loop >= 3 nt`)
/// within `primer`.
#[must_use]
pub(crate) fn min_3prime_hairpin_dg37_kcal(primer: &[u8]) -> f64 {
    let len = primer.len();
    if len < 2 * MIN_THERMO_STEM_BP + MIN_HAIRPIN_LOOP_NT {
        return f64::INFINITY;
    }
    let ln_na = DEFAULT_NA_MOLAR.ln();
    let mut best_dg = f64::INFINITY;

    for i in 0..len {
        let mut dh_nn = 0.0f64;
        let mut ds_nn = 0.0f64;
        let mut prev_l = 0u8;
        let mut k = 0usize;
        // Left base `i + k` and right base `len - 1 - k` must leave >= MIN_HAIRPIN_LOOP_NT bases
        // strictly between them: `(len - 1 - k) - (i + k) - 1 >= 3` <=> `i + 2*k + 4 < len`.
        while i + 2 * k + MIN_HAIRPIN_LOOP_NT + 1 < len {
            let l_cur = primer[i + k];
            if l_cur >= 4 || primer[len - 1 - k] != complement_base_code(l_cur) {
                break;
            }
            if k > 0 {
                let step = ((prev_l as usize) << 2) | (l_cur as usize);
                dh_nn += f64::from(SANTALUCIA_NN_DH_Q10[step]) * 0.1;
                ds_nn += f64::from(SANTALUCIA_NN_DS_Q10[step]) * 0.1;
                let loop_len = (len - 1 - k) - (i + k) - 1;
                let loop_dg = hairpin_loop_dg37_kcal(loop_len);
                let ds_salt = ds_nn + 0.368 * (k as f64) * ln_na;
                let mut dg37 = dh_nn - THERMO_TEMP_37C_K * (ds_salt * 1e-3) + loop_dg;
                // Closing A-T pair penalty (SantaLucia & Hicks 2004) + outer 3' A-T terminal penalty:
                if (l_cur & 1) == 0 {
                    dg37 += HAIRPIN_AT_TERMINAL_PENALTY_KCAL;
                }
                if (primer[i] & 1) == 0 {
                    dg37 += HAIRPIN_AT_TERMINAL_PENALTY_KCAL;
                }
                if dg37 < best_dg {
                    best_dg = dg37;
                }
            }
            prev_l = l_cur;
            k += 1;
        }
    }
    best_dg
}

#[inline]
fn dimer_dg37_penalty(dg37_kcal: f64, both_3p_paired: bool) -> f64 {
    if !dg37_kcal.is_finite() || dg37_kcal >= DIMER_DG37_PENALTY_THRESHOLD_KCAL {
        return 0.0;
    }
    (DIMER_DG37_PENALTY_THRESHOLD_KCAL - dg37_kcal) * 1.2 + if both_3p_paired { 0.75 } else { 0.0 }
}

#[inline]
fn hairpin_dg37_penalty(dg37_kcal: f64) -> f64 {
    if !dg37_kcal.is_finite() || dg37_kcal >= HAIRPIN_DG37_PENALTY_THRESHOLD_KCAL {
        return 0.0;
    }
    HAIRPIN_DG37_PENALTY_THRESHOLD_KCAL - dg37_kcal
}

/// Symmetric 3'-anchored cross-dimer thermodynamic penalty between full synthesized forward and
/// reverse primers (`5' overhang + annealing core`, `D6-H4`).
#[inline]
fn cross_dimer_3prime_penalty(fwd: &PrimerCandidate, rev: &PrimerCandidate) -> f64 {
    let f_full = fwd.full_code_slice();
    let r_full = rev.full_code_slice();
    let (f_dg, f_both) = min_3prime_duplex_dg37_kcal(f_full, r_full);
    let (r_dg, r_both) = min_3prime_duplex_dg37_kcal(r_full, f_full);
    if f_dg < r_dg - 1e-9 {
        dimer_dg37_penalty(f_dg, f_both)
    } else if r_dg < f_dg - 1e-9 {
        dimer_dg37_penalty(r_dg, r_both)
    } else {
        dimer_dg37_penalty(f_dg, f_both || r_both)
    }
}

/// Normalizes either an encoded `0..4` DNA code or an ASCII DNA byte (`A`/`C`/`T`/`G`,
/// case-insensitive) into `0..4`, mapping any unknown/ambiguous byte to `4`.
#[inline]
const fn normalize_dna_code(b: u8) -> u8 {
    if b < 4 {
        b
    } else if let Some(c) = encode_base(b) {
        c
    } else {
        4
    }
}

/// Internal zero-allocation low-complexity / tandem-repeat check on `0..4` encoded annealing cores
/// (`>= 4 bp` homopolymer run, `>= 3` tandem copies of any 2-bp or 3-bp repeat unit, or
/// single-base dominance `>= 60%`, `INV-W7-14`).
#[must_use]
fn primer_codes_have_low_complexity_or_tandem_repeat(codes: &[u8]) -> bool {
    let n = codes.len();
    if n < 4 {
        return false;
    }
    let mut counts = [0usize; 4];
    let mut run = 1usize;
    let first = usize::from(codes[0]);
    if first < 4 {
        counts[first] += 1;
    }
    for i in 1..n {
        let c = usize::from(codes[i]);
        if c < 4 {
            counts[c] += 1;
        }
        if codes[i] == codes[i - 1] {
            run += 1;
            if run >= 4 {
                return true;
            }
        } else {
            run = 1;
        }
    }
    let max_base = counts.into_iter().max().unwrap_or(0);
    if max_base.saturating_mul(5) >= n.saturating_mul(3) {
        return true;
    }
    // Dinucleotide tandem repeat: >= 3 consecutive copies (`>= 6 bp`, e.g., `ACACAC`).
    for i in 0..n.saturating_sub(5) {
        if codes[i] == codes[i + 2]
            && codes[i + 1] == codes[i + 3]
            && codes[i] == codes[i + 4]
            && codes[i + 1] == codes[i + 5]
        {
            return true;
        }
    }
    // Trinucleotide tandem repeat: >= 3 consecutive copies (`>= 9 bp`, e.g., `CAGCAGCAG`).
    for i in 0..n.saturating_sub(8) {
        if codes[i] == codes[i + 3]
            && codes[i + 1] == codes[i + 4]
            && codes[i + 2] == codes[i + 5]
            && codes[i] == codes[i + 6]
            && codes[i + 1] == codes[i + 7]
            && codes[i + 2] == codes[i + 8]
        {
            return true;
        }
    }
    false
}

/// Returns `true` iff a candidate primer annealing sequence (either ASCII DNA bytes or `0..4`
/// encoded base codes) contains a low-complexity or tandem-repeat slippage hazard (`>= 4 bp`
/// homopolymer run, `>= 3` tandem copies of any 2-bp or 3-bp repeat unit, or single-base
/// dominance `>= 60%`, `INV-W7-14`).
#[must_use]
pub fn primer_has_low_complexity_or_tandem_repeat(seq_or_codes: &[u8]) -> bool {
    let n = seq_or_codes.len();
    if n < 4 {
        return false;
    }
    if n <= 64 {
        let mut buf = [0u8; 64];
        for (dst, &b) in buf[..n].iter_mut().zip(seq_or_codes) {
            *dst = normalize_dna_code(b);
        }
        return primer_codes_have_low_complexity_or_tandem_repeat(&buf[..n]);
    }
    let normalized: Vec<u8> = seq_or_codes
        .iter()
        .copied()
        .map(normalize_dna_code)
        .collect();
    primer_codes_have_low_complexity_or_tandem_repeat(&normalized)
}

/// Computes single-primer quality adjustments: 3' GC clamp, 40–60% GC band, and low-complexity /
/// tandem-repeat slippage penalty on `annealing_codes`, plus `SantaLucia` (1998/2004) thermodynamic
/// $\Delta G^\circ_{37}$ 3' self-dimer and 3' intramolecular hairpin penalties across the full
/// synthesized oligo `full_codes` (`5' overhang + annealing core`, `INV-W7-14`, `D6-H4`).
fn single_primer_quality_penalty(annealing_codes: &[u8], full_codes: &[u8], gc_pct: f32) -> f64 {
    let len = annealing_codes.len();
    let mut pen = 0.0f64;
    // G(3) and C(1) both have bit 0 set (`code & 1 == 1`).
    let last_gc = (annealing_codes[len - 1] & 1) == 1;
    let last4_gc = annealing_codes[len - 4..]
        .iter()
        .filter(|&&c| (c & 1) == 1)
        .count();
    if last_gc && last4_gc <= 3 {
        pen -= 0.35;
    } else if last4_gc == 4 {
        pen += 0.75;
    }
    if !(40.0..=60.0).contains(&gc_pct) {
        pen += 0.25;
    }
    if primer_codes_have_low_complexity_or_tandem_repeat(annealing_codes) {
        pen += 1.25;
    }
    // Penalize tandem/homopolymer slippage specifically anchored at the 3' priming end (`>= 4 bp`
    // homopolymer, `>= 3x` dinucleotide, or `>= 3x` trinucleotide repeat) so extension steers
    // onto a unique 3' anchor without perturbing ordinary coding sequences (`INV-W7-14`).
    let tail_homopol4 = len >= 4
        && annealing_codes[len - 4] == annealing_codes[len - 3]
        && annealing_codes[len - 3] == annealing_codes[len - 2]
        && annealing_codes[len - 2] == annealing_codes[len - 1];
    let tail_dinuc3 = len >= 6 && {
        let t = &annealing_codes[len - 6..];
        t[0] == t[2] && t[1] == t[3] && t[0] == t[4] && t[1] == t[5]
    };
    let tail_trinuc3 = len >= 9 && {
        let t = &annealing_codes[len - 9..];
        t[0] == t[3] && t[1] == t[4] && t[2] == t[5] && t[0] == t[6] && t[1] == t[7] && t[2] == t[8]
    };
    if tail_homopol4 || tail_dinuc3 || tail_trinuc3 {
        pen += 6.0;
    }
    let (self_dg, self_both_3p) = min_3prime_duplex_dg37_kcal(full_codes, full_codes);
    pen += dimer_dg37_penalty(self_dg, self_both_3p);
    let hairpin_dg = min_3prime_hairpin_dg37_kcal(full_codes);
    pen += hairpin_dg37_penalty(hairpin_dg);
    pen
}

fn enumerate_primer_candidates(
    template_5_to_3: &[u8],
    overhang_5_to_3: &[u8],
) -> PrimerCandidateList {
    let mut list = PrimerCandidateList::new();
    if template_5_to_3.len() < MIN_PRIMER_LEN {
        return list;
    }
    let oh_len = overhang_5_to_3.len().min(MAX_CUSTOM_OVERHANG_LEN);
    let mut full_codes = [0xFFu8; MAX_FULL_PRIMER_LEN];
    for (idx, &b) in overhang_5_to_3[..oh_len].iter().enumerate() {
        full_codes[idx] = encode_base(b).unwrap_or(0xFF);
    }
    let max_len = template_5_to_3.len().min(MAX_PRIMER_LEN);
    let mut gc_count = 0usize;
    for (idx, &b) in template_5_to_3[..max_len].iter().enumerate() {
        let Some(code) = encode_base(b) else {
            break;
        };
        full_codes[oh_len + idx] = code;
        let len = idx + 1;
        gc_count += usize::from((code & 1) == 1);
        if len >= MIN_PRIMER_LEN {
            let Some(tm_c) =
                owczarzy_2008_tm_c(&template_5_to_3[..len], PcrBufferConditions::DEFAULT_PCR)
            else {
                continue;
            };
            let gc_pct = (gc_count as f32) * 100.0 / (len as f32);
            let annealing_slice = &full_codes[oh_len..(oh_len + len)];
            let full_slice = &full_codes[..(oh_len + len)];
            let single_penalty = single_primer_quality_penalty(annealing_slice, full_slice, gc_pct);
            list.push(PrimerCandidate {
                len,
                overhang_len: oh_len,
                tm_c,
                gc_pct,
                single_penalty,
                full_codes,
            });
        }
    }
    list
}

/// Deterministic strict preference comparator for joint `(fwd, rev)` selections.
fn is_better_joint_selection(
    cand: JointPrimerSelection,
    best: JointPrimerSelection,
    fwd_cands: &[PrimerCandidate],
    rev_cands: &[PrimerCandidate],
) -> bool {
    if cand.within_tm_band != best.within_tm_band {
        return cand.within_tm_band;
    }
    if (cand.pair_score - best.pair_score).abs() > 1e-9 {
        return cand.pair_score < best.pair_score;
    }
    let cand_key = (
        cand.tm_diff.to_bits(),
        fwd_cands[cand.fwd_idx].len + rev_cands[cand.rev_idx].len,
        fwd_cands[cand.fwd_idx].len,
        rev_cands[cand.rev_idx].len,
    );
    let best_key = (
        best.tm_diff.to_bits(),
        fwd_cands[best.fwd_idx].len + rev_cands[best.rev_idx].len,
        fwd_cands[best.fwd_idx].len,
        rev_cands[best.rev_idx].len,
    );
    cand_key < best_key
}

/// Selects the optimal joint `(fwd, rev)` annealing pair enforcing `|Tm_fwd - Tm_rev| <= 2.5 °C`
/// whenever any feasible pair exists in `18..=32 bp` (`INV-W1A-PRIMER-JOINT-4`).
fn select_joint_primer_pair(
    fwd_cands: &PrimerCandidateList,
    rev_cands: &PrimerCandidateList,
) -> Option<(PrimerCandidate, PrimerCandidate)> {
    let fwds = fwd_cands.as_slice();
    let revs = rev_cands.as_slice();
    let mut best: Option<JointPrimerSelection> = None;
    for (fi, f) in fwds.iter().enumerate() {
        for (ri, r) in revs.iter().enumerate() {
            let tm_diff = (f.tm_c - r.tm_c).abs();
            let mean_tm = f64::midpoint(f.tm_c, r.tm_c);
            let within_tm_band = tm_diff <= MAX_PRIMER_TM_DIFF_C;
            let cross_pen = cross_dimer_3prime_penalty(f, r);
            let diff_weight = if within_tm_band { 1.0 } else { 2.0 };
            let pair_score = diff_weight * tm_diff
                + (mean_tm - TARGET_PRIMER_TM_C).abs()
                + f.single_penalty
                + r.single_penalty
                + cross_pen;
            let cand = JointPrimerSelection {
                within_tm_band,
                pair_score,
                tm_diff,
                fwd_idx: fi,
                rev_idx: ri,
            };
            if best.is_none_or(|b| is_better_joint_selection(cand, b, fwds, revs)) {
                best = Some(cand);
            }
        }
    }
    let chosen = best?;
    Some((fwds[chosen.fwd_idx], revs[chosen.rev_idx]))
}

/// Single-end fallback used only when the opposite end has zero valid ACGT candidates.
fn select_single_primer_fallback(cands: &PrimerCandidateList) -> Option<PrimerCandidate> {
    let mut best: Option<(f64, PrimerCandidate)> = None;
    for &c in cands.as_slice() {
        let score = (c.tm_c - TARGET_PRIMER_TM_C).abs() + c.single_penalty;
        if best.is_none_or(|(best_score, _)| score < best_score - 1e-9) {
            best = Some((score, c));
        }
    }
    best.map(|(_, c)| c)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Validated Owczarzy Tm and GC% are finite bounded scalars fitting cleanly in f32"
)]
fn build_primer_dto(
    template_5_to_3: &[u8],
    cand: PrimerCandidate,
    direction: PrimerDirection,
    overhang: String,
) -> Option<CloningPrimerDto> {
    let annealing_seq = String::from_utf8(template_5_to_3[..cand.len].to_vec()).ok()?;
    let full_seq = format!("{overhang}{annealing_seq}");
    let length_bp = u16::try_from(full_seq.len()).unwrap_or(u16::MAX);
    let annealing_length_bp = u16::try_from(cand.len).unwrap_or(u16::MAX);
    Some(CloningPrimerDto {
        direction,
        annealing_seq,
        overhang_seq: overhang,
        full_seq,
        length_bp,
        annealing_length_bp,
        tm_c: (cand.tm_c * 10.0).round() as f32 / 10.0,
        gc_pct: (cand.gc_pct * 10.0).round() / 10.0,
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

/// Designs deterministic jointly-paired forward & reverse PCR cloning primers (`18..=32 bp`,
/// `|Tm_fwd - Tm_rev| <= 2.5 °C` whenever feasible, midpoint `Tm ~ 60 °C`) for `dna`
/// (`A/C/G/T`, case-insensitive, RNA `U` normalized to `T`) with optional Golden Gate or custom
/// Gibson 5' overhangs (`INV-W1A-PRIMER-JOINT-4`).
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
    let tail_start = bytes.len().saturating_sub(MAX_PRIMER_LEN);
    let rev_template = reverse_complement_bytes(&bytes[tail_start..]);
    let fwd_cands = enumerate_primer_candidates(bytes, fwd_oh.as_bytes());
    let rev_cands = enumerate_primer_candidates(&rev_template, rev_oh.as_bytes());

    if let Some((fwd_cand, rev_cand)) = select_joint_primer_pair(&fwd_cands, &rev_cands) {
        let fwd = build_primer_dto(bytes, fwd_cand, PrimerDirection::Forward, fwd_oh);
        let rev = build_primer_dto(&rev_template, rev_cand, PrimerDirection::Reverse, rev_oh);
        return Ok((fwd, rev));
    }

    let fwd = select_single_primer_fallback(&fwd_cands)
        .and_then(|c| build_primer_dto(bytes, c, PrimerDirection::Forward, fwd_oh));
    let rev = select_single_primer_fallback(&rev_cands)
        .and_then(|c| build_primer_dto(&rev_template, c, PrimerDirection::Reverse, rev_oh));
    Ok((fwd, rev))
}
