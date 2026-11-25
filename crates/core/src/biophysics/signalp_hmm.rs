//! First-principles 3-state (`n`/`h`/`c` + Sec/SPI `(-3, -1)` cleavage + competing TM1
//! signal-anchor) Nielsen & Krogh (1998) SignalP-HMM over the N-terminal prefix (`<= 70 aa`).
//!
//! ## Architecture & Mathematical Guarantees
//! * **3-Branch Competing Generative HMM (`INV-S1A-ZERO-HEAP-HMM-1`)**: Evaluates exact
//!   forward partition functions in `f64` likelihood-ratio space relative to cytosolic background
//!   (`Z_BG = 1.0`) across three mutually exclusive hypotheses:
//!   1. **Cytosolic / Globular Background (`BG`)**: prior `SIGNALP_PRIOR_BG`.
//!   2. **Cleavable Sec/SPI Signal Peptide (`SP`)**: explicit-duration chain
//!      `n (1..=24) -> h (7..=16) -> c_pre (0..=9) -> c_-3 -> c_-2 -> c_-1 | m_+1 -> m_+2 -> BG`
//!      scoring every valid cleavage position `c in 15..=min(64, L - 2)` simultaneously.
//!   3. **Uncleaved N-Terminal TM1 Signal Anchor (`TM1`)**: explicit-duration chain
//!      `sa_n (0..=40) -> 3-aa N-belt -> sa_core (9..=19) -> 3-aa C-belt -> 10-aa sa_c -> BG`.
//! * **Zero Heap Allocations & Zero Transcendentals in Inner Loop**: All 126 chain states and the
//!   65-entry cleavage accumulator reside on the stack (`< 4 KiB`), with `f64` likelihood ratios
//!   strictly bounded in `[0.004, 24.0]` so `0.004^60 >> f64::MIN_POSITIVE` and
//!   `24.0^60 << f64::MAX` without Rabiner renormalization branches or `exp()`/`ln()` calls.
//! * **Terminus Totality (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`)**: All public entry points accept
//!   [`PolypeptideSlice`] or explicit [`SequenceTermini`] and return pure cytosolic background
//!   whenever `!termini.has_intact_n_term()`.

use super::signalp_hmm_luts::{
    SIGNALP_C_PRE_ENTRY_PROB, SIGNALP_EMIT_C_PRE_32, SIGNALP_EMIT_CLEAVE_5X32, SIGNALP_EMIT_H_32,
    SIGNALP_EMIT_N_32, SIGNALP_EMIT_SA_C_32, SIGNALP_EMIT_SA_H_BELT_32, SIGNALP_EMIT_SA_H_CORE_32,
    SIGNALP_EMIT_SA_N_32, SIGNALP_H_EXIT_PROB, SIGNALP_N_EXIT_PROB, SIGNALP_PRIOR_BG,
    SIGNALP_PRIOR_SP, SIGNALP_PRIOR_TM1, SIGNALP_SA_CORE_EXIT_PROB, SIGNALP_SA_N_DIRECT_PROB,
    SIGNALP_SA_N_EXIT_PROB,
};
use crate::types::{PolypeptideSlice, SequenceTermini};
use serde::{Deserialize, Serialize};

/// Maximum N-terminal prefix length (`70 aa`) scanned by the Nielsen & Krogh (1998) SignalP-HMM.
pub const SIGNALP_HMM_MAX_PREFIX_LEN: usize = 70;

/// Minimum sequence length (`20 aa`) required to evaluate competing SP vs. TM1 hypotheses.
pub const SIGNALP_HMM_MIN_SEQ_LEN: usize = 20;

/// Minimum biologically valid 1-based Sec/SPI signal peptide cleavage length (`15 aa`).
pub const SIGNALP_HMM_MIN_CLEAVAGE_POS: usize = 15;

/// Maximum 1-based Sec/SPI cleavage position (`64 aa`) represented in [`SignalPeptideHmmPosterior`].
pub const SIGNALP_HMM_MAX_CLEAVAGE_POS: usize = 64;

const N_STATE_COUNT: usize = 24;
const H_STATE_COUNT: usize = 16;
const C_PRE_STATE_COUNT: usize = 9;
const SA_N_STATE_COUNT: usize = 40;
const SA_CORE_STATE_COUNT: usize = 19;
const SA_C_FLANK_LEN: usize = 10;
const H_MIN_LEN: usize = 7;
const SA_CORE_MIN_LEN: usize = 9;

mod serde_cdf65 {
    use core::fmt;
    use serde::ser::SerializeTuple;
    use serde::{Deserializer, Serializer, de};

    pub(super) fn serialize<S: Serializer>(
        arr: &[f32; 65],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut tup = serializer.serialize_tuple(65)?;
        for &v in arr {
            tup.serialize_element(&v)?;
        }
        tup.end()
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[f32; 65], D::Error> {
        struct ArrVisitor;

        impl<'de> de::Visitor<'de> for ArrVisitor {
            type Value = [f32; 65];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 65-element f32 array")
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0.0_f32; 65];
                for (idx, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| de::Error::invalid_length(idx, &self))?;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_tuple(65, ArrVisitor)
    }
}

/// Closed, typed posterior distribution emitted by the 3-state Nielsen & Krogh (1998) SignalP-HMM.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignalPeptideHmmPosterior {
    /// Exact posterior probability $P(\text{SP} \mid X) \in [0.0, 1.0]$ of a cleavable Sec/SPI
    /// signal peptide (vs. cytosolic background and uncleaved TM1 anchor).
    pub p_sp: f32,
    /// Exact posterior probability $P(\text{TM1} \mid X) \in [0.0, 1.0]$ of an uncleaved
    /// N-terminal transmembrane signal anchor / TM1 helix.
    pub p_tm1_anchor: f32,
    /// 1-based MAP Sec/SPI cleavage position (`15..=64`), present iff `p_sp > 0.0` and a valid
    /// cleavage site exists inside the scanned prefix.
    pub map_cleavage_pos: Option<u16>,
    /// Cumulative cleavage distribution $F(k) = \sum_{c=1}^{k} P(C = c \mid X)$ for $k \in 0..=64$
    /// (`cleavage_cdf_prefix[0] == 0.0`, `cleavage_cdf_prefix[64] == p_sp`, monotonically
    /// non-decreasing).
    #[serde(with = "serde_cdf65")]
    pub cleavage_cdf_prefix: [f32; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1],
}

impl Default for SignalPeptideHmmPosterior {
    #[inline]
    fn default() -> Self {
        Self::cytosolic_background()
    }
}

impl SignalPeptideHmmPosterior {
    /// Pure cytosolic background posterior (`p_sp = 0.0`, `p_tm1_anchor = 0.0`, no cleavage).
    #[inline]
    #[must_use]
    pub const fn cytosolic_background() -> Self {
        Self {
            p_sp: 0.0,
            p_tm1_anchor: 0.0,
            map_cleavage_pos: None,
            cleavage_cdf_prefix: [0.0; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1],
        }
    }

    /// Posterior probability $P(\text{BG} \mid X) = 1 - P(\text{SP}) - P(\text{TM1}) \in [0, 1]$.
    #[inline]
    #[must_use]
    pub fn p_cytosolic(&self) -> f32 {
        if !self.p_sp.is_finite() || !self.p_tm1_anchor.is_finite() {
            return 0.0;
        }
        (1.0 - self.p_sp - self.p_tm1_anchor).clamp(0.0, 1.0)
    }

    /// Posterior probability $P(C \ge \text{pos}_1 \mid X)$ that 1-based residue `pos1` lies
    /// inside the cleaved N-terminal signal peptide (`1..=C`).
    ///
    /// Returns `0.0` for `pos1 == 0`, `pos1 > 64`, or any negative/non-finite `p_sp` or CDF entry;
    /// equals `self.p_sp.min(1.0)` at `pos1 == 1` for valid posteriors and is monotonically
    /// non-increasing in `pos1` for `pos1 >= 1`.
    #[inline]
    #[must_use]
    pub fn p_cleaved_before(&self, pos1: u16) -> f32 {
        if pos1 == 0 || usize::from(pos1) > SIGNALP_HMM_MAX_CLEAVAGE_POS {
            return 0.0;
        }
        let cdf_prev = self.cleavage_cdf_prefix[usize::from(pos1 - 1)];
        if !self.p_sp.is_finite() || self.p_sp <= 0.0 || !cdf_prev.is_finite() {
            return 0.0;
        }
        let p_sp_clamped = self.p_sp.min(1.0);
        (p_sp_clamped - cdf_prev).clamp(0.0, p_sp_clamped)
    }
}

/// Stack-allocated forward state for the SP (`n`/`h`/`c`) branch.
struct SpBranchState {
    n: [f64; N_STATE_COUNT],
    h: [f64; H_STATE_COUNT],
    c_pre: [f64; C_PRE_STATE_COUNT],
    c_m3: f64,
    c_m2: f64,
}

impl SpBranchState {
    #[inline]
    fn new(code0: usize) -> Self {
        let mut n = [0.0_f64; N_STATE_COUNT];
        n[0] = f64::from(SIGNALP_EMIT_N_32[code0]);
        Self {
            n,
            h: [0.0_f64; H_STATE_COUNT],
            c_pre: [0.0_f64; C_PRE_STATE_COUNT],
            c_m3: 0.0,
            c_m2: 0.0,
        }
    }

    /// Advances the SP chain by one residue `code` and returns the mass exiting `c_-1` at step `t`.
    #[inline]
    fn step(&mut self, code: usize) -> f64 {
        let e_n = f64::from(SIGNALP_EMIT_N_32[code]);
        let e_h = f64::from(SIGNALP_EMIT_H_32[code]);
        let e_c_pre = f64::from(SIGNALP_EMIT_C_PRE_32[code]);

        let mut n_to_h = 0.0_f64;
        for (val, &exit_p) in self.n.iter().zip(SIGNALP_N_EXIT_PROB.iter()) {
            n_to_h += val * exit_p;
        }
        for k in (1..N_STATE_COUNT).rev() {
            self.n[k] = self.n[k - 1] * (1.0 - SIGNALP_N_EXIT_PROB[k - 1]) * e_n;
        }
        self.n[0] = 0.0;

        let mut h_to_c = 0.0_f64;
        for (&val, &exit_p) in self.h[(H_MIN_LEN - 1)..]
            .iter()
            .zip(SIGNALP_H_EXIT_PROB[(H_MIN_LEN - 1)..].iter())
        {
            h_to_c += val * exit_p;
        }
        for k in (1..H_STATE_COUNT).rev() {
            self.h[k] = self.h[k - 1] * (1.0 - SIGNALP_H_EXIT_PROB[k - 1]) * e_h;
        }
        self.h[0] = n_to_h * e_h;

        let c_m1 = self.c_m2 * f64::from(SIGNALP_EMIT_CLEAVE_5X32[2][code]);
        self.c_m2 = self.c_m3 * f64::from(SIGNALP_EMIT_CLEAVE_5X32[1][code]);
        self.c_m3 = (h_to_c * SIGNALP_C_PRE_ENTRY_PROB[0] + self.c_pre[0])
            * f64::from(SIGNALP_EMIT_CLEAVE_5X32[0][code]);

        for rem in 0..(C_PRE_STATE_COUNT - 1) {
            self.c_pre[rem] =
                (self.c_pre[rem + 1] + h_to_c * SIGNALP_C_PRE_ENTRY_PROB[rem + 1]) * e_c_pre;
        }
        self.c_pre[C_PRE_STATE_COUNT - 1] =
            h_to_c * SIGNALP_C_PRE_ENTRY_PROB[C_PRE_STATE_COUNT] * e_c_pre;

        c_m1
    }
}

/// Stack-allocated forward state for the competing uncleaved TM1 signal-anchor branch:
/// `sa_n (0..=40) -> 3-aa N-belt -> sa_core (9..=19) -> 3-aa C-belt -> 10-aa stop-transfer flank -> BG`.
struct Tm1BranchState {
    sa_n: [f64; SA_N_STATE_COUNT],
    nbelt: [f64; 3],
    core: [f64; SA_CORE_STATE_COUNT],
    cbelt: [f64; 3],
    sa_c: [f64; SA_C_FLANK_LEN],
    z_completed: f64,
}

impl Tm1BranchState {
    #[inline]
    fn new(code0: usize) -> Self {
        let mut sa_n = [0.0_f64; SA_N_STATE_COUNT];
        sa_n[0] = (1.0 - SIGNALP_SA_N_DIRECT_PROB) * f64::from(SIGNALP_EMIT_SA_N_32[code0]);
        let nbelt = [
            SIGNALP_SA_N_DIRECT_PROB * f64::from(SIGNALP_EMIT_SA_H_BELT_32[code0]),
            0.0,
            0.0,
        ];
        Self {
            sa_n,
            nbelt,
            core: [0.0_f64; SA_CORE_STATE_COUNT],
            cbelt: [0.0_f64; 3],
            sa_c: [0.0_f64; SA_C_FLANK_LEN],
            z_completed: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, code: usize) {
        let e_sa_n = f64::from(SIGNALP_EMIT_SA_N_32[code]);
        let e_core = f64::from(SIGNALP_EMIT_SA_H_CORE_32[code]);
        let e_belt = f64::from(SIGNALP_EMIT_SA_H_BELT_32[code]);
        let e_sa_c = f64::from(SIGNALP_EMIT_SA_C_32[code]);

        let mut sa_n_to_nbelt = 0.0_f64;
        for (val, &exit_p) in self.sa_n.iter().zip(SIGNALP_SA_N_EXIT_PROB.iter()) {
            sa_n_to_nbelt += val * exit_p;
        }
        for k in (1..SA_N_STATE_COUNT).rev() {
            self.sa_n[k] = self.sa_n[k - 1] * (1.0 - SIGNALP_SA_N_EXIT_PROB[k - 1]) * e_sa_n;
        }
        self.sa_n[0] = 0.0;

        let nbelt_to_core = self.nbelt[2];
        self.nbelt[2] = self.nbelt[1] * e_belt;
        self.nbelt[1] = self.nbelt[0] * e_belt;
        self.nbelt[0] = sa_n_to_nbelt * e_belt;

        let mut core_to_cbelt = 0.0_f64;
        for (&val, &exit_p) in self.core[(SA_CORE_MIN_LEN - 1)..]
            .iter()
            .zip(SIGNALP_SA_CORE_EXIT_PROB[(SA_CORE_MIN_LEN - 1)..].iter())
        {
            core_to_cbelt += val * exit_p;
        }
        for k in (1..SA_CORE_STATE_COUNT).rev() {
            self.core[k] = self.core[k - 1] * (1.0 - SIGNALP_SA_CORE_EXIT_PROB[k - 1]) * e_core;
        }
        self.core[0] = nbelt_to_core * e_core;

        let cbelt_to_sa_c = self.cbelt[2];
        self.cbelt[2] = self.cbelt[1] * e_belt;
        self.cbelt[1] = self.cbelt[0] * e_belt;
        self.cbelt[0] = core_to_cbelt * e_belt;

        for k in (1..SA_C_FLANK_LEN).rev() {
            self.sa_c[k] = self.sa_c[k - 1] * e_sa_c;
        }
        self.sa_c[0] = cbelt_to_sa_c * e_sa_c;
        self.z_completed += self.sa_c[SA_C_FLANK_LEN - 1];
    }

    /// Finalizes TM1 partition function including helices of length `>= 15` spanning past or
    /// finishing their C-terminal stop-transfer flank near the 70-aa prefix boundary.
    #[inline]
    fn finish_z(&self) -> f64 {
        let mut z = self.z_completed + self.cbelt[0] + self.cbelt[1] + self.cbelt[2];
        for &v in &self.sa_c[..(SA_C_FLANK_LEN - 1)] {
            z += v;
        }
        for &val in &self.core[(SA_CORE_MIN_LEN - 1)..] {
            z += val;
        }
        z
    }
}

/// Evaluates the 3-state Nielsen & Krogh (1998) SignalP-HMM on a terminus-tagged
/// [`PolypeptideSlice`] (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`, `INV-S1A-ZERO-HEAP-HMM-1`).
///
/// Returns pure cytosolic background whenever `!slice.termini().has_intact_n_term()` or
/// `slice.len() < SIGNALP_HMM_MIN_SEQ_LEN`.
#[must_use]
pub fn evaluate_signal_peptide_hmm(slice: PolypeptideSlice<'_>) -> SignalPeptideHmmPosterior {
    if !slice.termini().has_intact_n_term() || slice.len() < SIGNALP_HMM_MIN_SEQ_LEN {
        return SignalPeptideHmmPosterior::cytosolic_background();
    }
    let residues = slice.residues();
    let lim = residues.len().min(SIGNALP_HMM_MAX_PREFIX_LEN);
    let mut codes = [0u8; SIGNALP_HMM_MAX_PREFIX_LEN];
    for (slot, &r) in codes[..lim].iter_mut().zip(residues[..lim].iter()) {
        *slot = r.as_u8() & 0x1F;
    }
    eval_hmm_prefix_codes(&codes[..lim])
}

/// Evaluates the 3-state Nielsen & Krogh (1998) SignalP-HMM directly on unpacked 5-bit residue
/// codes (`0..32`) with explicit [`SequenceTermini`] gating (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`).
#[must_use]
pub fn evaluate_signal_peptide_hmm_codes(
    codes: &[u8],
    termini: SequenceTermini,
) -> SignalPeptideHmmPosterior {
    if !termini.has_intact_n_term() || codes.len() < SIGNALP_HMM_MIN_SEQ_LEN {
        return SignalPeptideHmmPosterior::cytosolic_background();
    }
    let lim = codes.len().min(SIGNALP_HMM_MAX_PREFIX_LEN);
    eval_hmm_prefix_codes(&codes[..lim])
}

fn eval_hmm_prefix_codes(codes: &[u8]) -> SignalPeptideHmmPosterior {
    let lim = codes.len();
    let code0 = usize::from(codes[0] & 0x1F);
    let mut sp = SpBranchState::new(code0);
    let mut tm1 = Tm1BranchState::new(code0);
    let mut site_mass = [0.0_f64; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1];

    for t in 1..lim {
        let cd = usize::from(codes[t] & 0x1F);
        let c_m1 = sp.step(cd);
        tm1.step(cd);

        let cleave_pos1 = t + 1;
        if (SIGNALP_HMM_MIN_CLEAVAGE_POS..=SIGNALP_HMM_MAX_CLEAVAGE_POS).contains(&cleave_pos1)
            && t + 2 < lim
        {
            let p1 = usize::from(codes[t + 1] & 0x1F);
            let p2 = usize::from(codes[t + 2] & 0x1F);
            let mass = c_m1
                * f64::from(SIGNALP_EMIT_CLEAVE_5X32[3][p1])
                * f64::from(SIGNALP_EMIT_CLEAVE_5X32[4][p2]);
            site_mass[cleave_pos1] = mass;
        }
    }

    finalize_posterior(&site_mass, tm1.finish_z())
}

fn finalize_posterior(
    site_mass: &[f64; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1],
    z_tm1: f64,
) -> SignalPeptideHmmPosterior {
    let mut z_sp = 0.0_f64;
    let mut best_mass = 0.0_f64;
    let mut best_pos1: Option<u16> = None;

    for (pos1, &mass) in site_mass
        .iter()
        .enumerate()
        .skip(SIGNALP_HMM_MIN_CLEAVAGE_POS)
    {
        if mass > 0.0 && mass.is_finite() {
            z_sp += mass;
            if mass > best_mass {
                best_mass = mass;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "pos1 <= SIGNALP_HMM_MAX_CLEAVAGE_POS (64) fits strictly in u16"
                )]
                {
                    best_pos1 = Some(pos1 as u16);
                }
            }
        }
    }

    let safe_tm1 = if z_tm1 > 0.0 && z_tm1.is_finite() {
        z_tm1
    } else {
        0.0
    };
    let w_bg = SIGNALP_PRIOR_BG;
    let w_sp = SIGNALP_PRIOR_SP * z_sp;
    let w_tm1 = SIGNALP_PRIOR_TM1 * safe_tm1;
    let z_total = w_bg + w_sp + w_tm1;
    if !(z_total > 0.0 && z_total.is_finite()) {
        return SignalPeptideHmmPosterior::cytosolic_background();
    }

    let inv_z = 1.0 / z_total;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Posterior probabilities in [0.0, 1.0] round to f32 within 0.5 ULP"
    )]
    let p_sp = (w_sp * inv_z).clamp(0.0, 1.0) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Posterior probabilities in [0.0, 1.0] round to f32 within 0.5 ULP"
    )]
    let p_tm1_anchor = (w_tm1 * inv_z).clamp(0.0, 1.0) as f32;

    let mut cdf = [0.0_f32; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1];
    let mut cum = 0.0_f64;
    for (pos1, &mass) in site_mass.iter().enumerate().skip(1) {
        if mass > 0.0 && mass.is_finite() {
            cum += SIGNALP_PRIOR_SP * mass * inv_z;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Cumulative posterior mass in [0.0, p_sp] <= 1.0 fits in f32"
        )]
        let c_f32 = (cum as f32).clamp(0.0, p_sp);
        cdf[pos1] = c_f32.max(cdf[pos1 - 1]);
    }
    cdf[SIGNALP_HMM_MAX_CLEAVAGE_POS] = p_sp;

    let map_cleavage_pos = if p_sp > 0.0 { best_pos1 } else { None };

    SignalPeptideHmmPosterior {
        p_sp,
        p_tm1_anchor,
        map_cleavage_pos,
        cleavage_cdf_prefix: cdf,
    }
}

#[cfg(test)]
mod tests {
    use super::super::signalp_hmm_luts::{
        SIGNALP_BG_FREQ_20, SIGNALP_EMIT_C_PRE_32, SIGNALP_EMIT_CLEAVE_5X32, SIGNALP_EMIT_H_32,
        SIGNALP_EMIT_N_32, SIGNALP_EMIT_SA_C_32, SIGNALP_EMIT_SA_H_BELT_32,
        SIGNALP_EMIT_SA_H_CORE_32, SIGNALP_EMIT_SA_N_32,
    };
    use super::*;
    use crate::types::Residue;

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn emission_tables_are_column_normalized_against_leak_free_background() {
        let tables: [(&str, &[f32; 32]); 12] = [
            ("n", &SIGNALP_EMIT_N_32),
            ("h", &SIGNALP_EMIT_H_32),
            ("c_pre", &SIGNALP_EMIT_C_PRE_32),
            ("cleave_-3", &SIGNALP_EMIT_CLEAVE_5X32[0]),
            ("cleave_-2", &SIGNALP_EMIT_CLEAVE_5X32[1]),
            ("cleave_-1", &SIGNALP_EMIT_CLEAVE_5X32[2]),
            ("cleave_+1", &SIGNALP_EMIT_CLEAVE_5X32[3]),
            ("cleave_+2", &SIGNALP_EMIT_CLEAVE_5X32[4]),
            ("sa_n", &SIGNALP_EMIT_SA_N_32),
            ("sa_h_core", &SIGNALP_EMIT_SA_H_CORE_32),
            ("sa_h_belt", &SIGNALP_EMIT_SA_H_BELT_32),
            ("sa_c", &SIGNALP_EMIT_SA_C_32),
        ];
        for (name, tbl) in tables {
            let mut sum = 0.0_f64;
            for (a, (&raw_r, &bg)) in tbl[..20].iter().zip(SIGNALP_BG_FREQ_20.iter()).enumerate() {
                let r = f64::from(raw_r);
                assert!(
                    (0.002..=25.0).contains(&r),
                    "{name}[{a}] out of safe bounds: {r}"
                );
                sum += bg * r;
            }
            assert!(
                (sum - 1.0).abs() <= 1e-5,
                "Emission table {name} column expectation {sum} != 1.0"
            );
            // Non-canonical U/O/X and unused 5-bit slots must be neutral 1.0
            for (offset, &val) in tbl[23..].iter().enumerate() {
                let slot = offset + 23;
                assert!(
                    (val - 1.0).abs() <= 1e-6,
                    "{name}[{slot}] must be neutral 1.0, got {val}"
                );
            }
        }
    }

    #[test]
    fn detects_canonical_and_challenging_signal_peptides_without_allowlists() {
        // Mouse IgK leader (METDT acidic n-region + 20-aa SP before D21) + mature cargo
        let igk = parse_seq(
            "METDTLLLWVLLLWVPGSTGDIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN",
        );
        // Human GH (P01241, 26-aa SP with P19 in c-region: ...CLPWLQEGSA|FPTI...)
        let hgh = parse_seq(
            "MATGSRTSLLLAFGLLCLPWLQEGSAFPTIPLSRLFDNAMLRAHRLHQLAFDTYQEFEEAYIPKEQKYSFLQNPQ",
        );
        // TEM-1 beta-lactamase (P62593, 23-aa SP with P12 in h-region & P20 at -4: ...PVFA|HPET...)
        let tem1 = parse_seq(
            "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLC",
        );
        // Hen egg-white lysozyme precursor (P00698, 18-aa SP: ...PLAALG|KVFG...)
        let lysc = parse_seq(
            "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQ",
        );
        // E. coli MBP precursor (P0AEX9, 26-aa bacterial SP: ...SASALA|KIEE...)
        let mbp_pre = parse_seq(
            "MKIKTGARILALSALTTMMFSASALAKIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQ",
        );

        for (name, seq, expected_c) in [
            ("IgK", &igk, 20u16),
            ("hGH_P01241", &hgh, 26u16),
            ("TEM1_P62593", &tem1, 23u16),
            ("Lysozyme_P00698", &lysc, 18u16),
            ("MBP_precursor_P0AEX9", &mbp_pre, 26u16),
        ] {
            let post = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(seq));
            assert!(
                post.p_sp >= 0.80,
                "{name} must detect Sec/SPI signal peptide (p_sp >= 0.80), got p_sp={}, p_tm1={}, map={:?}",
                post.p_sp,
                post.p_tm1_anchor,
                post.map_cleavage_pos
            );
            let map_c = post.map_cleavage_pos.expect("MAP cleavage pos");
            assert!(
                map_c.abs_diff(expected_c) <= 2,
                "{name} MAP cleavage {map_c} deviated >2 aa from canonical {expected_c}"
            );
            assert!(
                post.p_cleaved_before(1) >= 0.80,
                "{name} residue 1 must lie inside cleaved SP"
            );
            assert!(
                post.p_cleaved_before(expected_c + 5) <= 0.20,
                "{name} mature residue {} must not lie inside cleaved SP (got {})",
                expected_c + 5,
                post.p_cleaved_before(expected_c + 5)
            );
        }
    }

    #[test]
    fn rejects_cytosolic_soluble_controls_and_distinguishes_tm1_signal_anchors() {
        let gfp = parse_seq(
            "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYP",
        );
        let cah2 = parse_seq(
            "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQD",
        );
        let sod1 = parse_seq(
            "MATKAVCVLKGDGPVQGIINFEQKESNGPVKVWGSIKGLTEGLHGFHVHEFGDNTAGCTSAGPHFNPLSRKHGGP",
        );
        let trx_ecoli = parse_seq(
            "MSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRG",
        );
        let trx_human = parse_seq(
            "MVKQIESKTAFQEALDAAGDKLVVVDFSATWCGPCKMIKPFFHSLSEKYSNVIFLEVDVDDCQDVASECEVKCMP",
        );
        let mbp_mature = parse_seq(
            "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGL",
        );

        for (name, seq) in [
            ("GFP_P42212", &gfp),
            ("CAH2_P00918", &cah2),
            ("SOD1_P00441", &sod1),
            ("Trx_Ecoli_P0AA25", &trx_ecoli),
            ("Trx_Human_P10599", &trx_human),
            ("MBP_mature", &mbp_mature),
        ] {
            let post = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(seq));
            assert!(
                post.p_sp <= 0.20 && post.p_tm1_anchor <= 0.20,
                "Cytosolic control {name} must reject both SP and TM1: p_sp={}, p_tm1={}",
                post.p_sp,
                post.p_tm1_anchor
            );
            assert!(post.p_cytosolic() >= 0.60);
        }

        // N-terminal TM1 signal-anchor controls: CYP3A4 (P08684) and ADRB2 (P07550)
        let cyp3a4 = parse_seq(
            "MALIPDLAMETWLLLAVSLVLLYLYGTHSHGLFKKLGIPGPTPLPFLGNILSYHKGFCMFDMECHKKYGKVWGFY",
        );
        let adrb2 = parse_seq(
            "MGQPGNGSAFLLAPNGSHAPDHDVTQERDEVWVVGMGIVMSLIVLAIVFGNVLVITAIAKFERLQTVTNYFITSL",
        );

        let post_cyp = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&cyp3a4));
        assert!(
            post_cyp.p_sp <= 0.20
                && post_cyp.p_tm1_anchor > post_cyp.p_sp
                && post_cyp.p_tm1_anchor >= 0.50,
            "CYP3A4 (P08684) must classify as N-terminal TM1 anchor, not SP: p_sp={}, p_tm1={}, map={:?}",
            post_cyp.p_sp,
            post_cyp.p_tm1_anchor,
            post_cyp.map_cleavage_pos
        );

        let post_adrb2 = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&adrb2));
        assert!(
            post_adrb2.p_sp <= 0.20 && post_adrb2.p_tm1_anchor >= 0.80,
            "ADRB2 (P07550) must classify as N-terminal TM1 anchor, not SP: p_sp={}, p_tm1={}, map={:?}",
            post_adrb2.p_sp,
            post_adrb2.p_tm1_anchor,
            post_adrb2.map_cleavage_pos
        );
    }

    #[test]
    fn enforces_terminus_gating_cdf_monotonicity_simplex_sum_and_codes_parity() {
        let igk = parse_seq(
            "METDTLLLWVLLLWVPGSTGDIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN",
        );
        // Cropped slice lacking intact N-terminus must return pure cytosolic background
        let cropped = evaluate_signal_peptide_hmm(PolypeptideSlice::cropped(&igk));
        assert_eq!(cropped, SignalPeptideHmmPosterior::cytosolic_background());
        assert_eq!(cropped.p_cleaved_before(1), 0.0);

        // Short / empty / non-canonical safety
        let empty = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&[]));
        assert_eq!(empty, SignalPeptideHmmPosterior::cytosolic_background());
        let short = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&igk[..19]));
        assert_eq!(short, SignalPeptideHmmPosterior::cytosolic_background());
        let non_canon = parse_seq("MBZJUOXBZJUOXBZJUOXBZJUOXBZJUOXBZJUOX");
        let post_nc = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&non_canon));
        assert!(post_nc.p_sp.is_finite() && post_nc.p_tm1_anchor.is_finite());

        // Full-length invariants & codes parity
        let full = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&igk));
        let codes: Vec<u8> = igk.iter().map(|r| r.as_u8()).collect();
        let from_codes = evaluate_signal_peptide_hmm_codes(&codes, SequenceTermini::BOTH_INTACT);
        assert_eq!(full, from_codes);

        let sum = full.p_sp + full.p_tm1_anchor + full.p_cytosolic();
        assert!((sum - 1.0).abs() <= 1e-5, "Simplex sum {sum} != 1.0");
        assert_eq!(full.cleavage_cdf_prefix[0], 0.0);
        assert_eq!(full.cleavage_cdf_prefix[64], full.p_sp);
        assert_eq!(full.p_cleaved_before(0), 0.0);
        assert_eq!(full.p_cleaved_before(65), 0.0);
        assert!((full.p_cleaved_before(1) - full.p_sp).abs() <= 1e-6);

        for k in 1..=64 {
            assert!(
                full.cleavage_cdf_prefix[k] >= full.cleavage_cdf_prefix[k - 1],
                "CDF monotonicity violated at {k}"
            );
            if k >= 2 {
                #[expect(clippy::cast_possible_truncation, reason = "k <= 64 fits in u16")]
                let pos = k as u16;
                assert!(
                    full.p_cleaved_before(pos) <= full.p_cleaved_before(pos - 1) + 1e-6,
                    "p_cleaved_before monotonicity violated at {pos}"
                );
            }
        }

        // Corrupted/deserialized non-finite or negative posteriors must never panic or emit NaN/Inf
        for bad_p in [f32::NAN, -0.1, f32::INFINITY, f32::NEG_INFINITY] {
            let corrupt = SignalPeptideHmmPosterior {
                p_sp: bad_p,
                p_tm1_anchor: bad_p,
                map_cleavage_pos: Some(20),
                cleavage_cdf_prefix: [0.0; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1],
            };
            assert_eq!(corrupt.p_cleaved_before(1), 0.0);
            assert!(corrupt.p_cytosolic().is_finite());
        }
        let mut corrupt_cdf = full;
        corrupt_cdf.cleavage_cdf_prefix[0] = f32::NAN;
        assert_eq!(corrupt_cdf.p_cleaved_before(1), 0.0);
        corrupt_cdf.cleavage_cdf_prefix[0] = f32::INFINITY;
        assert_eq!(corrupt_cdf.p_cleaved_before(1), 0.0);

        // Serde round-trip & fixed 65-element tuple length validation
        let json = serde_json::to_string(&full).expect("serialize SignalPeptideHmmPosterior");
        let rt: SignalPeptideHmmPosterior =
            serde_json::from_str(&json).expect("deserialize SignalPeptideHmmPosterior");
        assert_eq!(rt, full);
        let short_cdf = json.replacen("[0.0,0.0,", "[0.0,", 1);
        assert_ne!(short_cdf, json);
        assert!(
            serde_json::from_str::<SignalPeptideHmmPosterior>(&short_cdf).is_err(),
            "short cleavage_cdf_prefix tuple must fail deserialization"
        );
    }
}
