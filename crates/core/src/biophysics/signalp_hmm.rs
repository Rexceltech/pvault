//! First-principles 3-state (`n`/`h`/`c`, Sec/SPI `(-3..-1, +1..+2)` cleavage, mature soluble
//! flank, and competing TM1 signal-anchor) Nielsen & Krogh (1998) SignalP-HMM over the N-terminal
//! prefix (`<= 70 aa`).
//!
//! ## Architecture & Mathematical Guarantees
//! * **3-Branch Competing Generative HMM (`INV-S1A-ZERO-HEAP-HMM-1`)**: Evaluates exact
//!   forward partition functions in `f64` likelihood-ratio space relative to cytosolic background
//!   (`Z_BG = 1.0`) across three mutually exclusive hypotheses with full `t = 0` initiator-Met
//!   neutrality across all three branches:
//!   1. **Cytosolic / Globular Background (`BG`)**: prior `SIGNALP_PRIOR_BG`.
//!   2. **Cleavable Sec/SPI Signal Peptide (`SP`)**: explicit-duration chain
//!      `n (1..=24) -> h (6..=14) -> c_pre (0..=9) -> c_-3 -> c_-2 -> c_-1 | m_+1 -> m_+2 -> m_post (+3..=+8) -> BG`
//!      scoring every valid cleavage position `c in 15..=min(64, L - 2)` simultaneously, scaled
//!      by `SIGNALP_SP_INV_REACHABLE_MASS_56[lim - 15]` (with competing TM1 scaled by
//!      `SIGNALP_TM1_INV_REACHABLE_MASS_56[lim - 15]`) so the truncated-support Bayes factors
//!      satisfy $E_{\text{BG}}[Z_{\text{SP}}(\text{lim})] = E_{\text{BG}}[Z_{\text{TM1}}(\text{lim})] = 1.0$
//!      at every evaluated prefix length `lim in 20..=70`.
//!   3. **Uncleaved N-Terminal TM1 Signal Anchor (`TM1`)**: dual-orientation Phobius / von Heijne
//!      (1992) positive-inside mixture (`N_in -> C_out` Type-II signal anchor with `pi_in` and
//!      `N_out -> C_in` Type-I/GPCR TM1 with `1 - pi_in`), sharing a tied helix core
//!      `sa_n_{in,out} (0..=50) -> 3-aa N-belt -> sa_core (9..=21) -> 3-aa C-belt -> 10-aa sa_c_{out,in} -> BG`.
//! * **Zero Heap Allocations & Zero Transcendentals in Inner Loop**: All chain states and the
//!   65-entry cleavage accumulator reside on the stack (`< 3 KiB << 4 KiB`), with `f64` likelihood
//!   ratios strictly bounded in `[0.004, 24.0]` so `0.004^69 >> f64::MIN_POSITIVE` and
//!   `24.0^69 << f64::MAX` without Rabiner renormalization branches or `exp()`/`ln()` calls.
//! * **Terminus Totality (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`)**: All public entry points accept
//!   [`PolypeptideSlice`] or explicit [`SequenceTermini`] and return pure cytosolic background
//!   whenever `!termini.has_intact_n_term()`.

use super::signalp_hmm_luts::{
    SIGNALP_C_PRE_ENTRY_PROB, SIGNALP_EMIT_C_PRE_32, SIGNALP_EMIT_CLEAVE_5X32, SIGNALP_EMIT_H_32,
    SIGNALP_EMIT_M_POST_32, SIGNALP_EMIT_N_32, SIGNALP_EMIT_SA_C_IN_32, SIGNALP_EMIT_SA_C_OUT_32,
    SIGNALP_EMIT_SA_H_BELT_C_32, SIGNALP_EMIT_SA_H_BELT_N_32, SIGNALP_EMIT_SA_H_CORE_32,
    SIGNALP_EMIT_SA_N_IN_32, SIGNALP_EMIT_SA_N_OUT_32, SIGNALP_H_EXIT_PROB, SIGNALP_N_EXIT_PROB,
    SIGNALP_PRIOR_BG, SIGNALP_PRIOR_SP, SIGNALP_PRIOR_TM1, SIGNALP_SA_CORE_EXIT_PROB,
    SIGNALP_SA_N_IN_DIRECT_PROB, SIGNALP_SA_N_IN_EXIT_PROB, SIGNALP_SA_N_OUT_DIRECT_PROB,
    SIGNALP_SA_N_OUT_EXIT_PROB, SIGNALP_SP_INV_REACHABLE_MASS_56,
    SIGNALP_TM1_INV_REACHABLE_MASS_56, SIGNALP_TM1_PRIOR_N_IN,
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
const H_STATE_COUNT: usize = 14;
const C_PRE_STATE_COUNT: usize = 9;
const M_POST_FLANK_LEN: usize = 6;
const SA_N_STATE_COUNT: usize = 50;
const SA_CORE_STATE_COUNT: usize = 21;
const SA_C_FLANK_LEN: usize = 10;
const H_MIN_LEN: usize = 6;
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

/// Stack-allocated forward state for the SP (`n`/`h`/`c_pre` + `(-3..-1)` cleavage) branch.
///
/// Because `n` starts strictly at `t = 0` and is never re-entered, at step `t` only length `t`
/// carries nonzero probability mass, collapsing the 24-state `n` chain into a single `f64`
/// scalar `n_mass` with exact 0-ULP equivalence (`O(1)` per residue).
struct SpBranchState {
    n_mass: f64,
    h: [f64; H_STATE_COUNT],
    c_pre: [f64; C_PRE_STATE_COUNT],
    c_m3: f64,
    c_m2: f64,
}

impl SpBranchState {
    /// Initializes `t = 0` emission-neutrally (`n_mass = 1.0`) so universal initiator Methionine
    /// cancels identically across `BG`, `SP`, and `TM1`.
    #[inline]
    const fn new() -> Self {
        Self {
            n_mass: 1.0,
            h: [0.0_f64; H_STATE_COUNT],
            c_pre: [0.0_f64; C_PRE_STATE_COUNT],
            c_m3: 0.0,
            c_m2: 0.0,
        }
    }

    /// Advances the SP chain by one residue `code` at step `t` (`>= 1`) and returns the mass
    /// exiting `c_-1`. Uses exact `O(1)` `n_mass` tracking and active prefix bounds to skip
    /// provably zero states.
    #[inline]
    fn step(&mut self, t: usize, code: usize) -> f64 {
        let e_h = f64::from(SIGNALP_EMIT_H_32[code]);

        let n_to_h = if t <= N_STATE_COUNT {
            let exit_p = SIGNALP_N_EXIT_PROB[t - 1];
            let out = self.n_mass * exit_p;
            self.n_mass *= (1.0 - exit_p) * f64::from(SIGNALP_EMIT_N_32[code]);
            out
        } else {
            0.0
        };

        let active_h = (t - 1).min(H_STATE_COUNT);
        let mut h_to_c = 0.0_f64;
        if active_h >= H_MIN_LEN {
            for (&val, &exit_p) in self.h[(H_MIN_LEN - 1)..active_h]
                .iter()
                .zip(SIGNALP_H_EXIT_PROB[(H_MIN_LEN - 1)..active_h].iter())
            {
                h_to_c += val * exit_p;
            }
        }
        let next_h_hi = t.min(H_STATE_COUNT);
        for k in (1..next_h_hi).rev() {
            self.h[k] = self.h[k - 1] * (1.0 - SIGNALP_H_EXIT_PROB[k - 1]) * e_h;
        }
        self.h[0] = n_to_h * e_h;

        if t <= H_MIN_LEN {
            return 0.0;
        }

        let e_c_pre = f64::from(SIGNALP_EMIT_C_PRE_32[code]);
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

/// Dual-lane `[N_in, N_out]` stack-allocated forward state for the competing uncleaved TM1
/// signal-anchor branch (Käll et al. 2004 Phobius; von Heijne 1992 positive-inside rule):
/// `sa_n_{in,out} (0..=50) -> 3-aa N-belt -> sa_core (9..=21) -> 3-aa C-belt -> 10-aa sa_c_{out,in} -> BG`.
///
/// Because `sa_n_{in,out}` starts strictly at `t = 0` and is never re-entered, at step `t` only
/// length `t` carries nonzero probability mass, collapsing both 50-state `sa_n` chains into a
/// single `[f64; 2]` pair (`O(1)` per residue, total HMM stack `< 1.7 KiB << 4 KiB`).
struct Tm1BranchState {
    sa_n_mass: [f64; 2],
    nbelt: [[f64; 2]; 3],
    core: [[f64; 2]; SA_CORE_STATE_COUNT],
    cbelt: [[f64; 2]; 3],
    sa_c: [[f64; 2]; SA_C_FLANK_LEN],
    z_completed: [f64; 2],
}

impl Tm1BranchState {
    /// Initializes `t = 0` emission-neutrally across both `sa_n_mass` and `nbelt[0]` in both
    /// orientations so `evaluate_signal_peptide_hmm_codes` is bit-exact invariant to `codes[0]`.
    #[inline]
    const fn new() -> Self {
        Self {
            sa_n_mass: [
                1.0 - SIGNALP_SA_N_IN_DIRECT_PROB,
                1.0 - SIGNALP_SA_N_OUT_DIRECT_PROB,
            ],
            nbelt: [
                [SIGNALP_SA_N_IN_DIRECT_PROB, SIGNALP_SA_N_OUT_DIRECT_PROB],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            core: [[0.0_f64; 2]; SA_CORE_STATE_COUNT],
            cbelt: [[0.0_f64; 2]; 3],
            sa_c: [[0.0_f64; 2]; SA_C_FLANK_LEN],
            z_completed: [0.0, 0.0],
        }
    }

    #[inline]
    fn step(&mut self, t: usize, code: usize) {
        let e_nbelt = f64::from(SIGNALP_EMIT_SA_H_BELT_N_32[code]);
        let e_core = f64::from(SIGNALP_EMIT_SA_H_CORE_32[code]);

        let [san_to_nb_in, san_to_nb_out] = if t <= SA_N_STATE_COUNT {
            let p_in = SIGNALP_SA_N_IN_EXIT_PROB[t - 1];
            let p_out = SIGNALP_SA_N_OUT_EXIT_PROB[t - 1];
            let out_in = self.sa_n_mass[0] * p_in;
            let out_out = self.sa_n_mass[1] * p_out;
            self.sa_n_mass[0] *= (1.0 - p_in) * f64::from(SIGNALP_EMIT_SA_N_IN_32[code]);
            self.sa_n_mass[1] *= (1.0 - p_out) * f64::from(SIGNALP_EMIT_SA_N_OUT_32[code]);
            [out_in, out_out]
        } else {
            [0.0, 0.0]
        };

        let nb_to_core = self.nbelt[2];
        self.nbelt[2] = [self.nbelt[1][0] * e_nbelt, self.nbelt[1][1] * e_nbelt];
        self.nbelt[1] = [self.nbelt[0][0] * e_nbelt, self.nbelt[0][1] * e_nbelt];
        self.nbelt[0] = [san_to_nb_in * e_nbelt, san_to_nb_out * e_nbelt];

        if t < 3 {
            return;
        }

        let active_core = (t - 3).min(SA_CORE_STATE_COUNT);
        let mut core_to_cb = [0.0_f64; 2];
        if active_core >= SA_CORE_MIN_LEN {
            for (val, &p) in self.core[(SA_CORE_MIN_LEN - 1)..active_core]
                .iter()
                .zip(SIGNALP_SA_CORE_EXIT_PROB[(SA_CORE_MIN_LEN - 1)..active_core].iter())
            {
                core_to_cb[0] += val[0] * p;
                core_to_cb[1] += val[1] * p;
            }
        }
        let next_core_hi = (t - 2).min(SA_CORE_STATE_COUNT);
        for k in (1..next_core_hi).rev() {
            let stay_e = (1.0 - SIGNALP_SA_CORE_EXIT_PROB[k - 1]) * e_core;
            self.core[k] = [self.core[k - 1][0] * stay_e, self.core[k - 1][1] * stay_e];
        }
        self.core[0] = [nb_to_core[0] * e_core, nb_to_core[1] * e_core];

        if t < 3 + SA_CORE_MIN_LEN {
            return;
        }

        let e_cbelt = f64::from(SIGNALP_EMIT_SA_H_BELT_C_32[code]);
        let cb_to_sac = self.cbelt[2];
        self.cbelt[2] = [self.cbelt[1][0] * e_cbelt, self.cbelt[1][1] * e_cbelt];
        self.cbelt[1] = [self.cbelt[0][0] * e_cbelt, self.cbelt[0][1] * e_cbelt];
        self.cbelt[0] = [core_to_cb[0] * e_cbelt, core_to_cb[1] * e_cbelt];

        if t < 6 + SA_CORE_MIN_LEN {
            return;
        }

        let e_sa_c_out = f64::from(SIGNALP_EMIT_SA_C_OUT_32[code]);
        let e_sa_c_in = f64::from(SIGNALP_EMIT_SA_C_IN_32[code]);
        for k in (1..SA_C_FLANK_LEN).rev() {
            self.sa_c[k][0] = self.sa_c[k - 1][0] * e_sa_c_out;
            self.sa_c[k][1] = self.sa_c[k - 1][1] * e_sa_c_in;
        }
        self.sa_c[0] = [cb_to_sac[0] * e_sa_c_out, cb_to_sac[1] * e_sa_c_in];
        self.z_completed[0] += self.sa_c[SA_C_FLANK_LEN - 1][0];
        self.z_completed[1] += self.sa_c[SA_C_FLANK_LEN - 1][1];
    }

    /// Finalizes the 2-orientation mixture TM1 partition function
    /// `Z_TM1 = pi_in * Z_TM1(N_in) + (1 - pi_in) * Z_TM1(N_out)`, conserving exact unit
    /// expectation `E_BG[Z_TM1] == 1.0`.
    #[inline]
    fn finish_z(&self) -> f64 {
        let mut z_in = self.z_completed[0] + self.cbelt[0][0] + self.cbelt[1][0] + self.cbelt[2][0];
        let mut z_out =
            self.z_completed[1] + self.cbelt[0][1] + self.cbelt[1][1] + self.cbelt[2][1];
        for v in &self.sa_c[..(SA_C_FLANK_LEN - 1)] {
            z_in += v[0];
            z_out += v[1];
        }
        for val in &self.core[(SA_CORE_MIN_LEN - 1)..] {
            z_in += val[0];
            z_out += val[1];
        }
        SIGNALP_TM1_PRIOR_N_IN * z_in + (1.0 - SIGNALP_TM1_PRIOR_N_IN) * z_out
    }
}

// Compile-time enforcement of INV-S1A-ZERO-HEAP-HMM-1 (< 4 KiB total stack working set).
const _: () = {
    let total_stack_bytes = core::mem::size_of::<SpBranchState>()
        + core::mem::size_of::<Tm1BranchState>()
        + core::mem::size_of::<[f64; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1]>()
        + core::mem::size_of::<[u8; SIGNALP_HMM_MAX_PREFIX_LEN]>()
        + core::mem::size_of::<[f32; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1]>();
    assert!(total_stack_bytes < 4096);
};

/// Closed 1-byte taxonomic policy gating prokaryotic `Sec/SPII` (`LspA`) lipobox suppression in
/// 1D `SignalP-HMM` and Hessa TM scanning (`INV-W1C-LIPOBOX-KINGDOM-4`, `HA-13`,
/// `size_of::<Option<LipoboxGuardMode>>() == 1`).
///
/// Eukaryotes lack the bacterial `Lgt`/`LspA` lipoprotein signal-peptidase II pathway; default is
/// [`Self::DisabledUnknownOrEukaryotic`] so prokaryotic lipobox suppression fires ONLY when
/// prokaryotic taxonomy (`Bacteria`/`Archaea`) is explicitly known.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LipoboxGuardMode {
    /// Unknown or eukaryotic taxonomy (default): bypass prokaryotic `LspA` lipobox suppression.
    #[default]
    DisabledUnknownOrEukaryotic = 1,
    /// Explicitly confirmed prokaryotic organism (`Bacteria`/`Archaea`): enable bacterial `LspA`
    /// lipobox blocking so prokaryotic lipoproteins (`Lpp`, `P69776`) abstain from `Sec/SPI`
    /// mis-cleavage and false `TM1` calls (`INV-TRUST-REDOX-LIPOBOX-TIER3-1`).
    EnabledProkaryotic = 2,
}

const _: () = assert!(core::mem::size_of::<LipoboxGuardMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LipoboxGuardMode>>() == 1);

impl LipoboxGuardMode {
    /// Maps an explicit `is_prokaryotic` classification into [`Self`] (`HA-13`).
    #[inline]
    #[must_use]
    pub const fn from_is_prokaryotic(is_prokaryotic: bool) -> Self {
        if is_prokaryotic {
            Self::EnabledProkaryotic
        } else {
            Self::DisabledUnknownOrEukaryotic
        }
    }

    /// Maps a [`crate::biophysics::pvtopo::CoarseTaxonomy`] superkingdom into [`Self`] (`HA-13`).
    #[inline]
    #[must_use]
    pub const fn from_coarse_taxonomy(tax: crate::biophysics::pvtopo::CoarseTaxonomy) -> Self {
        match tax {
            crate::biophysics::pvtopo::CoarseTaxonomy::Bac
            | crate::biophysics::pvtopo::CoarseTaxonomy::Arc => Self::EnabledProkaryotic,
            crate::biophysics::pvtopo::CoarseTaxonomy::Euk
            | crate::biophysics::pvtopo::CoarseTaxonomy::Unknown => {
                Self::DisabledUnknownOrEukaryotic
            }
        }
    }

    /// Returns `true` iff prokaryotic `LspA` lipobox suppression is enabled.
    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::EnabledProkaryotic)
    }
}

/// Evaluates the 3-state Nielsen & Krogh (1998) SignalP-HMM on a terminus-tagged
/// [`PolypeptideSlice`] with explicit taxonomic [`LipoboxGuardMode`] gating
/// (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`, `INV-S1A-ZERO-HEAP-HMM-1`, `INV-W1C-LIPOBOX-KINGDOM-4`).
///
/// Returns pure cytosolic background whenever `!slice.termini().has_intact_n_term()` or
/// `slice.len() < SIGNALP_HMM_MIN_SEQ_LEN`.
#[must_use]
pub fn evaluate_signal_peptide_hmm_with_lipobox_guard(
    slice: PolypeptideSlice<'_>,
    lipobox_guard: LipoboxGuardMode,
) -> SignalPeptideHmmPosterior {
    if !slice.termini().has_intact_n_term() || slice.len() < SIGNALP_HMM_MIN_SEQ_LEN {
        return SignalPeptideHmmPosterior::cytosolic_background();
    }
    let residues = slice.residues();
    let lim = residues.len().min(SIGNALP_HMM_MAX_PREFIX_LEN);
    let mut codes = [0u8; SIGNALP_HMM_MAX_PREFIX_LEN];
    for (slot, &r) in codes[..lim].iter_mut().zip(residues[..lim].iter()) {
        *slot = r.as_u8() & 0x1F;
    }
    eval_hmm_prefix_codes(&codes[..lim], lipobox_guard)
}

/// Evaluates the 3-state Nielsen & Krogh (1998) SignalP-HMM on a terminus-tagged
/// [`PolypeptideSlice`] (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`, `INV-S1A-ZERO-HEAP-HMM-1`) using
/// taxonomy-unknown default [`LipoboxGuardMode::default`] (`DisabledUnknownOrEukaryotic`).
///
/// Returns pure cytosolic background whenever `!slice.termini().has_intact_n_term()` or
/// `slice.len() < SIGNALP_HMM_MIN_SEQ_LEN`.
#[must_use]
pub fn evaluate_signal_peptide_hmm(slice: PolypeptideSlice<'_>) -> SignalPeptideHmmPosterior {
    evaluate_signal_peptide_hmm_with_lipobox_guard(slice, LipoboxGuardMode::default())
}

/// Evaluates the 3-state Nielsen & Krogh (1998) SignalP-HMM directly on unpacked 5-bit residue
/// codes (`0..32`) with explicit [`SequenceTermini`] and [`LipoboxGuardMode`] gating
/// (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`, `INV-W1C-LIPOBOX-KINGDOM-4`).
#[must_use]
pub fn evaluate_signal_peptide_hmm_codes_with_lipobox_guard(
    codes: &[u8],
    termini: SequenceTermini,
    lipobox_guard: LipoboxGuardMode,
) -> SignalPeptideHmmPosterior {
    if !termini.has_intact_n_term() || codes.len() < SIGNALP_HMM_MIN_SEQ_LEN {
        return SignalPeptideHmmPosterior::cytosolic_background();
    }
    let lim = codes.len().min(SIGNALP_HMM_MAX_PREFIX_LEN);
    eval_hmm_prefix_codes(&codes[..lim], lipobox_guard)
}

/// Evaluates the 3-state Nielsen & Krogh (1998) SignalP-HMM directly on unpacked 5-bit residue
/// codes (`0..32`) with explicit [`SequenceTermini`] gating (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`)
/// under taxonomy-unknown default [`LipoboxGuardMode::default`] (`DisabledUnknownOrEukaryotic`).
#[must_use]
pub fn evaluate_signal_peptide_hmm_codes(
    codes: &[u8],
    termini: SequenceTermini,
) -> SignalPeptideHmmPosterior {
    evaluate_signal_peptide_hmm_codes_with_lipobox_guard(
        codes,
        termini,
        LipoboxGuardMode::default(),
    )
}

/// Post-HMM low-complexity poly-Ala applicability guard (`INV-T1-9`): minimum contiguous Ala run
/// length inside `codes[1..cleave_pos1]` that triggers bulky-hydrophobic core verification.
const POLY_ALA_SP_GUARD_MIN_RUN: u8 = 6;
/// Maximum bulky hydrophobic residue count (`{F, I, L, M, V, W}`) inside `codes[1..cleave_pos1]`
/// below which a `>= 6`-Ala run is rejected as a non-SRP low-complexity poly-Ala tract lacking a
/// genuine bulky hydrophobic `h`-region (von Heijne, 1985; `INV-T1-9`).
const POLY_ALA_SP_GUARD_MAX_BULKY_HYDROPHOBIC: u8 = 4;
/// Bitmask over 5-bit `Residue` codes for bulky hydrophobic aliphatic/aromatic sidechains
/// (`{F, I, L, M, V, W}`) required in genuine Sec/SPI h-regions (von Heijne, 1985; `INV-T1-9`).
const POLY_ALA_BULKY_HYDROPHOBIC_MASK: u32 = (1u32 << crate::types::Residue::F.as_u8())
    | (1u32 << crate::types::Residue::I.as_u8())
    | (1u32 << crate::types::Residue::L.as_u8())
    | (1u32 << crate::types::Residue::M.as_u8())
    | (1u32 << crate::types::Residue::V.as_u8())
    | (1u32 << crate::types::Residue::W.as_u8());

/// Minimum 1-based lipobox `+1` Cys position for prokaryotic `Sec/SPII` (`LspA`) lipobox guard
/// (`PROSITE PS51257` / Juncker et al., 2003 `LipoP`).
const LIPOBOX_MIN_CYS_POS1: usize = 15;
/// Maximum 1-based lipobox `+1` Cys position for prokaryotic `Sec/SPII` (`LspA`) lipobox guard.
const LIPOBOX_MAX_CYS_POS1: usize = 30;
/// Bitmask for canonical bacterial lipobox `-3` residues (`{L, V, I}`).
const LIPOBOX_M3_MASK: u32 = (1u32 << crate::types::Residue::L.as_u8())
    | (1u32 << crate::types::Residue::V.as_u8())
    | (1u32 << crate::types::Residue::I.as_u8());
/// Bitmask for canonical bacterial lipobox `-2` residues (`{A, S, T, V, I}`).
const LIPOBOX_M2_MASK: u32 = (1u32 << crate::types::Residue::A.as_u8())
    | (1u32 << crate::types::Residue::S.as_u8())
    | (1u32 << crate::types::Residue::T.as_u8())
    | (1u32 << crate::types::Residue::V.as_u8())
    | (1u32 << crate::types::Residue::I.as_u8());
/// Bitmask for canonical bacterial lipobox `-1` residues (`{G, A, S}`).
const LIPOBOX_M1_MASK: u32 = (1u32 << crate::types::Residue::G.as_u8())
    | (1u32 << crate::types::Residue::A.as_u8())
    | (1u32 << crate::types::Residue::S.as_u8());
const LIPOBOX_BASIC_MASK: u32 =
    (1u32 << crate::types::Residue::K.as_u8()) | (1u32 << crate::types::Residue::R.as_u8());
const LIPOBOX_ACIDIC_MASK: u32 =
    (1u32 << crate::types::Residue::D.as_u8()) | (1u32 << crate::types::Residue::E.as_u8());
const LIPOBOX_H_FORBIDDEN_MASK: u32 =
    LIPOBOX_BASIC_MASK | LIPOBOX_ACIDIC_MASK | (1u32 << crate::types::Residue::P.as_u8());
const LIPOBOX_H_STRONG_HYDRO_MASK: u32 =
    POLY_ALA_BULKY_HYDROPHOBIC_MASK | (1u32 << crate::types::Residue::A.as_u8());
/// Minimum mean Kyte–Doolittle hydropathy (`* 10` = `16`, i.e., `>= +1.60`) in the uncharged
/// prokaryotic `h`-region preceding a `Sec/SPII` lipobox (`PROSITE PS51257` / `LipoP`).
const LIPOBOX_H_MIN_KD_TENTHS_PER_RES: i32 = 16;

/// Detects the earliest prokaryotic `Sec/SPII` lipoprotein signal-peptidase II (`LspA`) lipobox
/// (`[LVI][ASTVI][GAS]C` with `+1` Cys in 1-based `15..=30`, strictly disjoint positively charged
/// `n`-region `1..h_lo.min(7)`, and uncharged proline-free hydrophobic `h`-region `h_lo..=(c-4)`
/// with mean KD `>= +1.60` and `>= 4` `{A, F, I, L, M, V, W}`).
///
/// Scans strictly `codes[1..lim]` (zero inspection of `codes[0]`) to preserve bit-exact `t = 0`
/// initiator-Met invariance (`INV-T1-9`). Returns the earliest matching 1-based `cys_pos1`.
#[must_use]
pub(crate) fn detect_prokaryotic_lipobox_cys_pos1(codes: &[u8]) -> Option<usize> {
    let lim = codes.len();
    if lim < crate::biophysics::MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return None;
    }
    let cys_cd = crate::types::Residue::C.as_u8();
    let max_c = (LIPOBOX_MAX_CYS_POS1 - 1).min(lim.saturating_sub(2));
    for c in (LIPOBOX_MIN_CYS_POS1 - 1)..=max_c {
        let p1 = codes[c] & 0x1F;
        if p1 != cys_cd {
            continue;
        }
        let m1 = codes[c - 1] & 0x1F;
        let m2 = codes[c - 2] & 0x1F;
        let m3 = codes[c - 3] & 0x1F;
        if ((LIPOBOX_M1_MASK >> m1) & 1) == 0
            || ((LIPOBOX_M2_MASK >> m2) & 1) == 0
            || ((LIPOBOX_M3_MASK >> m3) & 1) == 0
        {
            continue;
        }
        // Strictly disjoint n-region (`1..h_lo.min(7)`) and h-region (`h_lo..=(c - 4)`).
        let h_lo = c.saturating_sub(11).max(3);
        let n_end = h_lo.min(7);
        if n_end <= 1 {
            continue;
        }
        let mut basic_n = 0u8;
        let mut acidic_n = 0u8;
        for &raw in &codes[1..n_end] {
            let cd = raw & 0x1F;
            if ((LIPOBOX_BASIC_MASK >> cd) & 1) != 0 {
                basic_n = basic_n.saturating_add(1);
            }
            if ((LIPOBOX_ACIDIC_MASK >> cd) & 1) != 0 {
                acidic_n = acidic_n.saturating_add(1);
            }
        }
        if basic_n == 0 || acidic_n > 0 {
            continue;
        }
        let h_hi = c - 4;
        let h_len = h_hi + 1 - h_lo;
        if h_len < 7 {
            continue;
        }
        let mut h_forbidden = false;
        let mut strong_hydro = 0u8;
        let mut kd_tenths_sum = 0i32;
        for &raw in &codes[h_lo..=h_hi] {
            let cd = raw & 0x1F;
            if ((LIPOBOX_H_FORBIDDEN_MASK >> cd) & 1) != 0 {
                h_forbidden = true;
                break;
            }
            if ((LIPOBOX_H_STRONG_HYDRO_MASK >> cd) & 1) != 0 {
                strong_hydro = strong_hydro.saturating_add(1);
            }
            kd_tenths_sum += i32::from(super::KYTE_DOOLITTLE_TENTHS_32[usize::from(cd)]);
        }
        let h_len_i32 = i32::try_from(h_len).unwrap_or(i32::MAX);
        if !h_forbidden
            && strong_hydro >= 4
            && kd_tenths_sum >= LIPOBOX_H_MIN_KD_TENTHS_PER_RES * h_len_i32
        {
            return Some(c + 1);
        }
    }
    None
}

/// Taxonomically gated wrapper around [`detect_prokaryotic_lipobox_cys_pos1`] returning `None`
/// unconditionally under [`LipoboxGuardMode::DisabledUnknownOrEukaryotic`] (`INV-W1C-LIPOBOX-KINGDOM-4`).
#[inline]
#[must_use]
pub(crate) fn detect_prokaryotic_lipobox_cys_pos1_with_guard(
    codes: &[u8],
    lipobox_guard: LipoboxGuardMode,
) -> Option<usize> {
    if !lipobox_guard.is_enabled() {
        return None;
    }
    detect_prokaryotic_lipobox_cys_pos1(codes)
}

/// Taxonomically gated zero-allocation residue-slice wrapper around
/// [`detect_prokaryotic_lipobox_cys_pos1`] (`INV-W1C-LIPOBOX-KINGDOM-4`).
#[inline]
#[must_use]
pub fn detect_prokaryotic_lipobox_cys_pos1_residues_with_guard(
    residues: &[crate::types::Residue],
    lipobox_guard: LipoboxGuardMode,
) -> Option<usize> {
    if !lipobox_guard.is_enabled() {
        return None;
    }
    detect_prokaryotic_lipobox_cys_pos1_residues(residues)
}

/// Zero-allocation residue-slice wrapper around [`detect_prokaryotic_lipobox_cys_pos1`].
#[must_use]
pub fn detect_prokaryotic_lipobox_cys_pos1_residues(
    residues: &[crate::types::Residue],
) -> Option<usize> {
    if residues.len() < crate::biophysics::MIN_SIGNAL_PEPTIDE_SEQ_LEN {
        return None;
    }
    let lim = residues.len().min(SIGNALP_HMM_MAX_PREFIX_LEN);
    let mut codes = [0u8; SIGNALP_HMM_MAX_PREFIX_LEN];
    for (slot, &r) in codes[..lim].iter_mut().zip(&residues[..lim]) {
        *slot = r.as_u8() & 0x1F;
    }
    detect_prokaryotic_lipobox_cys_pos1(&codes[..lim])
}

/// Closed 1-byte cleavage-motif slot identifying which position of the von Heijne (1986)
/// `(-3, -1)` Signal Peptidase I recognition rule was disrupted (`INV-W7-8`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SpCleavageBlockSlot {
    /// Position `-1` (`P1`, immediately upstream of the scissile bond; requires small neutral residue).
    MinusOneP1 = 1,
    /// Position `-3` (`P3`, three residues upstream of the scissile bond; forbids charged/aromatic/Pro).
    MinusThreeP3 = 2,
}

const _: () = assert!(core::mem::size_of::<SpCleavageBlockSlot>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SpCleavageBlockSlot>>() == 1);

impl SpCleavageBlockSlot {
    #[inline]
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::MinusOneP1 => "-1 (P1)",
            Self::MinusThreeP3 => "-3 (P3)",
        }
    }
}

/// Returns `true` iff `r` is biochemically forbidden at the Signal Peptidase I `-1` (`P1`) or `-3`
/// (`P3`) cleavage-recognition position under the von Heijne (1986) `(-3, -1)` rule (*Nucleic Acids
/// Res.* 14(11):4683–4690; charged `{R, K, D, E}`, bulky aromatic `{W, Y, F, H}`, or helix-breaking
/// `{P}` sidechains abolish `SPase` I cleavage).
#[inline]
#[must_use]
pub const fn is_spase_i_forbidden_cleavage_residue(r: crate::types::Residue) -> bool {
    use crate::types::Residue as R;
    matches!(
        r,
        R::R | R::K | R::D | R::E | R::W | R::Y | R::F | R::H | R::P
    )
}

/// Checks whether a candidate 1-based Sec/SPI cleavage position `sp_end_1based` (`>= 15`) on
/// `residues` is sterically/electrostatically blocked at `-1` (`P1`) or `-3` (`P3`) under
/// von Heijne's (1986) Signal Peptidase I rule (`INV-W7-8`).
///
/// Checks `-1` (`P1`) before `-3` (`P3`), returning `Some((blocked_pos_1based, residue, slot))`.
#[must_use]
pub fn detect_spase_i_cleavage_block_at(
    residues: &[crate::types::Residue],
    sp_end_1based: u16,
) -> Option<(u16, crate::types::Residue, SpCleavageBlockSlot)> {
    let end = usize::from(sp_end_1based);
    if end < SIGNALP_HMM_MIN_CLEAVAGE_POS || end > residues.len() {
        return None;
    }
    let p1_res = residues[end - 1];
    if is_spase_i_forbidden_cleavage_residue(p1_res) {
        return Some((sp_end_1based, p1_res, SpCleavageBlockSlot::MinusOneP1));
    }
    let p3_res = residues[end - 3];
    if is_spase_i_forbidden_cleavage_residue(p3_res) {
        return Some((
            sp_end_1based.saturating_sub(2),
            p3_res,
            SpCleavageBlockSlot::MinusThreeP3,
        ));
    }
    None
}

fn eval_hmm_prefix_codes(
    codes: &[u8],
    lipobox_guard: LipoboxGuardMode,
) -> SignalPeptideHmmPosterior {
    let lim = codes.len();
    let mut sp = SpBranchState::new();
    let mut tm1 = Tm1BranchState::new();
    let mut site_mass = [0.0_f64; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1];
    let mut cur_ala_run: u8 = 0;
    let mut max_ala_run: u8 = 0;
    let mut bulky_hydrophobic_count: u8 = 0;
    // Block Sec/SPI cleavage inside or downstream of a prokaryotic Sec/SPII lipobox
    // `[LVI][ASTVI][GAS]C` (`cys_pos1 - 3 ..= lim`) strictly when `lipobox_guard` is enabled
    // (`INV-TRUST-REDOX-LIPOBOX-TIER3-1`, `INV-W1C-LIPOBOX-KINGDOM-4`).
    let lipobox_cut_block_from =
        detect_prokaryotic_lipobox_cys_pos1_with_guard(codes, lipobox_guard)
            .map(|cys1| cys1.saturating_sub(3));

    let mut z_sp_full = 0.0_f64;

    for t in 1..lim {
        let cd = usize::from(codes[t] & 0x1F);
        if cd == usize::from(crate::types::Residue::A.as_u8()) {
            cur_ala_run = cur_ala_run.saturating_add(1);
            max_ala_run = max_ala_run.max(cur_ala_run);
        } else {
            cur_ala_run = 0;
        }
        if ((POLY_ALA_BULKY_HYDROPHOBIC_MASK >> cd) & 1) != 0 {
            bulky_hydrophobic_count = bulky_hydrophobic_count.saturating_add(1);
        }

        let c_m1 = sp.step(t, cd);
        tm1.step(t, cd);

        let cleave_pos1 = t + 1;
        if (SIGNALP_HMM_MIN_CLEAVAGE_POS..=SIGNALP_HMM_MAX_CLEAVAGE_POS).contains(&cleave_pos1)
            && t + 2 < lim
        {
            let p1 = usize::from(codes[t + 1] & 0x1F);
            let p2 = usize::from(codes[t + 2] & 0x1F);
            let mut mass = c_m1
                * f64::from(SIGNALP_EMIT_CLEAVE_5X32[3][p1])
                * f64::from(SIGNALP_EMIT_CLEAVE_5X32[4][p2]);
            let mp_end = lim.min(t + 3 + M_POST_FLANK_LEN);
            for &raw_mp in &codes[(t + 3)..mp_end] {
                mass *= f64::from(SIGNALP_EMIT_M_POST_32[usize::from(raw_mp & 0x1F)]);
            }
            if mass > 0.0 && mass.is_finite() {
                z_sp_full += mass;
            }
            if (max_ala_run >= POLY_ALA_SP_GUARD_MIN_RUN
                && bulky_hydrophobic_count <= POLY_ALA_SP_GUARD_MAX_BULKY_HYDROPHOBIC)
                || lipobox_cut_block_from.is_some_and(|blk| cleave_pos1 >= blk)
            {
                site_mass[cleave_pos1] = 0.0;
                continue;
            }
            site_mass[cleave_pos1] = mass;
        }
    }

    finalize_posterior(&site_mass, z_sp_full, tm1.finish_z(), lim)
}

fn finalize_posterior(
    site_mass: &[f64; SIGNALP_HMM_MAX_CLEAVAGE_POS + 1],
    z_sp_full: f64,
    z_tm1: f64,
    lim: usize,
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
    let safe_sp_full = if z_sp_full.is_finite() {
        z_sp_full.max(z_sp)
    } else {
        z_sp
    };
    let lut_idx = lim.clamp(SIGNALP_HMM_MIN_CLEAVAGE_POS, SIGNALP_HMM_MAX_PREFIX_LEN)
        - SIGNALP_HMM_MIN_CLEAVAGE_POS;
    let sp_weight = SIGNALP_PRIOR_SP * SIGNALP_SP_INV_REACHABLE_MASS_56[lut_idx];
    let tm1_weight = SIGNALP_PRIOR_TM1 * SIGNALP_TM1_INV_REACHABLE_MASS_56[lut_idx];
    let w_bg = SIGNALP_PRIOR_BG;
    let w_sp = sp_weight * z_sp;
    // Retain full un-gated SP partition mass in `z_total` so suppressed poly-Ala / prokaryotic
    // `Sec/SPII` lipobox mass transfers strictly to non-SP/non-TM1 background rather than falsely
    // inflating `p_tm1_anchor` (`HA-13`).
    let w_sp_full = sp_weight * safe_sp_full;
    let w_tm1 = tm1_weight * safe_tm1;
    let z_total = w_bg + w_sp_full + w_tm1;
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
            cum += sp_weight * mass * inv_z;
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
        SIGNALP_BG_FREQ_20, SIGNALP_C_PRE_ENTRY_PROB, SIGNALP_EMIT_C_PRE_32,
        SIGNALP_EMIT_CLEAVE_5X32, SIGNALP_EMIT_H_32, SIGNALP_EMIT_M_POST_32, SIGNALP_EMIT_N_32,
        SIGNALP_EMIT_SA_C_IN_32, SIGNALP_EMIT_SA_C_OUT_32, SIGNALP_EMIT_SA_H_BELT_C_32,
        SIGNALP_EMIT_SA_H_BELT_N_32, SIGNALP_EMIT_SA_H_CORE_32, SIGNALP_EMIT_SA_N_IN_32,
        SIGNALP_EMIT_SA_N_OUT_32, SIGNALP_H_EXIT_PROB, SIGNALP_N_EXIT_PROB, SIGNALP_PRIOR_BG,
        SIGNALP_PRIOR_SP, SIGNALP_PRIOR_TM1, SIGNALP_SA_CORE_EXIT_PROB,
        SIGNALP_SA_N_IN_DIRECT_PROB, SIGNALP_SA_N_IN_EXIT_PROB, SIGNALP_SA_N_OUT_DIRECT_PROB,
        SIGNALP_SA_N_OUT_EXIT_PROB, SIGNALP_SP_INV_REACHABLE_MASS, SIGNALP_TM1_PRIOR_N_IN,
    };
    use super::*;
    use crate::types::Residue;

    use crate::test_helpers::parse_seq_lossy as parse_seq;

    fn hazards_to_pmf(hazards: &[f64]) -> Vec<f64> {
        let mut surv = 1.0_f64;
        let mut pmf = Vec::with_capacity(hazards.len());
        for &h in hazards {
            assert!((0.0..=1.0).contains(&h), "Hazard {h} out of [0, 1]");
            let p = surv * h;
            pmf.push(p);
            surv = (surv - p).max(0.0);
        }
        pmf
    }

    #[test]
    fn emission_tables_are_column_normalized_and_bounded_against_leak_free_background() {
        let tables: [(&str, &[f32; 32]); 16] = [
            ("n", &SIGNALP_EMIT_N_32),
            ("h", &SIGNALP_EMIT_H_32),
            ("c_pre", &SIGNALP_EMIT_C_PRE_32),
            ("cleave_-3", &SIGNALP_EMIT_CLEAVE_5X32[0]),
            ("cleave_-2", &SIGNALP_EMIT_CLEAVE_5X32[1]),
            ("cleave_-1", &SIGNALP_EMIT_CLEAVE_5X32[2]),
            ("cleave_+1", &SIGNALP_EMIT_CLEAVE_5X32[3]),
            ("cleave_+2", &SIGNALP_EMIT_CLEAVE_5X32[4]),
            ("m_post", &SIGNALP_EMIT_M_POST_32),
            ("sa_n_in", &SIGNALP_EMIT_SA_N_IN_32),
            ("sa_n_out", &SIGNALP_EMIT_SA_N_OUT_32),
            ("sa_h_belt_n", &SIGNALP_EMIT_SA_H_BELT_N_32),
            ("sa_h_core", &SIGNALP_EMIT_SA_H_CORE_32),
            ("sa_h_belt_c", &SIGNALP_EMIT_SA_H_BELT_C_32),
            ("sa_c_out", &SIGNALP_EMIT_SA_C_OUT_32),
            ("sa_c_in", &SIGNALP_EMIT_SA_C_IN_32),
        ];
        for (name, tbl) in tables {
            let mut sum = 0.0_f64;
            for (a, (&raw_r, &bg)) in tbl[..20].iter().zip(SIGNALP_BG_FREQ_20.iter()).enumerate() {
                let r = f64::from(raw_r);
                assert!(
                    (0.004..=24.0).contains(&r),
                    "{name}[{a}] out of strict [0.004, 24.0] bounds: {r}"
                );
                sum += bg * r;
            }
            assert!(
                (sum - 1.0).abs() <= 1e-5,
                "Emission table {name} column expectation {sum} != 1.0"
            );
            // Exact IUPAC ambiguous midpoints: B=(D,N), Z=(E,Q), J=(I,L)
            for (amb, ca, cb) in [(20usize, 2usize, 11usize), (21, 3, 13), (22, 7, 9)] {
                let expected = f32::midpoint(tbl[ca], tbl[cb]);
                assert!(
                    (tbl[amb] - expected).abs() <= 1e-5,
                    "{name}[{amb}] IUPAC midpoint mismatch: {} vs {expected}",
                    tbl[amb]
                );
            }
            // Non-canonical U/O/X and unused 5-bit slots must be neutral 1.0
            for (offset, &val) in tbl[23..].iter().enumerate() {
                let slot = offset + 23;
                assert!(
                    (val - 1.0).abs() <= 1e-6,
                    "{name}[{slot}] must be neutral 1.0, got {val}"
                );
            }
        }
        // Biochemical SPase-I P1' != Proline upper cap <= 0.005
        assert!(
            SIGNALP_EMIT_CLEAVE_5X32[3][12] <= 0.005,
            "cleave[+1, Pro] must satisfy steric cap <= 0.005, got {}",
            SIGNALP_EMIT_CLEAVE_5X32[3][12]
        );
    }

    #[test]
    fn durations_priors_and_truncated_support_bayes_factors_conserve_exact_unit_mass() {
        let prior_sum = SIGNALP_PRIOR_BG + SIGNALP_PRIOR_SP + SIGNALP_PRIOR_TM1;
        assert!(
            (prior_sum - 1.0).abs() <= 1e-6,
            "Class priors sum {prior_sum} != 1.0"
        );
        const {
            assert!(SIGNALP_PRIOR_BG > 0.0 && SIGNALP_PRIOR_SP > 0.0 && SIGNALP_PRIOR_TM1 > 0.0);
        }

        let n_pmf = hazards_to_pmf(&SIGNALP_N_EXIT_PROB);
        assert!((n_pmf.iter().sum::<f64>() - 1.0).abs() <= 1e-6);
        assert!((SIGNALP_N_EXIT_PROB[N_STATE_COUNT - 1] - 1.0).abs() <= 1e-12);

        for &h in &SIGNALP_H_EXIT_PROB[..(H_MIN_LEN - 1)] {
            assert_eq!(h, 0.0);
        }
        let h_pmf = hazards_to_pmf(&SIGNALP_H_EXIT_PROB);
        assert!((h_pmf.iter().sum::<f64>() - 1.0).abs() <= 1e-6);
        assert!((SIGNALP_H_EXIT_PROB[H_STATE_COUNT - 1] - 1.0).abs() <= 1e-12);

        assert!((SIGNALP_C_PRE_ENTRY_PROB.iter().sum::<f64>() - 1.0).abs() <= 1e-6);

        const {
            assert!(SIGNALP_TM1_PRIOR_N_IN > 0.0 && SIGNALP_TM1_PRIOR_N_IN < 1.0);
        }
        for (direct, exit_probs) in [
            (SIGNALP_SA_N_IN_DIRECT_PROB, &SIGNALP_SA_N_IN_EXIT_PROB),
            (SIGNALP_SA_N_OUT_DIRECT_PROB, &SIGNALP_SA_N_OUT_EXIT_PROB),
        ] {
            let sa_n_pmf = hazards_to_pmf(exit_probs);
            let sa_n_tot = direct + (1.0 - direct) * sa_n_pmf.iter().sum::<f64>();
            assert!((sa_n_tot - 1.0).abs() <= 1e-6);
            assert!((exit_probs[SA_N_STATE_COUNT - 1] - 1.0).abs() <= 1e-12);
        }

        for &h in &SIGNALP_SA_CORE_EXIT_PROB[..(SA_CORE_MIN_LEN - 1)] {
            assert_eq!(h, 0.0);
        }
        let sa_core_pmf = hazards_to_pmf(&SIGNALP_SA_CORE_EXIT_PROB);
        assert!((sa_core_pmf.iter().sum::<f64>() - 1.0).abs() <= 1e-6);
        assert!((SIGNALP_SA_CORE_EXIT_PROB[SA_CORE_STATE_COUNT - 1] - 1.0).abs() <= 1e-12);

        // Evaluating a 70-aa neutral sequence (slot 25 = 'X' -> ratio 1.0 across all 16 tables)
        // must yield exact E_BG[Z_SP] == 1.0 and E_BG[Z_TM1] == 1.0, so posteriors match priors!
        let neutral_70 = [25u8; SIGNALP_HMM_MAX_PREFIX_LEN];
        let post = evaluate_signal_peptide_hmm_codes(&neutral_70, SequenceTermini::BOTH_INTACT);
        assert!(
            (f64::from(post.p_sp) - SIGNALP_PRIOR_SP).abs() <= 1e-4,
            "Neutral 70-aa p_sp {} != prior {}",
            post.p_sp,
            SIGNALP_PRIOR_SP
        );
        assert!(
            (f64::from(post.p_tm1_anchor) - SIGNALP_PRIOR_TM1).abs() <= 1e-4,
            "Neutral 70-aa p_tm1 {} != prior {}",
            post.p_tm1_anchor,
            SIGNALP_PRIOR_TM1
        );
        assert!(
            (f64::from(post.p_cytosolic()) - SIGNALP_PRIOR_BG).abs() <= 1e-4,
            "Neutral 70-aa p_bg {} != prior {}",
            post.p_cytosolic(),
            SIGNALP_PRIOR_BG
        );
        const {
            assert!(SIGNALP_SP_INV_REACHABLE_MASS >= 1.0 && SIGNALP_SP_INV_REACHABLE_MASS < 2.0);
        }
    }

    #[test]
    fn enforces_full_t0_initiator_met_invariance_and_mature_flank_discrimination() {
        let igk = parse_seq(
            "METDTLLLWVLLLWVPGSTGDIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN",
        );
        let cyp3a4 = parse_seq(
            "MALIPDLAMETWLLLAVSLVLLYLYGTHSHGLFKKLGIPGPTPLPFLGNILSYHKGFCMFDMECHKKYGKVWGFY",
        );
        for base_seq in [&igk, &cyp3a4] {
            let mut codes: Vec<u8> = base_seq.iter().map(|r| r.as_u8()).collect();
            let baseline = evaluate_signal_peptide_hmm_codes(&codes, SequenceTermini::BOTH_INTACT);
            for aa in 0u8..20u8 {
                codes[0] = aa;
                let mutated =
                    evaluate_signal_peptide_hmm_codes(&codes, SequenceTermini::BOTH_INTACT);
                assert_eq!(
                    mutated, baseline,
                    "t=0 mutation to code {aa} broke 3-branch initiator-Met invariance"
                );
            }
        }

        // Mature soluble flank (+3..=+8) vs continuing hydrophobic TM helix flank after cleavage
        let soluble_flank =
            parse_seq("MKKLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNNTTTTTSSSSSAAAAAGGGGGPPPPP");
        let hydro_flank =
            parse_seq("MKKLLLLLLLLLLSSAQALLLLLIIIIIVVVVVLLLLLQQQQQNNNNNTTTTTSSSSSAAAAAGGGGGPPPPP");
        let p_sol = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&soluble_flank));
        let p_hyd = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&hydro_flank));
        assert!(
            p_sol.p_sp > p_hyd.p_sp,
            "Soluble mature flank must score higher SP posterior than continuing hydrophobic flank: sol={} vs hyd={}",
            p_sol.p_sp,
            p_hyd.p_sp
        );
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

    #[test]
    fn gpx1_poly_ala_guard_suppresses_cytosolic_fp_without_hurting_true_sp() {
        // Human GPX1 (P07203): cytosolic selenoprotein with N-terminal poly-Ala tract (`A7`)
        // and only 1 bulky hydrophobic residue (`L6`) before cleavage candidate 15 (`INV-T1-6`).
        let gpx1 = "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVRPGGGFEPNFMLFEKCEVNGAGAHPLFAFLREALPAPSDDATALMTDPKLITWSPVCRNDVAWNFEKFLVGPDGVPLRRYSRRFQTIDIEPDIEALLSQGPSCA";
        let gpx1_res: Vec<Residue> = gpx1.bytes().filter_map(Residue::from_ascii).collect();
        let post_gpx1 = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&gpx1_res));
        assert!(
            post_gpx1.p_sp < 0.15,
            "GPX1 N-terminal poly-Ala leader must not trigger Sec/SPI FP, got p_sp={}",
            post_gpx1.p_sp
        );
        // Initiator-Met invariance: stripping M1 must still guard the poly-Ala leader identically.
        let post_gpx1_no_m1 =
            evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&gpx1_res[1..]));
        assert!(
            post_gpx1_no_m1.p_sp < 0.15,
            "GPX1 without initiator Met1 must still suppress poly-Ala FP, got p_sp={}",
            post_gpx1_no_m1.p_sp
        );

        // True Sec/SPI signal peptide (TEM-1 beta-lactamase, P62593): rich bulky hydrophobic h-core.
        let tem1 = "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVDAGQEQLGRRIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPAAMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW";
        let tem1_res: Vec<Residue> = tem1.bytes().filter_map(Residue::from_ascii).collect();
        let post_tem1 = evaluate_signal_peptide_hmm(PolypeptideSlice::full_length(&tem1_res));
        assert!(
            post_tem1.p_sp >= 0.85,
            "Canonical TEM-1 Sec/SPI signal peptide must remain high-confidence, got p_sp={}",
            post_tem1.p_sp
        );
    }

    #[test]
    fn prokaryotic_lipobox_guard_abstains_lpp_without_hurting_sec_spi_recall() {
        use crate::biophysics::{
            SignalPeptideOverride, count_tm_helices_19, resolve_construct_sp_cleavage_end,
            resolve_signal_peptide_residues_with_lipobox_guard,
        };
        // E. coli Braun's lipoprotein Lpp (P69776): canonical Sec/SPII lipobox `LAG|C21`
        let lpp = "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
        let lpp_res: Vec<Residue> = lpp.bytes().filter_map(Residue::from_ascii).collect();
        let lpp_codes: Vec<u8> = lpp_res.iter().map(|r| r.as_u8()).collect();
        assert_eq!(detect_prokaryotic_lipobox_cys_pos1(&lpp_codes), Some(21));
        let lpp_poly = PolypeptideSlice::full_length(&lpp_res);
        // Under explicit prokaryotic taxonomy (`EnabledProkaryotic`), Lpp Sec/SPII lipobox abstains
        // cleanly without inflating p_tm1_anchor (`HA-13`).
        let prok = LipoboxGuardMode::EnabledProkaryotic;
        let post_lpp_prok = evaluate_signal_peptide_hmm_with_lipobox_guard(lpp_poly, prok);
        let post_lpp_default = evaluate_signal_peptide_hmm(lpp_poly);
        assert!(post_lpp_prok.p_sp < 0.50);
        assert!(post_lpp_prok.p_tm1_anchor <= post_lpp_default.p_tm1_anchor + 1e-5);
        assert!(post_lpp_default.p_sp >= 0.50);
        let resolved_prok = resolve_signal_peptide_residues_with_lipobox_guard(
            lpp_poly,
            SignalPeptideOverride::Predicted,
            prok,
        );
        assert!(!resolved_prok.has_signal_peptide && resolved_prok.cleavage_end == 0);
        let resolved_curated = resolve_signal_peptide_residues_with_lipobox_guard(
            lpp_poly,
            SignalPeptideOverride::curated_flag(true),
            prok,
        );
        assert!(
            resolved_curated.has_signal_peptide && resolved_curated.cleavage_end > 0,
            "HA-13: Curated Swiss-Prot FT SIGNAL must never be revoked by lipobox heuristics"
        );
        assert_eq!(count_tm_helices_19(lpp_poly), 0);
        // Non-lipoprotein bacterial Sec/SPI controls retain full cleavage recall
        let ompa =
            "MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWL";
        let ompa_res: Vec<Residue> = ompa.bytes().filter_map(Residue::from_ascii).collect();
        let ompa_codes: Vec<u8> = ompa_res.iter().map(|r| r.as_u8()).collect();
        assert_eq!(detect_prokaryotic_lipobox_cys_pos1(&ompa_codes), None);
        let ompa_poly = PolypeptideSlice::full_length(&ompa_res);
        assert!(
            resolve_construct_sp_cleavage_end(ompa_poly, SignalPeptideOverride::Predicted)
                .is_some(),
            "OmpA Sec/SPI control must retain construct Sec/SPI cleavage"
        );
        let post_ompa = evaluate_signal_peptide_hmm(ompa_poly);
        assert!(post_ompa.p_sp >= 0.85, "OmpA p_sp={}", post_ompa.p_sp);
    }

    #[test]
    fn short_prefix_reachable_mass_luts_normalize_expected_bg_partition_to_unity() {
        // Under unit background emission ratios (E_BG[emit] == 1.0 for every state),
        // `SIGNALP_SP_INV_REACHABLE_MASS_56` and `SIGNALP_TM1_INV_REACHABLE_MASS_56` must
        // normalize both branch partition functions to exactly `1.000` across all `lim in 20..=70`
        // (and `lim = 70` must match `SIGNALP_SP_INV_REACHABLE_MASS` / `1.0`).
        assert!(
            (SIGNALP_SP_INV_REACHABLE_MASS_56[55] - SIGNALP_SP_INV_REACHABLE_MASS).abs() < 1e-7
        );
        assert!((SIGNALP_TM1_INV_REACHABLE_MASS_56[55] - 1.0).abs() < 1e-12);
        assert_eq!(SIGNALP_SP_INV_REACHABLE_MASS_56[0], 0.0);
        assert_eq!(SIGNALP_SP_INV_REACHABLE_MASS_56[1], 0.0);

        // Code 31 (`0x1F`) carries exact emission ratio 1.0 in every emission LUT, yielding exact
        // analytical `E_BG[Z_SP(lim)]` and `E_BG[Z_TM1(lim)]` in one pass!
        for lim in SIGNALP_HMM_MIN_CLEAVAGE_POS..=SIGNALP_HMM_MAX_PREFIX_LEN {
            let mut sp = SpBranchState::new();
            let mut tm1 = Tm1BranchState::new();
            let mut z_sp_raw = 0.0_f64;
            for t in 1..lim {
                let c_m1 = sp.step(t, 31);
                tm1.step(t, 31);
                let cleave_pos1 = t + 1;
                if (SIGNALP_HMM_MIN_CLEAVAGE_POS..=SIGNALP_HMM_MAX_CLEAVAGE_POS)
                    .contains(&cleave_pos1)
                    && t + 2 < lim
                {
                    z_sp_raw += c_m1;
                }
            }
            let z_tm1_raw = tm1.finish_z();
            let idx = lim - SIGNALP_HMM_MIN_CLEAVAGE_POS;
            let norm_tm1 = z_tm1_raw * SIGNALP_TM1_INV_REACHABLE_MASS_56[idx];
            assert!(
                (norm_tm1 - 1.0).abs() < 1e-6,
                "E_BG[Z_TM1({lim})] * inv_lut must equal 1.0, got {norm_tm1}"
            );
            if lim >= 17 {
                let norm_sp = z_sp_raw * SIGNALP_SP_INV_REACHABLE_MASS_56[idx];
                assert!(
                    (norm_sp - 1.0).abs() < 1e-6,
                    "E_BG[Z_SP({lim})] * inv_lut must equal 1.0, got {norm_sp}"
                );
            }
            // Full end-to-end check at evaluated lengths `20..=70`: uniform unit-ratio codes
            // must recover exact proteome priors `(SIGNALP_PRIOR_SP, SIGNALP_PRIOR_TM1)`.
            if lim >= SIGNALP_HMM_MIN_SEQ_LEN {
                let neutral_codes = vec![31u8; lim];
                let post =
                    evaluate_signal_peptide_hmm_codes(&neutral_codes, SequenceTermini::BOTH_INTACT);
                assert!(
                    (f64::from(post.p_sp) - SIGNALP_PRIOR_SP).abs() < 1e-5,
                    "lim={lim}: neutral p_sp={} must equal SIGNALP_PRIOR_SP={SIGNALP_PRIOR_SP}",
                    post.p_sp
                );
                assert!(
                    (f64::from(post.p_tm1_anchor) - SIGNALP_PRIOR_TM1).abs() < 1e-5,
                    "lim={lim}: neutral p_tm1={} must equal SIGNALP_PRIOR_TM1={SIGNALP_PRIOR_TM1}",
                    post.p_tm1_anchor
                );
            }
        }
    }

    #[test]
    fn lipobox_guard_mode_disables_prokaryotic_block_for_eukaryotes_while_preserving_lpp() {
        // Synthetic eukaryotic Sec/SPI leader carrying a bacterial-looking lipobox `[LVI][ASTVI][GAS]C`
        // (`LAAC` with Cys at 1-based pos 21) followed by a canonical eukaryotic `A-X-A` SPase-I site
        // and soluble mature domain (`INV-W1C-LIPOBOX-KINGDOM-4`).
        let euk_with_lipobox_motif =
            "MKKVLLILLLLVLLLLLAACAQADIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPK";
        let euk_res: Vec<Residue> = euk_with_lipobox_motif
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let euk_slice = PolypeptideSlice::full_length(&euk_res);

        // Confirm the sequence genuinely triggers the prokaryotic lipobox detector at pos 20/21.
        assert_eq!(
            detect_prokaryotic_lipobox_cys_pos1_residues_with_guard(
                &euk_res,
                LipoboxGuardMode::EnabledProkaryotic
            ),
            Some(20)
        );
        assert_eq!(
            LipoboxGuardMode::default(),
            LipoboxGuardMode::DisabledUnknownOrEukaryotic
        );
        assert_eq!(
            LipoboxGuardMode::from_coarse_taxonomy(
                crate::biophysics::pvtopo::CoarseTaxonomy::Unknown
            ),
            LipoboxGuardMode::DisabledUnknownOrEukaryotic
        );
        assert_eq!(
            LipoboxGuardMode::from_is_prokaryotic(true),
            LipoboxGuardMode::EnabledProkaryotic
        );
        assert_eq!(
            LipoboxGuardMode::from_is_prokaryotic(false),
            LipoboxGuardMode::DisabledUnknownOrEukaryotic
        );
        assert_eq!(
            detect_prokaryotic_lipobox_cys_pos1_residues_with_guard(
                &euk_res,
                LipoboxGuardMode::DisabledUnknownOrEukaryotic
            ),
            None
        );

        let prok_post = evaluate_signal_peptide_hmm_with_lipobox_guard(
            euk_slice,
            LipoboxGuardMode::EnabledProkaryotic,
        );
        let euk_post = evaluate_signal_peptide_hmm_with_lipobox_guard(
            euk_slice,
            LipoboxGuardMode::DisabledUnknownOrEukaryotic,
        );
        let default_post = evaluate_signal_peptide_hmm(euk_slice);
        assert_eq!(default_post, euk_post);
        assert!(
            prok_post.p_sp < 0.05,
            "Prokaryotic lipobox mode must suppress Sec/SPI mass at/after lipobox, got {}",
            prok_post.p_sp
        );
        assert!(
            prok_post.p_tm1_anchor <= euk_post.p_tm1_anchor + 1e-6,
            "Simplex renormalization must NOT inflate p_tm1_anchor when SP mass is suppressed: prok={} vs euk={}",
            prok_post.p_tm1_anchor,
            euk_post.p_tm1_anchor
        );
        assert!(
            (prok_post.p_sp + prok_post.p_tm1_anchor + prok_post.p_cytosolic() - 1.0).abs() <= 1e-5,
            "Simplex must sum to 1.0 under lipobox suppression"
        );
        assert!(
            euk_post.p_sp > 0.70,
            "DisabledUnknownOrEukaryotic mode must NOT zero eukaryotic Sec/SPI signal peptide containing [LVI]-x-x-C, got p_sp={}",
            euk_post.p_sp
        );

        // Bacterial Lpp (P69776) under EnabledProkaryotic remains cleanly suppressed (`p_sp < 0.50`)
        // AND does not falsely inflate `p_tm1_anchor` above its un-gated value!
        let lpp = "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK";
        let lpp_res: Vec<Residue> = lpp.bytes().filter_map(Residue::from_ascii).collect();
        let lpp_slice = PolypeptideSlice::full_length(&lpp_res);
        let lpp_prok = evaluate_signal_peptide_hmm_with_lipobox_guard(
            lpp_slice,
            LipoboxGuardMode::EnabledProkaryotic,
        );
        let lpp_ungated = evaluate_signal_peptide_hmm_with_lipobox_guard(
            lpp_slice,
            LipoboxGuardMode::DisabledUnknownOrEukaryotic,
        );
        assert!(
            lpp_prok.p_sp < 0.50,
            "Lpp under EnabledProkaryotic must remain suppressed, got p_sp={}",
            lpp_prok.p_sp
        );
        assert!(
            lpp_prok.p_tm1_anchor <= lpp_ungated.p_tm1_anchor + 1e-6,
            "Lpp lipobox suppression must NOT inflate p_tm1_anchor: prok={} vs ungated={}",
            lpp_prok.p_tm1_anchor,
            lpp_ungated.p_tm1_anchor
        );
    }
}
