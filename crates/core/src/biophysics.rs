//! Zero-Allocation 1D Protein Biophysical Property Algebra (`pvault_core::biophysics`).
//!
//! Computes exact sequence-level biophysical metrics directly from a 42-byte stack-allocated
//! [`AaComposition`] (`[u16; 20]` canonical amino acid counts + `u16` non-canonical count):
//! - Isoelectric point (`pI`) via 12-step Henderson-Hasselbalch bisection ($\pm 0.0017\,\text{pH}$)
//! - Net electrostatic charge at physiological $\text{pH } 7.4$ (precomputed partial-charge dot product)
//! - Kyte-Doolittle (1982) Grand Average of Hydropathy (`GRAVY`)
//! - Cysteine count (`cys`) and percentage (`cys_pct`)
//! - Aromatic residue percentage (`F + W + Y`, `aromatic_pct`)
//! - Tryptophan + Tyrosine count (`W + Y`, `trp_tyr` for $\text{UV}_{280}$ extinction)
//! - 1D amino acid Shannon composition entropy in bits (`seq_entropy`, $0.0..=4.322$)
//! - Molecular weight in Daltons (`mw_da`, IUPAC average isotopic residue masses + terminal $\text{H}_2\text{O}$)
//! - Ikai (1980) Aliphatic Index (`aliphatic_index`, thermostability proxy in $[0.0, 390.0]$)

use crate::packed::packed_5bit_byte_len;
use crate::simd::visit_packed_residues_5bit;
use crate::types::Residue;
use core::ops::ControlFlow;
use serde::{Deserialize, Serialize};

/// Standard IUPAC average isotopic amino acid residue masses in Daltons indexed by canonical `Residue` (`0..20`, `A..=Y`).
pub const RESIDUE_AVERAGE_MASS_DA: [f32; 20] = [
    71.0788,  // A (0)
    103.1388, // C (1)
    115.0886, // D (2)
    129.1155, // E (3)
    147.1766, // F (4)
    57.0519,  // G (5)
    137.1411, // H (6)
    113.1594, // I (7)
    128.1741, // K (8)
    113.1594, // L (9)
    131.1926, // M (10)
    114.1038, // N (11)
    97.1167,  // P (12)
    128.1307, // Q (13)
    156.1875, // R (14)
    87.0782,  // S (15)
    101.1051, // T (16)
    99.1326,  // V (17)
    186.2132, // W (18)
    163.176,  // Y (19)
];

const TERMINAL_WATER_MASS_DA: f32 = 18.01524;
const NON_CANONICAL_RESIDUE_MASS_DA: f32 = 110.0;

/// Kyte-Doolittle (1982) hydropathy index table indexed by canonical `Residue` (`0..20`, `A..=Y`).
pub const KYTE_DOOLITTLE_HYDROPATHY: [f32; 20] = [
    1.8,  // A (0)
    2.5,  // C (1)
    -3.5, // D (2)
    -3.5, // E (3)
    2.8,  // F (4)
    -0.4, // G (5)
    -3.2, // H (6)
    4.5,  // I (7)
    -3.9, // K (8)
    3.8,  // L (9)
    1.9,  // M (10)
    -3.5, // N (11)
    -1.6, // P (12)
    -3.5, // Q (13)
    -4.5, // R (14)
    -0.8, // S (15)
    -0.7, // T (16)
    4.2,  // V (17)
    -0.9, // W (18)
    -1.3, // Y (19)
];

// Standard Lehninger / IPC pKa constants:
// N-term = 8.0, C-term = 3.1, Asp = 3.9, Glu = 4.1, His = 6.0, Cys = 8.3, Tyr = 10.1, Lys = 10.5, Arg = 12.5
const PKA_N_TERM: f32 = 8.0;
const PKA_C_TERM: f32 = 3.1;
const PKA_ASP: f32 = 3.9;
const PKA_GLU: f32 = 4.1;
const PKA_HIS: f32 = 6.0;
const PKA_CYS: f32 = 8.3;
const PKA_TYR: f32 = 10.1;
const PKA_LYS: f32 = 10.5;
const PKA_ARG: f32 = 12.5;

// Precomputed Henderson-Hasselbalch partial charges at physiological pH 7.4:
// Positive group: +1 / (1 + 10^(7.4 - pKa))
// Negative group: -1 / (1 + 10^(pKa - 7.4))
const Q74_N_TERM: f32 = 0.799_287_5; // 1 / (1 + 10^(7.4 - 8.0))
const Q74_C_TERM: f32 = -0.999_949_9; // -1 / (1 + 10^(3.1 - 7.4))
const Q74_LYS: f32 = 0.999_206_4; // 1 / (1 + 10^(7.4 - 10.5))
const Q74_ARG: f32 = 0.999_992_1; // 1 / (1 + 10^(7.4 - 12.5))
const Q74_HIS: f32 = 0.038_287_58; // 1 / (1 + 10^(7.4 - 6.0))
const Q74_ASP: f32 = -0.999_683_86; // -1 / (1 + 10^(3.9 - 7.4))
const Q74_GLU: f32 = -0.999_498_8; // -1 / (1 + 10^(4.1 - 7.4))
const Q74_CYS: f32 = -0.111_656_24; // -1 / (1 + 10^(8.3 - 7.4))
const Q74_TYR: f32 = -0.001_991_299; // -1 / (1 + 10^(10.1 - 7.4))

/// Closed 10-variant ADT identifying a 1D biophysical sequence property (`size_of::<Option<BiophysicsMetric>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiophysicsMetric {
    IsoelectricPoint = 1,
    NetChargePh74 = 2,
    Gravy = 3,
    CysCount = 4,
    CysPct = 5,
    AromaticPct = 6,
    TrpTyrCount = 7,
    ShannonEntropyBits = 8,
    MolecularWeightDa = 9,
    AliphaticIndex = 10,
}

impl BiophysicsMetric {
    /// Returns the short-circuit evaluation priority (`1..=8`, lower is cheaper).
    ///
    /// Orders $O(1)$ array lookups (`CysCount`, `TrpTyrCount`) and simple ratios/dot-products
    /// (`CysPct`, `AliphaticIndex`, `MolecularWeightDa`, `AromaticPct`, `Gravy`, `NetChargePh74`)
    /// ahead of transcendental math (`ShannonEntropyBits`, `IsoelectricPoint`) when fusing
    /// multiple biophysical predicates on the same decoded [`AaComposition`].
    #[inline]
    #[must_use]
    pub const fn eval_priority(self) -> u8 {
        match self {
            Self::CysCount => 1,
            Self::TrpTyrCount => 2,
            Self::CysPct | Self::AliphaticIndex | Self::MolecularWeightDa => 3,
            Self::AromaticPct => 4,
            Self::Gravy => 5,
            Self::NetChargePh74 => 6,
            Self::ShannonEntropyBits => 7,
            Self::IsoelectricPoint => 8,
        }
    }
}

const _: () = assert!(core::mem::size_of::<BiophysicsMetric>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BiophysicsMetric>>() == 1);

/// Serializable summary of 1D biophysical metrics for a sequence record.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BiophysicsSummaryDto {
    pub pi: f32,
    pub net_charge_ph74: f32,
    pub gravy: f32,
    pub cys_count: u16,
    pub cys_pct: f32,
    pub aromatic_pct: f32,
    pub trp_tyr_count: u16,
    pub seq_entropy: f32,
    pub mw_da: f32,
    pub aliphatic_index: f32,
}

/// Stack-allocated (`42 bytes`), zero-heap-allocation amino acid composition vector.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AaComposition {
    counts: [u16; 20],
    non_canonical: u16,
}

impl AaComposition {
    pub const EMPTY: Self = Self {
        counts: [0; 20],
        non_canonical: 0,
    };

    /// Builds an [`AaComposition`] in a single linear pass over `residues`.
    #[inline]
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Self {
        let mut comp = Self::EMPTY;
        for &r in residues {
            comp.add_residue(r);
        }
        comp
    }

    /// Builds an [`AaComposition`] directly from a 5-bit packed residue slice (`0` heap allocations).
    /// Returns `None` if `packed` is shorter than `packed_5bit_byte_len(len)` or contains an invalid 5-bit code.
    #[inline]
    #[must_use]
    pub fn from_packed_5bit(packed: &[u8], len: u16) -> Option<Self> {
        if packed.len() < packed_5bit_byte_len(usize::from(len)) {
            return None;
        }
        let mut comp = Self::EMPTY;
        match visit_packed_residues_5bit(packed, len, |_, res| {
            comp.add_residue(res);
            ControlFlow::Continue(())
        }) {
            ControlFlow::Continue(visited) if visited == len => Some(comp),
            _ => None,
        }
    }

    /// Increments the count for `r`.
    #[inline]
    pub fn add_residue(&mut self, r: Residue) {
        let idx = r.as_usize();
        if idx < 20 {
            self.counts[idx] = self.counts[idx].saturating_add(1);
        } else {
            self.non_canonical = self.non_canonical.saturating_add(1);
        }
    }

    /// Decrements the count for `r`.
    #[inline]
    pub fn remove_residue(&mut self, r: Residue) {
        let idx = r.as_usize();
        if idx < 20 {
            self.counts[idx] = self.counts[idx].saturating_sub(1);
        } else {
            self.non_canonical = self.non_canonical.saturating_sub(1);
        }
    }

    /// Applies a single substitution `old_aa -> new_aa` in place.
    #[inline]
    pub fn apply_substitution(&mut self, old_aa: Residue, new_aa: Residue) {
        self.remove_residue(old_aa);
        self.add_residue(new_aa);
    }

    /// Decrements all residues in `deleted_slice` (`OP_DEL` or leading/trailing unaligned spans).
    #[inline]
    pub fn remove_slice(&mut self, deleted_slice: &[Residue]) {
        for &r in deleted_slice {
            self.remove_residue(r);
        }
    }

    /// Returns the raw 20-element canonical count array (`A..=Y`).
    #[inline]
    #[must_use]
    pub const fn canonical_counts(&self) -> &[u16; 20] {
        &self.counts
    }

    /// Returns the total number of canonical residues (`A..=Y`).
    #[inline]
    #[must_use]
    pub fn canonical_len(&self) -> u32 {
        let mut sum = 0u32;
        let mut i = 0usize;
        while i < 20 {
            sum += u32::from(self.counts[i]);
            i += 1;
        }
        sum
    }

    /// Returns the total sequence length (`canonical + non_canonical`).
    #[inline]
    #[must_use]
    pub fn total_len(&self) -> u32 {
        self.canonical_len() + u32::from(self.non_canonical)
    }

    /// Evaluates a single [`BiophysicsMetric`] on `self`.
    #[inline]
    #[must_use]
    pub fn evaluate_metric(&self, metric: BiophysicsMetric) -> f32 {
        match metric {
            BiophysicsMetric::IsoelectricPoint => self.isoelectric_point(),
            BiophysicsMetric::NetChargePh74 => self.net_charge_ph74(),
            BiophysicsMetric::Gravy => self.gravy(),
            BiophysicsMetric::CysCount => f32::from(self.cys_count()),
            BiophysicsMetric::CysPct => self.cys_pct(),
            BiophysicsMetric::AromaticPct => self.aromatic_pct(),
            BiophysicsMetric::TrpTyrCount => f32::from(self.trp_tyr_count()),
            BiophysicsMetric::ShannonEntropyBits => self.shannon_entropy_bits(),
            BiophysicsMetric::MolecularWeightDa => self.molecular_weight_da(),
            BiophysicsMetric::AliphaticIndex => self.aliphatic_index(),
        }
    }

    /// Computes all 10 1D biophysical metrics as a serializable [`BiophysicsSummaryDto`].
    #[must_use]
    pub fn to_summary_dto(&self) -> BiophysicsSummaryDto {
        BiophysicsSummaryDto {
            pi: (self.isoelectric_point() * 100.0).round() / 100.0,
            net_charge_ph74: (self.net_charge_ph74() * 100.0).round() / 100.0,
            gravy: (self.gravy() * 1000.0).round() / 1000.0,
            cys_count: self.cys_count(),
            cys_pct: (self.cys_pct() * 100.0).round() / 100.0,
            aromatic_pct: (self.aromatic_pct() * 100.0).round() / 100.0,
            trp_tyr_count: self.trp_tyr_count(),
            seq_entropy: (self.shannon_entropy_bits() * 1000.0).round() / 1000.0,
            mw_da: (self.molecular_weight_da() * 10.0).round() / 10.0,
            aliphatic_index: (self.aliphatic_index() * 100.0).round() / 100.0,
        }
    }

    /// Computes net electrostatic charge at an arbitrary `ph`.
    #[inline]
    #[must_use]
    pub fn net_charge_at_ph(&self, ph: f32) -> f32 {
        if self.total_len() == 0 {
            return 0.0;
        }
        let n_k = f32::from(self.counts[Residue::K.as_usize()]);
        let n_r = f32::from(self.counts[Residue::R.as_usize()]);
        let n_h = f32::from(self.counts[Residue::H.as_usize()]);
        let n_d = f32::from(self.counts[Residue::D.as_usize()]);
        let n_e = f32::from(self.counts[Residue::E.as_usize()]);
        let n_c = f32::from(self.counts[Residue::C.as_usize()]);
        let n_y = f32::from(self.counts[Residue::Y.as_usize()]);

        let pos = (1.0 / (1.0 + 10.0_f32.powf(ph - PKA_N_TERM)))
            + n_k / (1.0 + 10.0_f32.powf(ph - PKA_LYS))
            + n_r / (1.0 + 10.0_f32.powf(ph - PKA_ARG))
            + n_h / (1.0 + 10.0_f32.powf(ph - PKA_HIS));
        let neg = (1.0 / (1.0 + 10.0_f32.powf(PKA_C_TERM - ph)))
            + n_d / (1.0 + 10.0_f32.powf(PKA_ASP - ph))
            + n_e / (1.0 + 10.0_f32.powf(PKA_GLU - ph))
            + n_c / (1.0 + 10.0_f32.powf(PKA_CYS - ph))
            + n_y / (1.0 + 10.0_f32.powf(PKA_TYR - ph));
        pos - neg
    }

    /// Computes net electrostatic charge at physiological $\text{pH } 7.4$ in $O(1)$ without transcendental `powf`.
    #[inline]
    #[must_use]
    pub fn net_charge_ph74(&self) -> f32 {
        if self.total_len() == 0 {
            return 0.0;
        }
        let n_k = f32::from(self.counts[Residue::K.as_usize()]);
        let n_r = f32::from(self.counts[Residue::R.as_usize()]);
        let n_h = f32::from(self.counts[Residue::H.as_usize()]);
        let n_d = f32::from(self.counts[Residue::D.as_usize()]);
        let n_e = f32::from(self.counts[Residue::E.as_usize()]);
        let n_c = f32::from(self.counts[Residue::C.as_usize()]);
        let n_y = f32::from(self.counts[Residue::Y.as_usize()]);

        Q74_N_TERM
            + Q74_C_TERM
            + n_k * Q74_LYS
            + n_r * Q74_ARG
            + n_h * Q74_HIS
            + n_d * Q74_ASP
            + n_e * Q74_GLU
            + n_c * Q74_CYS
            + n_y * Q74_TYR
    }

    /// Computes theoretical isoelectric point (`pI`) via 12-iteration bisection on $[0.0, 14.0]$.
    #[inline]
    #[must_use]
    pub fn isoelectric_point(&self) -> f32 {
        if self.total_len() == 0 {
            return 7.0;
        }
        let mut lo = 0.0_f32;
        let mut hi = 14.0_f32;
        for _ in 0..12 {
            let mid = f32::midpoint(lo, hi);
            if self.net_charge_at_ph(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f32::midpoint(lo, hi)
    }

    /// Computes Kyte-Doolittle (1982) Grand Average of Hydropathy (`GRAVY`).
    #[inline]
    #[must_use]
    pub fn gravy(&self) -> f32 {
        let canon = self.canonical_len();
        if canon == 0 {
            return 0.0;
        }
        let mut sum = 0.0_f32;
        for (i, &cnt) in self.counts.iter().enumerate() {
            sum += f32::from(cnt) * KYTE_DOOLITTLE_HYDROPATHY[i];
        }
        sum / (canon as f32)
    }

    /// Returns raw Cysteine (`C`) residue count.
    #[inline]
    #[must_use]
    pub const fn cys_count(&self) -> u16 {
        self.counts[Residue::C.as_usize()]
    }

    /// Returns Cysteine percentage (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn cys_pct(&self) -> f32 {
        let tot = self.total_len();
        if tot == 0 {
            return 0.0;
        }
        (100.0 * f32::from(self.cys_count())) / (tot as f32)
    }

    /// Returns aromatic residue (`F + W + Y`) percentage (`0.0..=100.0`).
    #[inline]
    #[must_use]
    pub fn aromatic_pct(&self) -> f32 {
        let tot = self.total_len();
        if tot == 0 {
            return 0.0;
        }
        let arom = u32::from(self.counts[Residue::F.as_usize()])
            + u32::from(self.counts[Residue::W.as_usize()])
            + u32::from(self.counts[Residue::Y.as_usize()]);
        (100.0 * (arom as f32)) / (tot as f32)
    }

    /// Returns Tryptophan + Tyrosine (`W + Y`) residue count for $\text{UV}_{280}$ extinction.
    #[inline]
    #[must_use]
    pub const fn trp_tyr_count(&self) -> u16 {
        self.counts[Residue::W.as_usize()].saturating_add(self.counts[Residue::Y.as_usize()])
    }

    /// Computes 1D amino acid Shannon composition entropy in bits ($0.0..=4.321928$).
    #[inline]
    #[must_use]
    pub fn shannon_entropy_bits(&self) -> f32 {
        let canon = self.canonical_len();
        if canon <= 1 {
            return 0.0;
        }
        let inv_n = 1.0_f32 / (canon as f32);
        let mut h = 0.0_f32;
        for &cnt in &self.counts {
            if cnt > 0 {
                let p = f32::from(cnt) * inv_n;
                h -= p * p.log2();
            }
        }
        h.max(0.0)
    }

    /// Computes molecular weight in Daltons (`mw_da`) using standard IUPAC average isotopic
    /// residue masses plus terminal water ($18.01524\text{ Da}$) when `total_len() > 0`.
    #[inline]
    #[must_use]
    pub fn molecular_weight_da(&self) -> f32 {
        if self.total_len() == 0 {
            return 0.0;
        }
        let mut mass =
            TERMINAL_WATER_MASS_DA + f32::from(self.non_canonical) * NON_CANONICAL_RESIDUE_MASS_DA;
        for (i, &cnt) in self.counts.iter().enumerate() {
            mass += f32::from(cnt) * RESIDUE_AVERAGE_MASS_DA[i];
        }
        mass
    }

    /// Computes Ikai (1980) Aliphatic Index (`aliphatic_index`, thermostability proxy in $[0.0, 390.0]$):
    /// $\text{AI} = \frac{100}{L_{\text{canon}}}\left(n_{\text{Ala}} + 2.9\,n_{\text{Val}} + 3.9\,(n_{\text{Ile}} + n_{\text{Leu}})\right)$.
    #[inline]
    #[must_use]
    pub fn aliphatic_index(&self) -> f32 {
        let canon = self.canonical_len();
        if canon == 0 {
            return 0.0;
        }
        let weighted = f32::from(self.counts[Residue::A.as_usize()])
            + 2.9 * f32::from(self.counts[Residue::V.as_usize()])
            + 3.9
                * (f32::from(self.counts[Residue::I.as_usize()])
                    + f32::from(self.counts[Residue::L.as_usize()]));
        (100.0 * weighted) / (canon as f32)
    }
}

/// Computes conservative sequence/centroid length bounds `(min_len, max_len)` implied by a
/// molecular weight interval `[min_da, max_da]` in Daltons (`INV-OPT-DOMAIN-BOUNDS`).
///
/// Uses the exact extremum IUPAC residue masses ($m_{\text{Gly}} = 57.0519\text{ Da}$,
/// $m_{\text{Trp}} = 186.2132\text{ Da}$) plus terminal water ($18.01524\text{ Da}$),
/// scale-safe floating-point slack $\epsilon(W) = \max(0.5\text{ Da}, 10^{-4}\cdot |W|)$,
/// and a $\pm 1$ residue integer rounding margin.
///
/// Returns `(min_len, max_len)` with `min_len > max_len` (e.g., `(1, 0)`) when the interval
/// is provably unsatisfiable for any protein sequence in `0..=u16::MAX`.
#[must_use]
pub fn inferred_len_bounds_for_mw(min_da: f32, max_da: f32) -> (u16, u16) {
    const MIN_RES_MASS: f32 = 57.0519; // Glycine
    const MAX_RES_MASS: f32 = 186.2132; // Tryptophan
    if min_da.is_nan() || max_da.is_nan() || min_da > max_da {
        return (1, 0);
    }
    let eps_max = (1e-4 * max_da.abs()).max(0.5);
    if max_da + eps_max < 0.0 {
        return (1, 0);
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "raw_max is clamped to [0.0, f32::from(u16::MAX)] before converting to u16"
    )]
    let max_len = if !max_da.is_finite() || max_da >= f32::from(u16::MAX) * MAX_RES_MASS {
        u16::MAX
    } else if max_da + eps_max < TERMINAL_WATER_MASS_DA + MIN_RES_MASS {
        0
    } else {
        let raw_max = ((max_da - TERMINAL_WATER_MASS_DA + eps_max) / MIN_RES_MASS).ceil() + 1.0;
        if raw_max >= f32::from(u16::MAX) {
            u16::MAX
        } else {
            raw_max.max(0.0) as u16
        }
    };

    let eps_min = (1e-4 * min_da.abs()).max(0.5);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "raw_min is verified <= f32::from(u16::MAX) and clamped >= 1.0 before converting to u16"
    )]
    let min_len = if !min_da.is_finite() || min_da - eps_min <= 0.0 {
        0
    } else {
        let net = (min_da - TERMINAL_WATER_MASS_DA - eps_min).max(0.0);
        let raw_min = (net / MAX_RES_MASS).floor() - 1.0;
        if raw_min > f32::from(u16::MAX) {
            return (1, 0);
        }
        raw_min.max(1.0) as u16
    };
    (min_len, max_len)
}

/// Precomputed Henderson-Hasselbalch cut-point evaluator at a fixed `pH = 14 * k / 4096`.
///
/// Evaluates `comp.net_charge_at_ph(ph) > 0.0` in $O(1)$ without transcendental `powf` calls:
/// uses a fast 7-term FMA linear form when `|q_approx| > 1e-4`, and falls back to the exact
/// precomputed IEEE-754 division expression when `|q_approx| <= 1e-4` for 100% bit-exact boundary parity.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PiCutPoint {
    w_term: f32,
    w_k: f32,
    w_r: f32,
    w_h: f32,
    w_d: f32,
    w_e: f32,
    w_c: f32,
    w_y: f32,
    p_n_term: f32,
    q_c_term: f32,
    d_k: f32,
    d_r: f32,
    d_h: f32,
    d_d: f32,
    d_e: f32,
    d_c: f32,
    d_y: f32,
}

impl PiCutPoint {
    #[must_use]
    pub fn at_ph(ph: f32) -> Self {
        let p_n_term = 1.0 / (1.0 + 10.0_f32.powf(ph - PKA_N_TERM));
        let q_c_term = 1.0 / (1.0 + 10.0_f32.powf(PKA_C_TERM - ph));
        let d_k = 1.0 + 10.0_f32.powf(ph - PKA_LYS);
        let d_r = 1.0 + 10.0_f32.powf(ph - PKA_ARG);
        let d_h = 1.0 + 10.0_f32.powf(ph - PKA_HIS);
        let d_d = 1.0 + 10.0_f32.powf(PKA_ASP - ph);
        let d_e = 1.0 + 10.0_f32.powf(PKA_GLU - ph);
        let d_c = 1.0 + 10.0_f32.powf(PKA_CYS - ph);
        let d_y = 1.0 + 10.0_f32.powf(PKA_TYR - ph);
        Self {
            w_term: p_n_term - q_c_term,
            w_k: 1.0 / d_k,
            w_r: 1.0 / d_r,
            w_h: 1.0 / d_h,
            w_d: -1.0 / d_d,
            w_e: -1.0 / d_e,
            w_c: -1.0 / d_c,
            w_y: -1.0 / d_y,
            p_n_term,
            q_c_term,
            d_k,
            d_r,
            d_h,
            d_d,
            d_e,
            d_c,
            d_y,
        }
    }

    /// Returns `true` iff `comp.net_charge_at_ph(ph) > 0.0` (assuming `comp.total_len() > 0`).
    #[inline]
    #[must_use]
    pub fn is_net_charge_positive(&self, comp: &AaComposition) -> bool {
        let n_k = f32::from(comp.counts[Residue::K.as_usize()]);
        let n_r = f32::from(comp.counts[Residue::R.as_usize()]);
        let n_h = f32::from(comp.counts[Residue::H.as_usize()]);
        let n_d = f32::from(comp.counts[Residue::D.as_usize()]);
        let n_e = f32::from(comp.counts[Residue::E.as_usize()]);
        let n_c = f32::from(comp.counts[Residue::C.as_usize()]);
        let n_y = f32::from(comp.counts[Residue::Y.as_usize()]);

        let q_approx = self.w_term
            + n_k * self.w_k
            + n_r * self.w_r
            + n_h * self.w_h
            + n_d * self.w_d
            + n_e * self.w_e
            + n_c * self.w_c
            + n_y * self.w_y;
        let n_ion = n_k + n_r + n_h + n_d + n_e + n_c + n_y;
        let tol = 1e-4_f32.max(n_ion * 1e-5);
        if q_approx > tol {
            return true;
        }
        if q_approx < -tol {
            return false;
        }
        let pos = self.p_n_term + n_k / self.d_k + n_r / self.d_r + n_h / self.d_h;
        let neg = self.q_c_term + n_d / self.d_d + n_e / self.d_e + n_c / self.d_c + n_y / self.d_y;
        (pos - neg) > 0.0
    }
}

/// Contiguous interval `[k_min, k_max]` of 12-step bisection bins on $[0.0, 14.0]$.
#[derive(Copy, Clone, Debug, PartialEq)]
struct PiBinInterval {
    /// Present when `k_min > 0`: requires `net_charge_at_ph(c_{k_min}) > 0.0`.
    lower_cut: Option<PiCutPoint>,
    /// Present when `k_max < 4095`: requires `!(net_charge_at_ph(c_{k_max + 1}) > 0.0)`.
    upper_cut: Option<PiCutPoint>,
}

impl PiBinInterval {
    #[inline]
    fn matches_non_empty(&self, comp: &AaComposition) -> bool {
        if let Some(ref lo) = self.lower_cut
            && !lo.is_net_charge_positive(comp)
        {
            return false;
        }
        if let Some(ref hi) = self.upper_cut
            && hi.is_net_charge_positive(comp)
        {
            return false;
        }
        true
    }
}

/// Zero-`powf` evaluator for any predicate over `AaComposition::isoelectric_point()` (`INV-PI-MONOTONIC-EQUIVALENCE`).
#[derive(Clone, Debug, PartialEq)]
pub struct LinearPiPredicate {
    matches_empty_seq: bool,
    intervals: Vec<PiBinInterval>,
    all_non_empty_match: bool,
}

impl LinearPiPredicate {
    /// Compiles any boolean predicate `pred(pi)` over the 4,096 discrete 12-step bisection midpoints
    /// `m_k = 14 * (2k + 1) / 8192` (`k in 0..4096`) into a [`LinearPiPredicate`].
    #[must_use]
    pub fn from_predicate<F>(mut pred: F) -> Self
    where
        F: FnMut(f32) -> bool,
    {
        const NUM_BINS: u16 = 4096;
        let matches_empty_seq = pred(7.0);
        let mut intervals = Vec::new();
        let mut cur_start: Option<u16> = None;

        for k in 0..NUM_BINS {
            let mid_ph = (14.0 * f32::from(2 * k + 1)) / 8192.0;
            if pred(mid_ph) {
                if cur_start.is_none() {
                    cur_start = Some(k);
                }
            } else if let Some(k_min) = cur_start.take() {
                let k_max = k - 1;
                intervals.push(Self::build_interval(k_min, k_max));
            }
        }
        let mut all_non_empty_match = false;
        if let Some(k_min) = cur_start {
            let k_max = NUM_BINS - 1;
            if k_min == 0 {
                all_non_empty_match = true;
            }
            intervals.push(Self::build_interval(k_min, k_max));
        }

        Self {
            matches_empty_seq,
            intervals,
            all_non_empty_match,
        }
    }

    fn build_interval(k_min: u16, k_max: u16) -> PiBinInterval {
        let lower_cut = (k_min > 0).then(|| {
            let cut_ph = (14.0 * f32::from(k_min)) / 4096.0;
            PiCutPoint::at_ph(cut_ph)
        });
        let upper_cut = (k_max < 4095).then(|| {
            let cut_ph = (14.0 * f32::from(k_max + 1)) / 4096.0;
            PiCutPoint::at_ph(cut_ph)
        });
        PiBinInterval {
            lower_cut,
            upper_cut,
        }
    }

    /// Returns `true` if no sequence (empty or non-empty) can ever satisfy this `pI` predicate.
    #[inline]
    #[must_use]
    pub fn is_always_false(&self) -> bool {
        !self.matches_empty_seq && self.intervals.is_empty()
    }

    /// Returns `true` if every sequence (empty and non-empty) satisfies this `pI` predicate.
    #[inline]
    #[must_use]
    pub const fn is_always_true(&self) -> bool {
        self.matches_empty_seq && self.all_non_empty_match
    }

    /// Evaluates the compiled `pI` predicate on `comp` with zero `powf` calls (`100%` bit-exact with `pred(comp.isoelectric_point())`).
    #[inline]
    #[must_use]
    pub fn matches(&self, comp: &AaComposition) -> bool {
        if comp.total_len() == 0 {
            return self.matches_empty_seq;
        }
        if self.all_non_empty_match {
            return true;
        }
        self.intervals.iter().any(|iv| iv.matches_non_empty(comp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn test_biophysics_basic_peptides() {
        // Poly-Lysine (strongly basic, hydrophilic)
        let poly_k = AaComposition::from_residues(&parse_seq("KKKKKKKKKK"));
        assert!(poly_k.isoelectric_point() > 10.5);
        assert!(poly_k.net_charge_ph74() > 9.5);
        assert!((poly_k.gravy() - (-3.9)).abs() < 1e-4);
        assert_eq!(poly_k.cys_count(), 0);
        assert!(poly_k.shannon_entropy_bits().abs() < 1e-5);

        // Poly-Aspartate (strongly acidic, hydrophilic)
        let poly_d = AaComposition::from_residues(&parse_seq("DDDDDDDDDD"));
        assert!(poly_d.isoelectric_point() < 3.8);
        assert!(poly_d.net_charge_ph74() < -9.5);
        assert!((poly_d.gravy() - (-3.5)).abs() < 1e-4);

        // Hydrophobic aromatic peptide with cysteines
        let pep = AaComposition::from_residues(&parse_seq("ACDEFGHIKLMNPQRSTVWY"));
        assert_eq!(pep.total_len(), 20);
        assert_eq!(pep.cys_count(), 1);
        assert!((pep.cys_pct() - 5.0).abs() < 1e-4);
        assert!((pep.aromatic_pct() - 15.0).abs() < 1e-4);
        assert_eq!(pep.trp_tyr_count(), 2);
        // Uniform 20-AA distribution has maximum Shannon entropy log2(20) = 4.321928 bits
        assert!((pep.shannon_entropy_bits() - 20.0_f32.log2()).abs() < 1e-4);

        // Molecular weight and Ikai (1980) aliphatic index
        assert_eq!(AaComposition::EMPTY.molecular_weight_da(), 0.0);
        assert_eq!(AaComposition::EMPTY.aliphatic_index(), 0.0);
        // Uniform 20-AA peptide: 1 Ala + 1 Val + 1 Ile + 1 Leu over 20 residues -> 100 * (1 + 2.9 + 7.8) / 20 = 58.5
        assert!((pep.aliphatic_index() - 58.5).abs() < 1e-4);
        assert!((pep.molecular_weight_da() - 2395.7136).abs() < 0.05);

        let packed = crate::packed::pack_residues_5bit(&parse_seq("ACDEFGHIKLMNPQRSTVWY"));
        let from_packed = AaComposition::from_packed_5bit(&packed, 20).expect("valid packed");
        assert_eq!(from_packed, pep);
    }

    #[test]
    fn test_inferred_len_bounds_for_mw() {
        let (min_l, max_l) = inferred_len_bounds_for_mw(10_000.0, 20_000.0);
        // 10 kDa / 186.21 Da ~ 53.6 -> min_l <= 53
        // 20 kDa / 57.05 Da ~ 350.2 -> max_l >= 351
        assert!((50..=54).contains(&min_l), "min_l = {min_l}");
        assert!((350..=355).contains(&max_l), "max_l = {max_l}");

        // Pure Glycine chain of length 100 and pure Tryptophan chain of length 100
        let gly_100 = AaComposition::from_residues(&parse_seq(&"G".repeat(100)));
        let trp_100 = AaComposition::from_residues(&parse_seq(&"W".repeat(100)));
        let mw_gly = gly_100.molecular_weight_da();
        let mw_trp = trp_100.molecular_weight_da();
        let (g_min, g_max) = inferred_len_bounds_for_mw(mw_gly, mw_gly);
        assert!(
            g_min <= 100 && 100 <= g_max,
            "gly bounds: ({g_min}, {g_max})"
        );
        let (w_min, w_max) = inferred_len_bounds_for_mw(mw_trp, mw_trp);
        assert!(
            w_min <= 100 && 100 <= w_max,
            "trp bounds: ({w_min}, {w_max})"
        );

        // Impossible negative or inverted bounds
        let (bad_lo, bad_hi) = inferred_len_bounds_for_mw(30_000.0, 10_000.0);
        assert!(bad_lo > bad_hi);
    }

    #[test]
    fn test_linear_pi_predicate_bit_exact_equivalence() {
        let sample_seqs = [
            "",
            "KKKKKKKKKK",
            "DDDDDDDDDD",
            "ACDEFGHIKLMNPQRSTVWY",
            "MKTIIALSYIFCLVFADYKDDDDK",
            "CCCCCCCCCC",
            "HHHHHH",
            "RRRRRDDDDD",
            "EEEEEKKKKK",
            "YYYYYCCCCC",
            "AGVLI", // no ionizable side chains (only N-term and C-term)
        ];
        let comps: Vec<AaComposition> = sample_seqs
            .iter()
            .map(|s| AaComposition::from_residues(&parse_seq(s)))
            .collect();

        let predicates: Vec<Box<dyn Fn(f32) -> bool>> = vec![
            Box::new(|pi| (5.5..=8.5).contains(&pi)),
            Box::new(|pi| !(5.5..=8.5).contains(&pi)),
            Box::new(|pi| pi >= 6.0 - 1e-5),
            Box::new(|pi| pi <= 7.4 + 1e-5),
            Box::new(|pi| (pi - 5.998_779_3).abs() <= 1e-4),
            Box::new(|pi| (pi - 5.998_779_3).abs() > 1e-4),
            Box::new(|pi| pi > 15.0),
            Box::new(|pi| (0.0..=14.0).contains(&pi)),
        ];

        for pred in &predicates {
            let lin = LinearPiPredicate::from_predicate(pred);
            for comp in &comps {
                let exact = pred(comp.isoelectric_point());
                let fast = lin.matches(comp);
                assert_eq!(fast, exact, "mismatch on comp={comp:?}");
            }
        }

        let impossible = LinearPiPredicate::from_predicate(|pi| pi > 15.0);
        assert!(impossible.is_always_false());
        let tautology = LinearPiPredicate::from_predicate(|pi| (0.0..=14.0).contains(&pi));
        assert!(tautology.is_always_true());
    }
}
