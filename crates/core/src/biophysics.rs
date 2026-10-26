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

use crate::types::Residue;
use serde::{Deserialize, Serialize};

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

/// Closed 8-variant ADT identifying a 1D biophysical sequence property (`size_of::<Option<BiophysicsMetric>>() == 1`).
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
}

impl BiophysicsMetric {
    /// Returns the short-circuit evaluation priority (`1..=8`, lower is cheaper).
    ///
    /// Orders $O(1)$ array lookups (`CysCount`, `TrpTyrCount`) and simple ratios/dot-products
    /// (`CysPct`, `AromaticPct`, `Gravy`, `NetChargePh74`) ahead of transcendental math
    /// (`ShannonEntropyBits`, `IsoelectricPoint`) when fusing multiple biophysical predicates
    /// on the same decoded [`AaComposition`].
    #[inline]
    #[must_use]
    pub const fn eval_priority(self) -> u8 {
        match self {
            Self::CysCount => 1,
            Self::TrpTyrCount => 2,
            Self::CysPct => 3,
            Self::AromaticPct => 4,
            Self::Gravy => 5,
            Self::NetChargePh74 => 6,
            Self::ShannonEntropyBits => 7,
            Self::IsoelectricPoint => 8,
        }
    }
}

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
        }
    }

    /// Computes all 8 1D biophysical metrics as a serializable [`BiophysicsSummaryDto`].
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
    }
}
