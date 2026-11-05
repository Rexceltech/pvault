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
use crate::simd::{
    eval_u8_coupled_lut32_ge_mask64, eval_u8_coupled_lut32_ge_mask64_exact, eval_u8_lut_mask64,
    eval_u8_range_mask64, packed_8x_5bit_has_lane_eq,
};
pub use crate::simd::{
    eval_u8_range_mask16_exact, eval_u8_range_mask64_exact, eval_u16_range_mask16_exact,
    eval_u16_range_mask64, eval_u16_range_mask64_exact,
};
use crate::types::{
    BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, ClusterBiophysZone, PVSOA_BIOPHYS_MAGIC,
    RawSeqBiophys, RawSeqEntry, RawSoaBiophysHeader, Residue, ZoneMatch,
};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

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

/// Exact fixed-point tenths (`10 * hydropathy`) of [`KYTE_DOOLITTLE_HYDROPATHY`], enabling
/// single-pass `i32` dot-product accumulation with zero IEEE-754 decimal representation noise.
pub const KYTE_DOOLITTLE_TENTHS: [i16; 20] = [
    18,  // A (0)
    25,  // C (1)
    -35, // D (2)
    -35, // E (3)
    28,  // F (4)
    -4,  // G (5)
    -32, // H (6)
    45,  // I (7)
    -39, // K (8)
    38,  // L (9)
    19,  // M (10)
    -35, // N (11)
    -16, // P (12)
    -35, // Q (13)
    -45, // R (14)
    -8,  // S (15)
    -7,  // T (16)
    42,  // V (17)
    -9,  // W (18)
    -13, // Y (19)
];

/// Canonical 19-residue sliding window width for Kyte-Doolittle transmembrane hydropathy evaluation.
pub const KYTE_DOOLITTLE_TM_WINDOW: usize = 19;

/// 32-entry branchless lookup table (`0..20` = [`KYTE_DOOLITTLE_TENTHS`], `20..32` = `0`)
/// indexed by `r.as_usize() & 0x1F` with zero bounds checks.
const KYTE_DOOLITTLE_TENTHS_32: [i16; 32] = [
    18, 25, -35, -35, 28, -4, -32, 45, -39, 38, 19, -35, -16, -35, -45, -8, -7, 42, -9, -13, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Guruprasad, Reddy & Pandit (1990) $20 \times 20$ Dipeptide Instability Weight Value (`DIWV`) table
/// indexed as `GURUPRASAD_DIWV_1990[first.as_usize()][second.as_usize()]` across the 20 canonical
/// amino acids (`A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`).
pub const GURUPRASAD_DIWV_1990: [[f32; 20]; 20] = [
    // A
    [
        1.0, 44.94, -7.49, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ],
    // C
    [
        1.0, 1.0, 20.26, 1.0, 1.0, 1.0, 33.60, 1.0, 1.0, 20.26, 33.60, 1.0, 20.26, -6.54, 1.0, 1.0,
        33.60, -6.54, 24.68, 1.0,
    ],
    // D
    [
        1.0, 1.0, 1.0, 1.0, -6.54, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, -6.54, 20.26,
        -14.03, 1.0, 1.0, 1.0,
    ],
    // E
    [
        1.0, 44.94, 20.26, 33.60, 1.0, 1.0, -6.54, 20.26, 1.0, 1.0, 1.0, 1.0, 20.26, 20.26, 1.0,
        20.26, 1.0, 1.0, -14.03, 1.0,
    ],
    // F
    [
        1.0, 1.0, 13.34, 1.0, 1.0, 1.0, 1.0, 1.0, -14.03, 1.0, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 33.60,
    ],
    // G
    [
        -7.49, 1.0, 1.0, -6.54, 1.0, 13.34, 1.0, -7.49, -7.49, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 1.0,
        -7.49, 1.0, 13.34, -7.49,
    ],
    // H
    [
        1.0, 1.0, 1.0, 1.0, -9.37, -9.37, 1.0, 44.94, 24.68, 1.0, 1.0, 24.68, -1.88, 1.0, 1.0, 1.0,
        -6.54, 1.0, -1.88, 44.94,
    ],
    // I
    [
        1.0, 1.0, 1.0, 44.94, 1.0, 1.0, 13.34, 1.0, -7.49, 20.26, 1.0, 1.0, -1.88, 1.0, 1.0, 1.0,
        1.0, -7.49, 1.0, 1.0,
    ],
    // K
    [
        1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, -7.49, 1.0, -7.49, 33.60, 1.0, -6.54, 24.68, 33.60,
        1.0, 1.0, -7.49, 1.0, 1.0,
    ],
    // L
    [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 1.0, 1.0, 1.0, 20.26, 33.60, 20.26, 1.0,
        1.0, 1.0, 24.68, 1.0,
    ],
    // M
    [
        13.34, 1.0, 1.0, 1.0, 1.0, 1.0, 58.28, 1.0, 1.0, 1.0, -1.88, 1.0, 44.94, -6.54, -6.54,
        44.94, -1.88, 1.0, 1.0, 24.68,
    ],
    // N
    [
        1.0, -1.88, 1.0, 1.0, -14.03, -14.03, 1.0, 44.94, 24.68, 1.0, 1.0, 1.0, -1.88, -6.54, 1.0,
        1.0, -7.49, 1.0, -9.37, 1.0,
    ],
    // P
    [
        20.26, -6.54, -6.54, 18.38, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, -6.54, 1.0, 20.26, 20.26,
        -6.54, 20.26, 1.0, 20.26, -1.88, 1.0,
    ],
    // Q
    [
        1.0, -6.54, 20.26, 20.26, -6.54, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 20.26, 20.26, 1.0,
        44.94, 1.0, -6.54, 1.0, -6.54,
    ],
    // R
    [
        1.0, 1.0, 1.0, 1.0, 1.0, -7.49, 20.26, 1.0, 1.0, 1.0, 1.0, 13.34, 20.26, 20.26, 58.28,
        44.94, 1.0, 1.0, 58.28, -6.54,
    ],
    // S
    [
        1.0, 33.60, 1.0, 20.26, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 44.94, 20.26, 20.26, 20.26,
        1.0, 1.0, 1.0, 1.0,
    ],
    // T
    [
        1.0, 1.0, 1.0, 20.26, 13.34, -7.49, 1.0, 1.0, 1.0, 1.0, 1.0, -14.03, 1.0, -6.54, 1.0, 1.0,
        1.0, 1.0, -14.03, 1.0,
    ],
    // V
    [
        1.0, 1.0, -14.03, 1.0, 1.0, -7.49, 1.0, 1.0, -1.88, 1.0, 1.0, 1.0, 20.26, 1.0, 1.0, 1.0,
        -7.49, 1.0, 1.0, -6.54,
    ],
    // W
    [
        -14.03, 1.0, 1.0, 1.0, 1.0, -9.37, 24.68, 1.0, 1.0, 13.34, 24.68, 13.34, 1.0, 1.0, 1.0,
        1.0, -14.03, -7.49, 1.0, 1.0,
    ],
    // Y
    [
        24.68, 1.0, 24.68, -6.54, 1.0, -7.49, 13.34, 1.0, 1.0, 1.0, 44.94, 1.0, 13.34, 1.0, -15.91,
        1.0, -7.49, 1.0, -9.37, 13.34,
    ],
];

/// Alias for [`GURUPRASAD_DIWV_1990`].
pub const DIWV: [[f32; 20]; 20] = GURUPRASAD_DIWV_1990;

const C_LOG2_C_LUT_LEN: usize = 4096;

/// L1-resident (`16 KiB`) lookup table of `c * log2(c)` for `c in 0..4096`, computed in `f64`
/// and rounded to `f32` to eliminate per-amino-acid `f32::log2` calls in [`AaComposition::shannon_entropy_bits`].
static C_LOG2_C_LUT: LazyLock<[f32; C_LOG2_C_LUT_LEN]> = LazyLock::new(|| {
    core::array::from_fn(|c| {
        if c <= 1 {
            0.0
        } else {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "c in 2..4096 is exact in f64; c * log2(c) <= 49,152 fits in f32 with 0.5 ULP rounding"
            )]
            {
                let cf = c as f64;
                (cf * cf.log2()) as f32
            }
        }
    })
});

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
pub const Q74_N_TERM: f32 = 0.799_287_5; // 1 / (1 + 10^(7.4 - 8.0))
pub const Q74_C_TERM: f32 = -0.999_949_9; // -1 / (1 + 10^(3.1 - 7.4))
pub const Q74_LYS: f32 = 0.999_206_4; // 1 / (1 + 10^(7.4 - 10.5))
pub const Q74_ARG: f32 = 0.999_992_1; // 1 / (1 + 10^(7.4 - 12.5))
pub const Q74_HIS: f32 = 0.038_287_58; // 1 / (1 + 10^(7.4 - 6.0))
pub const Q74_ASP: f32 = -0.999_683_86; // -1 / (1 + 10^(3.9 - 7.4))
pub const Q74_GLU: f32 = -0.999_498_8; // -1 / (1 + 10^(4.1 - 7.4))
pub const Q74_CYS: f32 = -0.111_656_24; // -1 / (1 + 10^(8.3 - 7.4))
pub const Q74_TYR: f32 = -0.001_991_299; // -1 / (1 + 10^(10.1 - 7.4))

/// 32-entry branchless side-chain partial charge lookup table at physiological $\text{pH } 7.4$
/// indexed by `code & 0x1F` (`0..20` = canonical `A..=Y`, `20..32` = `0.0`).
const Q74_SIDECHAIN_32: [f32; 32] = [
    0.0,     // A (0)
    Q74_CYS, // C (1)
    Q74_ASP, // D (2)
    Q74_GLU, // E (3)
    0.0,     // F (4)
    0.0,     // G (5)
    Q74_HIS, // H (6)
    0.0,     // I (7)
    Q74_LYS, // K (8)
    0.0,     // L (9)
    0.0,     // M (10)
    0.0,     // N (11)
    0.0,     // P (12)
    0.0,     // Q (13)
    Q74_ARG, // R (14)
    0.0,     // S (15)
    0.0,     // T (16)
    0.0,     // V (17)
    0.0,     // W (18)
    Q74_TYR, // Y (19)
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Closed 14-variant ADT identifying a 1D biophysical sequence property (`size_of::<Option<BiophysicsMetric>>() == 1`).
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
    ProCount = 11,
    Uv280Extinction = 12,
    FractionChargedResidues = 13,
    MaxHydropathyWindow19 = 14,
}

impl BiophysicsMetric {
    /// Returns the short-circuit evaluation priority (`1..=9`, lower is cheaper).
    #[inline]
    #[must_use]
    pub const fn eval_priority(self) -> u8 {
        match self {
            Self::CysCount | Self::ProCount => 1,
            Self::TrpTyrCount => 2,
            Self::CysPct
            | Self::AliphaticIndex
            | Self::MolecularWeightDa
            | Self::FractionChargedResidues => 3,
            Self::AromaticPct | Self::Uv280Extinction => 4,
            Self::Gravy => 5,
            Self::NetChargePh74 => 6,
            Self::ShannonEntropyBits => 7,
            Self::IsoelectricPoint => 8,
            Self::MaxHydropathyWindow19 => 9,
        }
    }
}

const _: () = assert!(core::mem::size_of::<BiophysicsMetric>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BiophysicsMetric>>() == 1);

/// Serializable summary of 14 1D biophysical metrics for a sequence record (`48 bytes`).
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
    pub pro_count: u16,
    pub a280: f32,
    pub fcr: f32,
    pub max_hydro_19: f32,
}

impl BiophysicsSummaryDto {
    /// Computes all 14 1D biophysical metrics (including the 19-residue sliding-window hydropathy peak)
    /// from an unpacked `residues` slice.
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Self {
        let comp = AaComposition::from_residues(residues);
        let max_h19 = max_hydropathy_window_19(residues);
        comp.to_summary_dto_with_max_hydro_19(max_h19)
    }

    /// Reconstructs all 14 1D biophysical summary metrics in $O(1)$ directly from quantized
    /// [`RawSeqBiophys`] fields, cluster `mean_res_mass_q`, `cys_pct_q`, and `seq_len`
    /// without reading `.pvpack` delta arenas (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
    #[inline]
    #[must_use]
    pub fn from_raw_seq_biophys_quantized(
        raw: RawSeqBiophys,
        mean_res_mass_q: u8,
        cys_pct_q: u8,
        seq_len: u16,
    ) -> Self {
        if seq_len == 0 {
            return Self {
                pi: 7.0,
                ..Self::default()
            };
        }
        let cys_pct = if raw.cys == 0 {
            0.0
        } else if raw.cys < 255 {
            (((f32::from(raw.cys) * 100.0) / f32::from(seq_len)) * 100.0).round() / 100.0
        } else {
            0.5 * f32::from(cys_pct_q)
        };
        Self {
            pi: (200.0 + 5.0 * f32::from(raw.pi_q)).round() / 100.0,
            net_charge_ph74: 0.5 * f32::from(raw.charge_q),
            gravy: (f32::from(raw.gravy_q) * 40.0).round() / 1000.0,
            cys_count: u16::from(raw.cys),
            cys_pct,
            aromatic_pct: 0.5 * f32::from(raw.aromatic_pct_q),
            trp_tyr_count: u16::from(raw.trp_tyr),
            seq_entropy: (f32::from(raw.entropy_q) * 20.0).round() / 1000.0,
            mw_da: f32::from(member_mw_deca_da(seq_len, mean_res_mass_q)) * 10.0,
            aliphatic_index: 2.0 * f32::from(raw.ai_q),
            pro_count: u16::from(raw.pro),
            a280: (f32::from(raw.a280_q) * 20.0).round() / 1000.0,
            fcr: (f32::from(raw.fcr_q) * 5.0).round() / 1000.0,
            max_hydro_19: (f32::from(raw.max_hydro_19_q) * 40.0).round() / 1000.0,
        }
    }

    /// Reconstructs all 14 1D biophysical summary metrics in $O(1)$ from [`SoaBiophysView`]
    /// at `seq_idx` and `seq_len` without touching `.pvpack` (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
    #[inline]
    #[must_use]
    pub fn from_soa_quantized(
        soa: &SoaBiophysView<'_>,
        seq_idx: usize,
        seq_len: u16,
    ) -> Option<Self> {
        Self::from_soa_quantized_with_clusters(soa, seq_idx, seq_len, &[])
    }

    /// Reconstructs all 14 1D biophysical summary metrics in $O(1)$ from [`SoaBiophysView`]
    /// at `seq_idx` and `seq_len`, resolving Range A `mean_res_mass_q` via `cluster_seq_offsets`
    /// (`INV-SOA-COL13-SINGLETON`).
    #[inline]
    #[must_use]
    pub fn from_soa_quantized_with_clusters(
        soa: &SoaBiophysView<'_>,
        seq_idx: usize,
        seq_len: u16,
        cluster_seq_offsets: &[u32],
    ) -> Option<Self> {
        if seq_idx >= soa.num_seqs() {
            return None;
        }
        let raw = soa.raw_seq_biophys(seq_idx);
        let mean_res_mass_q = soa.mean_res_mass_q_at(seq_idx, cluster_seq_offsets);
        let cys_pct_q = soa.cys_pct_q(seq_idx);
        Some(Self::from_raw_seq_biophys_quantized(
            raw,
            mean_res_mass_q,
            cys_pct_q,
            seq_len,
        ))
    }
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

    /// Builds an [`AaComposition`] in a single branchless linear pass over `residues`.
    #[inline]
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Self {
        if u16::try_from(residues.len()).is_ok() {
            let mut bins = [0u16; 32];
            for &r in residues {
                bins[r.as_usize() & 0x1F] += 1;
            }
            let mut counts = [0u16; 20];
            counts.copy_from_slice(&bins[..20]);
            let non_canonical = bins[20] + bins[21] + bins[22] + bins[23] + bins[24] + bins[25];
            return Self {
                counts,
                non_canonical,
            };
        }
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
        Self::from_packed_5bit_with_max_cys(packed, len, u16::MAX)
    }

    /// Builds an [`AaComposition`] directly from a 5-bit packed residue slice while enforcing an
    /// early-abort upper bound `cys_count <= max_cys`.
    ///
    /// Uses a branchless 32-bin `[u16; 32]` stack histogram (deferring invalid-code `26..=31` and
    /// non-canonical `20..=25` reduction to the end of the sequence) and SWAR 8-lane `Residue::C`
    /// word rejection when `max_cys == 0`.
    #[inline]
    #[must_use]
    pub fn from_packed_5bit_with_max_cys(packed: &[u8], len: u16, max_cys: u16) -> Option<Self> {
        let len_usize = usize::from(len);
        let needed = packed_5bit_byte_len(len_usize);
        if packed.len() < needed {
            return None;
        }
        let mut bins = [0u16; 32];
        let full_groups = len_usize / 8;
        let rem = len_usize % 8;
        let cys_code = Residue::C.as_u8();
        let cys_idx = Residue::C.as_usize();

        if max_cys == u16::MAX {
            for group in 0..full_groups {
                let off = group * 5;
                let b = &packed[off..off + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "masked with 0x1F, so value is in 0..32"
                )]
                {
                    bins[(w as usize) & 0x1F] += 1;
                    bins[((w >> 5) as usize) & 0x1F] += 1;
                    bins[((w >> 10) as usize) & 0x1F] += 1;
                    bins[((w >> 15) as usize) & 0x1F] += 1;
                    bins[((w >> 20) as usize) & 0x1F] += 1;
                    bins[((w >> 25) as usize) & 0x1F] += 1;
                    bins[((w >> 30) as usize) & 0x1F] += 1;
                    bins[((w >> 35) as usize) & 0x1F] += 1;
                }
            }
        } else {
            for group in 0..full_groups {
                let off = group * 5;
                let b = &packed[off..off + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if max_cys == 0 && packed_8x_5bit_has_lane_eq(w, cys_code) {
                    return None;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "masked with 0x1F, so value is in 0..32"
                )]
                {
                    bins[(w as usize) & 0x1F] += 1;
                    bins[((w >> 5) as usize) & 0x1F] += 1;
                    bins[((w >> 10) as usize) & 0x1F] += 1;
                    bins[((w >> 15) as usize) & 0x1F] += 1;
                    bins[((w >> 20) as usize) & 0x1F] += 1;
                    bins[((w >> 25) as usize) & 0x1F] += 1;
                    bins[((w >> 30) as usize) & 0x1F] += 1;
                    bins[((w >> 35) as usize) & 0x1F] += 1;
                }
                if bins[cys_idx] > max_cys {
                    return None;
                }
            }
        }

        if rem > 0 {
            let tail = &packed[full_groups * 5..needed];
            let mut tail_buf = [0u8; 8];
            tail_buf[..tail.len()].copy_from_slice(tail);
            let w = u64::from_le_bytes(tail_buf);
            for i in 0..rem {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "masked with 0x1F, so value is in 0..32"
                )]
                let code = ((w >> (i * 5)) as usize) & 0x1F;
                bins[code] += 1;
            }
        }

        if (bins[26] | bins[27] | bins[28] | bins[29] | bins[30] | bins[31]) != 0
            || bins[cys_idx] > max_cys
        {
            return None;
        }

        let mut counts = [0u16; 20];
        counts.copy_from_slice(&bins[..20]);
        let non_canonical = bins[20] + bins[21] + bins[22] + bins[23] + bins[24] + bins[25];
        Some(Self {
            counts,
            non_canonical,
        })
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
            BiophysicsMetric::Gravy | BiophysicsMetric::MaxHydropathyWindow19 => self.gravy(),
            BiophysicsMetric::CysCount => f32::from(self.cys_count()),
            BiophysicsMetric::CysPct => self.cys_pct(),
            BiophysicsMetric::AromaticPct => self.aromatic_pct(),
            BiophysicsMetric::TrpTyrCount => f32::from(self.trp_tyr_count()),
            BiophysicsMetric::ShannonEntropyBits => self.shannon_entropy_bits(),
            BiophysicsMetric::MolecularWeightDa => self.molecular_weight_da(),
            BiophysicsMetric::AliphaticIndex => self.aliphatic_index(),
            BiophysicsMetric::ProCount => f32::from(self.pro_count()),
            BiophysicsMetric::Uv280Extinction => self.uv280_extinction(),
            BiophysicsMetric::FractionChargedResidues => self.fraction_charged_residues(),
        }
    }

    /// Computes the order-free expected Guruprasad (1990) dipeptide instability index
    /// `(10 / L) * sum_{a, b} (counts[a] * counts[b] / L) * DIWV[a][b]`
    /// when only amino acid composition counts are available (`0.0` when `L < 2`).
    #[inline]
    #[must_use]
    pub fn instability_index(&self) -> f32 {
        let len = self.canonical_len();
        if len < 2 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "canonical_len fits in u32 and is used as a continuous normalization denominator"
        )]
        let len_f = len as f32;
        let mut weighted_sum = 0.0f32;
        for (a, &cnt_a) in self.counts.iter().enumerate() {
            if cnt_a == 0 {
                continue;
            }
            let fa = f32::from(cnt_a);
            let row = &GURUPRASAD_DIWV_1990[a];
            let mut inner = 0.0f32;
            for (b, &cnt_b) in self.counts.iter().enumerate() {
                if cnt_b != 0 {
                    inner += f32::from(cnt_b) * row[b];
                }
            }
            weighted_sum += fa * (inner / len_f);
        }
        (10.0 / len_f) * weighted_sum
    }

    /// Computes all 14 1D biophysical metrics as a serializable [`BiophysicsSummaryDto`] given the
    /// sequence-order-dependent `max_hydro_19` peak (`INV-BIOPHYS-DTO-COMPLETE`).
    #[must_use]
    pub fn to_summary_dto_with_max_hydro_19(&self, max_hydro_19: f32) -> BiophysicsSummaryDto {
        let gravy_rounded = (self.gravy() * 1000.0).round() / 1000.0;
        BiophysicsSummaryDto {
            pi: (self.isoelectric_point() * 100.0).round() / 100.0,
            net_charge_ph74: (self.net_charge_ph74() * 100.0).round() / 100.0,
            gravy: gravy_rounded,
            cys_count: self.cys_count(),
            cys_pct: (self.cys_pct() * 100.0).round() / 100.0,
            aromatic_pct: (self.aromatic_pct() * 100.0).round() / 100.0,
            trp_tyr_count: self.trp_tyr_count(),
            seq_entropy: (self.shannon_entropy_bits() * 1000.0).round() / 1000.0,
            mw_da: (self.molecular_weight_da() * 10.0).round() / 10.0,
            aliphatic_index: (self.aliphatic_index() * 100.0).round() / 100.0,
            pro_count: self.pro_count(),
            a280: (self.uv280_extinction() * 1000.0).round() / 1000.0,
            fcr: (self.fraction_charged_residues() * 1000.0).round() / 1000.0,
            max_hydro_19: (max_hydro_19 * 1000.0).round() / 1000.0,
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
        self.net_charge_ph74_with_total(self.total_len())
    }

    #[inline]
    fn net_charge_ph74_with_total(&self, total_len: u32) -> f32 {
        if total_len == 0 {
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

    /// Returns `(sum_tenths, canonical_len)` where `sum_tenths = sum(counts[i] * KYTE_DOOLITTLE_TENTHS[i])`,
    /// computed in a single 20-element integer pass.
    #[inline]
    #[must_use]
    pub const fn gravy_tenths_sum(&self) -> (i32, u32) {
        let mut sum_tenths = 0i32;
        let mut canon = 0u32;
        let mut i = 0usize;
        while i < 20 {
            let cnt = self.counts[i];
            canon += cnt as u32;
            sum_tenths += (cnt as i32) * (KYTE_DOOLITTLE_TENTHS[i] as i32);
            i += 1;
        }
        (sum_tenths, canon)
    }

    /// Computes Kyte-Doolittle (1982) Grand Average of Hydropathy (`GRAVY`).
    #[inline]
    #[must_use]
    pub fn gravy(&self) -> f32 {
        let (sum_tenths, canon) = self.gravy_tenths_sum();
        if canon == 0 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum_tenths in [-2_949_075, +2_949_075] and canon * 10 <= 6_553_500 are both exact in 24-bit IEEE-754 f32 significand"
        )]
        {
            (sum_tenths as f32) / ((canon * 10) as f32)
        }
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
        self.aromatic_pct_with_total(self.total_len())
    }

    #[inline]
    fn aromatic_pct_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        let arom = u32::from(self.counts[Residue::F.as_usize()])
            + u32::from(self.counts[Residue::W.as_usize()])
            + u32::from(self.counts[Residue::Y.as_usize()]);
        #[expect(
            clippy::cast_precision_loss,
            reason = "arom and tot <= 20 * 65,535 fit in f32"
        )]
        {
            (100.0 * (arom as f32)) / (tot as f32)
        }
    }

    /// Returns Tryptophan + Tyrosine (`W + Y`) residue count for $\text{UV}_{280}$ extinction.
    #[inline]
    #[must_use]
    pub const fn trp_tyr_count(&self) -> u16 {
        self.counts[Residue::W.as_usize()].saturating_add(self.counts[Residue::Y.as_usize()])
    }

    /// Computes 1D amino acid Shannon composition entropy in bits ($0.0..=4.321928$).
    ///
    /// Uses the algebraic identity `(N * log2(N) - sum(c_i * log2(c_i))) / N`
    /// backed by the L1-resident (`16 KiB`) [`C_LOG2_C_LUT`], eliminating all 20 transcendental
    /// `f32::log2` calls and per-residue branches when `canonical_len() < 4096`.
    #[inline]
    #[must_use]
    pub fn shannon_entropy_bits(&self) -> f32 {
        self.shannon_entropy_bits_with_canon(self.canonical_len())
    }

    #[inline]
    fn shannon_entropy_bits_with_canon(&self, canon: u32) -> f32 {
        if canon <= 1 {
            return 0.0;
        }
        let lut: &[f32; C_LOG2_C_LUT_LEN] = &C_LOG2_C_LUT;
        let canon_usize = canon as usize;
        #[expect(
            clippy::cast_precision_loss,
            reason = "canon <= 65,535 * 20 fits in f32"
        )]
        let canon_f32 = canon as f32;

        if canon_usize < C_LOG2_C_LUT_LEN {
            let n_log2_n = lut[canon_usize];
            let mut sum_c_log2_c = 0.0_f32;
            for &cnt in &self.counts {
                sum_c_log2_c += lut[usize::from(cnt) & (C_LOG2_C_LUT_LEN - 1)];
            }
            return ((n_log2_n - sum_c_log2_c) / canon_f32).max(0.0);
        }

        let n_log2_n = canon_f32 * canon_f32.log2();
        let mut sum_c_log2_c = 0.0_f32;
        for &cnt in &self.counts {
            let idx = usize::from(cnt);
            if idx < C_LOG2_C_LUT_LEN {
                sum_c_log2_c += lut[idx];
            } else {
                let cf = f32::from(cnt);
                sum_c_log2_c += cf * cf.log2();
            }
        }
        ((n_log2_n - sum_c_log2_c) / canon_f32).max(0.0)
    }

    /// Computes molecular weight in Daltons (`mw_da`) using standard IUPAC average isotopic
    /// residue masses plus terminal water ($18.01524\text{ Da}$) when `total_len() > 0`.
    #[inline]
    #[must_use]
    pub fn molecular_weight_da(&self) -> f32 {
        self.molecular_weight_da_with_total(self.total_len())
    }

    #[inline]
    fn molecular_weight_da_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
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
        self.aliphatic_index_with_canon(self.canonical_len())
    }

    #[inline]
    fn aliphatic_index_with_canon(&self, canon: u32) -> f32 {
        if canon == 0 {
            return 0.0;
        }
        let weighted = f32::from(self.counts[Residue::A.as_usize()])
            + 2.9 * f32::from(self.counts[Residue::V.as_usize()])
            + 3.9
                * (f32::from(self.counts[Residue::I.as_usize()])
                    + f32::from(self.counts[Residue::L.as_usize()]));
        #[expect(
            clippy::cast_precision_loss,
            reason = "canon <= 20 * 65,535 fits in f32"
        )]
        {
            (100.0 * weighted) / (canon as f32)
        }
    }
}

impl AaComposition {
    /// Returns raw Proline (`P`) residue count.
    #[inline]
    #[must_use]
    pub const fn pro_count(&self) -> u16 {
        self.counts[Residue::P.as_usize()]
    }

    /// Computes Pace et al. (1995) specific $\text{UV}_{280}$ extinction coefficient
    /// $A_{280}^{0.1\%} = \varepsilon_{280} / \text{MW}$ ($\text{L}\,\text{g}^{-1}\,\text{cm}^{-1}$),
    /// where $\varepsilon_{280} = 5500\,n_{\text{Trp}} + 1490\,n_{\text{Tyr}} + 125\,\lfloor n_{\text{Cys}} / 2 \rfloor$.
    #[inline]
    #[must_use]
    pub fn uv280_extinction(&self) -> f32 {
        self.uv280_extinction_with_total(self.total_len())
    }

    #[inline]
    fn uv280_extinction_with_total(&self, tot: u32) -> f32 {
        let n_w = u32::from(self.counts[Residue::W.as_usize()]);
        let n_y = u32::from(self.counts[Residue::Y.as_usize()]);
        let n_c_pairs = u32::from(self.counts[Residue::C.as_usize()]) / 2;
        if n_w == 0 && n_y == 0 && n_c_pairs == 0 {
            return 0.0;
        }
        let mw = self.molecular_weight_da_with_total(tot);
        if mw <= 0.0 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "residue counts <= 65,535 fit exactly in f32"
        )]
        let eps = 5500.0 * (n_w as f32) + 1490.0 * (n_y as f32) + 125.0 * (n_c_pairs as f32);
        eps / mw
    }

    /// Fuses the three 20-element `counts` reductions (`GRAVY`, `shannon_entropy_bits`, and `uv280_extinction`
    /// molecular weight denominator) into a single pass over `self.counts[0..20]` when `canon_len < 4096`.
    #[inline]
    fn gravy_entropy_and_a280_with_totals(
        &self,
        canon_len: u32,
        total_len: u32,
    ) -> (f32, f32, f32) {
        let canon_usize = canon_len as usize;
        if canon_usize == 0 || canon_usize >= C_LOG2_C_LUT_LEN {
            return (
                self.gravy(),
                self.shannon_entropy_bits_with_canon(canon_len),
                self.uv280_extinction_with_total(total_len),
            );
        }
        let lut: &[f32; C_LOG2_C_LUT_LEN] = &C_LOG2_C_LUT;
        let mut sum_tenths = 0i32;
        let mut sum_c_log2_c = 0.0_f32;
        let mut mass =
            TERMINAL_WATER_MASS_DA + f32::from(self.non_canonical) * NON_CANONICAL_RESIDUE_MASS_DA;
        for i in 0..20 {
            let cnt = self.counts[i];
            sum_tenths += i32::from(cnt) * i32::from(KYTE_DOOLITTLE_TENTHS[i]);
            sum_c_log2_c += lut[usize::from(cnt) & (C_LOG2_C_LUT_LEN - 1)];
            mass += f32::from(cnt) * RESIDUE_AVERAGE_MASS_DA[i];
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "canon_len < 4096 and sum_tenths in [-184_320, 184_320] are exact in f32"
        )]
        let canon_f32 = canon_len as f32;
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum_tenths in [-184_320, 184_320] is exact in f32"
        )]
        let gravy = (sum_tenths as f32) / (canon_f32 * 10.0);
        let entropy_bits = if canon_len <= 1 {
            0.0
        } else {
            ((lut[canon_usize] - sum_c_log2_c) / canon_f32).max(0.0)
        };
        let n_w = u32::from(self.counts[Residue::W.as_usize()]);
        let n_y = u32::from(self.counts[Residue::Y.as_usize()]);
        let n_c_pairs = u32::from(self.counts[Residue::C.as_usize()]) / 2;
        let a280 = if (n_w == 0 && n_y == 0 && n_c_pairs == 0) || total_len == 0 || mass <= 0.0 {
            0.0
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "residue counts < 4096 are exact in f32"
            )]
            let eps = 5500.0 * (n_w as f32) + 1490.0 * (n_y as f32) + 125.0 * (n_c_pairs as f32);
            eps / mass
        };
        (gravy, entropy_bits, a280)
    }

    /// Computes Das-Pappu fraction of charged residues (`FCR`, $(n_{\text{Asp}} + n_{\text{Glu}} + n_{\text{Lys}} + n_{\text{Arg}}) / L_{\text{total}} \in [0.0, 1.0]$).
    #[inline]
    #[must_use]
    pub fn fraction_charged_residues(&self) -> f32 {
        self.fraction_charged_with_total(self.total_len())
    }

    #[inline]
    fn fraction_charged_with_total(&self, tot: u32) -> f32 {
        if tot == 0 {
            return 0.0;
        }
        let charged = u32::from(self.counts[Residue::D.as_usize()])
            + u32::from(self.counts[Residue::E.as_usize()])
            + u32::from(self.counts[Residue::K.as_usize()])
            + u32::from(self.counts[Residue::R.as_usize()]);
        #[expect(
            clippy::cast_precision_loss,
            reason = "charged and tot <= 20 * 65,535 fit in f32"
        )]
        {
            (charged as f32) / (tot as f32)
        }
    }
}

/// Computes the Kyte & Doolittle (1982) peak 19-residue sliding-window average hydropathy
/// over canonical residues ($W = \min(19, L_{\text{canon}})$) in a single $O(L)$ pass (`0` heap allocations).
#[inline]
#[must_use]
pub fn max_hydropathy_window_19(residues: &[Residue]) -> f32 {
    let mut canon_len = 0u32;
    let mut window_sum = 0i32;
    let mut max_sum_19 = i32::MIN;

    // Fast path: direct lookback `residues[i - 19]` while all encountered residues are canonical (`idx < 20`).
    let init_limit = residues.len().min(19);
    let mut idx_pos = 0usize;
    while idx_pos < init_limit {
        let r_idx = residues[idx_pos].as_usize();
        if r_idx >= 20 {
            break;
        }
        window_sum += i32::from(KYTE_DOOLITTLE_TENTHS[r_idx]);
        canon_len += 1;
        idx_pos += 1;
    }

    if idx_pos == init_limit {
        if canon_len == 19 {
            max_sum_19 = window_sum;
            while idx_pos < residues.len() {
                let in_idx = residues[idx_pos].as_usize();
                if in_idx >= 20 {
                    break;
                }
                let out_idx = residues[idx_pos - 19].as_usize();
                window_sum += i32::from(KYTE_DOOLITTLE_TENTHS[in_idx])
                    - i32::from(KYTE_DOOLITTLE_TENTHS[out_idx]);
                if window_sum > max_sum_19 {
                    max_sum_19 = window_sum;
                }
                canon_len += 1;
                idx_pos += 1;
            }
        }
        if idx_pos == residues.len() {
            if canon_len == 0 {
                return 0.0;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "window_sum and max_sum_19 are <= 855, exact in f32"
            )]
            return if canon_len < 19 {
                (window_sum as f32) / ((canon_len * 10) as f32)
            } else {
                (max_sum_19 as f32) / 190.0
            };
        }
    }

    // Fallback path when a non-canonical residue (`idx >= 20`) is encountered at `idx_pos`:
    // seed the 19-entry circular ring buffer from the preceding canonical prefix (`..idx_pos`)
    // and finish the scan.
    let mut ring = [0i16; 19];
    let mut ring_pos = 0usize;
    if canon_len < 19 {
        for &r in &residues[..idx_pos] {
            ring[ring_pos] = KYTE_DOOLITTLE_TENTHS[r.as_usize()];
            ring_pos += 1;
        }
    } else {
        for &r in &residues[idx_pos - 19..idx_pos] {
            ring[ring_pos] = KYTE_DOOLITTLE_TENTHS[r.as_usize()];
            ring_pos += 1;
        }
        ring_pos = 0;
    }

    for &r in &residues[idx_pos..] {
        let idx = r.as_usize();
        if idx < 20 {
            let kd10 = KYTE_DOOLITTLE_TENTHS[idx];
            if canon_len < 19 {
                ring[ring_pos] = kd10;
                window_sum += i32::from(kd10);
                ring_pos += 1;
                if ring_pos == 19 {
                    ring_pos = 0;
                    max_sum_19 = window_sum;
                }
            } else {
                window_sum += i32::from(kd10) - i32::from(ring[ring_pos]);
                ring[ring_pos] = kd10;
                ring_pos += 1;
                if ring_pos == 19 {
                    ring_pos = 0;
                }
                if window_sum > max_sum_19 {
                    max_sum_19 = window_sum;
                }
            }
            canon_len += 1;
        }
    }

    if canon_len == 0 {
        return 0.0;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "window_sum and max_sum_19 are <= 855, exact in f32"
    )]
    if canon_len < 19 {
        (window_sum as f32) / ((canon_len * 10) as f32)
    } else {
        (max_sum_19 as f32) / 190.0
    }
}

/// Returns the Henderson-Hasselbalch partial electrostatic charge of `res` at physiological
/// $\text{pH } 7.4$ (`[-1.9996, +1.7993]`), including optional N-terminal (`+0.7993`) and
/// C-terminal (`-0.9999`) backbone group contributions.
#[inline]
#[must_use]
pub const fn residue_charge_ph74(res: Residue, is_n_term: bool, is_c_term: bool) -> f32 {
    let sc = match res {
        Residue::K => Q74_LYS,
        Residue::R => Q74_ARG,
        Residue::H => Q74_HIS,
        Residue::D => Q74_ASP,
        Residue::E => Q74_GLU,
        Residue::C => Q74_CYS,
        Residue::Y => Q74_TYR,
        _ => 0.0,
    };
    let n_q = if is_n_term { Q74_N_TERM } else { 0.0 };
    let c_q = if is_c_term { Q74_C_TERM } else { 0.0 };
    sc + n_q + c_q
}

/// Default canonical residue length (`24`) for N/C-terminal biophysical window predicates.
pub const DEFAULT_TERMINAL_WINDOW_LEN: u8 = 24;
/// Minimum supported residue length (`8`) for N/C-terminal biophysical window predicates.
pub const MIN_TERMINAL_WINDOW_LEN: u8 = 8;
/// Maximum supported residue length (`64`) for N/C-terminal biophysical window predicates.
pub const MAX_TERMINAL_WINDOW_LEN: u8 = 64;

/// Closed 2-variant ADT selecting either the N-terminal (`0..W`) or C-terminal (`(L - W)..L`)
/// polypeptide sub-window (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminusKind {
    NTerm = 1,
    CTerm = 2,
}

const _: () = assert!(core::mem::size_of::<TerminusKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminusKind>>() == 1);

/// Closed 2-variant ADT selecting the biophysical metric evaluated over a terminal sub-window
/// (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalMetricKind {
    Gravy = 1,
    NetChargePh74 = 2,
}

const _: () = assert!(core::mem::size_of::<TerminalMetricKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminalMetricKind>>() == 1);

/// Cohesive 5-bit packed sequence sub-window descriptor (`[start_0based, start_0based + slice_len)`)
/// inside a packed chain of length `chain_len` (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Copy, Clone, Debug)]
pub struct PackedSubwindowSlice<'a> {
    pub packed_seq: &'a [u8],
    pub chain_len: usize,
    pub start_0based: usize,
    pub slice_len: usize,
}

/// Exact biophysical metrics computed on the fly over an N- or C-terminal polypeptide sub-window
/// (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerminalBiophysMetrics {
    pub gravy: f32,
    pub net_charge_ph7: f32,
}

impl TerminalBiophysMetrics {
    /// Selects the scalar value corresponding to `metric`.
    #[inline]
    #[must_use]
    pub const fn metric_value(self, metric: TerminalMetricKind) -> f32 {
        match metric {
            TerminalMetricKind::Gravy => self.gravy,
            TerminalMetricKind::NetChargePh74 => self.net_charge_ph7,
        }
    }
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph7` ($\text{pH } 7.4$)
/// over the N-terminal (`0..W`) or C-terminal (`(L - W)..L`) sub-window of a 5-bit packed sequence
/// (`W = min(window_len as usize, seq_len)`) using bit-shifted 8-residue SWAR unpacking
/// (`INV-SWAR-TERMINAL-BIOPHYS-2`).
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_packed(
    packed_seq: &[u8],
    seq_len: usize,
    terminus: TerminusKind,
    window_len: u8,
) -> TerminalBiophysMetrics {
    if seq_len == 0 || window_len == 0 || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(seq_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => seq_len - w_len,
    };
    let acc = accum_terminal_window_packed(packed_seq, rel_start, w_len);
    finalize_terminal_metrics(acc, w_len, rel_start, seq_len)
}

const TERMINAL_Q74_SCALE: f64 = 8_388_608.0; // 2^23
const TERMINAL_KD_BIAS: i32 = 45;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "kd_biased is in 0..=90 and q_biased is in 2652..=16_777_084 (strictly non-negative and < u32::MAX)"
)]
const fn build_terminal_biophys_lut_32() -> [u64; 32] {
    let mut lut = [0u64; 32];
    let mut i = 0;
    while i < 32 {
        let kd_biased = (KYTE_DOOLITTLE_TENTHS_32[i] as i32 + TERMINAL_KD_BIAS) as u64;
        let q_biased = ((Q74_SIDECHAIN_32[i] as f64 + 1.0) * TERMINAL_Q74_SCALE + 0.5) as u64;
        lut[i] = (kd_biased << 32) | q_biased;
        i += 1;
    }
    lut
}

/// Combined 64-bit SWAR lookup table packing biased Kyte-Doolittle hydropathy (`kd_tenths + 45` in
/// bits `32..64`) and Q8.23 fixed-point biased side-chain charge (`round((q74 + 1.0) * 2^23)` in
/// bits `0..32`) so each residue accumulates both metrics in a single associative `u64` integer add.
const TERMINAL_BIOPHYS_LUT_32: [u64; 32] = build_terminal_biophys_lut_32();

const fn build_terminal_biophys_pair_lut_1024() -> [u64; 1024] {
    let mut lut = [0u64; 1024];
    let mut r0 = 0;
    while r0 < 32 {
        let e0 = TERMINAL_BIOPHYS_LUT_32[r0];
        let mut r1 = 0;
        while r1 < 32 {
            lut[r0 | (r1 << 5)] = e0 + TERMINAL_BIOPHYS_LUT_32[r1];
            r1 += 1;
        }
        r0 += 1;
    }
    lut
}

/// 10-bit (2-residue dipeptide) SWAR lookup table (`8 KiB`) mapping `(r0) | (r1 << 5)` to the
/// sum of their packed `(kd_biased << 32) | q_biased` entries, halving LUT loads and shifts per
/// 8-residue (40-bit) word.
const TERMINAL_BIOPHYS_PAIR_LUT_1024: [u64; 1024] = build_terminal_biophys_pair_lut_1024();

#[inline]
fn sum_w40_lut(w: u64) -> u64 {
    let p0 = TERMINAL_BIOPHYS_PAIR_LUT_1024[(w & 0x3FF) as usize];
    let p1 = TERMINAL_BIOPHYS_PAIR_LUT_1024[((w >> 10) & 0x3FF) as usize];
    let p2 = TERMINAL_BIOPHYS_PAIR_LUT_1024[((w >> 20) & 0x3FF) as usize];
    let p3 = TERMINAL_BIOPHYS_PAIR_LUT_1024[((w >> 30) & 0x3FF) as usize];
    (p0 + p1) + (p2 + p3)
}

#[inline]
fn unpack_tail_w40(tail_bytes: &[u8], bit_shift: u32) -> u64 {
    let mut tail = [0u8; 8];
    let avail = tail_bytes.len().min(8);
    tail[..avail].copy_from_slice(&tail_bytes[..avail]);
    u64::from_le_bytes(tail) >> bit_shift
}

#[inline]
fn sum_3x_w40_lut(w0: u64, w1: u64, w2: u64) -> u64 {
    sum_w40_lut(w0) + sum_w40_lut(w1) + sum_w40_lut(w2)
}

fn accum_terminal_window_general(
    packed_seq: &[u8],
    mut byte_idx: usize,
    bit_shift: u32,
    w_len: usize,
) -> u64 {
    let full_blocks = w_len >> 3;
    let rem = w_len & 7;
    let mut acc = 0u64;

    if bit_shift == 0 {
        for s in packed_seq[byte_idx..byte_idx + full_blocks * 5]
            .as_chunks::<5>()
            .0
        {
            let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
            acc += sum_w40_lut(w40);
        }
        byte_idx += full_blocks * 5;
    } else {
        for _ in 0..full_blocks {
            let s = &packed_seq[byte_idx..byte_idx + 6];
            let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let hi16 = u16::from_le_bytes([s[4], s[5]]);
            let raw48 = u64::from(lo32) | (u64::from(hi16) << 32);
            acc += sum_w40_lut(raw48 >> bit_shift);
            byte_idx += 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[byte_idx..], bit_shift);
        for _ in 0..rem {
            let idx = (w_rem & 0x1F) as usize;
            acc += TERMINAL_BIOPHYS_LUT_32[idx];
            w_rem >>= 5;
        }
    }
    acc
}

#[inline]
fn accum_terminal_window_packed(packed_seq: &[u8], abs_start: usize, w_len: usize) -> u64 {
    let bit_pos = abs_start * 5;
    let byte_idx = bit_pos >> 3;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "masked with 7, so bit_shift is strictly in 0..=7"
    )]
    let bit_shift = (bit_pos & 7) as u32;

    if w_len == 24 {
        let end_byte = (bit_pos + 127) >> 3;
        if let Some(win) = packed_seq.get(byte_idx..end_byte)
            && win.len() >= 15
        {
            let s0 = &win[0..8];
            let s1 = &win[5..13];
            let s2 = &win[win.len() - 8..];
            let w0 = u64::from_le_bytes([s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6], s0[7]])
                >> bit_shift;
            let w1 = u64::from_le_bytes([s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7]])
                >> bit_shift;
            let w2_shift = 24 - ((8 - bit_shift) & 7);
            let w2 = u64::from_le_bytes([s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7]])
                >> w2_shift;
            return sum_3x_w40_lut(w0, w1, w2);
        }
    }

    accum_terminal_window_general(packed_seq, byte_idx, bit_shift, w_len)
}

#[inline]
fn finalize_terminal_metrics(
    acc: u64,
    w_len: usize,
    rel_start: usize,
    slice_len: usize,
) -> TerminalBiophysMetrics {
    let term_charge = (if rel_start == 0 {
        f64::from(Q74_N_TERM)
    } else {
        0.0
    }) + (if rel_start + w_len == slice_len {
        f64::from(Q74_C_TERM)
    } else {
        0.0
    });

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        reason = "w_len <= 255, kd_biased sum <= 22_950, and q_biased sum < u32::MAX"
    )]
    let (gravy, net_charge_ph7) = {
        let kd_biased_sum = (acc >> 32) as i32;
        let kd_sum_tenths = kd_biased_sum - TERMINAL_KD_BIAS * (w_len as i32);
        let gravy = (kd_sum_tenths as f32) / ((w_len * 10) as f32);
        let q_biased_sum = (acc & 0xFFFF_FFFF) as u32;
        let sidechain_charge =
            f64::from(q_biased_sum) * (1.0 / TERMINAL_Q74_SCALE) - (w_len as f64);
        let net_charge_ph7 = (term_charge + sidechain_charge) as f32;
        (gravy, net_charge_ph7)
    };

    TerminalBiophysMetrics {
        gravy,
        net_charge_ph7,
    }
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph7` ($\text{pH } 7.4$)
/// over the N- or C-terminal sub-window of a 5-bit packed sub-chain slice (`sub`) using
/// bit-shifted 8-residue SWAR unpacking (`INV-SWAR-TERMINAL-BIOPHYS-2`).
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_subwindow(
    sub: PackedSubwindowSlice<'_>,
    terminus: TerminusKind,
    window_len: u8,
) -> TerminalBiophysMetrics {
    if sub.slice_len == 0
        || window_len == 0
        || sub.start_0based.saturating_add(sub.slice_len) > sub.chain_len
        || sub.packed_seq.len() < packed_5bit_byte_len(sub.chain_len)
    {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(sub.slice_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => sub.slice_len - w_len,
    };
    let abs_start = sub.start_0based + rel_start;
    let acc = accum_terminal_window_packed(sub.packed_seq, abs_start, w_len);
    finalize_terminal_metrics(acc, w_len, rel_start, sub.slice_len)
}

/// Evaluates exact Kyte-Doolittle `gravy` and physiological `net_charge_ph7` ($\text{pH } 7.4$)
/// over the N-terminal (`0..W`) or C-terminal (`(L - W)..L`) sub-window of an unpacked `Residue`
/// slice (`INV-SWAR-TERMINAL-BIOPHYS-2`).
#[inline]
#[must_use]
pub fn eval_terminal_biophysics_residues(
    residues: &[Residue],
    terminus: TerminusKind,
    window_len: u8,
) -> TerminalBiophysMetrics {
    let seq_len = residues.len();
    if seq_len == 0 || window_len == 0 {
        return TerminalBiophysMetrics::default();
    }
    let w_len = usize::from(window_len).min(seq_len);
    let rel_start = match terminus {
        TerminusKind::NTerm => 0,
        TerminusKind::CTerm => seq_len - w_len,
    };
    let mut acc = 0u64;
    for &r in &residues[rel_start..rel_start + w_len] {
        acc += TERMINAL_BIOPHYS_LUT_32[r.as_usize() & 0x1F];
    }
    finalize_terminal_metrics(acc, w_len, rel_start, seq_len)
}

/// Computes the Guruprasad, Reddy & Pandit (1990) dipeptide instability index
/// `(10 / L) * sum_{i=0..L-2} DIWV[residues[i]][residues[i + 1]]`
/// across an unpacked `residues` slice (`0.0` when `residues.len() < 2`).
#[inline]
#[must_use]
pub fn instability_index_residues(residues: &[Residue]) -> f32 {
    let n = residues.len();
    if n < 2 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for pair in residues.windows(2) {
        let a = pair[0].as_usize();
        let b = pair[1].as_usize();
        if a < 20 && b < 20 {
            sum += GURUPRASAD_DIWV_1990[a][b];
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "sequence length n is used as a continuous normalization denominator in 10.0 / L"
    )]
    {
        (10.0 / (n as f32)) * sum
    }
}

/// Computes the Guruprasad, Reddy & Pandit (1990) dipeptide instability index
/// `(10 / L) * sum_{i=0..L-2} DIWV[s_i][s_{i + 1}]`
/// directly from a 5-bit packed sequence of length `seq_len` with zero heap allocations.
#[inline]
#[must_use]
pub fn instability_index_packed_5bit(packed_seq: &[u8], seq_len: usize) -> f32 {
    if seq_len < 2 || packed_seq.len() < packed_5bit_byte_len(seq_len) {
        return 0.0;
    }
    let full_blocks = seq_len >> 3;
    let rem = seq_len & 7;
    let mut sum = 0.0f32;
    let mut prev_code: Option<usize> = None;

    for s in packed_seq[..full_blocks * 5].as_chunks::<5>().0 {
        let lo32 = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        let mut w40 = u64::from(lo32) | (u64::from(s[4]) << 32);
        for _ in 0..8 {
            let cur = (w40 & 0x1F) as usize;
            if let Some(prev) = prev_code
                && prev < 20
                && cur < 20
            {
                sum += GURUPRASAD_DIWV_1990[prev][cur];
            }
            prev_code = Some(cur);
            w40 >>= 5;
        }
    }

    if rem > 0 {
        let mut w_rem = unpack_tail_w40(&packed_seq[full_blocks * 5..], 0);
        for _ in 0..rem {
            let cur = (w_rem & 0x1F) as usize;
            if let Some(prev) = prev_code
                && prev < 20
                && cur < 20
            {
                sum += GURUPRASAD_DIWV_1990[prev][cur];
            }
            prev_code = Some(cur);
            w_rem >>= 5;
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "seq_len is used as a continuous normalization denominator in 10.0 / L"
    )]
    {
        (10.0 / (seq_len as f32)) * sum
    }
}

/// Evaluates the clamped 19-residue sliding-window Kyte-Doolittle hydropathy centered at
/// `idx` in `O(1)` (`<= 19` iterations, `0` heap allocations).
///
/// Divides by `(KYTE_DOOLITTLE_TM_WINDOW * 10) as f32` (`190.0`) so ambiguous (`X`) residues
/// contribute `0.0` to the 19-AA window average rather than shrinking the denominator.
#[inline]
#[must_use]
pub fn hydropathy_window_19_at(residues: &[Residue], idx: usize) -> f32 {
    let n = residues.len();
    if n == 0 {
        return 0.0;
    }
    let clamped_idx = idx.min(n - 1);
    let win_len = n.min(KYTE_DOOLITTLE_TM_WINDOW);
    let start = clamped_idx.saturating_sub(9).min(n - win_len);
    let end = start + win_len;
    let mut sum_tenths = 0i32;
    for &r in &residues[start..end] {
        sum_tenths += i32::from(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "sum_tenths in [-855, 855] and 190 are exact in f32"
    )]
    {
        (sum_tenths as f32) / ((KYTE_DOOLITTLE_TM_WINDOW * 10) as f32)
    }
}

/// Computes the per-residue clamped 19-residue sliding-window Kyte-Doolittle hydropathy profile
/// across `residues` in a single $O(L)$ sliding-window pass (`1` output allocation).
#[must_use]
pub fn compute_hydropathy_window_19_profile(residues: &[Residue]) -> Vec<f32> {
    let n = residues.len();
    if n == 0 {
        return Vec::new();
    }
    let win_len = n.min(KYTE_DOOLITTLE_TM_WINDOW);
    let mut sum_tenths = 0i32;
    for &r in &residues[..win_len] {
        sum_tenths += i32::from(KYTE_DOOLITTLE_TENTHS_32[r.as_usize() & 0x1F]);
    }
    let mut out = Vec::with_capacity(n);
    let mut prev_start = 0usize;
    for i in 0..n {
        let start = i.saturating_sub(9).min(n - win_len);
        while prev_start < start {
            let out_idx = residues[prev_start].as_usize() & 0x1F;
            let in_idx = residues[prev_start + win_len].as_usize() & 0x1F;
            sum_tenths += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
                - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
            prev_start += 1;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "sum_tenths in [-855, 855] and 190 are exact in f32"
        )]
        let val = (sum_tenths as f32) / ((KYTE_DOOLITTLE_TM_WINDOW * 10) as f32);
        out.push(val);
    }
    out
}

/// Computes conservative sequence/centroid length bounds `(min_len, max_len)` implied by a
/// molecular weight interval `[min_da, max_da]` in Daltons (`INV-OPT-DOMAIN-BOUNDS`).
///
/// Uses the extremum residue masses ($m_{\text{Gly}} = 57.0\text{ Da}$,
/// $m_{\text{Trp}} = 187.8\text{ Da}$) plus terminal water ($18.01524\text{ Da}$),
/// scale-safe quantization slack $\epsilon(W) = \max(10.0\text{ Da}, 10^{-4}\cdot |W|)$,
/// and a $\pm 1$ residue integer rounding margin.
///
/// Returns `(min_len, max_len)` with `min_len > max_len` (e.g., `(1, 0)`) when the interval
/// is provably unsatisfiable for any protein sequence in `0..=u16::MAX`.
#[must_use]
pub fn inferred_len_bounds_for_mw(min_da: f32, max_da: f32) -> (u16, u16) {
    const MIN_RES_MASS: f32 = 57.0; // Glycine quantized floor
    const MAX_RES_MASS: f32 = 187.8; // Tryptophan quantized ceiling
    if min_da.is_nan() || max_da.is_nan() || min_da > max_da {
        return (1, 0);
    }
    let eps_max = (1e-4 * max_da.abs()).max(10.0);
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

    let eps_min = (1e-4 * min_da.abs()).max(10.0);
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
        self.is_net_charge_positive_counts(&IonizableCountsF32::from_composition(comp))
    }

    #[inline]
    fn is_net_charge_positive_counts(&self, ion: &IonizableCountsF32) -> bool {
        let q_approx = self.w_term
            + ion.n_k * self.w_k
            + ion.n_r * self.w_r
            + ion.n_h * self.w_h
            + ion.n_d * self.w_d
            + ion.n_e * self.w_e
            + ion.n_c * self.w_c
            + ion.n_y * self.w_y;
        if q_approx > ion.tol {
            return true;
        }
        if q_approx < -ion.tol {
            return false;
        }
        let pos = self.p_n_term + ion.n_k / self.d_k + ion.n_r / self.d_r + ion.n_h / self.d_h;
        let neg = self.q_c_term
            + ion.n_d / self.d_d
            + ion.n_e / self.d_e
            + ion.n_c / self.d_c
            + ion.n_y / self.d_y;
        (pos - neg) > 0.0
    }
}

/// Pre-converted `f32` ionizable residue counts and numerical tolerance hoisted out of the
/// 8-step `PI_QUANT_CUTPOINTS` binary search.
#[derive(Copy, Clone, Debug)]
struct IonizableCountsF32 {
    n_k: f32,
    n_r: f32,
    n_h: f32,
    n_d: f32,
    n_e: f32,
    n_c: f32,
    n_y: f32,
    tol: f32,
}

impl IonizableCountsF32 {
    #[inline]
    fn from_composition(comp: &AaComposition) -> Self {
        let n_k = f32::from(comp.counts[Residue::K.as_usize()]);
        let n_r = f32::from(comp.counts[Residue::R.as_usize()]);
        let n_h = f32::from(comp.counts[Residue::H.as_usize()]);
        let n_d = f32::from(comp.counts[Residue::D.as_usize()]);
        let n_e = f32::from(comp.counts[Residue::E.as_usize()]);
        let n_c = f32::from(comp.counts[Residue::C.as_usize()]);
        let n_y = f32::from(comp.counts[Residue::Y.as_usize()]);
        let n_ion = n_k + n_r + n_h + n_d + n_e + n_c + n_y;
        let tol = 1e-4_f32.max(n_ion * 1e-5);
        Self {
            n_k,
            n_r,
            n_h,
            n_d,
            n_e,
            n_c,
            n_y,
            tol,
        }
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

/// Precomputed 255 cut-points `pH = 2.025 + 0.05 * q` (`q in 0..255`) for 8-step binary search
/// quantization of `pi_q: u8` (`0..=255`, representing `2.00 + 0.05 * pi_q`) with zero runtime `powf` calls.
static PI_QUANT_CUTPOINTS: LazyLock<[PiCutPoint; 255]> = LazyLock::new(|| {
    core::array::from_fn(|q| {
        #[expect(
            clippy::cast_precision_loss,
            reason = "q in 0..255 fits in f32 without precision loss"
        )]
        let cut_ph = 2.025 + 0.05 * (q as f32);
        PiCutPoint::at_ph(cut_ph)
    })
});

#[inline]
fn quantize_pi_q_with_total(comp: &AaComposition, total_len: u32) -> u8 {
    if total_len == 0 {
        return 100; // 2.00 + 0.05 * 100 = 7.00
    }
    let ion = IonizableCountsF32::from_composition(comp);
    let cutpoints = &*PI_QUANT_CUTPOINTS;
    let mut lo = 0usize;
    let mut hi = 255usize;
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if cutpoints[mid].is_net_charge_positive_counts(&ion) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "lo is bounded to 0..=255 by binary search"
    )]
    {
        lo as u8
    }
}

/// Scans `residues` to populate `(AaComposition, canon_len, max_hydro_19)` using a branchless
/// 32-bin stack histogram (`r.as_usize() & 0x1F`) and a zero-bounds-check `tail.iter().zip(residues)`
/// 19-residue sliding window when `residues.len() < u16::MAX` and `non_canonical == 0`.
#[inline]
fn scan_composition_and_hydro_w19(residues: &[Residue]) -> (AaComposition, u32, f32) {
    if residues.len() < usize::from(u16::MAX) {
        let mut bins = [0u16; 32];
        let mut window_sum = 0i32;
        if residues.len() <= 19 {
            for &r in residues {
                let idx = r.as_usize() & 0x1F;
                bins[idx] += 1;
                window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
            }
            let non_canonical = bins[20] + bins[21] + bins[22] + bins[23] + bins[24] + bins[25];
            #[expect(
                clippy::cast_possible_truncation,
                reason = "residues.len() <= 19 fits in u32"
            )]
            let canon_len = (residues.len() as u32) - u32::from(non_canonical);
            let mut counts = [0u16; 20];
            counts.copy_from_slice(&bins[..20]);
            #[expect(
                clippy::cast_precision_loss,
                reason = "window_sum and canon_len * 10 <= 855 are exact in f32"
            )]
            let max_hydro_19 = if canon_len == 0 {
                0.0
            } else {
                (window_sum as f32) / ((canon_len * 10) as f32)
            };
            return (
                AaComposition {
                    counts,
                    non_canonical,
                },
                canon_len,
                max_hydro_19,
            );
        }

        let (head, tail) = residues.split_at(19);
        for &r in head {
            let idx = r.as_usize() & 0x1F;
            bins[idx] += 1;
            window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[idx]);
        }
        let mut max_sum_19 = window_sum;
        for (&r_in, &r_out) in tail.iter().zip(residues) {
            let in_idx = r_in.as_usize() & 0x1F;
            let out_idx = r_out.as_usize() & 0x1F;
            bins[in_idx] += 1;
            window_sum += i32::from(KYTE_DOOLITTLE_TENTHS_32[in_idx])
                - i32::from(KYTE_DOOLITTLE_TENTHS_32[out_idx]);
            if window_sum > max_sum_19 {
                max_sum_19 = window_sum;
            }
        }
        let non_canonical = bins[20] + bins[21] + bins[22] + bins[23] + bins[24] + bins[25];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "residues.len() < u16::MAX fits in u32"
        )]
        let canon_len = (residues.len() as u32) - u32::from(non_canonical);
        let mut counts = [0u16; 20];
        counts.copy_from_slice(&bins[..20]);
        #[expect(
            clippy::cast_precision_loss,
            reason = "max_sum_19 in [-855, 855] is exact in f32"
        )]
        let max_hydro_19 = if non_canonical == 0 {
            (max_sum_19 as f32) / 190.0
        } else {
            max_hydropathy_window_19(residues)
        };
        return (
            AaComposition {
                counts,
                non_canonical,
            },
            canon_len,
            max_hydro_19,
        );
    }

    let comp = AaComposition::from_residues(residues);
    let canon_len = comp.canonical_len();
    let max_hydro_19 = max_hydropathy_window_19(residues);
    (comp, canon_len, max_hydro_19)
}

/// Quantizes a Kyte-Doolittle hydropathy value (`GRAVY` or `MaxHydropathyWindow19`) into a
/// sign-preserving `i8` (`round(val * 25.0)` clamped to `-127..=127`, with non-zero inputs mapped to `!= 0`).
#[inline]
#[must_use]
pub fn quantize_hydropathy_i8(val: f32) -> i8 {
    quantize_i8_sign_preserving(val, 25.0)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped to -127..=127 before converting to i8"
)]
fn quantize_i8_sign_preserving(val: f32, scale: f32) -> i8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let prod = f64::from(val * scale);
    let q = if prod >= 0.0 {
        (prod + 0.5).min(127.0) as i32
    } else {
        (prod - 0.5).max(-127.0) as i32
    };
    if q == 0 {
        if val < 0.0 { -1 } else { 1 }
    } else {
        q as i8
    }
}

/// Sign-preserving `u8` quantizer (`round(val * scale)` clamped to `1..=max_q` when `val > 0.0`, `0` otherwise).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 1..=max_q (<= 255) before converting to u8"
)]
pub fn quantize_u8_sign_preserving(val: f32, scale: f32, max_q: u8) -> u8 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let prod = f64::from(val * scale);
    let max_f = f64::from(max_q);
    (prod + 0.5).clamp(1.0, max_f) as u8
}

/// Computes the quantized cluster centroid mean residue mass `mean_res_mass_q: u8`
/// (`round(((centroid_mw - 18.01524) / centroid_len - 57.0) * 1.95)` clamped to `0..=255`).
#[inline]
#[must_use]
pub fn quantize_centroid_mean_res_mass(centroid: &[Residue]) -> u8 {
    if centroid.is_empty() {
        return 103; // ~110 Da default
    }
    let comp = AaComposition::from_residues(centroid);
    let tot = comp.total_len();
    if tot == 0 {
        return 103;
    }
    #[expect(clippy::cast_precision_loss, reason = "tot <= 65,535 fits in f32")]
    let mean_mass = ((comp.molecular_weight_da() - TERMINAL_WATER_MASS_DA) / (tot as f32))
        .clamp(57.0, 187.769_23);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to [0.0, 255.0] before converting to u8"
    )]
    {
        (f64::from((mean_mass - 57.0) * 1.95) + 0.5).clamp(0.0, 255.0) as u8
    }
}

/// Compile-time lookup table mapping `mean_res_mass_q: u8` (`0..=255`) to
/// `57.0 + (f32::from(mean_res_mass_q) / 1.95)` (`INV-BIOPHYS-MW-LUT-ROUND-13`).
const MEAN_RES_MASS_DA_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut q = 0usize;
    while q < 256 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "q is in 0..256, which is exact in f32"
        )]
        {
            table[q] = 57.0 + ((q as f32) / 1.95);
        }
        q += 1;
    }
    table
};

/// Computes a member's quantized molecular weight in deca-Daltons (`10 Da` units, `0..=65535`)
/// from its `seq_len` and its cluster's `mean_res_mass_q` (`INV-BIOPHYS-MW-LUT-ROUND-13`).
#[inline]
#[must_use]
pub const fn member_mw_deca_da(seq_len: u16, mean_res_mass_q: u8) -> u16 {
    if seq_len == 0 {
        return 0;
    }
    let mean_mass = MEAN_RES_MASS_DA_LUT[mean_res_mass_q as usize];
    let mw = TERMINAL_WATER_MASS_DA + (seq_len as f32) * mean_mass;
    let deca_da = mw * 0.1;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "deca_da >= 0.0 and Rust float-to-u16 cast saturates to 0..=65535"
    )]
    {
        ((deca_da as f64) + 0.5) as u16
    }
}

/// Computes a member's quantized Cysteine percentage (`0.5%` steps, `0..=200`) from its
/// `RawSeqBiophys.cys` count and `seq_len`.
#[inline]
#[must_use]
pub fn member_cys_pct_q(cys: u8, seq_len: u16) -> u8 {
    if cys == 0 || seq_len == 0 {
        return 0;
    }
    let pct = (f32::from(cys) * 100.0) / f32::from(seq_len);
    quantize_u8_sign_preserving(pct, 2.0, 200)
}

impl RawSeqBiophys {
    /// Computes the 12-byte [`RawSeqBiophys`] record from an unpacked `residues` slice in a
    /// single $O(L)$ linear pass (`INV-BIOPHYS-METRIC-14`).
    #[must_use]
    pub fn from_residues(residues: &[Residue]) -> Self {
        let (comp, canon_len, max_hydro_19) = scan_composition_and_hydro_w19(residues);
        let total_len = canon_len + u32::from(comp.non_canonical);
        let cys = u8::try_from(comp.cys_count()).unwrap_or(255);
        let pro = u8::try_from(comp.pro_count()).unwrap_or(255);
        let trp_tyr = u8::try_from(comp.trp_tyr_count()).unwrap_or(255);
        let (gravy, entropy_bits, a280) =
            comp.gravy_entropy_and_a280_with_totals(canon_len, total_len);

        Self {
            pi_q: quantize_pi_q_with_total(&comp, total_len),
            gravy_q: quantize_i8_sign_preserving(gravy, 25.0),
            charge_q: quantize_i8_sign_preserving(comp.net_charge_ph74_with_total(total_len), 2.0),
            entropy_q: quantize_u8_sign_preserving(entropy_bits, 50.0, 216),
            ai_q: quantize_u8_sign_preserving(comp.aliphatic_index_with_canon(canon_len), 0.5, 195),
            cys,
            pro,
            trp_tyr,
            aromatic_pct_q: quantize_u8_sign_preserving(
                comp.aromatic_pct_with_total(total_len),
                2.0,
                200,
            ),
            fcr_q: quantize_u8_sign_preserving(
                comp.fraction_charged_with_total(total_len),
                200.0,
                200,
            ),
            a280_q: quantize_u8_sign_preserving(a280, 50.0, 255),
            max_hydro_19_q: quantize_i8_sign_preserving(max_hydro_19, 25.0),
        }
    }
}

impl ClusterBiophysZone {
    /// Extracts the 13 `u8` zone column values (`0..=12`, biased `u8` for signed columns)
    /// from a [`RawSeqBiophys`] record and its quantized `cys_pct_q`.
    #[inline]
    #[must_use]
    pub const fn extract_u8_cols(
        raw: &RawSeqBiophys,
        cys_pct_q: u8,
    ) -> [u8; BIOPHYS_ZONE_U8_COLUMN_COUNT] {
        [
            raw.pi_q,
            i8_to_u8_biased(raw.gravy_q),
            i8_to_u8_biased(raw.charge_q),
            raw.entropy_q,
            raw.ai_q,
            raw.cys,
            raw.pro,
            raw.trp_tyr,
            raw.aromatic_pct_q,
            raw.fcr_q,
            raw.a280_q,
            i8_to_u8_biased(raw.max_hydro_19_q),
            cys_pct_q,
        ]
    }

    /// Builds a [`ClusterBiophysZone`] envelope from pre-computed `min_bio` / `max_bio` records,
    /// `min_cys_pct_q` / `max_cys_pct_q`, `min_mw_deca_da` / `max_mw_deca_da`, and `mean_res_mass_q`.
    #[inline]
    #[must_use]
    pub const fn from_bounds(
        min_bio: &RawSeqBiophys,
        max_bio: &RawSeqBiophys,
        min_cys_pct_q: u8,
        max_cys_pct_q: u8,
        min_mw_deca_da: u16,
        max_mw_deca_da: u16,
        mean_res_mass_q: u8,
    ) -> Self {
        Self {
            min_cols: Self::extract_u8_cols(min_bio, min_cys_pct_q),
            max_cols: Self::extract_u8_cols(max_bio, max_cys_pct_q),
            min_mw_deca_da,
            max_mw_deca_da,
            mean_res_mass_q,
        }
    }

    /// Builds the [`ClusterBiophysZone`] envelope by folding the exact member-level
    /// quantized values across all members in the cluster (`INV-ZONE-PLANAR-SOA`).
    #[must_use]
    pub fn from_members(
        centroid: &[Residue],
        member_biophys: &[RawSeqBiophys],
        seq_entries: &[RawSeqEntry],
    ) -> Self {
        let mean_res_mass_q = quantize_centroid_mean_res_mass(centroid);
        let Some(&first_bio) = member_biophys.first() else {
            return Self {
                mean_res_mass_q,
                ..Self::default()
            };
        };
        let first_len = seq_entries.first().map_or(0, |e| e.seq_len);
        let first_mw = member_mw_deca_da(first_len, mean_res_mass_q);
        let first_cys_pct = member_cys_pct_q(first_bio.cys, first_len);

        let (min_bio, max_bio) = crate::simd::minmax_raw_seq_biophys(member_biophys);
        let mut min_mw = first_mw;
        let mut max_mw = first_mw;
        let mut min_cys_pct = first_cys_pct;
        let mut max_cys_pct = first_cys_pct;

        for (bio, entry) in member_biophys.iter().zip(seq_entries.iter()).skip(1) {
            let mw = member_mw_deca_da(entry.seq_len, mean_res_mass_q);
            min_mw = min_mw.min(mw);
            max_mw = max_mw.max(mw);
            let cp = member_cys_pct_q(bio.cys, entry.seq_len);
            min_cys_pct = min_cys_pct.min(cp);
            max_cys_pct = max_cys_pct.max(cp);
        }

        Self::from_bounds(
            &min_bio,
            &max_bio,
            min_cys_pct,
            max_cys_pct,
            min_mw,
            max_mw,
            mean_res_mass_q,
        )
    }

    /// Returns `true` iff every quantized metric of `(raw, target_len, cys_pct_q)` falls inside
    /// `self`'s `[min, max]` envelope.
    #[inline]
    #[must_use]
    pub fn contains_member(&self, raw: &RawSeqBiophys, target_len: u16, cys_pct_q: u8) -> bool {
        let cols = Self::extract_u8_cols(raw, cys_pct_q);
        let mw_deca = member_mw_deca_da(target_len, self.mean_res_mass_q);
        if mw_deca < self.min_mw_deca_da || mw_deca > self.max_mw_deca_da {
            return false;
        }
        let mut k = 0usize;
        while k < BIOPHYS_ZONE_U8_COLUMN_COUNT {
            let v = cols[k];
            if v < self.min_cols[k] || v > self.max_cols[k] {
                return false;
            }
            k += 1;
        }
        true
    }
}

/// Returns a 256-bit mask `[u64; 4]` with bits `lo..=hi` set to `1` (`lo <= hi`).
#[inline]
#[must_use]
const fn bitmask_256_range(lo: u8, hi: u8) -> [u64; 4] {
    let mut mask = [0u64; 4];
    let mut w = 0usize;
    while w < 4 {
        let w_lo = w * 64;
        let w_hi = w_lo + 63;
        if (hi as usize) >= w_lo && (lo as usize) <= w_hi {
            let start = (lo as usize).saturating_sub(w_lo);
            let end = if (hi as usize) < w_hi {
                (hi as usize) - w_lo
            } else {
                63
            };
            let len = end - start + 1;
            let bits = if len == 64 {
                u64::MAX
            } else {
                ((1u64 << len) - 1) << start
            };
            mask[w] = bits;
        }
        w += 1;
    }
    mask
}

#[inline]
const fn i8_to_u8_biased(v: i8) -> u8 {
    v.cast_unsigned() ^ 0x80
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CompiledBiophysRepr {
    /// 256-bit lookup table over quantized byte index `0..=255`, paired with the pre-resolved
    /// `SoA` column ID, valid domain mask, optional closed contiguous interval `(p_lo, p_hi)`,
    /// pre-widened `SoA` SIMD interval (`INV-SOA-PRECOMPUTED-INTERVAL-1`), and total active
    /// quantized bins (`0..=256`).
    ByteLut {
        lut: [u64; 4],
        domain_mask: [u64; 4],
        single_interval: Option<(u8, u8)>,
        soa_interval: Option<(u8, u8)>,
        active_bins: u16,
        col_id: BiophysicsColumnId,
    },
    /// Sorted, non-overlapping inclusive intervals `(lo, hi)` of deca-Daltons (`0..=65535`) for `MolecularWeightDa`.
    MwDecaIntervals(Vec<(u16, u16)>),
    /// Coupled lower bound on `MaxHydropathyWindow19` (biased `u8` in `1..=255`) indexed by
    /// `TrpTyrCount.min(31)` (`0..=31`).
    CoupledHydro19TrpTyr {
        req_biased_by_wy: [u8; 32],
        active_bins: u16,
    },
}

#[inline]
const fn widen_soa_u8_interval(
    single_interval: Option<(u8, u8)>,
    dom_lo: u8,
    dom_hi: u8,
) -> Option<(u8, u8)> {
    match single_interval {
        Some((lo, hi)) => {
            let soa_lo = if lo <= dom_lo { 0 } else { lo };
            let soa_hi = if hi >= dom_hi { u8::MAX } else { hi };
            Some((soa_lo, soa_hi))
        }
        None => None,
    }
}

/// Pre-compiled quantized evaluator for a `(BiophysicsMetric, NumericPredicate<f32>)` pair (`INV-BIOPHYS-ZONE-MEMBER-SCAN`).
///
/// Guarantees 100% relational envelope consistency between cluster-level [`ClusterBiophysZone`]
/// classification ([`ZoneMatch`]) and member-level [`RawSeqBiophys`] evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledBiophysPredicate {
    metric: BiophysicsMetric,
    repr: CompiledBiophysRepr,
}

#[derive(Copy, Clone)]
struct SoaChunk64EvalCtx<'a> {
    soa: &'a SoaBiophysView<'a>,
    seq_lens: &'a [u16],
    base_seq_idx: usize,
    n: usize,
    cluster_seq_offsets: &'a [u32],
    fixed_cluster_mass_q: Option<u8>,
}

impl CompiledBiophysPredicate {
    /// Minimum cluster `NoneMatch + AllMatch` ("decided") rate in permille (`150` = `15%`)
    /// required for a non-leading 1D `u8` zone predicate to be evaluated in `evaluate_zone_chunk64`
    /// rather than deferred to the 64-sequence `SoaBiophysView` SIMD pass (`INV-ZONE-LOW-SELECTIVITY-BYPASS`).
    pub const ZONE_BYPASS_DECIDED_PERMILLE_GATE: u16 = 150;

    /// Computes the bitmask of `preds` (`bit i == 1` iff `preds[i]` should be evaluated during
    /// cluster zone pruning) using `stats` (`INV-ZONE-LOW-SELECTIVITY-BYPASS`).
    ///
    /// Predicate `0` (the most selective leading predicate) is always kept active; any non-leading
    /// single-interval `u8` predicate (`i >= 1`) whose estimated cluster `skip + all_match` rate
    /// is `< 15%` (`< 150` permille) has its bit cleared so `evaluate_zone_chunk64` skips loading
    /// `zone_min_cols[col]` and `zone_max_cols[col]` for that column.
    #[inline]
    #[must_use]
    pub fn active_zone_predicate_mask(
        preds: &[Self],
        stats: Option<&crate::column_stats::VaultColumnStats>,
    ) -> u64 {
        let n = preds.len().min(64);
        if n == 0 {
            return 0;
        }
        let mut mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let Some(st) = stats else {
            return mask;
        };
        for (idx, cp) in preds.iter().enumerate().take(n).skip(1) {
            if let CompiledBiophysRepr::ByteLut {
                single_interval: Some((p_lo, p_hi)),
                col_id,
                ..
            } = &cp.repr
                && st
                    .estimate_zone_u8_decided_permille(*col_id, *p_lo, *p_hi)
                    .is_some_and(|pm| pm < Self::ZONE_BYPASS_DECIDED_PERMILLE_GATE)
            {
                mask &= !(1u64 << idx);
            }
        }
        mask
    }

    /// Compiles a predicate `pred(f32) -> bool` for `metric` over its quantized representation.
    #[must_use]
    pub fn from_predicate<F>(metric: BiophysicsMetric, mut pred: F) -> Self
    where
        F: FnMut(f32) -> bool,
    {
        if metric == BiophysicsMetric::MolecularWeightDa {
            let mut intervals: Vec<(u16, u16)> = Vec::new();
            let mut cur_start: Option<u16> = None;
            for q in 0..=u16::MAX {
                let da = f32::from(q) * 10.0;
                if pred(da) {
                    if cur_start.is_none() {
                        cur_start = Some(q);
                    }
                } else if let Some(s) = cur_start.take() {
                    intervals.push((s, q - 1));
                }
            }
            if let Some(s) = cur_start {
                intervals.push((s, u16::MAX));
            }
            return Self {
                metric,
                repr: CompiledBiophysRepr::MwDecaIntervals(intervals),
            };
        }

        let col_id = Self::u8_column_id(metric);
        let (idx_lo, idx_hi) = col_id.valid_raw_u8_domain();

        let domain_mask = bitmask_256_range(idx_lo, idx_hi);
        let mut lut = [0u64; 4];
        let mut first_one: Option<u8> = None;
        let mut last_one: u8 = 0;
        let mut total_ones: u32 = 0;
        for idx in idx_lo..=idx_hi {
            let val = Self::dequantize_byte_idx(metric, idx);
            if pred(val) {
                lut[(idx >> 6) as usize] |= 1u64 << (idx & 63);
                if first_one.is_none() {
                    first_one = Some(idx);
                }
                last_one = idx;
                total_ones += 1;
            }
        }
        let single_interval = first_one
            .and_then(|lo| (u32::from(last_one - lo) + 1 == total_ones).then_some((lo, last_one)));
        let soa_interval = widen_soa_u8_interval(single_interval, idx_lo, idx_hi);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "total_ones is bounded by 0..=256, which fits in u16"
        )]
        let active_bins = total_ones as u16;

        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval,
                soa_interval,
                active_bins,
                col_id,
            },
        }
    }

    /// Maps any of the 13 `1 B/seq` [`BiophysicsMetric`] variants to its [`BiophysicsColumnId`].
    #[inline]
    #[must_use]
    pub const fn u8_column_id(metric: BiophysicsMetric) -> BiophysicsColumnId {
        match metric {
            BiophysicsMetric::IsoelectricPoint => BiophysicsColumnId::IsoelectricPoint,
            BiophysicsMetric::Gravy => BiophysicsColumnId::Gravy,
            BiophysicsMetric::NetChargePh74 => BiophysicsColumnId::NetChargePh74,
            BiophysicsMetric::ShannonEntropyBits => BiophysicsColumnId::ShannonEntropyBits,
            BiophysicsMetric::AliphaticIndex => BiophysicsColumnId::AliphaticIndex,
            BiophysicsMetric::CysCount => BiophysicsColumnId::CysCount,
            BiophysicsMetric::ProCount => BiophysicsColumnId::ProCount,
            BiophysicsMetric::TrpTyrCount => BiophysicsColumnId::TrpTyrCount,
            BiophysicsMetric::AromaticPct => BiophysicsColumnId::AromaticPct,
            BiophysicsMetric::FractionChargedResidues => {
                BiophysicsColumnId::FractionChargedResidues
            }
            BiophysicsMetric::Uv280Extinction => BiophysicsColumnId::Uv280Extinction,
            BiophysicsMetric::MaxHydropathyWindow19 => BiophysicsColumnId::MaxHydropathyWindow19,
            BiophysicsMetric::CysPct | BiophysicsMetric::MolecularWeightDa => {
                BiophysicsColumnId::CysPct
            }
        }
    }

    /// Constructs a `ByteLut` [`CompiledBiophysPredicate`] for a `1 B/seq` `metric` directly from a
    /// positive (`negated = false`) or negated (`negated = true`) inclusive byte interval `interval`
    /// in $O(1)$ without scanning `0..=255` (`INV-U8-BIOPHYS-MONOTONIC-COMPILE`).
    #[must_use]
    pub fn from_u8_interval(
        metric: BiophysicsMetric,
        interval: Option<(u8, u8)>,
        negated: bool,
    ) -> Self {
        let col_id = Self::u8_column_id(metric);
        let (idx_lo, idx_hi) = col_id.valid_raw_u8_domain();
        let domain_mask = bitmask_256_range(idx_lo, idx_hi);
        let clamped = interval.and_then(|(lo, hi)| {
            let c_lo = lo.max(idx_lo);
            let c_hi = hi.min(idx_hi);
            (c_lo <= c_hi).then_some((c_lo, c_hi))
        });

        let (lut, single_interval, active_bins) = if negated {
            match clamped {
                None => (
                    domain_mask,
                    Some((idx_lo, idx_hi)),
                    u16::from(idx_hi - idx_lo) + 1,
                ),
                Some((lo, hi)) if lo == idx_lo && hi == idx_hi => ([0u64; 4], None, 0),
                Some((lo, hi)) if lo == idx_lo => {
                    let comp_lo = hi + 1;
                    (
                        bitmask_256_range(comp_lo, idx_hi),
                        Some((comp_lo, idx_hi)),
                        u16::from(idx_hi - comp_lo) + 1,
                    )
                }
                Some((lo, hi)) if hi == idx_hi => {
                    let comp_hi = lo - 1;
                    (
                        bitmask_256_range(idx_lo, comp_hi),
                        Some((idx_lo, comp_hi)),
                        u16::from(comp_hi - idx_lo) + 1,
                    )
                }
                Some((lo, hi)) => {
                    let ex = bitmask_256_range(lo, hi);
                    let comp_lut = [
                        domain_mask[0] & !ex[0],
                        domain_mask[1] & !ex[1],
                        domain_mask[2] & !ex[2],
                        domain_mask[3] & !ex[3],
                    ];
                    let active = (u16::from(idx_hi - idx_lo) + 1) - (u16::from(hi - lo) + 1);
                    (comp_lut, None, active)
                }
            }
        } else if let Some((lo, hi)) = clamped {
            (
                bitmask_256_range(lo, hi),
                Some((lo, hi)),
                u16::from(hi - lo) + 1,
            )
        } else {
            ([0u64; 4], None, 0)
        };
        let soa_interval = widen_soa_u8_interval(single_interval, idx_lo, idx_hi);

        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval,
                soa_interval,
                active_bins,
                col_id,
            },
        }
    }

    /// Compiles a `MolecularWeightDa` predicate directly from positive/negated `[min_da, max_da]`
    /// intervals in $O(1)$ without iterating `0..=65535`.
    #[must_use]
    pub fn from_mw_deca_intervals(intervals: Vec<(u16, u16)>) -> Self {
        Self {
            metric: BiophysicsMetric::MolecularWeightDa,
            repr: CompiledBiophysRepr::MwDecaIntervals(intervals),
        }
    }

    /// Constructs a `CompiledBiophysPredicate` requiring an unsigned `u8` quantized column bin
    /// `bin >= min_bin` (`min_bin in 0..=max_q`) in $O(1)$ with zero floating-point rounding.
    #[must_use]
    pub const fn from_min_quantized_u8(metric: BiophysicsMetric, min_bin: u8) -> Self {
        let (idx_hi, col_id) = match metric {
            BiophysicsMetric::IsoelectricPoint => (255, BiophysicsColumnId::IsoelectricPoint),
            BiophysicsMetric::ProCount => (255, BiophysicsColumnId::ProCount),
            BiophysicsMetric::TrpTyrCount => (255, BiophysicsColumnId::TrpTyrCount),
            BiophysicsMetric::Uv280Extinction => (255, BiophysicsColumnId::Uv280Extinction),
            BiophysicsMetric::ShannonEntropyBits => (216, BiophysicsColumnId::ShannonEntropyBits),
            BiophysicsMetric::AliphaticIndex => (195, BiophysicsColumnId::AliphaticIndex),
            BiophysicsMetric::CysPct => (200, BiophysicsColumnId::CysPct),
            BiophysicsMetric::AromaticPct => (200, BiophysicsColumnId::AromaticPct),
            BiophysicsMetric::FractionChargedResidues => {
                (200, BiophysicsColumnId::FractionChargedResidues)
            }
            BiophysicsMetric::CysCount
            | BiophysicsMetric::Gravy
            | BiophysicsMetric::NetChargePh74
            | BiophysicsMetric::MaxHydropathyWindow19
            | BiophysicsMetric::MolecularWeightDa => (255, BiophysicsColumnId::CysCount),
        };
        let domain_mask = bitmask_256_range(0, idx_hi);
        if min_bin > idx_hi {
            return Self {
                metric,
                repr: CompiledBiophysRepr::ByteLut {
                    lut: [0u64; 4],
                    domain_mask,
                    single_interval: None,
                    soa_interval: None,
                    active_bins: 0,
                    col_id,
                },
            };
        }
        let lut = bitmask_256_range(min_bin, idx_hi);
        let active_bins = (idx_hi - min_bin) as u16 + 1;
        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval: Some((min_bin, idx_hi)),
                soa_interval: Some((min_bin, u8::MAX)),
                active_bins,
                col_id,
            },
        }
    }

    /// Constructs a `CompiledBiophysPredicate` requiring a signed `i8` quantized column bin
    /// (`Gravy`, `NetChargePh74`, or `MaxHydropathyWindow19`) `bin >= min_bin_i8` in $O(1)$.
    #[must_use]
    pub const fn from_min_quantized_i8(metric: BiophysicsMetric, min_bin_i8: i8) -> Self {
        let col_id = match metric {
            BiophysicsMetric::Gravy => BiophysicsColumnId::Gravy,
            BiophysicsMetric::NetChargePh74 => BiophysicsColumnId::NetChargePh74,
            _ => BiophysicsColumnId::MaxHydropathyWindow19,
        };
        let lo_biased = i8_to_u8_biased(if min_bin_i8 < -127 { -127 } else { min_bin_i8 });
        let soa_lo = if lo_biased <= 1 { 0 } else { lo_biased };
        let domain_mask = bitmask_256_range(1, 255);
        let lut = bitmask_256_range(lo_biased, 255);
        let active_bins = (255 - lo_biased) as u16 + 1;
        Self {
            metric,
            repr: CompiledBiophysRepr::ByteLut {
                lut,
                domain_mask,
                single_interval: Some((lo_biased, 255)),
                soa_interval: Some((soa_lo, u8::MAX)),
                active_bins,
                col_id,
            },
        }
    }

    /// Constructs a `CompiledBiophysPredicate` enforcing the coupled `(TrpTyrCount, MaxHydropathyWindow19)`
    /// lower bound `max_hydro_19_q >= required_min_hydro_19_q(trp_tyr)` derived from a rigid canonical
    /// motif window (`min_uncond_tenths`, `min_no_wy_tenths`, `max_wy_drop_tenths`).
    #[must_use]
    pub fn from_coupled_hydro19_trp_tyr(
        min_uncond_tenths: i16,
        min_no_wy_tenths: i16,
        max_wy_drop_tenths: i16,
    ) -> Option<Self> {
        if min_uncond_tenths <= 0 && min_no_wy_tenths <= 0 {
            return None;
        }
        if max_wy_drop_tenths <= 0 || min_no_wy_tenths <= min_uncond_tenths {
            if min_uncond_tenths <= 0 {
                return None;
            }
            let q = quantize_hydropathy_i8(f32::from(min_uncond_tenths) / 190.0);
            return (q > 0)
                .then(|| Self::from_min_quantized_i8(BiophysicsMetric::MaxHydropathyWindow19, q));
        }
        let mut req_biased_by_wy = [1u8; 32];
        for (w, slot) in req_biased_by_wy.iter_mut().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_possible_wrap,
                reason = "w is bounded by 0..32, which fits in i16 without truncation or sign wrap"
            )]
            let wy_penalty = (w as i16).saturating_mul(max_wy_drop_tenths);
            let tenths = min_uncond_tenths.max(min_no_wy_tenths.saturating_sub(wy_penalty));
            if tenths > 0 {
                let q = quantize_hydropathy_i8(f32::from(tenths) / 190.0);
                if q > 0 {
                    *slot = i8_to_u8_biased(q);
                }
            }
        }
        if req_biased_by_wy[0] <= 1 {
            return None;
        }
        let active_bins = u16::from(255 - req_biased_by_wy[0]) + 1;
        Some(Self {
            metric: BiophysicsMetric::MaxHydropathyWindow19,
            repr: CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy,
                active_bins,
            },
        })
    }

    /// Returns the number of active quantized bins (`0..=256`) matched by this predicate,
    /// used by the query planner to evaluate the most selective predicates first.
    #[inline]
    #[must_use]
    pub fn active_quantized_bins(&self) -> u16 {
        match &self.repr {
            CompiledBiophysRepr::ByteLut { active_bins, .. }
            | CompiledBiophysRepr::CoupledHydro19TrpTyr { active_bins, .. } => *active_bins,
            CompiledBiophysRepr::MwDecaIntervals(ivs) => {
                let mut total_span: u32 = 0;
                for &(lo, hi) in ivs {
                    if hi >= lo {
                        total_span = total_span.saturating_add(u32::from(hi - lo) + 1);
                    }
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "total_span <= 65536 shifted right by 8 is in 0..=256"
                )]
                let bins = (total_span.div_ceil(256)) as u16;
                bins
            }
        }
    }

    /// Estimates the empirical sequence-level survival fraction in permille (`0..=1000`) using
    /// `stats` (`INV-HIST-PRED-ORDER-2`), falling back to `active_quantized_bins()` when `stats`
    /// is `None` or unpopulated.
    #[inline]
    #[must_use]
    pub fn est_survival_permille(
        &self,
        stats: Option<&crate::column_stats::VaultColumnStats>,
    ) -> u16 {
        let bins = self.active_quantized_bins();
        if bins == 0 {
            return 0;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "(bins * 1000) / 256 is bounded within 0..=1000 for bins <= 256"
        )]
        let fallback = ((u32::from(bins) * 1000) / 256).max(1) as u16;
        let Some(st) = stats else {
            return fallback;
        };
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                col_id,
                ..
            } => {
                let cdf = &st.biophys_cdf[col_id.as_usize()];
                if let Some((lo, hi)) = *single_interval {
                    cdf.range_survival_permille(lo, hi).unwrap_or(fallback)
                } else {
                    cdf.lut_survival_permille(lut).unwrap_or(fallback)
                }
            }
            CompiledBiophysRepr::MwDecaIntervals(ivs) => {
                if ivs.is_empty() {
                    return 0;
                }
                let total = st.mw_deca_cdf.sample_count();
                if total == 0 {
                    return fallback;
                }
                let mut matched: u32 = 0;
                for &(lo, hi) in ivs {
                    if hi >= lo {
                        let b_lo = crate::column_stats::quantize_mw_deca_bin(lo);
                        let b_hi = crate::column_stats::quantize_mw_deca_bin(hi);
                        matched += u32::from(st.mw_deca_cdf.range_count(b_lo, b_hi));
                    }
                }
                let clamped = matched.min(u32::from(total));
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "(clamped * 1000) / total is bounded within 0..=1000"
                )]
                let pm = ((clamped * 1000) / u32::from(total)) as u16;
                pm.max(1)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => st.biophys_cdf[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()]
                .range_survival_permille(req_biased_by_wy[0], u8::MAX)
                .unwrap_or(fallback),
        }
    }

    /// Dequantizes a raw `u8` byte bin `idx` (`0..=255`) for `metric` into its exact `f32` value.
    #[inline]
    #[must_use]
    pub fn dequantize_byte_idx(metric: BiophysicsMetric, idx: u8) -> f32 {
        match metric {
            BiophysicsMetric::IsoelectricPoint => 2.0 + 0.05 * f32::from(idx),
            BiophysicsMetric::Gravy | BiophysicsMetric::MaxHydropathyWindow19 => {
                let q = i16::from(idx) - 128;
                0.04 * f32::from(q)
            }
            BiophysicsMetric::NetChargePh74 => {
                let q = i16::from(idx) - 128;
                0.5 * f32::from(q)
            }
            BiophysicsMetric::ShannonEntropyBits | BiophysicsMetric::Uv280Extinction => {
                0.02 * f32::from(idx)
            }
            BiophysicsMetric::AliphaticIndex => 2.0 * f32::from(idx),
            BiophysicsMetric::CysCount
            | BiophysicsMetric::ProCount
            | BiophysicsMetric::TrpTyrCount => f32::from(idx),
            BiophysicsMetric::CysPct | BiophysicsMetric::AromaticPct => 0.5 * f32::from(idx),
            BiophysicsMetric::FractionChargedResidues => 0.005 * f32::from(idx),
            BiophysicsMetric::MolecularWeightDa => 0.0,
        }
    }

    /// Returns the underlying [`BiophysicsMetric`].
    #[inline]
    #[must_use]
    pub const fn metric(&self) -> BiophysicsMetric {
        self.metric
    }

    /// Returns `true` if this predicate requires `seq_len` when evaluating individual
    /// members in `SoaBiophysView` (`MolecularWeightDa`).
    #[inline]
    #[must_use]
    pub const fn needs_seq_len(&self) -> bool {
        matches!(self.metric, BiophysicsMetric::MolecularWeightDa)
    }

    /// Returns `true` if no representable quantized value can ever satisfy this predicate.
    #[inline]
    #[must_use]
    pub fn is_always_false(&self) -> bool {
        match &self.repr {
            CompiledBiophysRepr::ByteLut { active_bins, .. }
            | CompiledBiophysRepr::CoupledHydro19TrpTyr { active_bins, .. } => *active_bins == 0,
            CompiledBiophysRepr::MwDecaIntervals(ivs) => ivs.is_empty(),
        }
    }

    /// Returns `true` if every representable quantized value satisfies this predicate.
    #[inline]
    #[must_use]
    pub fn is_always_true(&self) -> bool {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut, domain_mask, ..
            } => lut == domain_mask,
            CompiledBiophysRepr::MwDecaIntervals(ivs) => ivs.len() == 1 && ivs[0] == (0, u16::MAX),
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => req_biased_by_wy[0] <= 1,
        }
    }

    /// Returns the largest active `u8` quantized bin (`0..=255`) matched by a `ByteLut` predicate,
    /// or `None` if no bin matches or if `self` is not a `ByteLut`.
    #[inline]
    #[must_use]
    pub const fn max_active_u8_bin(&self) -> Option<u8> {
        let CompiledBiophysRepr::ByteLut { lut, .. } = &self.repr else {
            return None;
        };
        let mut w = 4usize;
        while w > 0 {
            w -= 1;
            let word = lut[w];
            if word != 0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "w * 64 + word.ilog2() is in 0..=255"
                )]
                let idx = (w as u32 * 64 + word.ilog2()) as u8;
                return Some(idx);
            }
        }
        None
    }

    /// Returns the largest active signed `i8` quantized bin (`-127..=127`) matched by a signed
    /// `ByteLut` predicate (`Gravy`, `NetChargePh74`, `MaxHydropathyWindow19`).
    #[inline]
    #[must_use]
    pub const fn max_active_i8_bin(&self) -> Option<i8> {
        let Some(biased) = self.max_active_u8_bin() else {
            return None;
        };
        Some((biased ^ 0x80).cast_signed())
    }

    /// Classifies a cluster's [`ClusterBiophysZone`] into [`ZoneMatch::AllMatch`],
    /// [`ZoneMatch::NoneMatch`], or [`ZoneMatch::SomeMayMatch`] in $O(1)$.
    #[inline]
    #[must_use]
    pub fn evaluate_zone(&self, zone: &ClusterBiophysZone) -> ZoneMatch {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                col_id,
                ..
            } => {
                let col = col_id.as_usize();
                let lo = zone.min_cols[col];
                let hi = zone.max_cols[col];
                if let Some((p_lo, p_hi)) = *single_interval {
                    let lo_i = i32::from(lo);
                    let hi_i = i32::from(hi);
                    let p_lo_i = i32::from(p_lo);
                    let p_hi_i = i32::from(p_hi);
                    if ((hi_i - lo_i) | (hi_i - p_lo_i) | (p_hi_i - lo_i)) < 0 {
                        return ZoneMatch::NoneMatch;
                    }
                    return if ((lo_i - p_lo_i) | (p_hi_i - hi_i)) < 0 {
                        ZoneMatch::SomeMayMatch
                    } else {
                        ZoneMatch::AllMatch
                    };
                }
                if lo > hi {
                    return ZoneMatch::NoneMatch;
                }
                Self::evaluate_zone_byte_lut_multirange(lut, lo, hi)
            }
            CompiledBiophysRepr::MwDecaIntervals(ivs) => {
                Self::evaluate_zone_mw_intervals(ivs, zone.min_mw_deca_da, zone.max_mw_deca_da)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => Self::evaluate_zone_coupled_hydro_wy(
                req_biased_by_wy,
                zone.min_cols[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()],
                zone.max_cols[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()],
                zone.min_cols[BiophysicsColumnId::TrpTyrCount.as_usize()],
                zone.max_cols[BiophysicsColumnId::TrpTyrCount.as_usize()],
            ),
        }
    }

    #[inline(never)]
    fn evaluate_zone_byte_lut_multirange(lut: &[u64; 4], lo: u8, hi: u8) -> ZoneMatch {
        let mask = bitmask_256_range(lo, hi);
        let h0 = lut[0] & mask[0];
        let h1 = lut[1] & mask[1];
        let h2 = lut[2] & mask[2];
        let h3 = lut[3] & mask[3];
        if (h0 | h1 | h2 | h3) == 0 {
            ZoneMatch::NoneMatch
        } else if h0 == mask[0] && h1 == mask[1] && h2 == mask[2] && h3 == mask[3] {
            ZoneMatch::AllMatch
        } else {
            ZoneMatch::SomeMayMatch
        }
    }

    #[inline]
    fn evaluate_zone_mw_intervals(ivs: &[(u16, u16)], z_min: u16, z_max: u16) -> ZoneMatch {
        if z_min > z_max {
            return ZoneMatch::NoneMatch;
        }
        let mut any_overlap = false;
        for &(lo, hi) in ivs {
            if lo <= z_min && z_max <= hi {
                return ZoneMatch::AllMatch;
            }
            if lo <= z_max && hi >= z_min {
                any_overlap = true;
            }
        }
        if any_overlap {
            ZoneMatch::SomeMayMatch
        } else {
            ZoneMatch::NoneMatch
        }
    }

    #[inline]
    fn evaluate_zone_coupled_hydro_wy(
        req_biased_by_wy: &[u8; 32],
        lo_hydro: u8,
        hi_hydro: u8,
        lo_wy: u8,
        hi_wy: u8,
    ) -> ZoneMatch {
        if lo_hydro > hi_hydro || lo_wy > hi_wy {
            return ZoneMatch::NoneMatch;
        }
        let min_req = req_biased_by_wy[(hi_wy as usize).min(31)];
        let max_req = req_biased_by_wy[(lo_wy as usize).min(31)];
        if hi_hydro < min_req {
            ZoneMatch::NoneMatch
        } else if lo_hydro >= max_req {
            ZoneMatch::AllMatch
        } else {
            ZoneMatch::SomeMayMatch
        }
    }

    /// Evaluates this predicate on a single sequence's [`RawSeqBiophys`] record in $O(1)$.
    #[inline]
    #[must_use]
    pub fn evaluate_member(&self, raw: &RawSeqBiophys, seq_len: u16, mean_res_mass_q: u8) -> bool {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                ..
            } => {
                let idx = match self.metric {
                    BiophysicsMetric::IsoelectricPoint => raw.pi_q,
                    BiophysicsMetric::Gravy => i8_to_u8_biased(raw.gravy_q),
                    BiophysicsMetric::NetChargePh74 => i8_to_u8_biased(raw.charge_q),
                    BiophysicsMetric::ShannonEntropyBits => raw.entropy_q,
                    BiophysicsMetric::AliphaticIndex => raw.ai_q,
                    BiophysicsMetric::CysCount => raw.cys,
                    BiophysicsMetric::ProCount => raw.pro,
                    BiophysicsMetric::TrpTyrCount => raw.trp_tyr,
                    BiophysicsMetric::AromaticPct => raw.aromatic_pct_q,
                    BiophysicsMetric::FractionChargedResidues => raw.fcr_q,
                    BiophysicsMetric::Uv280Extinction => raw.a280_q,
                    BiophysicsMetric::MaxHydropathyWindow19 => i8_to_u8_biased(raw.max_hydro_19_q),
                    BiophysicsMetric::CysPct => member_cys_pct_q(raw.cys, seq_len),
                    BiophysicsMetric::MolecularWeightDa => unreachable!(),
                };
                if let Some((p_lo, p_hi)) = *single_interval {
                    idx >= p_lo && idx <= p_hi
                } else {
                    (lut[(idx >> 6) as usize] & (1u64 << (idx & 63))) != 0
                }
            }
            CompiledBiophysRepr::MwDecaIntervals(ivs) => {
                let mw_deca = member_mw_deca_da(seq_len, mean_res_mass_q);
                ivs.iter().any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let idx = i8_to_u8_biased(raw.max_hydro_19_q);
                idx >= req_biased_by_wy[(raw.trp_tyr as usize).min(31)]
            }
        }
    }

    /// Returns the [`BiophysicsColumnId`] backing this predicate in `SoaBiophysView`
    /// (`MeanResidueMass` for `MolecularWeightDa`, which combines `seq_len` and `MeanResidueMass`).
    #[inline]
    #[must_use]
    pub const fn soa_column_id(&self) -> BiophysicsColumnId {
        match self.metric {
            BiophysicsMetric::IsoelectricPoint => BiophysicsColumnId::IsoelectricPoint,
            BiophysicsMetric::Gravy => BiophysicsColumnId::Gravy,
            BiophysicsMetric::NetChargePh74 => BiophysicsColumnId::NetChargePh74,
            BiophysicsMetric::ShannonEntropyBits => BiophysicsColumnId::ShannonEntropyBits,
            BiophysicsMetric::AliphaticIndex => BiophysicsColumnId::AliphaticIndex,
            BiophysicsMetric::CysCount => BiophysicsColumnId::CysCount,
            BiophysicsMetric::ProCount => BiophysicsColumnId::ProCount,
            BiophysicsMetric::TrpTyrCount => BiophysicsColumnId::TrpTyrCount,
            BiophysicsMetric::AromaticPct => BiophysicsColumnId::AromaticPct,
            BiophysicsMetric::FractionChargedResidues => {
                BiophysicsColumnId::FractionChargedResidues
            }
            BiophysicsMetric::Uv280Extinction => BiophysicsColumnId::Uv280Extinction,
            BiophysicsMetric::MaxHydropathyWindow19 => BiophysicsColumnId::MaxHydropathyWindow19,
            BiophysicsMetric::CysPct => BiophysicsColumnId::CysPct,
            BiophysicsMetric::MolecularWeightDa => BiophysicsColumnId::MeanResidueMass,
        }
    }

    /// Computes the deduplicated [` crate::types::BiophysColumnMask`] of all `SoaBiophysView`
    /// columns referenced by `preds` in $O(|preds|)$ with zero heap allocation (`INV-MADVISE-ADT-5`).
    #[inline]
    #[must_use]
    pub fn column_mask(preds: &[Self]) -> crate::types::BiophysColumnMask {
        let mut mask = crate::types::BiophysColumnMask::EMPTY;
        for p in preds {
            mask.insert(p.soa_column_id());
            if matches!(p.repr, CompiledBiophysRepr::CoupledHydro19TrpTyr { .. }) {
                mask.insert(BiophysicsColumnId::TrpTyrCount);
            }
        }
        mask
    }

    /// Returns the [`BiophysicsColumnId`] backing this predicate (`None` for `MolecularWeightDa`,
    /// which combines `seq_len` and `MeanResidueMass`).
    #[inline]
    #[must_use]
    pub const fn column_id(&self) -> Option<BiophysicsColumnId> {
        match self.metric {
            BiophysicsMetric::IsoelectricPoint => Some(BiophysicsColumnId::IsoelectricPoint),
            BiophysicsMetric::Gravy => Some(BiophysicsColumnId::Gravy),
            BiophysicsMetric::NetChargePh74 => Some(BiophysicsColumnId::NetChargePh74),
            BiophysicsMetric::ShannonEntropyBits => Some(BiophysicsColumnId::ShannonEntropyBits),
            BiophysicsMetric::AliphaticIndex => Some(BiophysicsColumnId::AliphaticIndex),
            BiophysicsMetric::CysCount => Some(BiophysicsColumnId::CysCount),
            BiophysicsMetric::ProCount => Some(BiophysicsColumnId::ProCount),
            BiophysicsMetric::TrpTyrCount => Some(BiophysicsColumnId::TrpTyrCount),
            BiophysicsMetric::AromaticPct => Some(BiophysicsColumnId::AromaticPct),
            BiophysicsMetric::FractionChargedResidues => {
                Some(BiophysicsColumnId::FractionChargedResidues)
            }
            BiophysicsMetric::Uv280Extinction => Some(BiophysicsColumnId::Uv280Extinction),
            BiophysicsMetric::MaxHydropathyWindow19 => {
                Some(BiophysicsColumnId::MaxHydropathyWindow19)
            }
            BiophysicsMetric::CysPct => Some(BiophysicsColumnId::CysPct),
            BiophysicsMetric::MolecularWeightDa => None,
        }
    }

    #[inline]
    fn evaluate_soa_chunk64_unmasked(
        &self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        base_seq_idx: usize,
        n: usize,
    ) -> u64 {
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.evaluate_soa_chunk64_with_active_mask(
            SoaChunk64EvalCtx {
                soa,
                seq_lens,
                base_seq_idx,
                n,
                cluster_seq_offsets: &[],
                fixed_cluster_mass_q: None,
            },
            valid_mask,
        )
    }

    #[inline]
    fn evaluate_soa_chunk64_with_active_mask(
        &self,
        ctx: SoaChunk64EvalCtx<'_>,
        active_mask: u64,
    ) -> u64 {
        match &self.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                soa_interval,
                col_id,
                ..
            } => {
                let full_col = ctx.soa.column(*col_id);
                if let Some((soa_lo, soa_hi)) = *soa_interval {
                    if let Some(chunk) = full_col
                        .get(ctx.base_seq_idx..)
                        .and_then(|s| s.first_chunk::<64>())
                    {
                        eval_u8_range_mask64_exact(chunk, soa_lo, soa_hi)
                    } else {
                        let simd_len = (full_col.len().saturating_sub(ctx.base_seq_idx))
                            .min(ctx.n.next_multiple_of(32).min(64));
                        eval_u8_range_mask64(
                            &full_col[ctx.base_seq_idx..ctx.base_seq_idx + simd_len],
                            soa_lo,
                            soa_hi,
                        )
                    }
                } else {
                    let col_slice = &full_col[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
                    eval_u8_lut_mask64(col_slice, lut)
                }
            }
            CompiledBiophysRepr::MwDecaIntervals(ivs) => {
                Self::evaluate_soa_mw_chunk64(ivs, ctx, active_mask)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let full_hydro = ctx.soa.column(BiophysicsColumnId::MaxHydropathyWindow19);
                let full_wy = ctx.soa.column(BiophysicsColumnId::TrpTyrCount);
                if let (Some(hydro_chunk), Some(wy_chunk)) = (
                    full_hydro
                        .get(ctx.base_seq_idx..)
                        .and_then(|s| s.first_chunk::<64>()),
                    full_wy
                        .get(ctx.base_seq_idx..)
                        .and_then(|s| s.first_chunk::<64>()),
                ) {
                    eval_u8_coupled_lut32_ge_mask64_exact(hydro_chunk, wy_chunk, req_biased_by_wy)
                } else {
                    eval_u8_coupled_lut32_ge_mask64(
                        &full_hydro[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n],
                        &full_wy[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n],
                        req_biased_by_wy,
                    )
                }
            }
        }
    }

    #[inline]
    fn evaluate_soa_mw_chunk64(
        ivs: &[(u16, u16)],
        ctx: SoaChunk64EvalCtx<'_>,
        active_mask: u64,
    ) -> u64 {
        let len_slice = &ctx.seq_lens[ctx.base_seq_idx..ctx.base_seq_idx + ctx.n];
        let mut mask = 0u64;
        let mut rem = active_mask;
        if let Some(mass_q) = ctx.fixed_cluster_mass_q {
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let mw_deca = member_mw_deca_da(len_slice[i], mass_q);
                if ivs.iter().any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi) {
                    mask |= 1u64 << i;
                }
            }
            return mask;
        }
        let multi_end = ctx.soa.multi_member_seq_end();
        let singleton_mass_col = ctx.soa.singleton_mean_res_mass_col();
        if ctx.base_seq_idx >= multi_end {
            let sing_base = ctx.base_seq_idx - multi_end;
            let mass_slice = &singleton_mass_col[sing_base..sing_base + ctx.n];
            while rem != 0 {
                let i = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let mw_deca = member_mw_deca_da(len_slice[i], mass_slice[i]);
                if ivs.iter().any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi) {
                    mask |= 1u64 << i;
                }
            }
            return mask;
        }
        let cluster_masses = ctx.soa.cluster_mean_res_mass_q();
        let mut c_idx = usize::MAX;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let abs_idx = ctx.base_seq_idx + i;
            let mass_q = if abs_idx >= multi_end {
                singleton_mass_col
                    .get(abs_idx - multi_end)
                    .copied()
                    .unwrap_or(0)
            } else if !ctx.cluster_seq_offsets.is_empty() {
                if c_idx == usize::MAX {
                    c_idx = ctx
                        .cluster_seq_offsets
                        .partition_point(|&off| (off as usize) <= abs_idx)
                        .saturating_sub(1);
                } else {
                    while c_idx + 1 < ctx.cluster_seq_offsets.len()
                        && (ctx.cluster_seq_offsets[c_idx + 1] as usize) <= abs_idx
                    {
                        c_idx += 1;
                    }
                }
                cluster_masses.get(c_idx).copied().unwrap_or(0)
            } else {
                0
            };
            let mw_deca = member_mw_deca_da(len_slice[i], mass_q);
            if ivs.iter().any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi) {
                mask |= 1u64 << i;
            }
        }
        mask
    }

    /// Evaluates this predicate across a slice of up to 64 contiguous sequence entries starting at
    /// `base_seq_idx` in `soa`, returning a `u64` bitmask (`bit k == 1` iff sequence `base_seq_idx + k` matches).
    ///
    /// Uses 32-wide AVX2 (`eval_u8_range_mask64_exact` / `eval_u8_range_mask64`) for single-interval
    /// predicates over any of the 13 direct `1 B/seq` `SoA` columns (including precomputed `CysPct`),
    /// touching only `1 B/seq` instead of `12 B/seq`.
    #[inline]
    #[must_use]
    pub fn evaluate_soa_chunk64(
        &self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
    ) -> u64 {
        let n = count.min(64);
        if n == 0 {
            return 0;
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.evaluate_soa_chunk64_unmasked(soa, seq_lens, base_seq_idx, n) & valid_mask
    }
}

/// Zero-copy Structure-of-Arrays (`SoA`) view over the 13 full-vault `1 B/seq` biophysical columns,
/// Range B singleton-restricted Column 13 (`MeanResidueMass`, `INV-SOA-COL13-SINGLETON`), and
/// planar 64-byte-aligned multi-member cluster zone maps in `SectionKind::BiophysIndex`
/// (`INV-ZONE-PLANAR-SOA`, `INV-ZONE-SIMD64-EVAL`).
#[derive(Copy, Clone, Debug)]
pub struct SoaBiophysView<'a> {
    header: &'a RawSoaBiophysHeader,
    num_seqs: usize,
    num_multi_clusters: usize,
    multi_member_seq_end: usize,
    columns: [&'a [u8]; BiophysicsColumnId::COUNT],
    zone_min_cols: [&'a [u8]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT],
    zone_max_cols: [&'a [u8]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT],
    zone_min_mw: &'a [u16],
    zone_max_mw: &'a [u16],
    cluster_mean_res_mass_q: &'a [u8],
    column_stats: Option<&'a crate::column_stats::VaultColumnStats>,
}

impl<'a> SoaBiophysView<'a> {
    /// Parses and validates a zero-copy [`SoaBiophysView`] from `section_bytes`.
    #[must_use]
    pub fn from_bytes(
        section_bytes: &'a [u8],
        expected_num_seqs: usize,
        expected_num_multi_clusters: usize,
    ) -> Option<Self> {
        let hdr_size = core::mem::size_of::<RawSoaBiophysHeader>();
        if section_bytes.len() < hdr_size {
            return None;
        }
        let hdr: &RawSoaBiophysHeader =
            bytemuck::try_from_bytes(&section_bytes[..hdr_size]).ok()?;
        if hdr.magic != PVSOA_BIOPHYS_MAGIC {
            return None;
        }
        if usize::try_from(hdr.num_seqs).ok()? != expected_num_seqs
            || usize::try_from(hdr.num_multi_clusters).ok()? != expected_num_multi_clusters
        {
            return None;
        }

        let mut cols = [&[][..]; BiophysicsColumnId::COUNT];
        let mut multi_member_seq_end = 0usize;
        for (i, desc) in hdr.columns.iter().enumerate() {
            let start = usize::try_from(desc.offset).ok()?;
            let len = usize::try_from(desc.byte_len).ok()?;
            if usize::from(desc.column_id) != i {
                return None;
            }
            if i == BiophysicsColumnId::MeanResidueMass.as_usize() {
                if len > expected_num_seqs {
                    return None;
                }
                multi_member_seq_end = expected_num_seqs - len;
                if expected_num_multi_clusters == 0 && multi_member_seq_end != 0 {
                    return None;
                }
                if expected_num_multi_clusters > 0
                    && multi_member_seq_end < expected_num_multi_clusters
                {
                    return None;
                }
            } else if len != expected_num_seqs {
                return None;
            }
            let end = start.checked_add(len)?;
            cols[i] = section_bytes.get(start..end)?;
        }

        let zones_start = usize::try_from(hdr.zones_offset).ok()?;
        let mut zone_min_cols = [&[][..]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        let mut zone_max_cols = [&[][..]; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        let (zone_min_mw, zone_max_mw, cluster_mean_res_mass_q, zones_end) =
            if expected_num_multi_clusters == 0 {
                if zones_start > section_bytes.len() {
                    return None;
                }
                (&[][..], &[][..], &[][..], zones_start)
            } else {
                let c_stride =
                    crate::types::aligned_member_u8_col_byte_len(expected_num_multi_clusters);
                let mw_stride = crate::types::aligned_zone_mw_byte_len(expected_num_multi_clusters);
                let mw_raw_len =
                    expected_num_multi_clusters.checked_mul(core::mem::size_of::<u16>())?;
                let mut cur = zones_start;
                for slot in &mut zone_min_cols {
                    let end = cur.checked_add(c_stride)?;
                    *slot = section_bytes.get(cur..end)?;
                    cur = end;
                }
                for slot in &mut zone_max_cols {
                    let end = cur.checked_add(c_stride)?;
                    *slot = section_bytes.get(cur..end)?;
                    cur = end;
                }
                let min_mw_bytes = section_bytes.get(cur..cur.checked_add(mw_raw_len)?)?;
                let min_mw: &[u16] = bytemuck::try_cast_slice(min_mw_bytes).ok()?;
                cur = cur.checked_add(mw_stride)?;
                let max_mw_bytes = section_bytes.get(cur..cur.checked_add(mw_raw_len)?)?;
                let max_mw: &[u16] = bytemuck::try_cast_slice(max_mw_bytes).ok()?;
                cur = cur.checked_add(mw_stride)?;
                let mass_end = cur.checked_add(c_stride)?;
                let mass_padded = section_bytes.get(cur..mass_end)?;
                (
                    min_mw,
                    max_mw,
                    &mass_padded[..expected_num_multi_clusters],
                    mass_end,
                )
            };

        let column_stats = Self::parse_trailing_column_stats(section_bytes, zones_end);

        Some(Self {
            header: hdr,
            num_seqs: expected_num_seqs,
            num_multi_clusters: expected_num_multi_clusters,
            multi_member_seq_end,
            columns: cols,
            zone_min_cols,
            zone_max_cols,
            zone_min_mw,
            zone_max_mw,
            cluster_mean_res_mass_q,
            column_stats,
        })
    }

    #[inline]
    fn parse_trailing_column_stats(
        section_bytes: &'a [u8],
        zones_end: usize,
    ) -> Option<&'a crate::column_stats::VaultColumnStats> {
        let stats_size = core::mem::size_of::<crate::types::RawVaultColumnStats>();
        let stats_end = zones_end.checked_add(stats_size)?;
        let stats_bytes = section_bytes.get(zones_end..stats_end)?;
        let raw_stats: &'a crate::types::RawVaultColumnStats =
            bytemuck::try_from_bytes(stats_bytes).ok()?;
        Some(&raw_stats.stats)
    }

    /// Returns the zero-copy persisted [`crate::column_stats::VaultColumnStats`] if present in
    /// `SectionKind::BiophysIndex` (`INV-EXACT-INGEST-COLUMN-STATS`).
    #[inline]
    #[must_use]
    pub const fn column_stats(&self) -> Option<&'a crate::column_stats::VaultColumnStats> {
        self.column_stats
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawSoaBiophysHeader {
        self.header
    }

    /// Returns the relative byte span (`start..end`) of `col_id` inside `SectionKind::BiophysIndex`.
    #[inline]
    #[must_use]
    pub fn column_relative_span(&self, col_id: BiophysicsColumnId) -> core::ops::Range<usize> {
        let desc = &self.header.columns[col_id.as_usize()];
        let start = usize::try_from(desc.offset).unwrap_or(0);
        let len = usize::try_from(desc.byte_len).unwrap_or(0);
        start..start.saturating_add(len)
    }

    /// Returns the relative byte span (`start..end`) of the contiguous planar columns region
    /// (`256..zones_offset`) inside `SectionKind::BiophysIndex`.
    #[inline]
    #[must_use]
    pub fn all_columns_relative_span(&self) -> core::ops::Range<usize> {
        let start = core::mem::size_of::<RawSoaBiophysHeader>();
        let end = usize::try_from(self.header.zones_offset).unwrap_or(start);
        start..end.max(start)
    }

    /// Returns the relative byte span (`start..end`) of the planar cluster zone region inside
    /// `SectionKind::BiophysIndex`.
    #[inline]
    #[must_use]
    pub fn zones_relative_span(&self) -> core::ops::Range<usize> {
        let start = usize::try_from(self.header.zones_offset).unwrap_or(0);
        let byte_len = crate::types::soa_biophys_zones_byte_len(self.num_multi_clusters);
        start..start.saturating_add(byte_len)
    }

    #[inline]
    #[must_use]
    pub const fn num_seqs(&self) -> usize {
        self.num_seqs
    }

    #[inline]
    #[must_use]
    pub const fn num_multi_clusters(&self) -> usize {
        self.num_multi_clusters
    }

    #[inline]
    #[must_use]
    pub const fn multi_member_seq_end(&self) -> usize {
        self.multi_member_seq_end
    }

    #[inline]
    #[must_use]
    pub const fn column(&self, id: BiophysicsColumnId) -> &'a [u8] {
        self.columns[id.as_usize()]
    }

    /// Returns the Range B singleton-restricted `MeanResidueMass` column slice
    /// (`len == num_seqs - multi_member_seq_end`, `INV-SOA-COL13-SINGLETON`).
    #[inline]
    #[must_use]
    pub const fn singleton_mean_res_mass_col(&self) -> &'a [u8] {
        self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
    }

    /// Returns the 64-byte-padded planar `zone_min` column for `col_id` (`0..13`).
    #[inline]
    #[must_use]
    pub const fn zone_min_col(&self, col_id: BiophysicsColumnId) -> &'a [u8] {
        let idx = col_id.as_usize();
        if idx < crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT {
            self.zone_min_cols[idx]
        } else {
            &[]
        }
    }

    /// Returns the 64-byte-padded planar `zone_max` column for `col_id` (`0..13`).
    #[inline]
    #[must_use]
    pub const fn zone_max_col(&self, col_id: BiophysicsColumnId) -> &'a [u8] {
        let idx = col_id.as_usize();
        if idx < crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT {
            self.zone_max_cols[idx]
        } else {
            &[]
        }
    }

    /// Returns the planar `min_mw_deca_da: [u16; num_multi_clusters]` slice.
    #[inline]
    #[must_use]
    pub const fn zone_min_mw(&self) -> &'a [u16] {
        self.zone_min_mw
    }

    /// Returns the planar `max_mw_deca_da: [u16; num_multi_clusters]` slice.
    #[inline]
    #[must_use]
    pub const fn zone_max_mw(&self) -> &'a [u16] {
        self.zone_max_mw
    }

    /// Returns the planar `cluster_mean_res_mass_q: [u8; num_multi_clusters]` slice.
    #[inline]
    #[must_use]
    pub const fn cluster_mean_res_mass_q(&self) -> &'a [u8] {
        self.cluster_mean_res_mass_q
    }

    /// Reconstructs the [`ClusterBiophysZone`] for multi-member cluster `c_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn cluster_zone(&self, c_idx: usize) -> Option<ClusterBiophysZone> {
        if c_idx >= self.num_multi_clusters {
            return None;
        }
        let mut min_cols = [0u8; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        let mut max_cols = [0u8; crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT];
        for col in 0..crate::types::BIOPHYS_ZONE_U8_COLUMN_COUNT {
            min_cols[col] = self.zone_min_cols[col][c_idx];
            max_cols[col] = self.zone_max_cols[col][c_idx];
        }
        Some(ClusterBiophysZone {
            min_cols,
            max_cols,
            min_mw_deca_da: self.zone_min_mw[c_idx],
            max_mw_deca_da: self.zone_max_mw[c_idx],
            mean_res_mass_q: self.cluster_mean_res_mass_q[c_idx],
        })
    }

    /// Reconstructs the 12-byte [`RawSeqBiophys`] record for sequence `seq_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub const fn raw_seq_biophys(&self, seq_idx: usize) -> RawSeqBiophys {
        RawSeqBiophys {
            pi_q: self.columns[BiophysicsColumnId::IsoelectricPoint.as_usize()][seq_idx],
            gravy_q: (self.columns[BiophysicsColumnId::Gravy.as_usize()][seq_idx] ^ 0x80)
                .cast_signed(),
            charge_q: (self.columns[BiophysicsColumnId::NetChargePh74.as_usize()][seq_idx] ^ 0x80)
                .cast_signed(),
            entropy_q: self.columns[BiophysicsColumnId::ShannonEntropyBits.as_usize()][seq_idx],
            ai_q: self.columns[BiophysicsColumnId::AliphaticIndex.as_usize()][seq_idx],
            cys: self.columns[BiophysicsColumnId::CysCount.as_usize()][seq_idx],
            pro: self.columns[BiophysicsColumnId::ProCount.as_usize()][seq_idx],
            trp_tyr: self.columns[BiophysicsColumnId::TrpTyrCount.as_usize()][seq_idx],
            aromatic_pct_q: self.columns[BiophysicsColumnId::AromaticPct.as_usize()][seq_idx],
            fcr_q: self.columns[BiophysicsColumnId::FractionChargedResidues.as_usize()][seq_idx],
            a280_q: self.columns[BiophysicsColumnId::Uv280Extinction.as_usize()][seq_idx],
            max_hydro_19_q: (self.columns[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()]
                [seq_idx]
                ^ 0x80)
                .cast_signed(),
        }
    }

    /// Returns the quantized `mean_res_mass_q` for a Range B singleton `seq_idx >= multi_member_seq_end` in $O(1)$.
    #[inline]
    #[must_use]
    pub const fn singleton_mean_res_mass_q(&self, seq_idx: usize) -> u8 {
        self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
            [seq_idx - self.multi_member_seq_end]
    }

    /// Resolves `mean_res_mass_q` for any `seq_idx < num_seqs`, using `cluster_seq_offsets` for
    /// Range A (`seq_idx < multi_member_seq_end`) and `singleton_mean_res_mass_col` for Range B.
    #[inline]
    #[must_use]
    pub fn mean_res_mass_q_at(&self, seq_idx: usize, cluster_seq_offsets: &[u32]) -> u8 {
        if seq_idx >= self.multi_member_seq_end {
            self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
                .get(seq_idx - self.multi_member_seq_end)
                .copied()
                .unwrap_or(0)
        } else if !cluster_seq_offsets.is_empty() {
            let c_idx = cluster_seq_offsets
                .partition_point(|&off| (off as usize) <= seq_idx)
                .saturating_sub(1);
            self.cluster_mean_res_mass_q
                .get(c_idx)
                .copied()
                .unwrap_or(0)
        } else {
            0
        }
    }

    /// Returns the quantized `cys_pct_q` for `seq_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub const fn cys_pct_q(&self, seq_idx: usize) -> u8 {
        self.columns[BiophysicsColumnId::CysPct.as_usize()][seq_idx]
    }

    /// Synthesizes a 1-member [`ClusterBiophysZone`] for a Range B singleton `seq_idx` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn singleton_zone(
        &self,
        seq_idx: usize,
        seq_len: u16,
        raw: RawSeqBiophys,
    ) -> ClusterBiophysZone {
        let mean_res_mass_q = self.singleton_mean_res_mass_q(seq_idx);
        let cys_pct_q = self.cys_pct_q(seq_idx);
        let mw_deca = member_mw_deca_da(seq_len, mean_res_mass_q);
        let cols = ClusterBiophysZone::extract_u8_cols(&raw, cys_pct_q);
        ClusterBiophysZone {
            min_cols: cols,
            max_cols: cols,
            min_mw_deca_da: mw_deca,
            max_mw_deca_da: mw_deca,
            mean_res_mass_q,
        }
    }

    /// Extracts the 14 `1 B/seq` planar column bytes for a sequence from its `RawSeqBiophys`,
    /// `seq_len`, and cluster `mean_res_mass_q`.
    #[inline]
    #[must_use]
    pub fn extract_column_values(
        raw: &RawSeqBiophys,
        seq_len: u16,
        mean_res_mass_q: u8,
    ) -> [u8; BiophysicsColumnId::COUNT] {
        [
            raw.pi_q,
            i8_to_u8_biased(raw.gravy_q),
            i8_to_u8_biased(raw.charge_q),
            raw.entropy_q,
            raw.ai_q,
            raw.cys,
            raw.pro,
            raw.trp_tyr,
            raw.aromatic_pct_q,
            raw.fcr_q,
            raw.a280_q,
            i8_to_u8_biased(raw.max_hydro_19_q),
            member_cys_pct_q(raw.cys, seq_len),
            mean_res_mass_q,
        ]
    }

    /// Evaluates a single [`CompiledBiophysPredicate`] against multi-member cluster `c_idx`
    /// directly from the planar zone columns in $O(1)$.
    #[inline]
    #[must_use]
    pub fn evaluate_single_pred_zone_at(
        &self,
        cp: &CompiledBiophysPredicate,
        c_idx: usize,
    ) -> ZoneMatch {
        match &cp.repr {
            CompiledBiophysRepr::ByteLut {
                lut,
                single_interval,
                col_id,
                ..
            } => {
                let col = col_id.as_usize();
                let lo = self.zone_min_cols[col][c_idx];
                let hi = self.zone_max_cols[col][c_idx];
                if let Some((p_lo, p_hi)) = *single_interval {
                    let lo_i = i32::from(lo);
                    let hi_i = i32::from(hi);
                    let p_lo_i = i32::from(p_lo);
                    let p_hi_i = i32::from(p_hi);
                    if ((hi_i - lo_i) | (hi_i - p_lo_i) | (p_hi_i - lo_i)) < 0 {
                        return ZoneMatch::NoneMatch;
                    }
                    return if ((lo_i - p_lo_i) | (p_hi_i - hi_i)) < 0 {
                        ZoneMatch::SomeMayMatch
                    } else {
                        ZoneMatch::AllMatch
                    };
                }
                if lo > hi {
                    return ZoneMatch::NoneMatch;
                }
                CompiledBiophysPredicate::evaluate_zone_byte_lut_multirange(lut, lo, hi)
            }
            CompiledBiophysRepr::MwDecaIntervals(ivs) => {
                CompiledBiophysPredicate::evaluate_zone_mw_intervals(
                    ivs,
                    self.zone_min_mw[c_idx],
                    self.zone_max_mw[c_idx],
                )
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let h_col = BiophysicsColumnId::MaxHydropathyWindow19.as_usize();
                let wy_col = BiophysicsColumnId::TrpTyrCount.as_usize();
                CompiledBiophysPredicate::evaluate_zone_coupled_hydro_wy(
                    req_biased_by_wy,
                    self.zone_min_cols[h_col][c_idx],
                    self.zone_max_cols[h_col][c_idx],
                    self.zone_min_cols[wy_col][c_idx],
                    self.zone_max_cols[wy_col][c_idx],
                )
            }
        }
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s against multi-member cluster `c_idx`
    /// directly from the planar zone columns in $O(1)$, short-circuiting on the first [`ZoneMatch::NoneMatch`].
    #[inline]
    #[must_use]
    pub fn evaluate_zone_at(&self, preds: &[CompiledBiophysPredicate], c_idx: usize) -> ZoneMatch {
        if c_idx >= self.num_multi_clusters {
            return ZoneMatch::NoneMatch;
        }
        let mut partial_bits = 0i32;
        for cp in preds {
            if let CompiledBiophysRepr::ByteLut {
                single_interval: Some((p_lo, p_hi)),
                col_id,
                ..
            } = &cp.repr
            {
                let col = col_id.as_usize();
                let lo_i = i32::from(self.zone_min_cols[col][c_idx]);
                let hi_i = i32::from(self.zone_max_cols[col][c_idx]);
                let p_lo_i = i32::from(*p_lo);
                let p_hi_i = i32::from(*p_hi);
                if ((hi_i - lo_i) | (hi_i - p_lo_i) | (p_hi_i - lo_i)) < 0 {
                    return ZoneMatch::NoneMatch;
                }
                partial_bits |= (lo_i - p_lo_i) | (p_hi_i - hi_i);
            } else {
                match self.evaluate_single_pred_zone_at(cp, c_idx) {
                    ZoneMatch::NoneMatch => return ZoneMatch::NoneMatch,
                    ZoneMatch::SomeMayMatch => partial_bits = -1,
                    ZoneMatch::AllMatch => {}
                }
            }
        }
        if partial_bits < 0 {
            ZoneMatch::SomeMayMatch
        } else {
            ZoneMatch::AllMatch
        }
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s against a [`ClusterBiophysZone`]
    /// in $O(1)$, short-circuiting on the first [`ZoneMatch::NoneMatch`].
    #[inline]
    #[must_use]
    pub fn evaluate_zone_conjunction(
        preds: &[CompiledBiophysPredicate],
        zone: &ClusterBiophysZone,
    ) -> ZoneMatch {
        let mut partial_bits = 0i32;
        for cp in preds {
            match cp.evaluate_zone(zone) {
                ZoneMatch::NoneMatch => return ZoneMatch::NoneMatch,
                ZoneMatch::SomeMayMatch => partial_bits = -1,
                ZoneMatch::AllMatch => {}
            }
        }
        if partial_bits < 0 {
            ZoneMatch::SomeMayMatch
        } else {
            ZoneMatch::AllMatch
        }
    }

    /// Evaluates `preds` across up to 64 contiguous multi-member clusters starting at `base_cluster`
    /// using 64-wide AVX2 / WASM SIMD128 comparisons over planar `zone_min_cols` and `zone_max_cols`
    /// (`INV-ZONE-SIMD64-EVAL`, `INV-ZONE-LOW-SELECTIVITY-BYPASS`).
    ///
    /// Returns `(alive_mask, all_match_mask)` restricted to `active_cluster_mask`, where:
    /// - `alive_mask`: bit `k == 1` iff cluster `base_cluster + k` is NOT `NoneMatch` (`SomeMayMatch | AllMatch`).
    /// - `all_match_mask`: bit `k == 1` iff cluster `base_cluster + k` is guaranteed `AllMatch` across all `preds`.
    #[inline]
    #[must_use]
    pub fn evaluate_zone_chunk64(
        &self,
        preds: &[CompiledBiophysPredicate],
        base_cluster: usize,
        count: usize,
        active_cluster_mask: u64,
        active_zone_pred_mask: u64,
    ) -> (u64, u64) {
        let max_avail = self.num_multi_clusters.saturating_sub(base_cluster);
        let n = count.min(max_avail).min(64);
        if n == 0 {
            return (0, 0);
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let mut alive_mask = valid_mask & active_cluster_mask;
        if alive_mask == 0 {
            return (0, 0);
        }
        let mut all_match_mask = alive_mask;
        for (pred_idx, cp) in preds.iter().enumerate() {
            if pred_idx < 64 && (active_zone_pred_mask & (1u64 << pred_idx)) == 0 {
                all_match_mask = 0;
                continue;
            }
            let (pred_alive, pred_all) = self.evaluate_single_pred_zone_chunk64(
                cp,
                base_cluster,
                n,
                alive_mask,
                all_match_mask != 0,
            );
            alive_mask &= pred_alive;
            all_match_mask &= pred_all;
            if alive_mask == 0 {
                return (0, 0);
            }
        }
        (alive_mask, all_match_mask & alive_mask)
    }

    #[inline]
    fn evaluate_single_pred_zone_chunk64(
        &self,
        cp: &CompiledBiophysPredicate,
        base_cluster: usize,
        n: usize,
        alive_mask: u64,
        need_all_match: bool,
    ) -> (u64, u64) {
        match &cp.repr {
            CompiledBiophysRepr::ByteLut {
                single_interval: Some((p_lo, p_hi)),
                col_id,
                ..
            } => {
                let col = col_id.as_usize();
                let z_min_col = self.zone_min_cols[col];
                let z_max_col = self.zone_max_cols[col];
                let lo = *p_lo;
                let hi = *p_hi;
                if let (Some(min_chunk), Some(max_chunk)) = (
                    z_min_col
                        .get(base_cluster..)
                        .and_then(|s| s.first_chunk::<64>()),
                    z_max_col
                        .get(base_cluster..)
                        .and_then(|s| s.first_chunk::<64>()),
                ) {
                    let max_ge_lo = if lo == 0 {
                        u64::MAX
                    } else {
                        eval_u8_range_mask64_exact(max_chunk, lo, u8::MAX)
                    };
                    let min_le_hi = if hi == u8::MAX {
                        u64::MAX
                    } else {
                        eval_u8_range_mask64_exact(min_chunk, 0, hi)
                    };
                    let pred_alive = max_ge_lo & min_le_hi;
                    let pred_all = if need_all_match && (pred_alive & alive_mask) != 0 {
                        let min_ge_lo = if lo == 0 {
                            u64::MAX
                        } else {
                            eval_u8_range_mask64_exact(min_chunk, lo, u8::MAX)
                        };
                        let max_le_hi = if hi == u8::MAX {
                            u64::MAX
                        } else {
                            eval_u8_range_mask64_exact(max_chunk, 0, hi)
                        };
                        min_ge_lo & max_le_hi
                    } else {
                        0
                    };
                    (pred_alive, pred_all)
                } else {
                    let min_slice = &z_min_col[base_cluster..base_cluster + n];
                    let max_slice = &z_max_col[base_cluster..base_cluster + n];
                    let pred_alive = eval_u8_range_mask64(max_slice, lo, u8::MAX)
                        & eval_u8_range_mask64(min_slice, 0, hi);
                    let pred_all = if need_all_match {
                        eval_u8_range_mask64(min_slice, lo, u8::MAX)
                            & eval_u8_range_mask64(max_slice, 0, hi)
                    } else {
                        0
                    };
                    (pred_alive, pred_all)
                }
            }
            CompiledBiophysRepr::MwDecaIntervals(ivs) if ivs.len() == 1 => {
                let (lo, hi) = ivs[0];
                let min_mw = &self.zone_min_mw[base_cluster..base_cluster + n];
                let max_mw = &self.zone_max_mw[base_cluster..base_cluster + n];
                let pred_alive = eval_u16_range_mask64(max_mw, lo, u16::MAX)
                    & eval_u16_range_mask64(min_mw, 0, hi);
                let pred_all = if need_all_match && (pred_alive & alive_mask) != 0 {
                    eval_u16_range_mask64(min_mw, lo, u16::MAX)
                        & eval_u16_range_mask64(max_mw, 0, hi)
                } else {
                    0
                };
                (pred_alive, pred_all)
            }
            _ => {
                let mut pred_alive = 0u64;
                let mut pred_all = 0u64;
                let mut rem = alive_mask;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    match self.evaluate_single_pred_zone_at(cp, base_cluster + bit) {
                        ZoneMatch::NoneMatch => {}
                        ZoneMatch::SomeMayMatch => pred_alive |= 1u64 << bit,
                        ZoneMatch::AllMatch => {
                            pred_alive |= 1u64 << bit;
                            pred_all |= 1u64 << bit;
                        }
                    }
                }
                (pred_alive, pred_all)
            }
        }
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// starting at `base_seq_idx` using AVX2 32-wide range comparisons, short-circuiting as soon as
    /// the 64-sequence bitmask becomes `0`.
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
    ) -> u64 {
        self.evaluate_chunk64_masked(preds, seq_lens, base_seq_idx, count, u64::MAX)
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// inside a single cluster with known `cluster_mass_q: u8`.
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_in_cluster(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
        cluster_mass_q: u8,
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(
            preds,
            SoaChunk64EvalCtx {
                soa: self,
                seq_lens,
                base_seq_idx,
                n: count.min(64),
                cluster_seq_offsets: &[],
                fixed_cluster_mass_q: Some(cluster_mass_q),
            },
            u64::MAX,
        )
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// starting at `base_seq_idx` restricted to `active_mask`, short-circuiting immediately when
    /// `active_mask == 0` or after any predicate reduces the bitmask to `0` (`INV-ZONE-COALESCE-WINDOW64`).
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_masked(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
        active_mask: u64,
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(
            preds,
            SoaChunk64EvalCtx {
                soa: self,
                seq_lens,
                base_seq_idx,
                n: count.min(64),
                cluster_seq_offsets: &[],
                fixed_cluster_mass_q: None,
            },
            active_mask,
        )
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s across up to 64 contiguous sequences
    /// starting at `base_seq_idx` restricted to `active_mask`, resolving Range A `MeanResidueMass`
    /// via `cluster_seq_offsets` (`INV-SOA-COL13-SINGLETON`).
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64_masked_with_clusters(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_lens: &[u16],
        base_seq_idx: usize,
        count: usize,
        active_mask: u64,
        cluster_seq_offsets: &[u32],
    ) -> u64 {
        Self::evaluate_chunk64_masked_with_context(
            preds,
            SoaChunk64EvalCtx {
                soa: self,
                seq_lens,
                base_seq_idx,
                n: count.min(64),
                cluster_seq_offsets,
                fixed_cluster_mass_q: None,
            },
            active_mask,
        )
    }

    #[inline]
    fn evaluate_chunk64_masked_with_context(
        preds: &[CompiledBiophysPredicate],
        ctx: SoaChunk64EvalCtx<'_>,
        active_mask: u64,
    ) -> u64 {
        if ctx.n == 0 {
            return 0;
        }
        let valid_mask = if ctx.n == 64 {
            u64::MAX
        } else {
            (1u64 << ctx.n) - 1
        };
        let mut mask = valid_mask & active_mask;
        if mask == 0 {
            return 0;
        }
        for cp in preds {
            mask &= cp.evaluate_soa_chunk64_with_active_mask(ctx, mask);
            if mask == 0 {
                return 0;
            }
        }
        mask
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s for a single sequence `seq_idx`
    /// touching only the referenced `1 B/seq` columns (`INV-CENTROID-ZONE-SHORTCIRCUIT` & `INV-EVAL-MEMBER-HOT-BYTELUT`).
    #[inline]
    #[must_use]
    pub fn evaluate_member(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_idx: usize,
        seq_len: u16,
    ) -> bool {
        let mass_q = if seq_idx >= self.multi_member_seq_end {
            self.columns[BiophysicsColumnId::MeanResidueMass.as_usize()]
                .get(seq_idx - self.multi_member_seq_end)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        self.evaluate_member_with_mass(preds, seq_idx, seq_len, mass_q)
    }

    /// Evaluates a conjunction of [`CompiledBiophysPredicate`]s for a single sequence `seq_idx`
    /// with an explicit `mean_res_mass_q: u8` (`INV-SOA-COL13-SINGLETON`).
    #[inline]
    #[must_use]
    pub fn evaluate_member_with_mass(
        &self,
        preds: &[CompiledBiophysPredicate],
        seq_idx: usize,
        seq_len: u16,
        mean_res_mass_q: u8,
    ) -> bool {
        if seq_idx >= self.num_seqs {
            return false;
        }
        for cp in preds {
            let matched = match &cp.repr {
                CompiledBiophysRepr::ByteLut {
                    lut,
                    single_interval,
                    col_id,
                    ..
                } => {
                    let val = self.columns[col_id.as_usize()][seq_idx];
                    if let Some((lo, hi)) = *single_interval {
                        val.wrapping_sub(lo) <= hi.wrapping_sub(lo)
                    } else {
                        (lut[(val >> 6) as usize] & (1u64 << (val & 63))) != 0
                    }
                }
                CompiledBiophysRepr::MwDecaIntervals(_)
                | CompiledBiophysRepr::CoupledHydro19TrpTyr { .. } => {
                    self.evaluate_member_complex(cp, seq_idx, seq_len, mean_res_mass_q)
                }
            };
            if !matched {
                return false;
            }
        }
        true
    }

    #[inline(never)]
    fn evaluate_member_complex(
        &self,
        cp: &CompiledBiophysPredicate,
        seq_idx: usize,
        seq_len: u16,
        mean_res_mass_q: u8,
    ) -> bool {
        match &cp.repr {
            CompiledBiophysRepr::MwDecaIntervals(ivs) => {
                let mw_deca = member_mw_deca_da(seq_len, mean_res_mass_q);
                ivs.iter().any(|&(lo, hi)| mw_deca >= lo && mw_deca <= hi)
            }
            CompiledBiophysRepr::CoupledHydro19TrpTyr {
                req_biased_by_wy, ..
            } => {
                let (Some(&hydro_b), Some(&wy)) = (
                    self.columns[BiophysicsColumnId::MaxHydropathyWindow19.as_usize()].get(seq_idx),
                    self.columns[BiophysicsColumnId::TrpTyrCount.as_usize()].get(seq_idx),
                ) else {
                    return false;
                };
                hydro_b >= req_biased_by_wy[(wy as usize).min(31)]
            }
            CompiledBiophysRepr::ByteLut { .. } => false,
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum PreboundBytePred<'a> {
    SingleInterval { col: &'a [u8], lo: u8, span: u8 },
    BitLut { col: &'a [u8], lut: [u64; 4] },
}

/// Pre-bound centroid/member biophysics evaluator that resolves `&'a [u8]` column slices once
/// outside hot loops, eliminating per-centroid enum dispatch and 2D column table indexing
/// (`INV-CENTROID-PREBOUND-BIOPHYS-3`).
#[derive(Clone, Debug)]
pub struct CentroidBiophysEvaluator<'a> {
    soa: &'a SoaBiophysView<'a>,
    num_seqs: usize,
    byte_preds: Vec<PreboundBytePred<'a>>,
    complex_preds: Vec<&'a CompiledBiophysPredicate>,
}

impl<'a> CentroidBiophysEvaluator<'a> {
    /// Pre-binds `preds` against the planar columns of `soa`.
    #[inline]
    #[must_use]
    pub fn new(soa: &'a SoaBiophysView<'a>, preds: &'a [CompiledBiophysPredicate]) -> Self {
        let mut byte_preds = Vec::with_capacity(preds.len());
        let mut complex_preds = Vec::new();
        for cp in preds {
            match &cp.repr {
                CompiledBiophysRepr::ByteLut {
                    lut,
                    single_interval,
                    col_id,
                    ..
                } => {
                    let col = soa.column(*col_id);
                    if let Some((lo, hi)) = *single_interval {
                        byte_preds.push(PreboundBytePred::SingleInterval {
                            col,
                            lo,
                            span: hi.wrapping_sub(lo),
                        });
                    } else {
                        byte_preds.push(PreboundBytePred::BitLut { col, lut: *lut });
                    }
                }
                CompiledBiophysRepr::MwDecaIntervals(_)
                | CompiledBiophysRepr::CoupledHydro19TrpTyr { .. } => {
                    complex_preds.push(cp);
                }
            }
        }
        Self {
            soa,
            num_seqs: soa.num_seqs(),
            byte_preds,
            complex_preds,
        }
    }

    /// Returns `true` if no biophysical predicates are active.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.byte_preds.is_empty() && self.complex_preds.is_empty()
    }

    /// Evaluates all pre-bound predicates for sequence `seq_idx` (`seq_len`), short-circuiting
    /// on the first non-matching column.
    #[inline]
    #[must_use]
    pub fn matches(&self, seq_idx: usize, seq_len: u16) -> bool {
        let mass_q = if seq_idx >= self.soa.multi_member_seq_end() {
            self.soa
                .singleton_mean_res_mass_col()
                .get(seq_idx - self.soa.multi_member_seq_end())
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        self.matches_with_mass(seq_idx, seq_len, mass_q)
    }

    /// Evaluates all pre-bound predicates for Range A cluster centroid `c_idx` (`seq_idx`, `seq_len`).
    #[inline]
    #[must_use]
    pub fn matches_cluster_centroid(&self, c_idx: usize, seq_idx: usize, seq_len: u16) -> bool {
        let mass_q = self
            .soa
            .cluster_mean_res_mass_q()
            .get(c_idx)
            .copied()
            .unwrap_or(0);
        self.matches_with_mass(seq_idx, seq_len, mass_q)
    }

    /// Evaluates all pre-bound predicates for sequence `seq_idx` (`seq_len`) with explicit `mean_res_mass_q`.
    #[inline]
    #[must_use]
    pub fn matches_with_mass(&self, seq_idx: usize, seq_len: u16, mean_res_mass_q: u8) -> bool {
        if seq_idx >= self.num_seqs {
            return false;
        }
        for bp in &self.byte_preds {
            match bp {
                PreboundBytePred::SingleInterval { col, lo, span } => {
                    if col[seq_idx].wrapping_sub(*lo) > *span {
                        return false;
                    }
                }
                PreboundBytePred::BitLut { col, lut } => {
                    let val = col[seq_idx];
                    if (lut[(val >> 6) as usize] & (1u64 << (val & 63))) == 0 {
                        return false;
                    }
                }
            }
        }
        if !self.complex_preds.is_empty() {
            return self.matches_complex_slow(seq_idx, seq_len, mean_res_mass_q);
        }
        true
    }

    #[inline(never)]
    fn matches_complex_slow(&self, seq_idx: usize, seq_len: u16, mean_res_mass_q: u8) -> bool {
        for &cp in &self.complex_preds {
            if !self
                .soa
                .evaluate_member_complex(cp, seq_idx, seq_len, mean_res_mass_q)
            {
                return false;
            }
        }
        true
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

    #[test]
    fn test_packed_5bit_with_max_cys_and_luts() {
        for (i, &kd) in KYTE_DOOLITTLE_HYDROPATHY.iter().enumerate() {
            let from_tenths = f32::from(KYTE_DOOLITTLE_TENTHS[i]) / 10.0;
            assert!(
                (from_tenths - kd).abs() < 1e-6,
                "mismatch at residue {i}: {from_tenths} vs {kd}"
            );
        }

        // Sequence with C in word 0, word 1, and in the < 8 residue tail, plus non-canonical X/B
        let s_word0 = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let packed_w0 = crate::packed::pack_residues_5bit(&s_word0);
        assert!(AaComposition::from_packed_5bit_with_max_cys(&packed_w0, 20, 0).is_none());
        assert_eq!(
            AaComposition::from_packed_5bit_with_max_cys(&packed_w0, 20, 1),
            Some(AaComposition::from_residues(&s_word0))
        );

        // Sequence with C only in the tail (pos 17 out of 19) and non-canonical residues B, X, Z
        let s_tail = parse_seq("ADEFGHIKLMNPQRSTVCBX");
        let packed_tail = crate::packed::pack_residues_5bit(&s_tail);
        assert!(AaComposition::from_packed_5bit_with_max_cys(&packed_tail, 20, 0).is_none());
        let comp_tail =
            AaComposition::from_packed_5bit_with_max_cys(&packed_tail, 20, 1).expect("1 cys ok");
        assert_eq!(comp_tail, AaComposition::from_residues(&s_tail));
        assert_eq!(comp_tail.total_len(), 20);
        assert_eq!(comp_tail.canonical_len(), 18);

        // Sequence > 4096 residues to exercise the >= 4096 Shannon entropy fallback path
        let mut giant_seq = Vec::with_capacity(5000);
        for _ in 0..4500 {
            giant_seq.push(Residue::A);
        }
        for _ in 0..500 {
            giant_seq.push(Residue::G);
        }
        let giant_comp = AaComposition::from_residues(&giant_seq);
        let p_a = 4500.0_f32 / 5000.0;
        let p_g = 500.0_f32 / 5000.0;
        let expected_h = -(p_a * p_a.log2() + p_g * p_g.log2());
        assert!(
            (giant_comp.shannon_entropy_bits() - expected_h).abs() < 1e-5,
            "giant entropy = {}, expected = {expected_h}",
            giant_comp.shannon_entropy_bits()
        );
    }

    #[test]
    fn test_raw_seq_biophys_zone_map_and_14_metrics() {
        // Soluble construct vs hydrophobic TM-like construct
        let s1 = parse_seq("ACDEFGHIKLMNPQRSTVWY"); // 20 aa, 1 P, 1 C, 1 W, 1 Y, 4 charged (D,E,K,R) -> FCR=0.20
        let s3 = parse_seq("IIIIIIIIIIIIIIIIIIIVVVVV"); // 24 aa, 19-window all I -> max_hydro_19 = 4.5, 0 C, 0 P, 0 W/Y

        let dto1 = BiophysicsSummaryDto::from_residues(&s1);
        assert_eq!(dto1.pro_count, 1);
        assert!((dto1.fcr - 0.20).abs() < 1e-3);
        assert!(dto1.a280 > 2.5);
        assert!((dto1.max_hydro_19 - max_hydropathy_window_19(&s1)).abs() < 1e-3);

        let comp1 = AaComposition::from_residues(&s1);
        let dto1_via_comp = comp1.to_summary_dto_with_max_hydro_19(max_hydropathy_window_19(&s1));
        assert_eq!(dto1, dto1_via_comp);

        let dto3 = BiophysicsSummaryDto::from_residues(&s3);
        assert_eq!(dto3.pro_count, 0);
        assert!((dto3.fcr - 0.0).abs() < 1e-5);
        assert!((dto3.a280 - 0.0).abs() < 1e-5);
        assert!((dto3.max_hydro_19 - 4.5).abs() < 1e-3);

        // Verify per-residue 19-window profile and O(1) point query parity with max_hydropathy_window_19
        for seq in [&s1, &s3] {
            let prof = compute_hydropathy_window_19_profile(seq);
            assert_eq!(prof.len(), seq.len());
            let mut max_prof = f32::NEG_INFINITY;
            for (idx, &val) in prof.iter().enumerate() {
                let pt = hydropathy_window_19_at(seq, idx);
                assert!(
                    (val - pt).abs() < 1e-6,
                    "profile vs point mismatch at {idx}: {val} vs {pt}"
                );
                if val > max_prof {
                    max_prof = val;
                }
            }
            let expected_max = max_hydropathy_window_19(seq);
            assert!(
                (max_prof - expected_max).abs() < 1e-5,
                "max(profile)={max_prof} != max_hydropathy_window_19={expected_max}"
            );
        }
        assert!(compute_hydropathy_window_19_profile(&[]).is_empty());
        assert!((hydropathy_window_19_at(&[], 0) - 0.0).abs() < 1e-6);

        // Verify per-residue physiological charge at pH 7.4 (with and without terminal contributions)
        assert!(residue_charge_ph74(Residue::K, false, false) > 0.99);
        assert!(residue_charge_ph74(Residue::R, false, false) > 0.99);
        assert!(residue_charge_ph74(Residue::H, false, false) > 0.03);
        assert!(residue_charge_ph74(Residue::D, false, false) < -0.99);
        assert!(residue_charge_ph74(Residue::E, false, false) < -0.99);
        assert!((residue_charge_ph74(Residue::A, false, false) - 0.0).abs() < 1e-6);
        assert!(
            residue_charge_ph74(Residue::A, true, false)
                > residue_charge_ph74(Residue::A, false, false)
        );
        assert!(
            residue_charge_ph74(Residue::A, false, true)
                < residue_charge_ph74(Residue::A, false, false)
        );
    }

    #[test]
    fn test_compiled_biophys_zone_and_member_consistency() {
        let s1 = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let s2 = parse_seq("DEKRDEKRPPWWYYACFGHI");
        let s3 = parse_seq("IIIIIIIIIIIIIIIIIIIVVVVV");

        let b1 = RawSeqBiophys::from_residues(&s1);
        let b2 = RawSeqBiophys::from_residues(&s2);
        let b3 = RawSeqBiophys::from_residues(&s3);
        let entries = [
            RawSeqEntry {
                local_delta_len: 0,
                seq_len: 20,
                pct_id_to_centroid: 100,
                cov_to_centroid: 100,
            },
            RawSeqEntry {
                local_delta_len: 5,
                seq_len: 20,
                pct_id_to_centroid: 85,
                cov_to_centroid: 100,
            },
            RawSeqEntry {
                local_delta_len: 8,
                seq_len: 24,
                pct_id_to_centroid: 70,
                cov_to_centroid: 100,
            },
        ];
        let members = [b1, b2, b3];
        let zone = ClusterBiophysZone::from_members(&s1, &members, &entries);

        // Verify relational envelope soundness across all 14 metrics:
        let test_preds = [
            (
                BiophysicsMetric::IsoelectricPoint,
                CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |v| {
                    (4.0..=10.0).contains(&v)
                }),
            ),
            (
                BiophysicsMetric::CysCount,
                CompiledBiophysPredicate::from_predicate(BiophysicsMetric::CysCount, |v| {
                    (v - 1.0).abs() < 1e-4
                }),
            ),
            (
                BiophysicsMetric::ProCount,
                CompiledBiophysPredicate::from_predicate(BiophysicsMetric::ProCount, |v| v >= 1.0),
            ),
            (
                BiophysicsMetric::ProCount,
                CompiledBiophysPredicate::from_predicate(BiophysicsMetric::ProCount, |v| v <= 5.0),
            ),
            (
                BiophysicsMetric::ProCount,
                CompiledBiophysPredicate::from_predicate(BiophysicsMetric::ProCount, |v| v >= 10.0),
            ),
            (
                BiophysicsMetric::Uv280Extinction,
                CompiledBiophysPredicate::from_predicate(BiophysicsMetric::Uv280Extinction, |v| {
                    v >= 0.5
                }),
            ),
            (
                BiophysicsMetric::FractionChargedResidues,
                CompiledBiophysPredicate::from_predicate(
                    BiophysicsMetric::FractionChargedResidues,
                    |v| v >= 0.15,
                ),
            ),
            (
                BiophysicsMetric::MaxHydropathyWindow19,
                CompiledBiophysPredicate::from_predicate(
                    BiophysicsMetric::MaxHydropathyWindow19,
                    |v| v < 1.6,
                ),
            ),
            (
                BiophysicsMetric::MolecularWeightDa,
                CompiledBiophysPredicate::from_predicate(
                    BiophysicsMetric::MolecularWeightDa,
                    |v| (1500.0..=3500.0).contains(&v),
                ),
            ),
        ];

        for (_m, pred) in &test_preds {
            let zm = pred.evaluate_zone(&zone);
            let matched_count = members
                .iter()
                .zip(entries.iter())
                .filter(|(raw, e)| pred.evaluate_member(raw, e.seq_len, zone.mean_res_mass_q))
                .count();
            match zm {
                ZoneMatch::AllMatch => assert_eq!(matched_count, members.len()),
                ZoneMatch::NoneMatch => assert_eq!(matched_count, 0),
                ZoneMatch::SomeMayMatch => {
                    assert!(matched_count > 0 && matched_count < members.len());
                }
            }
        }
    }

    #[test]
    fn test_canonical_and_non_canonical_sliding_window_parity() {
        let canonical = parse_seq("MKTIIALSYIFCLVFADYKDDDDKACDEFGHIKLMNPQRSTVWY");
        let with_x_early = parse_seq("MKTIIXALSYIFCLVFADYKDDDDKACDEFGHIKLMNPQRSTVWY");
        let with_x_late = parse_seq("MKTIIALSYIFCLVFADYKDDDDKXACDEFGHIKLMNPQRSTVWY");
        assert!(
            (max_hydropathy_window_19(&canonical) - max_hydropathy_window_19(&with_x_early)).abs()
                < 1e-6
        );
        assert!(
            (max_hydropathy_window_19(&canonical) - max_hydropathy_window_19(&with_x_late)).abs()
                < 1e-6
        );
        let b_canon = RawSeqBiophys::from_residues(&canonical);
        let b_early = RawSeqBiophys::from_residues(&with_x_early);
        let b_late = RawSeqBiophys::from_residues(&with_x_late);
        assert_eq!(b_canon.max_hydro_19_q, b_early.max_hydro_19_q);
        assert_eq!(b_canon.max_hydro_19_q, b_late.max_hydro_19_q);
        assert_eq!(b_canon.pi_q, b_early.pi_q);
        assert_eq!(b_canon.gravy_q, b_early.gravy_q);
    }

    #[test]
    fn test_member_mw_deca_da_lut_and_inline_round_bit_identity() {
        for q in 0..=u8::MAX {
            let mean_mass = 57.0 + (f32::from(q) / 1.95);
            for seq_len in [
                0u16,
                1,
                2,
                15,
                64,
                127,
                255,
                512,
                1024,
                4096,
                16384,
                u16::MAX,
            ] {
                let expected = if seq_len == 0 {
                    0u16
                } else {
                    let mw = TERMINAL_WATER_MASS_DA + f32::from(seq_len) * mean_mass;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "clamped to [0.0, 65535.0] in reference test"
                    )]
                    {
                        (mw * 0.1).round().clamp(0.0, f32::from(u16::MAX)) as u16
                    }
                };
                assert_eq!(member_mw_deca_da(seq_len, q), expected);
            }
        }
    }

    #[test]
    fn test_cluster_biophys_zone_bounds_and_contains_member() {
        let min_raw = RawSeqBiophys {
            pi_q: 11,
            gravy_q: -42,
            charge_q: -17,
            entropy_q: 88,
            ai_q: 33,
            cys: 2,
            pro: 4,
            trp_tyr: 3,
            aromatic_pct_q: 19,
            fcr_q: 27,
            a280_q: 54,
            max_hydro_19_q: -9,
        };
        let max_raw = RawSeqBiophys {
            pi_q: 211,
            gravy_q: 64,
            charge_q: 35,
            entropy_q: 199,
            ai_q: 144,
            cys: 12,
            pro: 18,
            trp_tyr: 15,
            aromatic_pct_q: 95,
            fcr_q: 110,
            a280_q: 180,
            max_hydro_19_q: 72,
        };
        let zone = ClusterBiophysZone::from_bounds(&min_raw, &max_raw, 7, 43, 1200, 4800, 105);
        assert_eq!(
            zone.min_cols[BiophysicsColumnId::IsoelectricPoint.as_usize()],
            11
        );
        assert_eq!(
            zone.max_cols[BiophysicsColumnId::IsoelectricPoint.as_usize()],
            211
        );
        assert_eq!(
            zone.min_cols[BiophysicsColumnId::Gravy.as_usize()],
            i8_to_u8_biased(-42)
        );
        assert_eq!(
            zone.max_cols[BiophysicsColumnId::Gravy.as_usize()],
            i8_to_u8_biased(64)
        );
        assert_eq!(zone.min_cols[BiophysicsColumnId::CysPct.as_usize()], 7);
        assert_eq!(zone.max_cols[BiophysicsColumnId::CysPct.as_usize()], 43);
    }

    #[test]
    fn test_soa_biophys_evaluate_chunk64_masked_parity() {
        use crate::types::RawBiophysColumnDesc;

        let num_seqs = 64usize;
        let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
        let col_stride = 64usize;
        let total_len = hdr_len + BiophysicsColumnId::COUNT * col_stride;
        let mut aligned = vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
        let _: &[RawSoaBiophysHeader] = &aligned;
        let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
        let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
        for (i, desc) in columns.iter_mut().enumerate() {
            desc.column_id = u8::try_from(i).expect("fits");
            desc.offset = (hdr_len + i * col_stride) as u64;
            desc.byte_len = u32::try_from(num_seqs).expect("fits");
        }
        let hdr = RawSoaBiophysHeader {
            magic: PVSOA_BIOPHYS_MAGIC,
            num_seqs: num_seqs as u64,
            num_multi_clusters: 0,
            zones_offset: total_len as u64,
            columns,
        };
        buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

        // Populate IsoelectricPoint (col 0) and MeanResidueMass (col 13)
        let pi_off = hdr_len;
        let mass_off = hdr_len + (BiophysicsColumnId::MeanResidueMass as usize) * col_stride;
        let mut seq_lens = vec![0u16; num_seqs];
        for k in 0..num_seqs {
            buf[pi_off + k] = u8::try_from((k * 3) % 256).expect("fits");
            buf[mass_off + k] = u8::try_from((k * 5) % 256).expect("fits");
            seq_lens[k] = u16::try_from(80 + k * 4).expect("fits");
        }

        let soa = SoaBiophysView::from_bytes(buf, num_seqs, 0).expect("valid SoaBiophysView");
        let preds = [
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |pi| {
                (4.0..=9.0).contains(&pi)
            }),
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |mw| {
                (12_000.0..=28_000.0).contains(&mw)
            }),
        ];

        let unmasked = soa.evaluate_chunk64(&preds, &seq_lens, 0, num_seqs);
        for active_mask in [
            0u64,
            u64::MAX,
            0x5555_5555_5555_5555,
            0x0000_FFFF_00FF_0F0F,
            1u64 << 37,
        ] {
            let masked = soa.evaluate_chunk64_masked(&preds, &seq_lens, 0, num_seqs, active_mask);
            assert_eq!(masked, unmasked & active_mask);
        }

        let dto = BiophysicsSummaryDto::from_soa_quantized(&soa, 0, seq_lens[0])
            .expect("in-bounds seq_idx");
        assert!((dto.pi - 2.0).abs() < 1e-5);
        assert!(dto.mw_da > 0.0);
        assert!(BiophysicsSummaryDto::from_soa_quantized(&soa, num_seqs, 100).is_none());
        let empty_dto = BiophysicsSummaryDto::from_soa_quantized(&soa, 0, 0).expect("empty seq");
        assert!((empty_dto.pi - 7.0).abs() < 1e-5);
        assert!(empty_dto.mw_da.abs() < 1e-5);
    }

    #[test]
    fn test_eval_terminal_biophysics_packed_and_subwindow_parity_all_bit_alignments() {
        use crate::packed::pack_residues_5bit;

        let empty = eval_terminal_biophysics_packed(&[], 0, TerminusKind::NTerm, 24);
        assert_eq!(empty, TerminalBiophysMetrics::default());

        let mut seq = Vec::with_capacity(140);
        for i in 0..140usize {
            let code = u8::try_from((i * 7 + 3) % 21).expect("0..21 fits in u8");
            seq.push(Residue::from_u8(code).expect("valid residue"));
        }

        for len in 1..=140usize {
            let sub_seq = &seq[..len];
            let packed = pack_residues_5bit(sub_seq);
            for w in [8u8, 9, 13, 16, 19, 24, 31, 32, 47, 64] {
                for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
                    let from_packed = eval_terminal_biophysics_packed(&packed, len, terminus, w);
                    let from_res = eval_terminal_biophysics_residues(sub_seq, terminus, w);
                    assert_eq!(
                        from_packed.gravy.to_bits(),
                        from_res.gravy.to_bits(),
                        "gravy bit mismatch at len={len}, w={w}, terminus={terminus:?}"
                    );
                    assert_eq!(
                        from_packed.net_charge_ph7.to_bits(),
                        from_res.net_charge_ph7.to_bits(),
                        "charge bit mismatch at len={len}, w={w}, terminus={terminus:?}"
                    );
                }
            }
        }

        // Verify PackedSubwindowSlice across arbitrary sub-chain offsets (`start_0based in 0..16`)
        let full_packed = pack_residues_5bit(&seq);
        for start in 0..16usize {
            for slice_len in [1usize, 7, 8, 15, 24, 37, 64, 95] {
                if start + slice_len > seq.len() {
                    continue;
                }
                let slice_res = &seq[start..start + slice_len];
                for w in [8u8, 16, 24, 40, 64] {
                    for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
                        let got = eval_terminal_biophysics_subwindow(
                            PackedSubwindowSlice {
                                packed_seq: &full_packed,
                                chain_len: seq.len(),
                                start_0based: start,
                                slice_len,
                            },
                            terminus,
                            w,
                        );
                        let expected = eval_terminal_biophysics_residues(slice_res, terminus, w);
                        assert_eq!(got.gravy.to_bits(), expected.gravy.to_bits());
                        assert_eq!(
                            got.net_charge_ph7.to_bits(),
                            expected.net_charge_ph7.to_bits()
                        );
                    }
                }
            }
        }

        // Verify whole-chain equivalence when W >= L on a purely canonical sequence
        let canon_seq: Vec<Residue> = b"MKKLLFAIPLVVPFYSHSTMEVKDDEERRK"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let canon_packed = pack_residues_5bit(&canon_seq);
        let comp = AaComposition::from_residues(&canon_seq);
        for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
            let full_win =
                eval_terminal_biophysics_packed(&canon_packed, canon_seq.len(), terminus, 64);
            assert!((full_win.gravy - comp.gravy()).abs() < 1e-6);
            assert!((full_win.net_charge_ph7 - comp.net_charge_ph74()).abs() < 1e-5);
        }
    }

    #[test]
    fn test_guruprasad_1990_dipeptide_instability_anagram_sensitivity_and_18x_1i_hydropathy() {
        use crate::packed::pack_residues_5bit;

        // Two anagrams with identical amino acid composition (5 M, 5 H, 5 G, 5 A) but distinct dipeptide orderings:
        // `anagram_unstable` alternates M-H (DIWV[M][H] = 58.28) and G-A (DIWV[G][A] = -7.49),
        // while `anagram_grouped` groups MMMMMHHHHHGGGGGAAAAA.
        let anagram_unstable = parse_seq("MHMHMHMHMHGAGAGAGAGA");
        let anagram_grouped = parse_seq("MMMMMHHHHHGGGGGAAAAA");
        let comp_u = AaComposition::from_residues(&anagram_unstable);
        let comp_g = AaComposition::from_residues(&anagram_grouped);
        assert_eq!(comp_u, comp_g);
        assert!((comp_u.instability_index() - comp_g.instability_index()).abs() < 1e-6);

        let ii_unstable = instability_index_residues(&anagram_unstable);
        let ii_grouped = instability_index_residues(&anagram_grouped);
        assert!(
            (ii_unstable - ii_grouped).abs() > 10.0,
            "Anagrams with distinct dipeptide orderings must produce distinct Guruprasad instability indices: {ii_unstable} vs {ii_grouped}"
        );

        let packed_u = pack_residues_5bit(&anagram_unstable);
        let packed_g = pack_residues_5bit(&anagram_grouped);
        assert!(
            (instability_index_packed_5bit(&packed_u, anagram_unstable.len()) - ii_unstable).abs()
                < 1e-5
        );
        assert!(
            (instability_index_packed_5bit(&packed_g, anagram_grouped.len()) - ii_grouped).abs()
                < 1e-5
        );

        // 18-X + 1-I window (length 19) must divide by 190.0 (yielding 4.5 / 19.0) rather than 4.5.
        let win_18x_1i = parse_seq("XXXXXXXXXIXXXXXXXXX");
        assert_eq!(win_18x_1i.len(), 19);
        let h_at = hydropathy_window_19_at(&win_18x_1i, 9);
        let expected = 4.5_f32 / 19.0_f32;
        assert!(
            (h_at - expected).abs() < 1e-6,
            "Expected 18-X + 1-I window hydropathy to be 4.5 / 19.0 ({expected}), got {h_at}"
        );
        let prof = compute_hydropathy_window_19_profile(&win_18x_1i);
        assert_eq!(prof.len(), 19);
        for &v in &prof {
            assert!((v - expected).abs() < 1e-6);
        }
    }
}
