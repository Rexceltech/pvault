//! Zero-Allocation 1D Protein Biophysical Property Algebra (`pvault_core::biophysics`).
//!
//! Computes exact sequence-level biophysical metrics directly from a 48-byte stack-allocated
//! [`AaComposition`] (`[u16; 20]` canonical amino acid counts + `U`/`O`/non-canonical counts +
//! 1-byte niche `n_term`/`c_term` terminal residues for `ExPASy` Bjellqvist 1993/1994 titration):
//! - Isoelectric point (`pI`) via 12-step Henderson-Hasselbalch bisection ($\pm 0.0017\,\text{pH}$)
//! - Net electrostatic charge at physiological $\text{pH } 7.4$ (precomputed partial-charge dot product)
//! - Kyte-Doolittle (1982) Grand Average of Hydropathy (`GRAVY`)
//! - Cysteine count (`cys`) and percentage (`cys_pct`)
//! - Aromatic residue percentage (`F + W + Y`, `aromatic_pct`)
//! - Tryptophan + Tyrosine count (`W + Y`, `trp_tyr` for $\text{UV}_{280}$ extinction)
//! - 1D amino acid Shannon composition entropy in bits (`seq_entropy`, $0.0..=4.322$)
//! - Molecular weight in Daltons (`mw_da`, IUPAC average isotopic residue masses + terminal $\text{H}_2\text{O}$)
//! - Ikai (1980) Aliphatic Index (`aliphatic_index`, thermostability proxy in $[0.0, 390.0]$)

use crate::simd::{
    eval_u8_coupled_lut32_ge_mask64, eval_u8_coupled_lut32_ge_mask64_exact, eval_u8_lut_mask64,
    eval_u8_range_mask64, packed_8x_5bit_has_lane_eq,
};
pub use crate::simd::{
    eval_u8_range_mask16_exact, eval_u8_range_mask64_exact, eval_u16_range_mask16_exact,
    eval_u16_range_mask64, eval_u16_range_mask64_exact,
};
use crate::types::{
    BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, PVSOA_BIOPHYS_MAGIC, RawSeqBiophys,
    RawSeqEntry, RawSoaBiophysHeader, Residue, ZoneMatch,
};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

/// Standard IUPAC average isotopic amino acid residue masses in Daltons indexed by canonical `Residue` (`0..20`, `A..=Y`),
/// derived directly from the atomic-formula SSOT in [`exact_mass`] (`INV-W7-6`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Canonical amino acid average residue masses are in [57.0, 187.0] Da, exact to <= 1e-5 Da in f32"
)]
pub const RESIDUE_AVERAGE_MASS_DA: [f32; 20] = {
    let mut out = [0.0_f32; 20];
    let mut i = 0usize;
    while i < 20 {
        out[i] = exact_mass::CANONICAL_RESIDUE_AVERAGE_MASS_F64[i] as f32;
        i += 1;
    }
    out
};

/// Exact IUPAC average mass of terminal water ($\text{H}_2\text{O}$) in Daltons added to non-empty polypeptides,
/// derived from the atomic-formula SSOT in [`exact_mass`] (`INV-W7-6`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Terminal H2O average mass (18.01528 Da) fits cleanly in finite f32"
)]
pub const TERMINAL_WATER_MASS_DA: f32 = exact_mass::TERMINAL_WATER_AVERAGE_MASS_F64 as f32;
pub(super) const NON_CANONICAL_RESIDUE_MASS_DA: f32 = 110.0;
/// Exact IUPAC average residue mass for Selenocysteine (`U`, `C3H5NOSe` = `150.0498 Da`),
/// derived from [`exact_mass::SELENOCYSTEINE_AVERAGE_MASS_F64`] (`INV-W7-6`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Selenocysteine average residue mass (~150.0498 Da) fits cleanly in finite f32"
)]
pub const SELENOCYSTEINE_RESIDUE_MASS_DA: f32 = exact_mass::SELENOCYSTEINE_AVERAGE_MASS_F64 as f32;
/// Exact IUPAC average residue mass for Pyrrolysine (`O`, `C12H19N3O2` = `237.30176 Da`),
/// derived from [`exact_mass::PYRROLYSINE_AVERAGE_MASS_F64`] (`INV-W7-6`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Pyrrolysine average residue mass (~237.30176 Da) fits cleanly in finite f32"
)]
pub const PYRROLYSINE_RESIDUE_MASS_DA: f32 = exact_mass::PYRROLYSINE_AVERAGE_MASS_F64 as f32;
/// Minimum possible IUPAC average residue mass in Daltons across all canonical and non-canonical residues (Glycine `G`).
pub const MIN_RESIDUE_MASS_DA: f32 = RESIDUE_AVERAGE_MASS_DA[5];
/// Maximum possible IUPAC average residue mass in Daltons across all canonical and non-canonical residues (Pyrrolysine `O`).
pub const MAX_RESIDUE_MASS_DA: f32 = PYRROLYSINE_RESIDUE_MASS_DA;
/// Conservative upper bound in Daltons on any valid sequence up to `u16::MAX` (`65,535` aa),
/// strictly `>= TERMINAL_WATER_MASS_DA + (u16::MAX as f32) * MAX_RESIDUE_MASS_DA` (`15,551,589.6 Da`)
/// and `< 2^24` (`16,777,216.0`, exact in IEEE-754 `f32`, `INV-PYL-MW-SOUNDNESS-7`).
pub const MAX_SEQ_MW_DA: f32 = 16_000_000.0;

const _: () = {
    let mut i = 0usize;
    while i < RESIDUE_AVERAGE_MASS_DA.len() {
        let m = RESIDUE_AVERAGE_MASS_DA[i];
        let m_f64 = exact_mass::CANONICAL_RESIDUE_AVERAGE_MASS_F64[i];
        let diff = (m as f64) - m_f64;
        assert!(diff > -1e-4 && diff < 1e-4);
        assert!(m >= MIN_RESIDUE_MASS_DA);
        assert!(m <= MAX_RESIDUE_MASS_DA);
        assert!((RESIDUE_MASS_TENTHS_FLOOR[i] as f64) <= m_f64 * 10.0);
        assert!(m_f64 * 10.0 <= (RESIDUE_MASS_TENTHS_CEIL[i] as f64));
        i += 1;
    }
    let u_diff =
        (SELENOCYSTEINE_RESIDUE_MASS_DA as f64) - exact_mass::SELENOCYSTEINE_AVERAGE_MASS_F64;
    assert!(u_diff > -1e-4 && u_diff < 1e-4);
    let o_diff = (PYRROLYSINE_RESIDUE_MASS_DA as f64) - exact_mass::PYRROLYSINE_AVERAGE_MASS_F64;
    assert!(o_diff > -1e-4 && o_diff < 1e-4);
    let w_diff = (TERMINAL_WATER_MASS_DA as f64) - exact_mass::TERMINAL_WATER_AVERAGE_MASS_F64;
    assert!(w_diff > -1e-4 && w_diff < 1e-4);
    assert!(
        (RESIDUE_MASS_TENTHS_FLOOR[23] as f64)
            <= exact_mass::SELENOCYSTEINE_AVERAGE_MASS_F64 * 10.0
    );
    assert!(
        exact_mass::SELENOCYSTEINE_AVERAGE_MASS_F64 * 10.0 <= (RESIDUE_MASS_TENTHS_CEIL[23] as f64)
    );
    assert!(
        (RESIDUE_MASS_TENTHS_FLOOR[24] as f64) <= exact_mass::PYRROLYSINE_AVERAGE_MASS_F64 * 10.0
    );
    assert!(
        exact_mass::PYRROLYSINE_AVERAGE_MASS_F64 * 10.0 <= (RESIDUE_MASS_TENTHS_CEIL[24] as f64)
    );
    assert!(NON_CANONICAL_RESIDUE_MASS_DA >= MIN_RESIDUE_MASS_DA);
    assert!(NON_CANONICAL_RESIDUE_MASS_DA <= MAX_RESIDUE_MASS_DA);
    assert!(SELENOCYSTEINE_RESIDUE_MASS_DA >= MIN_RESIDUE_MASS_DA);
    assert!(SELENOCYSTEINE_RESIDUE_MASS_DA <= MAX_RESIDUE_MASS_DA);
    assert!(PYRROLYSINE_RESIDUE_MASS_DA >= MIN_RESIDUE_MASS_DA);
    assert!(PYRROLYSINE_RESIDUE_MASS_DA <= MAX_RESIDUE_MASS_DA);
    assert!(MAX_SEQ_MW_DA >= TERMINAL_WATER_MASS_DA + 65_535.0_f32 * MAX_RESIDUE_MASS_DA);
    assert!(MAX_SEQ_MW_DA < 16_777_216.0_f32);
};

/// Directed lower-bound average residue mass in tenths of a Dalton (`floor(mass_da * 10)`) indexed
/// by `Residue` (`0..26`, `A..=Y` from `RESIDUE_AVERAGE_MASS_DA`, non-canonical `20..26` = `1100`
/// preserving zero-reingest soundness for legacy on-disk `.pvault` `U = 110 Da` rows).
pub const RESIDUE_MASS_TENTHS_FLOOR: [u32; Residue::COUNT] = [
    710,  // A (71.0788)
    1031, // C (103.1388)
    1150, // D (115.0886)
    1291, // E (129.1155)
    1471, // F (147.1766)
    570,  // G (57.0519)
    1371, // H (137.1411)
    1131, // I (113.1594)
    1281, // K (128.1741)
    1131, // L (113.1594)
    1311, // M (131.1926)
    1141, // N (114.1038)
    971,  // P (97.1167)
    1281, // Q (128.1307)
    1561, // R (156.1875)
    870,  // S (87.0782)
    1011, // T (101.1051)
    991,  // V (99.1326)
    1862, // W (186.2132)
    1631, // Y (163.176)
    1100, // B
    1100, // Z
    1100, // J
    1100, // U (legacy 110.0 Da floor preserves zero-reingest soundness)
    1100, // O
    1100, // X
];

/// Directed upper-bound average residue mass in tenths of a Dalton (`ceil(mass_da * 10)`) indexed
/// by `Residue` (`0..26`, `A..=Y` from `RESIDUE_AVERAGE_MASS_DA`, `U = 1501` for `150.035 Da`,
/// other non-canonical `20..26` = `1100`).
pub const RESIDUE_MASS_TENTHS_CEIL: [u32; Residue::COUNT] = [
    711,  // A
    1032, // C
    1151, // D
    1292, // E
    1472, // F
    571,  // G
    1372, // H
    1132, // I
    1282, // K
    1132, // L
    1312, // M
    1142, // N
    972,  // P
    1282, // Q
    1562, // R
    871,  // S
    1012, // T
    992,  // V
    1863, // W
    1632, // Y
    1100, // B
    1100, // Z
    1100, // J
    1501, // U (150.0498 Da exact Selenocysteine residue mass)
    2374, // O (237.30176 Da exact Pyrrolysine residue mass; strictly sound for legacy 237.298 Da too)
    1100, // X
];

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
pub(super) const KYTE_DOOLITTLE_TENTHS_32: [i16; 32] = [
    18, 25, -35, -35, 28, -4, -32, 45, -39, 38, 19, -35, -16, -35, -45, -8, -7, 42, -9, -13, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Glycine-zero-shifted Black & Mould (*Anal. Biochem.* 1991) physiological amino acid sidechain
/// hydrophobicity scale (`h_bm - 0.501` in `[-0.501, +0.499]`, `Gly = 0.000`),
/// canonical for Spatial Aggregation Propensity (`SAP-8Å`, Chennamsetty et al., *PNAS* 2009),
/// indexed by canonical [`Residue`] (`0..20`, `A..=Y`).
pub const BLACK_MOULD_SHIFTED_HYDROPHOBICITY: [f32; 20] = [
    0.115,  // A (0)
    0.179,  // C (1)
    -0.473, // D (2)
    -0.458, // E (3)
    0.499,  // F (4)
    0.000,  // G (5)
    -0.336, // H (6)
    0.442,  // I (7)
    -0.218, // K (8)
    0.442,  // L (9)
    0.237,  // M (10)
    -0.265, // N (11)
    0.210,  // P (12)
    -0.250, // Q (13)
    -0.501, // R (14)
    -0.142, // S (15)
    -0.051, // T (16)
    0.324,  // V (17)
    0.377,  // W (18)
    0.379,  // Y (19)
];

/// Returns `true` iff `res` belongs to the closed nonpolar/aromatic sidechain set
/// `{Phe, Ile, Trp, Tyr, Leu, Val, Met, Cys}` eligible to nucleate a `SAP-8Å` hydrophobic patch
/// (excluding `Pro`, `Ala`, `Gly`, and polar/charged residues).
#[inline]
#[must_use]
pub const fn is_sap_hydrophobic_patch_center(res: Residue) -> bool {
    matches!(
        res,
        Residue::F
            | Residue::I
            | Residue::W
            | Residue::Y
            | Residue::L
            | Residue::V
            | Residue::M
            | Residue::C
    )
}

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

pub(super) const C_LOG2_C_LUT_LEN: usize = 4096;

/// L1-resident (`16 KiB`) lookup table of `c * log2(c)` for `c in 0..4096`, computed in `f64`
/// and rounded to `f32` to eliminate per-amino-acid `f32::log2` calls in [`AaComposition::shannon_entropy_bits`].
static C_LOG2_C_LUT: LazyLock<[f32; C_LOG2_C_LUT_LEN]> = LazyLock::new(|| {
    core::array::from_fn(|c| {
        if c <= 1 {
            0.0
        } else {
            #[expect(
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

// ExPASy ProtParam / Bjellqvist et al. (1993, 1994) residue-specific terminal & sidechain pKa constants
// + Huber & Criddle (1967) Selenocysteine pKa = 5.20 (`BjellqvistPi-v2`):
// N-term: Default = 7.50, Met = 7.00, Gly = 7.50, Ala = 7.59, Ser = 6.93, Thr = 6.82, Pro = 8.36, Val = 7.44, Glu = 7.70
// C-term: Default = 3.55, Asp = 4.55, Glu = 4.75
// Sidechains: Asp = 4.05, Glu = 4.45, Sec(U) = 5.20, His = 5.98, Cys = 9.00, Tyr = 10.00, Lys = 10.00, Arg = 12.00
pub(super) const N_TERM_PKA_COUNT: usize = 9;
pub(super) const C_TERM_PKA_COUNT: usize = 3;

pub(super) const PKA_N_TERM_DEFAULT: f32 = 7.50;
pub(super) const PKA_C_TERM_DEFAULT: f32 = 3.55;

/// Bjellqvist (1993, 1994) / `ExPASy` `ProtParam` N-terminal `pKa` table indexed by [`n_term_pka_slot`]:
/// `[Default (7.50), Met (7.00), Gly (7.50), Ala (7.59), Ser (6.93), Thr (6.82), Pro (8.36), Val (7.44), Glu (7.70)]`.
pub(super) const PKA_N_TERM_LUT: [f32; N_TERM_PKA_COUNT] = [
    PKA_N_TERM_DEFAULT, // 0: Default
    7.00,               // 1: Met
    7.50,               // 2: Gly
    7.59,               // 3: Ala
    6.93,               // 4: Ser
    6.82,               // 5: Thr (global minimum N-term pKa)
    8.36,               // 6: Pro (global maximum N-term pKa)
    7.44,               // 7: Val
    7.70,               // 8: Glu
];

/// Exact `f64` Bjellqvist (1993, 1994) N-terminal `pKa` table indexed by [`n_term_pka_slot`].
pub(super) const PKA_N_TERM_F64_LUT: [f64; N_TERM_PKA_COUNT] =
    [7.50, 7.00, 7.50, 7.59, 6.93, 6.82, 8.36, 7.44, 7.70];

/// Bjellqvist (1993, 1994) / `ExPASy` `ProtParam` C-terminal `pKa` table indexed by [`c_term_pka_slot`]:
/// `[Default (3.55), Asp (4.55), Glu (4.75)]`.
pub(super) const PKA_C_TERM_LUT: [f32; C_TERM_PKA_COUNT] = [
    PKA_C_TERM_DEFAULT, // 0: Default (global minimum C-term pKa, most negative charge)
    4.55,               // 1: Asp
    4.75,               // 2: Glu (global maximum C-term pKa, least negative charge)
];

/// Exact `f64` Bjellqvist (1993, 1994) C-terminal `pKa` table indexed by [`c_term_pka_slot`].
pub(super) const PKA_C_TERM_F64_LUT: [f64; C_TERM_PKA_COUNT] = [3.55, 4.55, 4.75];

/// Maps an optional N-terminal residue to its closed `0..9` Bjellqvist (1993, 1994) N-term `pKa` slot.
///
/// Using an explicit `match` lets LLVM statically prove `slot <= 8` at every `p_n_term[slot]`
/// index site, eliminating runtime bounds-check branches in `PiCutPoint::is_net_charge_positive_counts`.
#[inline]
#[must_use]
pub(super) const fn n_term_pka_slot(res: Option<Residue>) -> usize {
    match res {
        Some(Residue::M) => 1,
        Some(Residue::G) => 2,
        Some(Residue::A) => 3,
        Some(Residue::S) => 4,
        Some(Residue::T) => 5,
        Some(Residue::P) => 6,
        Some(Residue::V) => 7,
        Some(Residue::E) => 8,
        _ => 0,
    }
}

/// Maps an optional C-terminal residue to its closed `0..3` Bjellqvist (1993, 1994) C-term `pKa` slot.
#[inline]
#[must_use]
pub(super) const fn c_term_pka_slot(res: Option<Residue>) -> usize {
    match res {
        Some(Residue::D) => 1,
        Some(Residue::E) => 2,
        _ => 0,
    }
}

/// Returns the Bjellqvist (1993, 1994) / `ExPASy` `ProtParam` N-terminal `pKa` for `res`
/// (`7.50` default for unspecified/other/ambiguous residues).
#[inline]
#[must_use]
pub const fn pka_n_term(res: Option<Residue>) -> f32 {
    PKA_N_TERM_LUT[n_term_pka_slot(res)]
}

/// Returns the Bjellqvist (1993, 1994) / `ExPASy` `ProtParam` C-terminal `pKa` for `res`
/// (`3.55` default for unspecified/other/ambiguous residues).
#[inline]
#[must_use]
pub const fn pka_c_term(res: Option<Residue>) -> f32 {
    PKA_C_TERM_LUT[c_term_pka_slot(res)]
}

pub(super) const PKA_ASP: f32 = 4.05;
pub(super) const PKA_GLU: f32 = 4.45;
pub(super) const PKA_SEC: f32 = 5.20;
pub(super) const PKA_HIS: f32 = 5.98;
pub(super) const PKA_CYS: f32 = 9.00;
pub(super) const PKA_TYR: f32 = 10.00;
pub(super) const PKA_LYS: f32 = 10.00;
pub(super) const PKA_ARG: f32 = 12.00;

// Precomputed Henderson-Hasselbalch partial charges at physiological pH 7.4 (exact f64 -> f32):
// Positive group: +1 / (1 + 10^(7.4 - pKa))
// Negative group: -1 / (1 + 10^(pKa - 7.4))
pub(super) const Q74_N_TERM_LUT: [f32; N_TERM_PKA_COUNT] = [
    0.557_311_65, // 0: Default (pKa 7.50)
    0.284_747_24, // 1: Met     (pKa 7.00)
    0.557_311_65, // 2: Gly     (pKa 7.50)
    0.607_661_07, // 3: Ala     (pKa 7.59)
    0.253_087_07, // 4: Ser     (pKa 6.93)
    0.208_251_16, // 5: Thr     (pKa 6.82, global minimum)
    0.901_186_8,  // 6: Pro     (pKa 8.36, global maximum)
    0.523_009_6,  // 7: Val     (pKa 7.44)
    0.666_139_4,  // 8: Glu     (pKa 7.70)
];

pub(super) const Q74_C_TERM_LUT: [f32; C_TERM_PKA_COUNT] = [
    -0.999_858_74, // 0: Default (pKa 3.55, global minimum / most negative)
    -0.998_589_46, // 1: Asp     (pKa 4.55)
    -0.997_766_26, // 2: Glu     (pKa 4.75, global maximum / least negative)
];

/// Default N-terminal partial charge at $\text{pH } 7.4$ (`pKa = 7.50`, non-special residues).
pub const Q74_N_TERM: f32 = Q74_N_TERM_LUT[0];
/// Minimum possible N-terminal partial charge at $\text{pH } 7.4$ (`Thr`, `pKa = 6.82`).
pub const Q74_N_TERM_MIN: f32 = Q74_N_TERM_LUT[5];
/// Maximum possible N-terminal partial charge at $\text{pH } 7.4$ (`Pro`, `pKa = 8.36`).
pub const Q74_N_TERM_MAX: f32 = Q74_N_TERM_LUT[6];
/// Default (and global minimum / most negative) C-terminal partial charge at $\text{pH } 7.4$ (`pKa = 3.55`).
pub const Q74_C_TERM: f32 = Q74_C_TERM_LUT[0];
/// Minimum (most negative) possible C-terminal partial charge at $\text{pH } 7.4$ (`Default`, `pKa = 3.55`).
pub const Q74_C_TERM_MIN: f32 = Q74_C_TERM_LUT[0];
/// Maximum (least negative) possible C-terminal partial charge at $\text{pH } 7.4$ (`Glu`, `pKa = 4.75`).
pub const Q74_C_TERM_MAX: f32 = Q74_C_TERM_LUT[2];

/// Returns the Bjellqvist (1993, 1994) N-terminal backbone partial charge at $\text{pH } 7.4$ for `res`.
#[inline]
#[must_use]
pub const fn q74_n_term(res: Option<Residue>) -> f32 {
    Q74_N_TERM_LUT[n_term_pka_slot(res)]
}

/// Returns the Bjellqvist (1993, 1994) C-terminal backbone partial charge at $\text{pH } 7.4$ for `res`.
#[inline]
#[must_use]
pub const fn q74_c_term(res: Option<Residue>) -> f32 {
    Q74_C_TERM_LUT[c_term_pka_slot(res)]
}

pub const Q74_LYS: f32 = 0.997_494_4; // 1 / (1 + 10^(7.4 - 10.00))
pub const Q74_ARG: f32 = 0.999_974_9; // 1 / (1 + 10^(7.4 - 12.00))
pub const Q74_HIS: f32 = 0.036_626_44; // 1 / (1 + 10^(7.4 - 5.98))
pub const Q74_ASP: f32 = -0.999_553_5; // -1 / (1 + 10^(4.05 - 7.4))
pub const Q74_GLU: f32 = -0.998_879_25; // -1 / (1 + 10^(4.45 - 7.4))
pub const Q74_SEC: f32 = -0.993_73; // -1 / (1 + 10^(5.20 - 7.4)) = -0.9937299876585661
pub const Q74_CYS: f32 = -0.024_503_367; // -1 / (1 + 10^(9.00 - 7.4))
pub const Q74_TYR: f32 = -0.002_505_592_8; // -1 / (1 + 10^(10.00 - 7.4))

/// 32-entry branchless side-chain partial charge lookup table at physiological $\text{pH } 7.4$
/// indexed by `code & 0x1F` (`0..20` = canonical `A..=Y`, `23` = `U` [`Q74_SEC`], others `0.0`).
pub(super) const Q74_SIDECHAIN_32: [f32; 32] = [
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
    0.0,     // B (20)
    0.0,     // Z (21)
    0.0,     // J (22)
    Q74_SEC, // U (23)
    0.0,     // O (24)
    0.0,     // X (25)
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Closed 16-variant ADT identifying a 1D biophysical or construct topology sequence property (`size_of::<Option<BiophysicsMetric>>() == 1`).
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
    Topology = 15,
    LongestIdr = 16,
    ProPct = 17,
}

impl BiophysicsMetric {
    /// Returns the short-circuit evaluation priority (`1..=9`, lower is cheaper).
    #[inline]
    #[must_use]
    pub const fn eval_priority(self) -> u8 {
        match self {
            Self::CysCount | Self::ProCount | Self::Topology | Self::LongestIdr => 1,
            Self::TrpTyrCount => 2,
            Self::CysPct
            | Self::ProPct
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

/// Serializable summary of 19 1D biophysical and construct topology metrics for a sequence record.
///
/// **Redox convention**: `pi` and `net_charge_ph74` use the strictly reduced all-free-thiol
/// Bjellqvist convention (all cysteines titratable at `pKa = 9.00`), whereas `a280_01pct` uses the
/// `ExPASy` `ProtParam` / Pace et al. (1995) oxidized-cystine convention
/// (`(5500*n_W + 1490*n_Y + 125*floor(n_C / 2)) / MW`, using reduced average `MW`), matching
/// `.pvault` Section 6 `BiophysIndex`. By contrast, Construct Audit
/// `cleavage_profile.{expressed,mature}_a280_molar` and `buffer_audit` are strictly reduced
/// (`INV-W15A-REDUCED-TIER1-PHYSICS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BiophysicsSummaryDto {
    /// Theoretical 1D isoelectric point (Bjellqvist 1993/1994 + Huber–Criddle Sec `U` `pKa = 5.20`),
    /// strictly reduced all-free-thiol state (all cysteines titratable).
    pub pi: f32,
    /// Net electrostatic charge at physiological pH 7.40 (strictly reduced all-free-thiol state).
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
    #[serde(default)]
    pub pro_pct: f32,
    /// Specific UV280 extinction coefficient $A_{280}^{0.1\%}$ ($\text{L}\,\text{g}^{-1}\,\text{cm}^{-1}$)
    /// under the `ExPASy` `ProtParam` / Pace et al. (1995) oxidized-cystine convention
    /// (`(5500*n_W + 1490*n_Y + 125*floor(n_C / 2)) / MW`, using reduced average `MW`).
    pub a280_01pct: f32,
    pub fcr: f32,
    pub max_hydro_19: f32,
    #[serde(default)]
    pub tm_helices: u8,
    #[serde(default)]
    pub has_signal_peptide: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_peptide_provenance: Option<SignalPeptideProvenance>,
    #[serde(default)]
    pub coiled_coils: u8,
    #[serde(default)]
    pub longest_idr: u16,
}

impl BiophysicsSummaryDto {
    /// Returns the canonical display-rounded `f32` value for any scalar [`BiophysicsMetric`] column
    /// (returns `None` for the packed bitfield [`BiophysicsMetric::Topology`]).
    #[inline]
    #[must_use]
    pub fn metric_value(&self, metric: BiophysicsMetric) -> Option<f32> {
        match metric {
            BiophysicsMetric::IsoelectricPoint => Some(self.pi),
            BiophysicsMetric::NetChargePh74 => Some(self.net_charge_ph74),
            BiophysicsMetric::Gravy => Some(self.gravy),
            BiophysicsMetric::CysCount => Some(f32::from(self.cys_count)),
            BiophysicsMetric::CysPct => Some(self.cys_pct),
            BiophysicsMetric::AromaticPct => Some(self.aromatic_pct),
            BiophysicsMetric::TrpTyrCount => Some(f32::from(self.trp_tyr_count)),
            BiophysicsMetric::ShannonEntropyBits => Some(self.seq_entropy),
            BiophysicsMetric::MolecularWeightDa => Some(self.mw_da),
            BiophysicsMetric::AliphaticIndex => Some(self.aliphatic_index),
            BiophysicsMetric::ProCount => Some(f32::from(self.pro_count)),
            BiophysicsMetric::ProPct => Some(self.pro_pct),
            BiophysicsMetric::Uv280Extinction => Some(self.a280_01pct),
            BiophysicsMetric::FractionChargedResidues => Some(self.fcr),
            BiophysicsMetric::MaxHydropathyWindow19 => Some(self.max_hydro_19),
            BiophysicsMetric::LongestIdr => Some(f32::from(self.longest_idr)),
            BiophysicsMetric::Topology => None,
        }
    }

    /// Returns a copy with explicit [`SignalPeptideProvenance`].
    #[inline]
    #[must_use]
    pub const fn with_sp_provenance(mut self, provenance: SignalPeptideProvenance) -> Self {
        self.signal_peptide_provenance = Some(provenance);
        self
    }

    /// Computes all 19 1D biophysical and construct topology metrics from a [`crate::types::PolypeptideSlice`]
    /// carrying explicit biological terminus provenance (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`).
    #[must_use]
    pub fn from_polypeptide(slice: crate::types::PolypeptideSlice<'_>) -> Self {
        Self::from_polypeptide_with_sp_override(slice, SignalPeptideOverride::Predicted)
    }

    /// Computes all 19 1D biophysical and construct topology metrics from a [`crate::types::PolypeptideSlice`]
    /// honoring an explicit [`SignalPeptideOverride`].
    #[must_use]
    pub fn from_polypeptide_with_sp_override(
        slice: crate::types::PolypeptideSlice<'_>,
        sp_override: SignalPeptideOverride,
    ) -> Self {
        let residues = slice.residues();
        let comp = AaComposition::from_residues(residues);
        let max_h19 = max_hydropathy_window_19(residues);
        let topo = eval_construct_topology_residues_with_sp(slice, sp_override);
        comp.to_summary_dto_with_topology(max_h19, topo)
            .with_sp_provenance(sp_override.provenance())
    }

    /// Computes exact continuous 1D biophysical floats and exact integer residue counts from `slice`
    /// while injecting authoritative precomputed discrete construct topology (`topo`, `sp_provenance`)
    /// directly without re-running live Hessa TM, Lupas MTIDK coiled-coil, SEG IDR, or von Heijne SP
    /// predictors (`INV-SECTION6-SINGLE-AUTHORITY-HYDRATION-2`).
    #[must_use]
    pub fn from_polypeptide_with_stored_topology(
        slice: crate::types::PolypeptideSlice<'_>,
        topo: ConstructTopologyMetrics,
        sp_provenance: SignalPeptideProvenance,
    ) -> Self {
        let residues = slice.residues();
        let comp = AaComposition::from_residues(residues);
        let max_h19 = max_hydropathy_window_19(residues);
        comp.to_summary_dto_with_topology(max_h19, topo)
            .with_sp_provenance(sp_provenance)
    }

    /// Reconstructs all 18 1D biophysical and construct topology summary metrics in $O(1)$ directly
    /// from quantized [`RawSeqBiophys`] fields, cluster `mean_res_mass_q`, `cys_pct_q`, and `seq_len`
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
        } else if let Some(exact_cys) = raw.cys_exact() {
            (((f32::from(exact_cys) * 100.0) / f32::from(seq_len)) * 100.0).round() / 100.0
        } else {
            0.5 * f32::from(cys_pct_q)
        };
        let pro_pct = if raw.pro == 0 {
            0.0
        } else if let Some(exact_pro) = raw.pro_exact() {
            (((f32::from(exact_pro) * 100.0) / f32::from(seq_len)) * 100.0).round() / 100.0
        } else {
            0.5 * f32::from(member_pro_pct_q(raw.pro, seq_len))
        };
        let tm_helices = crate::types::unpack_topology_tm(raw.topology_q);
        let coiled_coils = crate::types::unpack_topology_cc(raw.topology_q);
        let has_signal_peptide = crate::types::unpack_topology_sp(raw.topology_q);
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
            pro_pct,
            a280_01pct: (f32::from(raw.a280_q) * 20.0).round() / 1000.0,
            fcr: (f32::from(raw.fcr_q) * 5.0).round() / 1000.0,
            max_hydro_19: (f32::from(raw.max_hydro_19_q) * 40.0).round() / 1000.0,
            tm_helices,
            has_signal_peptide,
            signal_peptide_provenance: Some(SignalPeptideProvenance::Predicted),
            coiled_coils,
            longest_idr: u16::from(raw.longest_idr),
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

    /// Reconstructs all 19 1D biophysical summary metrics in $O(1)$ from [`SoaBiophysView`]
    /// at `seq_idx` and `seq_len`, resolving Range A `mean_res_mass_q` via `cluster_seq_offsets`
    /// (`INV-SOA-COL13-SINGLETON`) and hydrating exact unclamped values from `PVOVF1` when present
    /// (`INV-OVF-MW-SENTINEL-COMPLETENESS-3`).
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
        let mut dto =
            Self::from_raw_seq_biophys_quantized(raw, mean_res_mass_q, cys_pct_q, seq_len);
        if seq_len > 0
            && let Some(ovf) = soa.overflow()
            && let Ok(seq_id) = u32::try_from(seq_idx)
        {
            dto.apply_overflow_hydration(raw, seq_id, seq_len, mean_res_mass_q, &ovf);
        }
        Some(dto)
    }

    #[inline]
    fn apply_overflow_hydration(
        &mut self,
        raw: RawSeqBiophys,
        seq_id: u32,
        seq_len: u16,
        mean_res_mass_q: u8,
        ovf: &BiophysOverflowView<'_>,
    ) {
        if raw.is_cys_saturated()
            && let Some(exact_cys) = ovf.lookup_cys(seq_id)
        {
            self.cys_count = exact_cys;
            self.cys_pct =
                (((f32::from(exact_cys) * 100.0) / f32::from(seq_len)) * 100.0).round() / 100.0;
        }
        if raw.is_pro_saturated()
            && let Some(exact_pro) = ovf.lookup_pro(seq_id)
        {
            self.pro_count = exact_pro;
            self.pro_pct =
                (((f32::from(exact_pro) * 100.0) / f32::from(seq_len)) * 100.0).round() / 100.0;
        }
        if raw.is_trp_tyr_saturated()
            && let Some(exact_wy) = ovf.lookup_trp_tyr(seq_id)
        {
            self.trp_tyr_count = exact_wy;
        }
        if raw.is_a280_saturated()
            && let Some(exact_a280) = ovf.lookup_a280(seq_id)
        {
            self.a280_01pct = exact_a280;
        }
        if crate::types::unpack_topology_tm(raw.topology_q) == crate::types::TOPOLOGY_TM_SENTINEL
            && let Some(exact_tm) = ovf.lookup_tm_helices(seq_id)
        {
            self.tm_helices = exact_tm;
        }
        if crate::types::unpack_topology_cc(raw.topology_q) == crate::types::TOPOLOGY_CC_SENTINEL
            && let Some(exact_cc) = ovf.lookup_coiled_coils(seq_id)
        {
            self.coiled_coils = exact_cc;
        }
        if (mw_deca_exact(member_mw_deca_da(seq_len, mean_res_mass_q)).is_none()
            || mw_seq_len_may_overflow(seq_len))
            && let Some(exact_mw) = ovf.lookup_mw_da(seq_id)
        {
            {
                self.mw_da = exact_mw as f32;
            }
        }
        if raw.is_charge_saturated()
            && let Some(exact_charge) = ovf.lookup_charge(seq_id)
        {
            self.net_charge_ph74 = exact_charge;
        }
        if raw.longest_idr == crate::types::TOPOLOGY_IDR_SENTINEL
            && let Some(exact_idr) = ovf.lookup_longest_idr(seq_id)
        {
            self.longest_idr = exact_idr;
        }
    }
}

pub mod bayesian;
mod bayesian_luts;
pub mod cassette;
pub mod coiled_coil_hmm;
mod coiled_coil_hmm_luts;
pub mod composition;
pub mod developability;
pub mod exact_mass;
pub mod fusion_tags;
pub mod immunoglobulin;
pub mod isoelectric;
pub mod mass_spec;
pub mod n_degron;
pub mod nucleotide;
pub mod overflow;
pub mod predicate;
pub mod pvtopo;
pub mod pvvep;
pub mod signalp_hmm;
mod signalp_hmm_luts;
pub mod soa_view;

pub use self::bayesian::*;
pub use self::cassette::*;
pub use self::coiled_coil_hmm::*;
pub use self::composition::*;
pub use self::developability::*;
pub use self::exact_mass::*;
pub use self::fusion_tags::*;
pub use self::immunoglobulin::*;
pub use self::isoelectric::*;
pub use self::mass_spec::*;
pub use self::n_degron::*;
pub use self::nucleotide::*;
pub use self::overflow::*;
pub use self::predicate::*;
pub use self::signalp_hmm::*;
pub use self::soa_view::*;

#[cfg(test)]
mod tests;
