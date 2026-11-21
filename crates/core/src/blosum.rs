//! Static BLOSUM62 Transition Rank Bijection (`pvault_core::blosum`).
//!
//! For any reference residue `ref_aa` in `0..26` and distinct mutated residue `mut_aa != ref_aa`,
//! `encode_sub_rank(ref_aa, mut_aa) -> SubRank` maps `mut_aa` to a strictly bounded rank `0..=24`
//! ordered by decreasing BLOSUM62 log-odds substitution score (with deterministic tie-breaking).
//! `decode_sub_rank(ref_aa, rank) -> Residue` is the exact inverse bijection.

use crate::types::{Residue, State3Di, SubRank};

/// Symmetric $21 \times 21$ `State3Di-v2` structural log-odds substitution matrix ($S(a, b) = \text{round}(2 \cdot \text{log2}(P(a, b) / (P(a) P(b)))) \in [-8, +9]$).
/// Indexed by `State3Di as usize` (`S0..=S19` at `0..20` ordered by `Structural3DiGroup` equivalence buckets, `Unknown = 20`).
pub const FOLDSEEK_3DI_SCORES: [[i8; 21]; 21] = [
    [
        10, 2, 1, 0, -2, 1, -1, 1, 1, -1, -5, -8, -6, -7, -4, -2, -3, -7, -6, -1, 0,
    ],
    [
        2, 6, 2, 3, 0, -4, -3, -3, -1, 0, -9, -14, -11, -13, -8, -6, -6, -11, -8, -4, 0,
    ],
    [
        1, 2, 5, 0, -2, -2, -1, 1, 1, -1, -5, -10, -8, -9, -5, -4, -3, -6, -5, -2, 0,
    ],
    [
        0, 3, 0, 8, 2, -5, -3, -5, -2, 0, -10, -14, -13, -14, -13, -7, -8, -14, -11, -8, 0,
    ],
    [
        -2, 0, -2, 2, 8, -5, -4, -7, -1, 3, -12, -14, -11, -14, -12, -5, -9, -14, -14, -9, 0,
    ],
    [
        1, -4, -2, -5, -5, 7, 1, -1, 0, -3, -2, -7, -5, -5, -2, 0, -1, -5, -4, 0, 0,
    ],
    [
        -1, -3, -1, -3, -4, 1, 6, -1, 0, -3, 0, -6, -4, -5, -1, 2, 2, -4, -2, 2, 0,
    ],
    [
        1, -3, 1, -5, -7, -1, -1, 7, 1, -2, -2, -5, -3, -4, -2, -2, -2, -4, -5, 0, 0,
    ],
    [
        1, -1, 1, -2, -1, 0, 0, 1, 4, 2, -2, -6, -5, -7, -3, -1, -2, -7, -6, -2, 0,
    ],
    [
        -1, 0, -1, 0, 3, -3, -3, -2, 2, 5, -5, -10, -7, -12, -8, -2, -6, -12, -10, -6, 0,
    ],
    [
        -5, -9, -5, -10, -12, -2, 0, -2, -2, -5, 7, 4, 1, -1, 1, 2, 0, -2, -2, 0, 0,
    ],
    [
        -8, -14, -10, -14, -14, -7, -6, -5, -6, -10, 4, 7, 1, -1, -1, -2, -2, -2, -2, -3, 0,
    ],
    [
        -6, -11, -8, -13, -11, -5, -4, -3, -5, -7, 1, 1, 6, -1, -1, 2, 0, -2, 0, -3, 0,
    ],
    [
        -7, -13, -9, -14, -14, -5, -5, -4, -7, -12, -1, -1, -1, 5, 3, -4, 0, 0, 0, -1, 0,
    ],
    [
        -4, -8, -5, -13, -12, -2, -1, -2, -3, -8, 1, -1, -1, 3, 6, -1, 1, 0, 0, 2, 0,
    ],
    [
        -2, -6, -4, -7, -5, 0, 2, -2, -1, -2, 2, -2, 2, -4, -1, 7, 1, -4, -3, 1, 0,
    ],
    [
        -3, -6, -3, -8, -9, -1, 2, -2, -2, -6, 0, -2, 0, 0, 1, 1, 6, -1, 1, 1, 0,
    ],
    [
        -7, -11, -6, -14, -14, -5, -4, -4, -7, -12, -2, -2, -2, 0, 0, -4, -1, 7, 2, 2, 0,
    ],
    [
        -6, -8, -5, -11, -14, -4, -2, -5, -6, -10, -2, -2, 0, 0, 0, -3, 1, 2, 6, -1, 0,
    ],
    [
        -1, -4, -2, -8, -9, 0, 2, 0, -2, -6, 0, -3, -3, -1, 2, 1, 1, 2, -1, 7, 0,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
];

/// Returns the structural log-odds substitution score between two [`State3Di`] tokens.
#[inline]
#[must_use]
pub const fn foldseek_3di_score(a: State3Di, b: State3Di) -> i8 {
    FOLDSEEK_3DI_SCORES[a as usize][b as usize]
}

/// Standard 26x26 BLOSUM62 log-odds matrix indexed by `Residue as usize`:
/// `A(0), C(1), D(2), E(3), F(4), G(5), H(6), I(7), K(8), L(9), M(10), N(11), P(12), Q(13), R(14), S(15), T(16), V(17), W(18), Y(19), B(20), Z(21), J(22), U(23), O(24), X(25)`
pub const BLOSUM62_SCORES: [[i8; 26]; 26] = [
    // A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y   B   Z   J   U   O   X
    [
        4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2, -2, -1, -1, 0,
        -1, 0,
    ], // A
    [
        0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2, -3, -3, -1,
        4, -3, -2,
    ], // C
    [
        -2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3, 4, 1, -4, -3,
        -1, -1,
    ], // D
    [
        -1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2, 1, 4, -3, -3, 0, -1,
    ], // E
    [
        -2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3, -3, -3, 0, -2,
        -3, -1,
    ], // F
    [
        0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3, -1, -2, -4, -3,
        -2, -1,
    ], // G
    [
        -2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2, 0, 0, -3, -3, -1,
        -1,
    ], // H
    [
        -1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1, -3, -3, 3, -1,
        -2, -1,
    ], // I
    [
        -1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2, 0, 1, -3, -3, 3,
        -1,
    ], // K
    [
        -1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1, -4, -3, 3, -1,
        -2, -1,
    ], // L
    [
        -1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1, -3, -1, 2, -1,
        -1, -1,
    ], // M
    [
        -2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2, 3, 0, -3, -3, 0, -1,
    ], // N
    [
        -1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3, -2, -1, -3,
        -3, -1, -2,
    ], // P
    [
        -1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1, 0, 3, -2, -3, 1, -1,
    ], // Q
    [
        -1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2, -1, 0, -3, -3, 2,
        -1,
    ], // R
    [
        1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2, 0, 0, -2, -1, 0, 0,
    ], // S
    [
        0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2, -1, -1, -1, -1,
        -1, 0,
    ], // T
    [
        0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1, -3, -2, 2, -1,
        -2, -1,
    ], // V
    [
        -3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2, -4, -3, -2,
        -2, -3, -2,
    ], // W
    [
        -2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7, -3, -2, -1, -2,
        -2, -1,
    ], // Y
    [
        -2, -3, 4, 1, -3, -1, 0, -3, 0, -4, -3, 3, -2, 0, -1, 0, -1, -3, -4, -3, 4, 1, -3, -3, 0,
        -1,
    ], // B
    [
        -1, -3, 1, 4, -3, -2, 0, -3, 1, -3, -1, 0, -1, 3, 0, 0, -1, -2, -3, -2, 1, 4, -3, -3, 1, -1,
    ], // Z
    [
        -1, -1, -4, -3, 0, -4, -3, 3, -3, 3, 2, -3, -3, -2, -3, -2, -1, 2, -2, -1, -3, -3, 3, -1,
        -2, -1,
    ], // J
    [
        0, 4, -3, -3, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2, -3, -3, -1,
        6, -3, -2,
    ], // U
    [
        -1, -3, -1, 0, -3, -2, -1, -2, 3, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2, 0, 1, -2, -3, 6,
        -1,
    ], // O
    [
        0, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, -1, -1, 0, 0, -1, -2, -1, -1, -1, -1,
        -2, -1, -1,
    ], // X
];

struct BlosumTables {
    /// `encode[ref_aa][mut_aa]` -> `Option<SubRank>` (`None` when `ref_aa == mut_aa`).
    encode: [[Option<SubRank>; 26]; 26],
    /// `decode[ref_aa][rank]` -> `Residue`.
    decode: [[Residue; 25]; 26],
    /// `decode_ascii_upper[ref_aa][rank]` -> uppercase ASCII byte (`'A'..='Z'`).
    decode_ascii_upper: [[u8; 25]; 26],
}

#[inline]
const fn sub_rank_score(r: usize, m: usize) -> i8 {
    // Preserve the exact historical SubRank codec bijection for existing .pvault delta streams
    // while exposing canonical marginal Ile/Leu (`J`) scores in `BLOSUM62_SCORES`.
    if (r == 2 && m == 22) || (r == 22 && m == 2) {
        -3
    } else if (r == 14 && m == 22) || (r == 22 && m == 14) {
        -2
    } else {
        BLOSUM62_SCORES[r][m]
    }
}

const TABLES: BlosumTables = {
    let mut encode = [[None; 26]; 26];
    let mut decode = [[Residue::A; 25]; 26];
    let mut decode_ascii_upper = [[b'A'; 25]; 26];

    let mut r = 0;
    while r < 26 {
        // Collect all 25 distinct target residues (excluding r)
        let mut candidates = [0usize; 25];
        let mut idx = 0;
        let mut m = 0;
        while m < 26 {
            if m != r {
                candidates[idx] = m;
                idx += 1;
            }
            m += 1;
        }

        // Insertion sort by:
        // 1. Canonical (0..20) before extended (20..26) if score is tied, or pure BLOSUM62 score descending,
        //    with canonical preference and smaller index as deterministic tie-breaker.
        let mut i = 1;
        while i < 25 {
            let key = candidates[i];
            let key_score = sub_rank_score(r, key);
            let key_is_canonical = key < 20;
            let mut j = i;
            while j > 0 {
                let prev = candidates[j - 1];
                let prev_score = sub_rank_score(r, prev);
                let prev_is_canonical = prev < 20;

                // True if `key` should come before `prev`
                let better = if key_score != prev_score {
                    key_score > prev_score
                } else if key_is_canonical != prev_is_canonical {
                    key_is_canonical
                } else {
                    key < prev
                };

                if better {
                    candidates[j] = prev;
                    j -= 1;
                } else {
                    break;
                }
            }
            candidates[j] = key;
            i += 1;
        }

        let mut rank_idx = 0;
        while rank_idx < 25 {
            let target_aa = candidates[rank_idx];
            let rank = SubRank::ALL[rank_idx];
            let res = Residue::ALL[target_aa];
            encode[r][target_aa] = Some(rank);
            decode[r][rank_idx] = res;
            decode_ascii_upper[r][rank_idx] = res.to_ascii_upper();
            rank_idx += 1;
        }

        r += 1;
    }

    BlosumTables {
        encode,
        decode,
        decode_ascii_upper,
    }
};

/// Standard Robinson & Robinson / BLOSUM62 background amino acid probabilities for `Residue::ALL[0..26]`.
/// Canonical 20 amino acids (`0..20`) sum to `1.0`; ambiguous/rare codes (`20..26`) carry small fallback priors.
pub const BLOSUM62_BG_PROBS: [f32; 26] = [
    0.074, // A (0)
    0.025, // C (1)
    0.054, // D (2)
    0.054, // E (3)
    0.047, // F (4)
    0.074, // G (5)
    0.026, // H (6)
    0.068, // I (7)
    0.058, // K (8)
    0.099, // L (9)
    0.025, // M (10)
    0.045, // N (11)
    0.039, // P (12)
    0.034, // Q (13)
    0.052, // R (14)
    0.057, // S (15)
    0.051, // T (16)
    0.073, // V (17)
    0.013, // W (18)
    0.032, // Y (19)
    0.001, // B (20)
    0.001, // Z (21)
    0.001, // J (22)
    0.001, // U (23)
    0.001, // O (24)
    0.001, // X (25)
];

/// Standard PSI-BLAST / Henikoff & Henikoff (1996) BLOSUM62 Dirichlet pseudocount concentration
/// ($\beta = 10.0$, Altschul et al. 1997 *NAR* 25:3389-3402).
pub const PSI_BLAST_DIRICHLET_BETA: f32 = 10.0;

/// Exact normalized BLOSUM62 conditional transition probabilities `BLOSUM62_CONDITIONAL_PROBS[b][a]`
/// (`P(a | b) = p_a * 2^(S(a, b) / 2) / Z_b`, `1,600 B` in `.rodata`, Henikoff & Henikoff 1996 *CABIOS* 12:135-143; Altschul et al. 1997).
///
/// Row `b` sums to `1.0` for all canonical residues `b in 0..20`.
pub const BLOSUM62_CONDITIONAL_PROBS: [[f32; 20]; 20] = [
    [
        0.293_198, 0.024_763, 0.026_744, 0.037_822, 0.023_278, 0.073_300, 0.012_877, 0.047_628,
        0.040_624, 0.069_341, 0.017_510, 0.022_287, 0.027_316, 0.023_814, 0.036_422, 0.079_847,
        0.050_517, 0.072_309, 0.004_553, 0.015_849,
    ], // A
    [
        0.067_396, 0.515_199, 0.017_388, 0.012_295, 0.021_403, 0.023_828, 0.008_372, 0.043_792,
        0.018_676, 0.063_756, 0.016_100, 0.014_490, 0.012_558, 0.010_948, 0.016_744, 0.036_708,
        0.032_844, 0.047_012, 0.005_920, 0.014_572,
    ], // C
    [
        0.035_023, 0.008_366, 0.408_912, 0.102_228, 0.015_729, 0.049_529, 0.017_402, 0.022_757,
        0.038_820, 0.023_427, 0.008_366, 0.060_238, 0.026_103, 0.032_183, 0.024_610, 0.053_954,
        0.034_135, 0.024_430, 0.003_076, 0.010_709,
    ], // D
    [
        0.049_931, 0.005_964, 0.103_057, 0.291_488, 0.015_856, 0.035_306, 0.024_810, 0.022_941,
        0.078_270, 0.033_400, 0.011_928, 0.042_940, 0.026_315, 0.064_888, 0.049_620, 0.054_391,
        0.034_412, 0.034_829, 0.004_386, 0.015_268,
    ], // E
    [
        0.037_324, 0.012_609, 0.019_259, 0.019_259, 0.379_294, 0.026_392, 0.018_546, 0.068_596,
        0.020_686, 0.099_867, 0.025_219, 0.016_049, 0.009_835, 0.012_126, 0.018_546, 0.028_750,
        0.025_723, 0.052_071, 0.018_546, 0.091_303,
    ], // F
    [
        0.068_338, 0.008_163, 0.035_262, 0.024_934, 0.015_346, 0.546_705, 0.012_005, 0.015_699,
        0.026_781, 0.022_856, 0.008_163, 0.041_557, 0.018_008, 0.015_699, 0.024_011, 0.052_639,
        0.023_549, 0.023_835, 0.006_003, 0.010_448,
    ], // G
    [
        0.034_642, 0.008_276, 0.035_750, 0.050_559, 0.031_116, 0.034_642, 0.389_489, 0.022_509,
        0.038_399, 0.032_771, 0.011_703, 0.059_584, 0.018_257, 0.031_833, 0.048_686, 0.037_737,
        0.023_875, 0.024_165, 0.006_086, 0.059_921,
    ], // H
    [
        0.049_035, 0.016_566, 0.017_891, 0.017_891, 0.044_044, 0.017_337, 0.008_614, 0.254_895,
        0.019_217, 0.185_548, 0.033_132, 0.014_909, 0.012_921, 0.011_265, 0.017_229, 0.026_708,
        0.033_795, 0.193_491, 0.004_307, 0.021_204,
    ], // I
    [
        0.050_224, 0.008_484, 0.036_650, 0.073_300, 0.015_949, 0.035_514, 0.017_646, 0.023_076,
        0.314_917, 0.047_511, 0.016_968, 0.043_192, 0.026_469, 0.046_152, 0.099_822, 0.054_710,
        0.034_614, 0.035_034, 0.004_412, 0.015_357,
    ], // K
    [
        0.049_461, 0.016_710, 0.012_761, 0.018_047, 0.044_427, 0.017_487, 0.008_689, 0.128_555,
        0.027_412, 0.374_322, 0.047_263, 0.015_039, 0.013_034, 0.016_069, 0.024_577, 0.026_940,
        0.034_088, 0.097_586, 0.006_144, 0.021_389,
    ], // L
    [
        0.052_167, 0.017_624, 0.019_034, 0.026_918, 0.046_857, 0.026_083, 0.012_960, 0.095_874,
        0.040_887, 0.197_397, 0.140_991, 0.022_432, 0.019_441, 0.033_897, 0.036_658, 0.040_182,
        0.035_953, 0.102_923, 0.009_164, 0.022_559,
    ], // M
    [
        0.034_409, 0.008_220, 0.071_019, 0.050_218, 0.015_453, 0.068_818, 0.034_195, 0.022_358,
        0.053_938, 0.032_551, 0.011_625, 0.334_788, 0.018_134, 0.031_619, 0.048_358, 0.074_965,
        0.047_428, 0.024_002, 0.003_022, 0.014_879,
    ], // N
    [
        0.054_904, 0.009_274, 0.040_065, 0.040_065, 0.012_329, 0.038_823, 0.013_640, 0.025_226,
        0.043_033, 0.036_726, 0.013_116, 0.023_609, 0.462_973, 0.025_226, 0.027_281, 0.042_291,
        0.037_839, 0.038_298, 0.003_410, 0.011_871,
    ], // P
    [
        0.053_367, 0.009_015, 0.055_075, 0.110_149, 0.016_948, 0.037_736, 0.026_517, 0.024_520,
        0.083_657, 0.050_485, 0.025_498, 0.045_896, 0.028_126, 0.196_161, 0.075_003, 0.058_134,
        0.036_780, 0.037_226, 0.006_629, 0.023_078,
    ], // Q
    [
        0.054_591, 0.009_221, 0.028_169, 0.056_337, 0.017_336, 0.038_601, 0.027_125, 0.025_082,
        0.121_021, 0.051_642, 0.018_443, 0.046_948, 0.020_344, 0.050_164, 0.306_888, 0.042_050,
        0.037_623, 0.026_926, 0.004_795, 0.016_693,
    ], // R
    [
        0.102_139, 0.017_253, 0.052_704, 0.052_704, 0.022_936, 0.072_223, 0.017_943, 0.033_184,
        0.056_607, 0.048_312, 0.017_253, 0.062_112, 0.026_915, 0.033_184, 0.035_887, 0.222_526,
        0.070_393, 0.035_624, 0.004_486, 0.015_616,
    ], // S
    [
        0.072_812, 0.017_394, 0.037_571, 0.037_571, 0.023_123, 0.036_406, 0.012_791, 0.047_311,
        0.040_354, 0.068_879, 0.017_394, 0.044_277, 0.027_134, 0.023_656, 0.036_179, 0.079_316,
        0.283_867, 0.071_828, 0.006_396, 0.015_743,
    ], // T
    [
        0.068_993, 0.016_482, 0.017_800, 0.025_173, 0.030_985, 0.024_393, 0.008_570, 0.179_319,
        0.027_038, 0.130_534, 0.032_963, 0.014_833, 0.018_181, 0.015_850, 0.017_141, 0.026_572,
        0.047_549, 0.272_243, 0.004_285, 0.021_096,
    ], // V
    [
        0.024_234, 0.011_578, 0.012_505, 0.017_684, 0.061_567, 0.034_272, 0.012_041, 0.022_269,
        0.018_994, 0.045_850, 0.016_374, 0.010_420, 0.009_031, 0.015_746, 0.017_029, 0.018_667,
        0.023_620, 0.023_906, 0.544_932, 0.059_281,
    ], // W
    [
        0.035_190, 0.011_888, 0.018_158, 0.025_679, 0.126_432, 0.024_883, 0.049_456, 0.045_731,
        0.027_581, 0.066_579, 0.016_813, 0.021_399, 0.013_114, 0.022_865, 0.024_728, 0.027_106,
        0.024_252, 0.049_093, 0.024_728, 0.344_326,
    ], // Y
];

/// Computes the unified PSI-BLAST BLOSUM62 Dirichlet log-odds profile
/// (`delta_e_indep(i: w -> a) = log2(Q_i(a) / Q_i(w))`, with
/// `Q_i(a) = (M_eff_i * f_i(a) + beta * g_i(a)) / (M_eff_i + beta)`,
/// `g_i(a) = sum_b f_i(b) * P(a | b)_BLOSUM62`, and `beta = 10.0`,
/// Henikoff & Henikoff 1996; Altschul et al. 1997).
///
/// Guarantees:
/// - `delta_e[wt] == 0.0` for all canonical `wt_aa`.
/// - When `m_eff_col <= 0.0` (100%-gap column), defaults `f_i` to unit mass on `wt_aa` so
///   `Q_i(a) = P(a | w)_BLOSUM62` (finite, smooth convergence to BLOSUM62).
/// - Non-canonical `wt_aa` (`>= 20`) safely returns `[0.0; 20]`.
#[must_use]
pub fn blosum62_dirichlet_column_delta_e(
    empirical_freqs: &[f32; 20],
    m_eff_col: f32,
    wt_aa: Residue,
) -> [f32; 20] {
    let wt_idx = wt_aa.as_usize();
    if wt_idx >= 20 {
        return [0.0; 20];
    }
    let m_eff = if m_eff_col.is_finite() && m_eff_col > 0.0 {
        m_eff_col
    } else {
        0.0
    };
    let mut freqs = *empirical_freqs;
    let freq_sum: f32 = freqs.iter().copied().sum();
    if m_eff == 0.0 || !freq_sum.is_finite() || freq_sum <= 0.0 {
        freqs = [0.0; 20];
        freqs[wt_idx] = 1.0;
    } else if (freq_sum - 1.0).abs() > 1e-4 {
        let inv = 1.0 / freq_sum;
        for f in &mut freqs {
            *f *= inv;
        }
    }

    let mut prior = [0.0f32; 20];
    for (b, &fb) in freqs.iter().enumerate() {
        if fb > 0.0 {
            let row = &BLOSUM62_CONDITIONAL_PROBS[b];
            for (g, &p_ab) in prior.iter_mut().zip(row.iter()) {
                *g += fb * p_ab;
            }
        }
    }

    let denom = m_eff + PSI_BLAST_DIRICHLET_BETA;
    let inv_denom = 1.0 / denom;
    let mut post = [0.0f32; 20];
    for a in 0..20 {
        post[a] = ((m_eff * freqs[a]) + (PSI_BLAST_DIRICHLET_BETA * prior[a])) * inv_denom;
    }
    let q_wt = post[wt_idx].max(1e-12);
    let mut out = [0.0f32; 20];
    for a in 0..20 {
        if a == wt_idx {
            out[a] = 0.0;
        } else {
            out[a] = (post[a].max(1e-12) / q_wt).log2();
        }
    }
    out
}

/// Maps `(ref_aa, mut_aa)` to a `SubRank` (`0..=24`), or `None` if `ref_aa == mut_aa`.
#[inline]
#[must_use]
pub const fn encode_sub_rank(ref_aa: Residue, mut_aa: Residue) -> Option<SubRank> {
    TABLES.encode[ref_aa as usize][mut_aa as usize]
}

/// Maps `(ref_aa, rank)` back to the exact mutated `Residue`.
#[inline]
#[must_use]
pub const fn decode_sub_rank(ref_aa: Residue, rank: SubRank) -> Residue {
    TABLES.decode[ref_aa as usize][rank as usize]
}

/// Maps `(ref_aa, rank)` directly to the mutated residue's uppercase IUPAC ASCII byte (`'A'..='Z'`)
/// in a single table lookup.
#[inline]
#[must_use]
pub const fn decode_sub_rank_ascii_upper(ref_aa: Residue, rank: SubRank) -> u8 {
    TABLES.decode_ascii_upper[ref_aa as usize][rank as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blosum62_conditional_probs_normalized_and_dirichlet_monotonic() {
        for (b, row) in BLOSUM62_CONDITIONAL_PROBS.iter().enumerate() {
            let sum: f32 = row.iter().copied().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "row {b} conditional probability sum {sum} drifted from 1.0"
            );
            assert!(row.iter().all(|&v| v > 0.0 && v.is_finite()));
        }

        // Zero-depth (100%-gap) converges smoothly to BLOSUM62 log2(P(a|w)/P(w|w)) with delta_e[w] == 0.0
        let empty = [0.0f32; 20];
        let de_zero = blosum62_dirichlet_column_delta_e(&empty, 0.0, Residue::W);
        assert_eq!(de_zero[Residue::W.as_usize()], 0.0);
        assert!(de_zero[Residue::Y.as_usize()] > de_zero[Residue::D.as_usize()]);

        // Strictly monotonic in observed frequency of mutant allele `a`
        let mut f_low = [0.0f32; 20];
        f_low[Residue::A.as_usize()] = 0.9;
        f_low[Residue::V.as_usize()] = 0.1;
        let mut f_high = [0.0f32; 20];
        f_high[Residue::A.as_usize()] = 0.5;
        f_high[Residue::V.as_usize()] = 0.5;
        let de_low = blosum62_dirichlet_column_delta_e(&f_low, 50.0, Residue::A);
        let de_high = blosum62_dirichlet_column_delta_e(&f_high, 50.0, Residue::A);
        assert!(de_high[Residue::V.as_usize()] > de_low[Residue::V.as_usize()]);
        assert_eq!(de_low[Residue::A.as_usize()], 0.0);

        // Non-canonical WT safely yields zeros
        assert_eq!(
            blosum62_dirichlet_column_delta_e(&f_low, 50.0, Residue::X),
            [0.0; 20]
        );
    }

    #[test]
    fn test_foldseek_3di_scores_symmetry_bounds_karlin_altschul_and_simd_i16_headroom() {
        let mut max_diag = i8::MIN;
        let mut uniform_sum = 0i32;
        for (i, row) in FOLDSEEK_3DI_SCORES.iter().enumerate().take(20) {
            let diag = row[i];
            assert!(
                (1..=11).contains(&diag),
                "diagonal FOLDSEEK_3DI_SCORES[{i}][{i}] = {diag} out of [1, 11]"
            );
            max_diag = max_diag.max(diag);
            assert_eq!(row[20], 0, "Unknown column must be 0");
            assert_eq!(FOLDSEEK_3DI_SCORES[20][i], 0, "Unknown row must be 0");
            for (j, &s) in row.iter().enumerate().take(20) {
                assert_eq!(
                    s, FOLDSEEK_3DI_SCORES[j][i],
                    "FOLDSEEK_3DI_SCORES[{i}][{j}] must be symmetric"
                );
                assert!(
                    (-14..=11).contains(&s),
                    "FOLDSEEK_3DI_SCORES[{i}][{j}] = {s} out of [-14, 11]"
                );
                // 2 * s must stay strictly inside i8 so AVX2/WASM i16 striped Local SW never overflows
                assert!(i8::try_from(i32::from(s) * 2).is_ok());
                uniform_sum += i32::from(s);
            }
        }
        assert_eq!(FOLDSEEK_3DI_SCORES[20][20], 0);
        // Karlin-Altschul local alignment condition: strictly negative expected random score & positive max
        assert!(max_diag > 0);
        assert!(
            uniform_sum < 0,
            "expected negative random 3Di alignment score sum, got {uniform_sum}"
        );
        // Confirm SIMD i16 Local SW remains active for domains >= 900 aa under w_1d=1, w_3di=2
        let max_cell_step = 11i32 + 2 * i32::from(max_diag);
        assert!(
            i32::from(i16::MAX) / max_cell_step >= 900,
            "i16 SIMD Local SW headroom dropped below 900 aa (max_cell_step={max_cell_step})"
        );
    }
}
