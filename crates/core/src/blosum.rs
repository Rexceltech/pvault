//! Static BLOSUM62 Transition Rank Bijection (`pvault_core::blosum`).
//!
//! For any reference residue `ref_aa` in `0..26` and distinct mutated residue `mut_aa != ref_aa`,
//! `encode_sub_rank(ref_aa, mut_aa) -> SubRank` maps `mut_aa` to a strictly bounded rank `0..=24`
//! ordered by decreasing BLOSUM62 log-odds substitution score (with deterministic tie-breaking).
//! `decode_sub_rank(ref_aa, rank) -> Residue` is the exact inverse bijection.

use crate::types::{Residue, SubRank};

/// Symmetric $21 \times 21$ `State3Di-v2` structural log-odds substitution matrix ($S(a, b) = \text{round}(2 \cdot \text{log2}(P(a, b) / (P(a) P(b)))) \in [-14, +10]$).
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

/// Standard Robinson & Robinson (1991) / BLOSUM62 background amino acid probabilities for `Residue::ALL[0..26]`.
///
/// The 20 canonical amino acids (`0..20`) form a normalized probability simplex summing to `1.000`.
/// Extended/ambiguous codes (`B, Z, J, U, O, X` at `20..26`) each carry an independent `0.001` fallback prior
/// (bringing the raw 26-element slice sum to `1.006`) and MUST NOT be summed together with `0..20` as a single simplex.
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

/// Maximum base-2 Shannon entropy over 20 canonical amino acids (`log2(20) ~= 4.321928` bits).
pub const LOG2_20_BITS: f32 = 4.321_928_f32;

/// Exact integer permil (`* 1000`) representation of canonical Robinson & Robinson (1991)
/// [`BLOSUM62_BG_PROBS`] (`0..20`), summing to exactly `1000`.
pub const BLOSUM62_BG_PERMIL: [i32; 20] = [
    74, 25, 54, 54, 47, 74, 26, 68, 58, 99, 25, 45, 39, 34, 52, 57, 51, 73, 13, 32,
];

const _: () = {
    let mut sum = 0i32;
    let mut i = 0usize;
    while i < 20 {
        sum += BLOSUM62_BG_PERMIL[i];
        i += 1;
    }
    assert!(sum == 1000);
};

/// Standard PSI-BLAST / Henikoff & Henikoff (1996) BLOSUM62 Dirichlet pseudocount concentration
/// ($\beta = 10.0$, Altschul et al. 1997 *NAR* 25:3389-3402).
pub const PSI_BLAST_DIRICHLET_BETA: f32 = 10.0;

/// Canonical NCBI BLAST ungapped BLOSUM62 Karlin-Altschul scale parameter
/// (`lambda_u = 0.3176` nats/score unit, Altschul et al. 1997 *NAR* 25:3389-3402),
/// satisfying `sum_{a,b in 0..20} p_a * p_b * exp(lambda_u * S_ab) ~= 1.000`.
pub const BLOSUM62_UNGAPPED_LAMBDA: f64 = 0.3176;

/// Canonical NCBI BLAST gapped BLOSUM62 (`-11/-1`, first-gap `-12`) Karlin-Altschul scale parameter
/// ($\lambda = 0.267$ nats/score unit; Altschul & Gish 1996; Altschul et al. 1997, 2001).
pub const BLOSUM62_GAPPED_LAMBDA_11_1: f64 = 0.267;

/// Exact normalized BLOSUM62 conditional transition probabilities `BLOSUM62_CONDITIONAL_PROBS[b][a]`
/// (`P(a | b) = p_a * exp(BLOSUM62_UNGAPPED_LAMBDA * S(a, b)) / Z_b`, `1,600 B` in `.rodata`,
/// Henikoff & Henikoff 1996 *CABIOS* 12:135-143; Altschul et al. 1997 *NAR* 25:3389-3402).
///
/// Row `b` sums to `1.0` for all canonical residues `b in 0..20`.
pub const BLOSUM62_CONDITIONAL_PROBS: [[f32; 20]; 20] = [
    [
        0.266_195, 0.025_245, 0.028_892, 0.039_692, 0.025_146, 0.074_726, 0.013_911, 0.049_983,
        0.042_632, 0.072_769, 0.018_376, 0.024_076, 0.028_666, 0.024_991, 0.038_222, 0.079_077,
        0.051_500, 0.073_716, 0.005_063, 0.017_121,
    ], // A
    [
        0.074_554, 0.439_103, 0.020_982, 0.015_272, 0.025_088, 0.028_752, 0.010_102, 0.049_867,
        0.022_536, 0.072_601, 0.018_334, 0.017_485, 0.015_153, 0.013_211, 0.020_204, 0.041_801,
        0.037_400, 0.053_534, 0.006_939, 0.017_081,
    ], // C
    [
        0.039_182, 0.009_635, 0.362_829, 0.101_853, 0.018_114, 0.053_829, 0.018_913, 0.026_208,
        0.042_190, 0.027_773, 0.009_635, 0.061_782, 0.028_369, 0.033_978, 0.027_533, 0.056_963,
        0.037_098, 0.028_135, 0.003_647, 0.012_333,
    ], // D
    [
        0.053_222, 0.006_934, 0.100_704, 0.261_122, 0.017_910, 0.038_740, 0.025_690, 0.025_912,
        0.078_732, 0.037_725, 0.013_088, 0.044_463, 0.028_049, 0.063_406, 0.051_380, 0.056_320,
        0.036_680, 0.038_216, 0.004_954, 0.016_752,
    ], // E
    [
        0.041_507, 0.014_023, 0.022_047, 0.022_047, 0.334_535, 0.030_213, 0.020_035, 0.071_988,
        0.023_680, 0.104_806, 0.026_466, 0.018_373, 0.011_590, 0.013_881, 0.021_230, 0.031_971,
        0.028_606, 0.056_253, 0.018_907, 0.087_841,
    ], // F
    [
        0.073_204, 0.009_538, 0.038_883, 0.028_303, 0.017_931, 0.492_180, 0.013_627, 0.018_883,
        0.030_399, 0.027_492, 0.009_538, 0.044_516, 0.020_441, 0.017_820, 0.027_255, 0.056_387,
        0.026_731, 0.027_850, 0.006_814, 0.012_208,
    ], // G
    [
        0.039_293, 0.009_663, 0.039_392, 0.054_118, 0.034_286, 0.039_293, 0.330_659, 0.026_282,
        0.042_310, 0.038_264, 0.013_275, 0.061_958, 0.020_709, 0.034_075, 0.052_114, 0.041_581,
        0.027_081, 0.028_215, 0.006_903, 0.060_529,
    ], // H
    [
        0.052_408, 0.017_705, 0.020_262, 0.020_262, 0.045_729, 0.020_212, 0.009_756, 0.235_685,
        0.021_763, 0.181_800, 0.033_417, 0.016_885, 0.014_634, 0.012_758, 0.019_512, 0.029_384,
        0.036_119, 0.184_168, 0.004_878, 0.022_663,
    ], // I
    [
        0.053_490, 0.009_575, 0.039_033, 0.073_671, 0.018_000, 0.038_935, 0.018_794, 0.026_043,
        0.281_878, 0.052_089, 0.018_071, 0.044_688, 0.028_191, 0.046_386, 0.097_463, 0.056_604,
        0.036_865, 0.038_409, 0.004_979, 0.016_837,
    ], // K
    [
        0.052_781, 0.017_831, 0.014_854, 0.020_407, 0.046_055, 0.020_355, 0.009_825, 0.125_762,
        0.030_112, 0.345_573, 0.046_236, 0.017_006, 0.014_738, 0.017_652, 0.026_997, 0.029_593,
        0.036_376, 0.098_272, 0.006_749, 0.022_824,
    ], // L
    [
        0.054_759, 0.018_500, 0.021_171, 0.029_086, 0.047_780, 0.029_013, 0.014_004, 0.094_972,
        0.042_919, 0.189_955, 0.124_381, 0.024_238, 0.021_006, 0.034_565, 0.038_479, 0.042_179,
        0.037_739, 0.101_955, 0.009_620, 0.023_679,
    ], // M
    [
        0.038_146, 0.009_381, 0.072_179, 0.052_539, 0.017_635, 0.071_997, 0.034_753, 0.025_515,
        0.056_430, 0.037_147, 0.012_887, 0.294_367, 0.020_104, 0.033_080, 0.050_593, 0.076_189,
        0.049_620, 0.027_391, 0.003_551, 0.016_496,
    ], // N
    [
        0.059_994, 0.010_739, 0.043_780, 0.043_780, 0.014_695, 0.043_669, 0.015_343, 0.029_209,
        0.047_022, 0.042_525, 0.014_753, 0.026_556, 0.401_234, 0.027_565, 0.030_687, 0.046_212,
        0.041_347, 0.043_079, 0.004_065, 0.013_746,
    ], // P
    [
        0.056_090, 0.010_040, 0.056_231, 0.106_131, 0.018_875, 0.040_827, 0.027_074, 0.027_308,
        0.082_974, 0.054_620, 0.026_033, 0.046_859, 0.029_561, 0.173_270, 0.074_391, 0.059_355,
        0.038_656, 0.040_276, 0.007_172, 0.024_255,
    ], // Q
    [
        0.057_832, 0.010_352, 0.030_718, 0.057_978, 0.019_461, 0.042_096, 0.027_915, 0.028_157,
        0.117_533, 0.056_317, 0.019_538, 0.048_315, 0.022_186, 0.050_151, 0.273_233, 0.044_546,
        0.039_857, 0.030_227, 0.005_383, 0.018_204,
    ], // R
    [
        0.101_038, 0.018_085, 0.053_668, 0.053_668, 0.024_749, 0.073_545, 0.018_809, 0.035_807,
        0.057_643, 0.052_131, 0.018_085, 0.061_442, 0.028_213, 0.033_791, 0.037_618, 0.201_801,
        0.069_634, 0.038_440, 0.004_983, 0.016_850,
    ], // S
    [
        0.074_642, 0.018_355, 0.039_647, 0.039_647, 0.025_118, 0.039_548, 0.013_895, 0.049_926,
        0.042_584, 0.072_687, 0.018_355, 0.045_390, 0.028_634, 0.024_963, 0.038_179, 0.078_988,
        0.251_757, 0.073_633, 0.006_948, 0.017_102,
    ], // T
    [
        0.071_328, 0.017_540, 0.020_074, 0.027_578, 0.032_976, 0.027_508, 0.009_665, 0.169_955,
        0.029_621, 0.131_098, 0.033_106, 0.016_728, 0.019_917, 0.017_364, 0.019_330, 0.029_110,
        0.049_159, 0.250_658, 0.004_833, 0.022_452,
    ], // V
    [
        0.030_311, 0.014_068, 0.016_100, 0.022_119, 0.068_580, 0.041_643, 0.014_631, 0.027_854,
        0.023_758, 0.055_711, 0.019_328, 0.013_417, 0.011_628, 0.019_133, 0.021_300, 0.023_348,
        0.028_700, 0.029_902, 0.454_322, 0.064_148,
    ], // W
    [
        0.039_463, 0.013_332, 0.020_962, 0.028_798, 0.122_665, 0.028_725, 0.049_393, 0.049_820,
        0.030_931, 0.072_532, 0.018_316, 0.023_998, 0.015_139, 0.024_910, 0.027_731, 0.030_398,
        0.027_198, 0.053_483, 0.024_696, 0.297_509,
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
        // Verify canonical 0..20 background simplex sum vs extended 20..26 fallback priors
        let canon_bg_sum: f64 = BLOSUM62_BG_PROBS[..20].iter().map(|&p| f64::from(p)).sum();
        let ext_bg_sum: f64 = BLOSUM62_BG_PROBS[20..].iter().map(|&p| f64::from(p)).sum();
        assert!(
            (canon_bg_sum - 1.0).abs() < 1e-6,
            "canonical BLOSUM62_BG_PROBS[..20] must sum to 1.0, got {canon_bg_sum}"
        );
        assert!(
            (ext_bg_sum - 0.006).abs() < 1e-6,
            "extended BLOSUM62_BG_PROBS[20..] must sum to 0.006, got {ext_bg_sum}"
        );

        // Verify exact Karlin-Altschul ungapped partition sum with BLOSUM62_UNGAPPED_LAMBDA = 0.3176
        let mut ka_partition = 0.0f64;
        for a in 0..20 {
            for b in 0..20 {
                ka_partition += f64::from(BLOSUM62_BG_PROBS[a])
                    * f64::from(BLOSUM62_BG_PROBS[b])
                    * (BLOSUM62_UNGAPPED_LAMBDA * f64::from(BLOSUM62_SCORES[a][b])).exp();
            }
        }
        assert!(
            (ka_partition - 1.0).abs() < 0.005,
            "BLOSUM62 ungapped partition sum with lambda_u={BLOSUM62_UNGAPPED_LAMBDA} drifted from 1.0: {ka_partition}"
        );

        for (b, row) in BLOSUM62_CONDITIONAL_PROBS.iter().enumerate() {
            let sum: f32 = row.iter().copied().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "row {b} conditional probability sum {sum} drifted from 1.0"
            );
            assert!(row.iter().all(|&v| v > 0.0 && v.is_finite()));
            let z_b: f64 = (0..20)
                .map(|a| {
                    f64::from(BLOSUM62_BG_PROBS[a])
                        * (BLOSUM62_UNGAPPED_LAMBDA * f64::from(BLOSUM62_SCORES[a][b])).exp()
                })
                .sum();
            for (a, &prob) in row.iter().enumerate() {
                let expected = (f64::from(BLOSUM62_BG_PROBS[a])
                    * (BLOSUM62_UNGAPPED_LAMBDA * f64::from(BLOSUM62_SCORES[a][b])).exp())
                    / z_b;
                assert!(
                    (f64::from(prob) - expected).abs() < 2e-6,
                    "BLOSUM62_CONDITIONAL_PROBS[{b}][{a}] = {prob} drifted from lambda_u={BLOSUM62_UNGAPPED_LAMBDA} expected {expected}"
                );
            }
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
        let mut min_score = i8::MAX;
        let mut max_score = i8::MIN;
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
                min_score = min_score.min(s);
                max_score = max_score.max(s);
                assert_eq!(
                    s, FOLDSEEK_3DI_SCORES[j][i],
                    "FOLDSEEK_3DI_SCORES[{i}][{j}] must be symmetric"
                );
                assert!(
                    (-14..=10).contains(&s),
                    "FOLDSEEK_3DI_SCORES[{i}][{j}] = {s} out of [-14, +10]"
                );
                // 2 * s must stay strictly inside i8 so AVX2/WASM i16 striped Local SW never overflows
                assert!(i8::try_from(i32::from(s) * 2).is_ok());
                uniform_sum += i32::from(s);
            }
        }
        assert_eq!(min_score, -14);
        assert_eq!(max_score, 10);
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
