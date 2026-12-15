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

/// Standard Robinson & Robinson (1991) / NCBI `blast_stat.c` (`STD_AMINO_ACID_FREQS`) background
/// amino acid probabilities for `Residue::ALL[0..26]`.
///
/// The 20 canonical amino acids (`0..20`) form a normalized probability simplex summing to `1.00000`.
/// Extended/ambiguous codes (`B, Z, J, U, O, X` at `20..26`) each carry an independent `0.001` fallback prior
/// (bringing the raw 26-element slice sum to `1.006`) and MUST NOT be summed together with `0..20` as a single simplex.
pub const BLOSUM62_BG_PROBS: [f32; 26] = [
    0.07805, // A (0)
    0.01925, // C (1)
    0.05364, // D (2)
    0.06295, // E (3)
    0.03856, // F (4)
    0.07377, // G (5)
    0.02199, // H (6)
    0.05142, // I (7)
    0.05744, // K (8)
    0.09019, // L (9)
    0.02243, // M (10)
    0.04487, // N (11)
    0.05203, // P (12)
    0.04264, // Q (13)
    0.05129, // R (14)
    0.07120, // S (15)
    0.05841, // T (16)
    0.06441, // V (17)
    0.01330, // W (18)
    0.03216, // Y (19)
    0.001,   // B (20)
    0.001,   // Z (21)
    0.001,   // J (22)
    0.001,   // U (23)
    0.001,   // O (24)
    0.001,   // X (25)
];

/// Maximum base-2 Shannon entropy over 20 canonical amino acids (`log2(20) ~= 4.321928` bits).
pub const LOG2_20_BITS: f32 = 4.321_928_f32;

/// Exact 5-decimal integer (`* 100_000`) representation of canonical Robinson & Robinson (1991)
/// [`BLOSUM62_BG_PROBS`] (`0..20`), summing to exactly `100_000` with zero rounding drift.
pub const BLOSUM62_BG_PER_100K: [i32; 20] = [
    7805, 1925, 5364, 6295, 3856, 7377, 2199, 5142, 5744, 9019, 2243, 4487, 5203, 4264, 5129, 7120,
    5841, 6441, 1330, 3216,
];

const _: () = {
    let mut sum = 0i32;
    let mut i = 0usize;
    while i < 20 {
        sum += BLOSUM62_BG_PER_100K[i];
        i += 1;
    }
    assert!(sum == 100_000);
};

/// Largest-remainder rounded permil (`* 1000`) representation of canonical Robinson & Robinson (1991)
/// [`BLOSUM62_BG_PROBS`] (`0..20`), summing to exactly `1000` (used for compact 10-bit tie-break keys).
pub const BLOSUM62_BG_PERMIL: [i32; 20] = [
    78, 19, 54, 63, 39, 74, 22, 51, 58, 90, 23, 45, 52, 43, 51, 71, 58, 64, 13, 32,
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

/// Exact ungapped BLOSUM62 Karlin-Altschul scale parameter
/// (`lambda_u = 0.3176059574949146` nats/score unit; Altschul et al. 1997, 2001; NCBI `blast_stat.c`)
/// solving `sum_{a,b in 0..20} p_a * p_b * exp(lambda_u * S_ab) = 1.0` directly on
/// Robinson & Robinson (1991) [`BLOSUM62_BG_PROBS`] and [`BLOSUM62_SCORES`].
pub const BLOSUM62_UNGAPPED_LAMBDA: f64 = 0.317_605_957_494_914_6;

/// Exact ungapped BLOSUM62 Karlin-Altschul relative entropy
/// (`H_u = lambda_u * sum_{a,b < 20} p_a * p_b * S_ab * exp(lambda_u * S_ab) ~= 0.401215` nats/res)
/// on Robinson & Robinson (1991) [`BLOSUM62_BG_PROBS`] and [`BLOSUM62_SCORES`].
pub const BLOSUM62_UNGAPPED_H: f64 = 0.401_214_522_815_810_8;

/// Exact half-bit BLOSUM62 background pair expectation
/// $\mu_{\text{bg}} = \sum_{a,b < 20} \tilde{p}_a \tilde{p}_b S_{\text{B62}}(a,b) \approx -0.952124$
/// computed at compile time directly from normalized [`BLOSUM62_BG_PROBS`] and [`BLOSUM62_SCORES`].
pub const BLOSUM62_BG_PAIR_MU: f64 = {
    let mut sum_p = 0.0_f64;
    let mut i = 0usize;
    while i < 20 {
        sum_p += BLOSUM62_BG_PROBS[i] as f64;
        i += 1;
    }
    let inv_p = 1.0_f64 / sum_p;
    let mut mu = 0.0_f64;
    let mut a = 0usize;
    while a < 20 {
        let pa = (BLOSUM62_BG_PROBS[a] as f64) * inv_p;
        let mut b = 0usize;
        while b < 20 {
            let pb = (BLOSUM62_BG_PROBS[b] as f64) * inv_p;
            mu += pa * pb * (BLOSUM62_SCORES[a][b] as f64);
            b += 1;
        }
        a += 1;
    }
    mu
};

/// Canonical NCBI BLAST gapped BLOSUM62 (`-11/-1`, first-gap `-12`) Karlin-Altschul scale parameter
/// ($\lambda = 0.267$ nats/score unit; Altschul & Gish 1996; Altschul et al. 1997, 2001).
pub const BLOSUM62_GAPPED_LAMBDA_11_1: f64 = 0.267;

/// Exact normalized BLOSUM62 conditional transition probabilities `BLOSUM62_CONDITIONAL_PROBS[b][a]`
/// (`P(a | b) = p_a * exp(BLOSUM62_UNGAPPED_LAMBDA * S(a, b)) / Z_b`, `1,600 B` in `.rodata`,
/// Robinson & Robinson 1991; Henikoff & Henikoff 1996 *CABIOS* 12:135-143; Altschul et al. 1997 *NAR* 25:3389-3402).
///
/// Row `b` sums to `1.0` (`< 1e-6`) for all canonical residues `b in 0..20`.
pub const BLOSUM62_CONDITIONAL_PROBS: [[f32; 20]; 20] = [
    [
        0.274_903_6,
        0.019_032_7,
        0.028_098_9,
        0.045_303_4,
        0.020_199_4,
        0.072_937_2,
        0.011_519_3,
        0.037_005_6,
        0.041_338_0,
        0.064_907_3,
        0.016_142_3,
        0.023_504_8,
        0.037_444_6,
        0.030_686_8,
        0.036_912_0,
        0.096_712_8,
        0.057_750_6,
        0.063_682_9,
        0.005_071_3,
        0.016_846_8,
    ], // A
    [
        0.087_712_2,
        0.377_162_3,
        0.023_247_3,
        0.019_858_4,
        0.022_959_1,
        0.031_971_5,
        0.009_530_3,
        0.042_061_5,
        0.024_894_2,
        0.073_775_3,
        0.018_347_7,
        0.019_446_4,
        0.022_549_5,
        0.018_479_9,
        0.022_228_8,
        0.058_241_5,
        0.047_779_3,
        0.052_687_3,
        0.007_919_0,
        0.019_148_5,
    ], // C
    [
        0.040_052_9,
        0.007_190_5,
        0.349_322,
        0.115_078_7,
        0.014_403_4,
        0.052_008_6,
        0.015_503_2,
        0.019_207_0,
        0.040_495_8,
        0.024_521_7,
        0.008_378_3,
        0.059_706_4,
        0.036_681_7,
        0.041_299_7,
        0.026_320_5,
        0.068_962_0,
        0.041_179_7,
        0.024_059_1,
        0.003_616_1,
        0.012_012_8,
    ], // D
    [
        0.052_729_6,
        0.005_015_4,
        0.093_966_7,
        0.285_946_2,
        0.013_802_2,
        0.036_276_6,
        0.020_409_9,
        0.018_405_4,
        0.073_242_8,
        0.032_282_8,
        0.011_030_0,
        0.041_645_9,
        0.035_150_8,
        0.074_696_8,
        0.047_604_6,
        0.066_084_0,
        0.039_461_1,
        0.031_673_8,
        0.004_760_6,
        0.015_814_8,
    ], // E
    [
        0.047_434_9,
        0.011_699_2,
        0.023_729_0,
        0.027_847_5,
        0.297_397_8,
        0.032_634_0,
        0.018_360_5,
        0.058_982_8,
        0.025_410_0,
        0.103_455_1,
        0.025_729_0,
        0.019_849_3,
        0.016_753_6,
        0.018_862_8,
        0.022_689_4,
        0.043_271_8,
        0.035_498_6,
        0.053_779_0,
        0.020_959_4,
        0.095_656_2,
    ], // F
    [
        0.075_933_6,
        0.007_222_5,
        0.037_985_3,
        0.032_448_0,
        0.014_467_5,
        0.482_556_2,
        0.011_334_9,
        0.014_042_8,
        0.029_607_8,
        0.024_631_0,
        0.008_415_6,
        0.043_653_3,
        0.026_819_2,
        0.021_979_1,
        0.026_437_8,
        0.069_269_3,
        0.030_107_8,
        0.024_166_3,
        0.006_855_6,
        0.012_066_3,
    ], // G
    [
        0.042_906_3,
        0.007_702_7,
        0.040_510_9,
        0.065_315_0,
        0.029_121_9,
        0.040_553_5,
        0.289_546_6,
        0.020_575_3,
        0.043_380_7,
        0.036_088_8,
        0.012_330_4,
        0.063_959_9,
        0.028_602_4,
        0.044_242_0,
        0.053_216_9,
        0.053_772_8,
        0.032_109_6,
        0.025_773_1,
        0.007_311_4,
        0.062_979_9,
    ], // H
    [
        0.060_483_6,
        0.014_917_5,
        0.022_023_4,
        0.025_845_9,
        0.041_052_2,
        0.022_046_5,
        0.009_028_6,
        0.195_015_4,
        0.023_583_6,
        0.181_228_4,
        0.032_806_7,
        0.018_422_6,
        0.021_362_4,
        0.017_507_0,
        0.021_058_5,
        0.040_161_5,
        0.045_263_9,
        0.177_809_8,
        0.005_460_7,
        0.024_921_9,
    ], // I
    [
        0.055_001_1,
        0.007_187_2,
        0.037_799_6,
        0.083_726_5,
        0.014_396_8,
        0.037_839_3,
        0.015_496_1,
        0.019_198_2,
        0.272_157_1,
        0.046_261_7,
        0.015_806_2,
        0.043_439_9,
        0.036_665_0,
        0.056_713_2,
        0.093_720_4,
        0.068_930_7,
        0.041_160_9,
        0.033_038_2,
        0.004_965_7,
        0.016_496_0,
    ], // K
    [
        0.059_467_9,
        0.014_667_0,
        0.015_761_4,
        0.025_411_9,
        0.040_362_8,
        0.021_676_3,
        0.008_877_0,
        0.101_588_7,
        0.031_855_9,
        0.336_310_8,
        0.044_314_2,
        0.018_113_3,
        0.021_003_6,
        0.023_647_9,
        0.028_445_1,
        0.039_487_1,
        0.044_503_8,
        0.092_625_8,
        0.007_376_1,
        0.024_503_4,
    ], // L
    [
        0.060_232_4,
        0.014_855_5,
        0.021_931_9,
        0.035_360_5,
        0.040_881_7,
        0.030_162_5,
        0.012_352_3,
        0.074_895_9,
        0.044_327_3,
        0.180_475_8,
        0.116_384,
        0.025_204_5,
        0.029_226_5,
        0.045_207_3,
        0.039_581_3,
        0.054_946_1,
        0.045_075_9,
        0.093_816_5,
        0.010_263_8,
        0.024_818_4,
    ], // M
    [
        0.039_262_6,
        0.007_048_6,
        0.069_967_8,
        0.059_768_3,
        0.014_119_1,
        0.070_041_4,
        0.028_683_7,
        0.018_828_0,
        0.054_536_8,
        0.033_024_0,
        0.011_283_3,
        0.286_442_9,
        0.026_173_4,
        0.040_484_8,
        0.048_697_6,
        0.092_873_0,
        0.055_457_7,
        0.023_584_4,
        0.003_544_8,
        0.016_177_9,
    ], // N
    [
        0.055_363_0,
        0.007_234_5,
        0.038_048_3,
        0.044_652_2,
        0.010_548_2,
        0.038_088_4,
        0.011_353_7,
        0.019_324_6,
        0.040_743_8,
        0.033_895_0,
        0.011_580_9,
        0.023_166_9,
        0.468_356_8,
        0.030_245_7,
        0.026_481_7,
        0.050_504_1,
        0.041_431_8,
        0.033_255_7,
        0.003_638_3,
        0.012_086_3,
    ], // P
    [
        0.055_600_8,
        0.007_265_6,
        0.052_496_6,
        0.116_280_6,
        0.014_553_8,
        0.038_251_9,
        0.021_521_3,
        0.019_407_6,
        0.077_230_9,
        0.046_766_2,
        0.021_951_9,
        0.043_913_5,
        0.037_064_8,
        0.204_235_9,
        0.068_962_0,
        0.069_682_3,
        0.041_609_7,
        0.033_398_5,
        0.006_896_4,
        0.022_909_9,
    ], // Q
    [
        0.059_972_9,
        0.007_836_9,
        0.030_001_0,
        0.066_452_6,
        0.015_698_2,
        0.041_259_8,
        0.023_213_6,
        0.020_933_6,
        0.114_445_8,
        0.050_443_6,
        0.017_235_0,
        0.047_366_6,
        0.029_100_5,
        0.061_839_8,
        0.264_985_2,
        0.054_709_4,
        0.044_881_7,
        0.026_222_0,
        0.005_414_6,
        0.017_987_2,
    ], // R
    [
        0.100_541_7,
        0.013_138_2,
        0.050_295_3,
        0.059_024_8,
        0.019_156_1,
        0.069_170_2,
        0.015_008_2,
        0.025_544_8,
        0.053_858_4,
        0.044_805_2,
        0.015_308_5,
        0.057_800_2,
        0.035_510_6,
        0.039_981_2,
        0.035_005_6,
        0.237_824_7,
        0.075_242_1,
        0.031_998_0,
        0.004_809_4,
        0.015_976_7,
    ], // S
    [
        0.075_586_3,
        0.013_569_6,
        0.037_811_5,
        0.044_374_3,
        0.019_785_1,
        0.037_851_3,
        0.011_283_0,
        0.036_246_6,
        0.040_490_2,
        0.063_576_1,
        0.015_811_2,
        0.043_453_6,
        0.036_676_6,
        0.030_057_5,
        0.036_155_0,
        0.094_729_3,
        0.276_840_6,
        0.062_376_8,
        0.006_824_2,
        0.016_501_3,
    ], // T
    [
        0.080_385_1,
        0.014_431_1,
        0.021_305_3,
        0.034_350_2,
        0.028_907_1,
        0.029_300_8,
        0.008_734_2,
        0.137_321_4,
        0.031_343_5,
        0.127_613_2,
        0.031_737_0,
        0.017_822_0,
        0.028_391_4,
        0.023_267_6,
        0.020_371_9,
        0.038_852_0,
        0.060_157_5,
        0.236_316_5,
        0.005_282_6,
        0.024_109_3,
    ], // V
    [
        0.032_000_7,
        0.010_843_1,
        0.016_008_1,
        0.025_809_7,
        0.056_319_9,
        0.041_552_9,
        0.012_386_4,
        0.021_082_3,
        0.023_550_6,
        0.050_801_9,
        0.017_357_4,
        0.013_390_9,
        0.015_527_7,
        0.024_018_1,
        0.021_029_0,
        0.029_192_2,
        0.032_901_0,
        0.026_408_3,
        0.465_287_8,
        0.064_532_0,
    ], // W
    [
        0.042_846_2,
        0.010_567_4,
        0.021_433_5,
        0.034_556_9,
        0.103_597_4,
        0.029_477_1,
        0.043_003_4,
        0.038_779_8,
        0.031_532_2,
        0.068_019_3,
        0.016_916_2,
        0.024_631_8,
        0.020_790_2,
        0.032_158_1,
        0.028_156_1,
        0.039_085_8,
        0.032_064_6,
        0.048_576_6,
        0.026_009_3,
        0.307_798_1,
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

        // Verify exact Karlin-Altschul ungapped partition sum with Robinson & Robinson (1991) lambda_u
        let mut ka_partition = 0.0f64;
        let mut expected_h = 0.0f64;
        let mut expected_mu = 0.0f64;
        for a in 0..20 {
            for b in 0..20 {
                let pa = f64::from(BLOSUM62_BG_PROBS[a]) / canon_bg_sum;
                let pb = f64::from(BLOSUM62_BG_PROBS[b]) / canon_bg_sum;
                let s = f64::from(BLOSUM62_SCORES[a][b]);
                let term = pa * pb * (BLOSUM62_UNGAPPED_LAMBDA * s).exp();
                ka_partition += term;
                expected_h += term * BLOSUM62_UNGAPPED_LAMBDA * s;
                expected_mu += pa * pb * s;
            }
        }
        assert!(
            (ka_partition - 1.0).abs() < 1e-6,
            "BLOSUM62 ungapped partition sum with lambda_u={BLOSUM62_UNGAPPED_LAMBDA} drifted from 1.0: {ka_partition}"
        );
        assert!(
            (expected_h - BLOSUM62_UNGAPPED_H).abs() < 1e-12,
            "BLOSUM62_UNGAPPED_H mismatch: {expected_h} vs {BLOSUM62_UNGAPPED_H}"
        );
        assert!(
            (expected_mu - BLOSUM62_BG_PAIR_MU).abs() < 1e-12,
            "BLOSUM62_BG_PAIR_MU mismatch: {expected_mu} vs {BLOSUM62_BG_PAIR_MU}"
        );
        for a in 0..20 {
            let p100k = f64::from(BLOSUM62_BG_PER_100K[a]) * 1.0e-5;
            assert!(
                (p100k - f64::from(BLOSUM62_BG_PROBS[a])).abs() < 1e-7,
                "BLOSUM62_BG_PER_100K[{a}] drifted from BLOSUM62_BG_PROBS[{a}]"
            );
        }

        for (b, row) in BLOSUM62_CONDITIONAL_PROBS.iter().enumerate() {
            let sum: f32 = row.iter().copied().sum();
            assert!(
                (sum - 1.0).abs() < 1e-6,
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
                    (f64::from(prob) - expected).abs() < 1e-6,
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
