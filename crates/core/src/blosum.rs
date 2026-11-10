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
        9, 3, 2, 0, -4, -5, -3, -7, -8, -8, -5, -6, -3, 0, -2, -6, -8, -8, -8, -8, 0,
    ],
    [
        3, 8, 4, -4, -7, -5, -4, -8, -8, -8, -7, -4, -7, -4, -5, -8, -8, -8, -8, -8, 0,
    ],
    [
        2, 4, 8, -4, -3, -4, -3, -7, -8, -8, -5, -5, -4, -1, -1, -6, -8, -8, -8, -8, 0,
    ],
    [
        0, -4, -4, 9, 3, -7, -5, 0, -2, -3, -6, -8, -2, -1, -3, -1, -4, -2, -3, -5, 0,
    ],
    [
        -4, -7, -3, 3, 8, -8, -7, -2, -3, -3, -8, -8, -4, -3, -2, 0, -3, 1, -3, -5, 0,
    ],
    [
        -5, -5, -4, -7, -8, 9, 1, -3, -6, -8, -1, -2, 0, -1, -3, -7, -8, -8, -8, -8, 0,
    ],
    [
        -3, -4, -3, -5, -7, 1, 8, -4, -5, -4, 1, 0, 2, -1, -1, -5, -8, -8, -8, -5, 0,
    ],
    [
        -7, -8, -7, 0, -2, -3, -4, 9, 3, 0, -1, -4, 1, -6, -4, -1, -5, -7, -4, -2, 0,
    ],
    [
        -8, -8, -8, -2, -3, -6, -5, 3, 7, 0, -6, -8, -1, -8, -5, -2, -2, -5, -2, -1, 0,
    ],
    [
        -8, -8, -8, -3, -3, -8, -4, 0, 0, 7, -6, -8, -1, -7, -5, -2, -2, -5, -1, -1, 0,
    ],
    [
        -5, -7, -5, -6, -8, -1, 1, -1, -6, -6, 9, 3, 0, -4, -3, -7, -8, -8, -8, -8, 0,
    ],
    [
        -6, -4, -5, -8, -8, -2, 0, -4, -8, -8, 3, 8, -5, -5, -5, -8, -8, -8, -8, -8, 0,
    ],
    [
        -3, -7, -4, -2, -4, 0, 2, 1, -1, -1, 0, -5, 7, -1, 1, -1, -7, -8, -6, -4, 0,
    ],
    [
        0, -4, -1, -1, -3, -1, -1, -6, -8, -7, -4, -5, -1, 8, 1, -5, -8, -8, -8, -8, 0,
    ],
    [
        -2, -5, -1, -3, -2, -3, -1, -4, -5, -5, -3, -5, 1, 1, 6, 0, -6, -6, -7, -8, 0,
    ],
    [
        -6, -8, -6, -1, 0, -7, -5, -1, -2, -2, -7, -8, -1, -5, 0, 7, -1, -4, -3, -4, 0,
    ],
    [
        -8, -8, -8, -4, -3, -8, -8, -5, -2, -2, -8, -8, -7, -8, -6, -1, 5, -2, 2, -3, 0,
    ],
    [
        -8, -8, -8, -2, 1, -8, -8, -7, -5, -5, -8, -8, -8, -8, -6, -4, -2, 6, -2, -5, 0,
    ],
    [
        -8, -8, -8, -3, -3, -8, -8, -4, -2, -1, -8, -8, -6, -8, -7, -3, 2, -2, 5, -2, 0,
    ],
    [
        -8, -8, -8, -5, -5, -8, -5, -2, -1, -1, -8, -8, -4, -8, -8, -4, -3, -5, -2, 6, 0,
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
