//! Information-Theoretic Nucleotide-vs-Protein Sequence Detector (`INV-W1A-NT-INFO-1`,
//! `INV-P1-6-M-PREFIX-NT`).
//!
//! Single-source-of-truth detector shared across `pvault-audit::fasta_input` and
//! `pvault-core::epistasis::evaluator` batch ranking (`INV-SCI-SINGLE-SOURCE`).

use crate::blosum::BLOSUM62_BG_PROBS;
use crate::types::Residue;

/// Minimum residue length (`15`) required before invoking nucleotide-vs-protein classification.
pub const MIN_NUCLEOTIDE_DETECT_LEN: usize = 15;

/// Minimum residue length (`30`) required for an initiator-`M`-prefixed sequence (`MATGC...`)
/// to be evaluated as a nucleotide sequence rather than a short `Met1`-initiated peptide.
pub const MIN_M_PREFIX_NUCLEOTIDE_DETECT_LEN: usize = 30;

/// Minimum full-sequence Neyman–Pearson log-likelihood ratio (`20.0` bits, including the
/// leading-`M` penalty) required to classify an `M`-prefixed sequence (`len >= 30`) as
/// nucleotide-like (`INV-P1-6-M-PREFIX-NT`).
pub const MIN_M_PREFIX_NUCLEOTIDE_LLR_BITS: f64 = 20.0;

/// Quantitative evidence returned when a polypeptide input is statistically far more likely to
/// be a raw DNA/RNA nucleotide sequence than a protein (`INV-W1A-NT-INFO-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NucleotideLikelihoodEvidence {
    pub nt_count: usize,
    pub entropy_bits: f64,
    pub llr_bits: f64,
}

/// Information-theoretic nucleotide-vs-protein detector (`INV-W1A-NT-INFO-1`, `INV-P1-6-M-PREFIX-NT`).
///
/// Requires ALL conditions simultaneously:
/// 1. `residues.len() >= 15`.
/// 2. If leading residue is `M`:
///    - For `15 <= len < 30`, returns `None` (protects short `Met1`-initiated peptides).
///    - For `len >= 30`, evaluates `{A, C, G, T, U, N}` purity (`>= 98%`) on `residues[1..]` and
///      requires full-sequence Neyman–Pearson `llr_bits > 20.0` (including the leading-`M` penalty).
/// 3. If leading residue is not `M`: `{A, C, G, T, U, N}` purity is `100%` for `15 <= len < 30`
///    and `>= 98%` for `len >= 30`, with `llr_bits > 0.0`.
/// 4. 4-state canonical base Shannon entropy (`{A, C, G, T∪U}`) satisfies `H > 1.0` bit
///    (mathematically rejecting all homopolymers `H = 0` and 2-letter repeats `H <= 1.0`).
/// 5. Positive Neyman–Pearson log-likelihood ratio `sum log2(p_NT(x) / p_AA(x))` against
///    Swiss-Prot / Robinson–Robinson background amino-acid frequencies (`BLOSUM62_BG_PROBS`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue counts are bounded by MAX_SEQ_LEN (65,535) and fit exactly in f64 mantissa"
)]
pub fn evaluate_nucleotide_like_sequence(
    residues: &[Residue],
) -> Option<NucleotideLikelihoodEvidence> {
    let len = residues.len();
    if len < MIN_NUCLEOTIDE_DETECT_LEN {
        return None;
    }
    let has_m_prefix = residues.first().copied() == Some(Residue::M);
    if has_m_prefix && len < MIN_M_PREFIX_NUCLEOTIDE_DETECT_LEN {
        return None;
    }

    let purity_slice = if has_m_prefix {
        &residues[1..]
    } else {
        residues
    };
    let purity_len = purity_slice.len();
    let mut a_cnt = 0usize;
    let mut c_cnt = 0usize;
    let mut g_cnt = 0usize;
    let mut t_cnt = 0usize;
    let mut u_cnt = 0usize;
    let mut n_cnt = 0usize;
    for &res in purity_slice {
        match res {
            Residue::A => a_cnt += 1,
            Residue::C => c_cnt += 1,
            Residue::G => g_cnt += 1,
            Residue::T => t_cnt += 1,
            Residue::U => u_cnt += 1,
            Residue::N => n_cnt += 1,
            _ => {}
        }
    }
    let nt_count = a_cnt + c_cnt + g_cnt + t_cnt + u_cnt + n_cnt;
    let purity_ok = if len < MIN_M_PREFIX_NUCLEOTIDE_DETECT_LEN {
        nt_count == purity_len
    } else {
        nt_count.saturating_mul(100) >= purity_len.saturating_mul(98)
    };
    if !purity_ok {
        return None;
    }

    let canon_counts = [a_cnt, c_cnt, g_cnt, t_cnt + u_cnt];
    let canon_total: usize = canon_counts.iter().sum();
    if canon_total == 0 {
        return None;
    }
    let inv_canon = 1.0 / (canon_total as f64);
    let mut entropy_bits = 0.0f64;
    for cnt in canon_counts {
        if cnt > 0 {
            let p = (cnt as f64) * inv_canon;
            entropy_bits -= p * p.log2();
        }
    }
    if entropy_bits <= 1.0 {
        return None;
    }

    let is_rna = u_cnt > t_cnt;
    let mut llr_bits = 0.0f64;
    for &res in residues {
        let p_nt: f64 = match res {
            Residue::A | Residue::C | Residue::G => 0.2475,
            Residue::T => {
                if is_rna {
                    5e-5
                } else {
                    0.2475
                }
            }
            Residue::U => {
                if is_rna {
                    0.2475
                } else {
                    5e-5
                }
            }
            Residue::N => 0.009,
            _ => 5e-5,
        };
        let p_aa = f64::from(BLOSUM62_BG_PROBS[res.as_usize()]).max(1e-6);
        llr_bits += (p_nt / p_aa).log2();
    }
    let min_llr = if has_m_prefix {
        MIN_M_PREFIX_NUCLEOTIDE_LLR_BITS
    } else {
        0.0
    };
    (llr_bits.is_finite() && llr_bits > min_llr).then_some(NucleotideLikelihoodEvidence {
        nt_count,
        entropy_bits,
        llr_bits,
    })
}
