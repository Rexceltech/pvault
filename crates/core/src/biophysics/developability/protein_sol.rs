//! Published *E. coli* Cytosolic Expression Solubility Predictor (`Protein-Sol`).
//!
//! Implements the exact published 10-active-of-35-feature linear solubility model of
//! Hebditch, Carballo-Amador, Charonis, Curtis & Warwicker (2017) *Bioinformatics*
//! 33(19):3098–3100 (University of Manchester `protein-sol` `seq_reference_data.txt` /
//! `server_prediction_seq_export.pl`), trained on the Niwa et al. (2009) cell-free *E. coli*
//! dataset with zero re-fitting.
//!
//! Strictly applicable under `ConstructCompartmentIntent::Cytosolic` for mature chains
//! $\ge 20\text{ aa}$ and decoupled from pH 7.4 purification buffer isoelectric crash guidance
//! (`IsoelectricBufferAuditDto`).

use super::AaComposition;
use crate::types::Residue;

/// Experimental *E. coli* population average scaled solubility (`PopAvrSol = 0.4456 ≈ 0.45`,
/// Hebditch et al. 2017). Scores above `0.45` indicate above-average *E. coli* expression solubility.
pub const PROTEIN_SOL_POP_AVG_SCALED: f32 = 0.45;

/// Low *E. coli* cytosolic expression solubility warning threshold (`scaled_sol < 0.35`).
pub const PROTEIN_SOL_LOW_THRESHOLD: f32 = 0.35;

/// Minimum mature polypeptide length (`20 aa`) required to report `protein_sol_score`.
pub const PROTEIN_SOL_MIN_RESIDUES: usize = 20;

/// Minimum Wootton & Federhen (1993) 20-AA Shannon sequence entropy (`0.50 bits`) required for
/// globular-proteome empirical predictors (`Protein-Sol`, Hebditch et al. 2017; 1D PROSITE
/// cofactor regexes) to remain within their training applicability domain (`INV-W4B-SEG-GATE-5`).
///
/// Pure homopolymers (`H = 0.00 bits`, e.g. `A*200`, `C*80`, `Q*200`) and `>= 90%` single-residue
/// tracts (`H < 0.50 bits`) fall far outside the globular *E. coli* `eSol` distribution
/// (mean `H ≈ 4.00–4.11 bits`) and must abstain (`SKIPPED`).
pub const SEG_APPLICABILITY_MIN_ENTROPY_BITS: f32 = 0.50;

/// Closed applicability-domain outcome for Hebditch et al. (2017) `Protein-Sol` cytosolic
/// *E. coli* expression solubility evaluation (`INV-W4B-SEG-GATE-5`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ProteinSolEvalOutcome {
    /// Sequence satisfied both canonical length (`>= 20 aa`) and Wootton–Federhen SEG entropy
    /// (`H >= 0.50 bits`) applicability criteria; carries scaled solubility in `[0.0, 1.0]`.
    Scored(f32),
    /// Canonical residue count is below [`PROTEIN_SOL_MIN_RESIDUES`] (`20 aa`), including empty or
    /// ambiguity-dominated (`X*40`) inputs.
    SkippedTooShort { canonical_len: u16 },
    /// 20-AA Shannon sequence entropy is below [`SEG_APPLICABILITY_MIN_ENTROPY_BITS`] (`0.50 bits`),
    /// placing the sequence outside the globular *E. coli* `eSol` training domain.
    SkippedLowComplexity { shannon_entropy_bits: f32 },
}

/// Returns `true` iff `residues` contains at least one canonical amino acid and its 20-AA
/// Wootton & Federhen (1993) Shannon sequence entropy is strictly below
/// [`SEG_APPLICABILITY_MIN_ENTROPY_BITS`] (`0.50 bits`), identifying extreme homopolymers and
/// `>= 90%` single-residue low-complexity tracts (`INV-W4B-SEG-GATE-5`).
#[inline]
#[must_use]
pub fn is_extreme_low_complexity_homopolymer(residues: &[Residue]) -> bool {
    let comp = AaComposition::from_residues(residues);
    comp.canonical_len() > 0 && comp.shannon_entropy_bits() < SEG_APPLICABILITY_MIN_ENTROPY_BITS
}

/// Evaluates Hebditch et al. (2017) `Protein-Sol` scaled solubility with canonical-length and
/// Wootton & Federhen (1993) SEG Shannon entropy applicability-domain gating (`INV-W4B-SEG-GATE-5`).
#[must_use]
pub fn evaluate_protein_sol_with_seg_gate(residues: &[Residue]) -> ProteinSolEvalOutcome {
    let comp = AaComposition::from_residues(residues);
    let canon_u32 = comp.canonical_len();
    let canon_usize = usize::try_from(canon_u32).unwrap_or(usize::MAX);
    if canon_usize < PROTEIN_SOL_MIN_RESIDUES {
        return ProteinSolEvalOutcome::SkippedTooShort {
            canonical_len: u16::try_from(canon_u32).unwrap_or(u16::MAX),
        };
    }
    let entropy = comp.shannon_entropy_bits();
    if !entropy.is_finite() || entropy < SEG_APPLICABILITY_MIN_ENTROPY_BITS {
        return ProteinSolEvalOutcome::SkippedLowComplexity {
            shannon_entropy_bits: if entropy.is_finite() { entropy } else { 0.0 },
        };
    }
    let raw = comp.protein_sol_scaled_solubility();
    ProteinSolEvalOutcome::Scored((raw * 1000.0).round() / 1000.0)
}

/// Exact published Hebditch et al. (2017) `(low_avg, top_avg, |zscore_diff|)` parameters for the
/// 10 active features (`use_for_prob == 'y'` in `seq_reference_data.txt`).
const PROTEIN_SOL_ACTIVE_PARAMS: [(f64, f64, f64); 10] = [
    (-2.651, 1.042, 1.096),    // 0: K - R (%)
    (437.096, 188.055, 1.523), // 1: naa (total sequence length)
    (2.923, 2.259, 0.484),     // 2: H (%)
    (10.676, 9.202, 0.557),    // 3: L (%)
    (6.001, 7.112, 0.522),     // 4: V (%)
    (11.395, 13.657, 0.876),   // 5: D + E (%)
    (8.918, 6.447, 0.931),     // 6: F + W + Y (%)
    (0.016, 0.047, 1.105),     // 7: |K + R - D - E| / L (abs-charge)
    (0.150, 0.089, 0.711), // 8: Uversky/Prilusky FoldIndex = 2.785 * KD_norm - abs_charge - 1.151
    (4.113, 3.995, 1.382), // 9: 20-AA Shannon sequence entropy (bits)
];

const PROTEIN_SOL_WEIGHT_SUM: f64 =
    1.096 + 1.523 + 0.484 + 0.557 + 0.522 + 0.876 + 0.931 + 1.105 + 0.711 + 1.382;

impl AaComposition {
    /// Evaluates the exact published Hebditch et al. (2017) Protein-Sol scaled *E. coli*
    /// expression solubility score in `[0.0, 1.0]` directly from `AaComposition` in $O(1)$
    /// with zero heap allocations.
    ///
    /// Returns `0.0` for empty or non-canonical-only sequences (`canonical_len() == 0`).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled solubility is clamped strictly to [0.0, 1.0] before casting f64 -> f32"
    )]
    pub fn protein_sol_scaled_solubility(&self) -> f32 {
        let total = self.total_len();
        let n_canon = self.canonical_len();
        if total == 0 || n_canon == 0 {
            return 0.0;
        }
        let total_f64 = f64::from(total);
        let inv_total = 1.0_f64 / total_f64;
        let pct_scale = 100.0_f64 * inv_total;

        let n_d = f64::from(self.counts[Residue::D.as_usize()]);
        let n_e = f64::from(self.counts[Residue::E.as_usize()]);
        let n_f = f64::from(self.counts[Residue::F.as_usize()]);
        let n_h = f64::from(self.counts[Residue::H.as_usize()]);
        let n_k = f64::from(self.counts[Residue::K.as_usize()]);
        let n_l = f64::from(self.counts[Residue::L.as_usize()]);
        let n_r = f64::from(self.counts[Residue::R.as_usize()]);
        let n_v = f64::from(self.counts[Residue::V.as_usize()]);
        let n_w = f64::from(self.counts[Residue::W.as_usize()]);
        let n_y = f64::from(self.counts[Residue::Y.as_usize()]);

        let k_minus_r = (n_k - n_r) * pct_scale;
        let naa = total_f64;
        let h_pct = n_h * pct_scale;
        let l_pct = n_l * pct_scale;
        let v_pct = n_v * pct_scale;
        let d_plus_e = (n_d + n_e) * pct_scale;
        let f_w_y = (n_f + n_w + n_y) * pct_scale;
        let abs_charge = ((n_k + n_r) - (n_d + n_e)).abs() * inv_total;

        // Uversky (2000) / Prilusky (2005) FoldIndex using normalized Kyte-Doolittle (KD + 4.5) / 9.0
        // over canonical residues (matching Manchester seq_compositions_perc_pipeline_export.pl).
        let (gravy_tenths, gravy_valid) = self.gravy_tenths_sum();
        let gravy_denom = if gravy_valid > 0 {
            f64::from(gravy_valid)
        } else {
            f64::from(n_canon)
        };
        let gravy_canon = f64::from(gravy_tenths) / (10.0_f64 * gravy_denom);
        let kd_norm = (gravy_canon + 4.5_f64) / 9.0_f64;
        let fold_index = 2.785_f64 * kd_norm - abs_charge - 1.151_f64;

        let entropy = f64::from(self.shannon_entropy_bits());

        let features = [
            k_minus_r, naa, h_pct, l_pct, v_pct, d_plus_e, f_w_y, abs_charge, fold_index, entropy,
        ];

        let mut weighted_sum = 0.0_f64;
        for (val, (low_avg, top_avg, weight)) in features.into_iter().zip(PROTEIN_SOL_ACTIVE_PARAMS)
        {
            let clamped = if low_avg <= top_avg {
                val.clamp(low_avg, top_avg)
            } else {
                val.clamp(top_avg, low_avg)
            };
            let frac = (clamped - low_avg) / (top_avg - low_avg);
            weighted_sum += weight * frac;
        }
        (weighted_sum / PROTEIN_SOL_WEIGHT_SUM).clamp(0.0, 1.0) as f32
    }
}

/// Evaluates the exact published Hebditch et al. (2017) *Bioinformatics* 33:3098–3100
/// Protein-Sol scaled *E. coli* expression solubility score in `[0.0, 1.0]` (`PopAvrSol = 0.45`).
#[inline]
#[must_use]
pub fn protein_sol_scaled_solubility(residues: &[Residue]) -> f32 {
    if residues.is_empty() {
        return 0.0;
    }
    AaComposition::from_residues(residues).protein_sol_scaled_solubility()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn test_protein_sol_matches_manchester_published_reference_vectors() {
        // Official University of Manchester protein-sol `example.fasta` / `seq_prediction.txt`:
        // >P00547 (E. coli ThrC, 310 aa): scaled-sol = 0.336 (0.335 unrounded composition)
        let p00547 = parse_seq(concat!(
            "MVKVYAPASSANMSVGFDVLGAAVTPVDGALLGDVVTVEAAETFSLNNLGRFADKLPSEPRENIVYQCWERFCQELGKQIPVA",
            "MTLEKNMPIGSGLGSSACSVVAALMAMNEHCGKPLNDTRLLALMGELEGRISGSIHYDNVAPCFLGGMQLMIEENDIISQQVP",
            "GFDEWLWVLAYPGIKVSTAEARAILPAQYRRQDCIAHGRHLAGFIHACYSRQPELAAKLMKDVIAEPYRERLLPGFRQARQAV",
            "AEIGAVASGISGSGPTLFALCDKPETAQRVADWLGKNYLQNQEGFVHICRLDTAGARVLEN"
        ));
        let sol_p00547 = protein_sol_scaled_solubility(&p00547);
        assert!(
            (sol_p00547 - 0.335).abs() <= 0.002,
            "P00547 Protein-Sol expected ~0.335 (Manchester 0.336), got {sol_p00547}"
        );

        // >P61626 (LYSC_HUMAN, 148 aa): scaled-sol = 0.548
        let p61626 = parse_seq(concat!(
            "MKALIVLGLVLLSVTVQGKVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWC",
            "NDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV"
        ));
        let sol_p61626 = protein_sol_scaled_solubility(&p61626);
        assert!(
            (sol_p61626 - 0.548).abs() <= 0.002,
            "P61626 Protein-Sol expected ~0.548 (Manchester 0.548), got {sol_p61626}"
        );
    }

    #[test]
    fn test_protein_sol_monotonicity_and_degenerate_bounds() {
        assert_eq!(protein_sol_scaled_solubility(&[]), 0.0);
        assert_eq!(protein_sol_scaled_solubility(&[Residue::X; 40]), 0.0);

        // Replacing Arg with Lys raises K-R while holding length/charge/entropy similar.
        let arg_rich = parse_seq("RAAAAARAAAAARAAAAARAAAAARAAAAARAAAAA");
        let lys_rich = parse_seq("KAAAAAKAAAAAKAAAAAKAAAAAKAAAAAKAAAAA");
        assert!(
            protein_sol_scaled_solubility(&lys_rich) > protein_sol_scaled_solubility(&arg_rich),
            "K-R enrichment must monotonically increase Protein-Sol score"
        );

        // Acidic polar soluble protein vs neutral long aromatic/Leu/Arg/His-rich insoluble protein.
        let soluble = parse_seq("DEKDEKDEKVAEKDEKVAEKDEKVAEDEKVAEKDEK");
        let insoluble = parse_seq(&"FWYLHRACGNQSTMIWFLHD".repeat(20));
        let s_hi = protein_sol_scaled_solubility(&soluble);
        let s_lo = protein_sol_scaled_solubility(&insoluble);
        assert!(s_hi > PROTEIN_SOL_POP_AVG_SCALED, "got s_hi={s_hi}");
        assert!(s_lo < PROTEIN_SOL_LOW_THRESHOLD, "got s_lo={s_lo}");
        assert!((0.0..=1.0).contains(&s_hi));
        assert!((0.0..=1.0).contains(&s_lo));
    }
}
