//! Modality-Pure Per-Residue & Chain-Scalar Quality Quantization
//! (`pvault_3d::pdb_ingest::quality`, `RM-120`, `INV-P3D-PER-RESIDUE-CONFIDENCE`).

use pvault_core::types::{
    UNANNOTATED_PLDDT_SENTINEL, dequantize_experimental_bfactor_half,
    quantize_experimental_bfactor_half,
};

/// Modality-pure quantized per-residue and chain-scalar quality output (`RM-120`,
/// `INV-P3D-PER-RESIDUE-CONFIDENCE`, `INV-P3D-PACK-NMR-ELISION`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedChainQuality {
    /// Per-residue quantized quality (`Vec::new()` when elided on NMR or coordinate-only chains;
    /// otherwise `len == residues.len()`, storing `0..=100` `pLDDT` on predicted chains or
    /// `0` unannotated / `1..=255` `0.5 Å²` half-steps on experimental chains).
    pub quality_q: Vec<u8>,
    /// Section 4 Column `0` / Section 2 `RawConformationEntry::mean_quality_q` union byte.
    pub col0_mean_q: u8,
    /// Section 4 Column `1` worst-case quality union byte (`min_plddt_q` or `max_bfactor_h`).
    pub col1_worst_q: u8,
}

/// Quantizes per-residue $C_\alpha$ `B_iso_or_equiv` / `tempFactor` values according to modality:
/// - **Experimental (`is_experimental == true`)**:
///   - All `b_i <= 0.0` (e.g. Solution NMR): elides `quality_q` (`0 B`), `col0 = 0`, `col1 = 0`.
///   - Any `b_i > 0.0`: `quality_q[i] = 0` where `b_i <= 0.0` and `1..=255` (`0.5 Å²` steps) where
///     `b_i > 0.0`; `col0_mean_q` averages strictly over `{b_i | b_i > 0.0}`; `col1_worst_q = max_i`.
/// - **Predicted (`is_experimental == false`)**:
///   - All `b_i <= 0.0` and `global_plddt_override.is_none()` (coordinate-only upload): elides
///     `quality_q` (`0 B`), `col0 = UNANNOTATED_PLDDT_SENTINEL` (`255`), `col1 = 255`.
///   - Otherwise: `quality_q[i] = round(clamp(eff_b_i, 0.0, 100.0))`, `col0_mean_q = round(mean)`,
///     `col1_worst_q = min_i`.
#[must_use]
pub fn quantize_chain_quality(
    raw_b_factors: &[f32],
    global_plddt_override: Option<f32>,
    is_experimental: bool,
) -> QuantizedChainQuality {
    if is_experimental {
        let mut pos_sum = 0.0_f64;
        let mut pos_count = 0usize;
        for &b in raw_b_factors {
            if b.is_finite() && b > 0.0 {
                pos_sum += f64::from(b);
                pos_count += 1;
            }
        }
        if pos_count == 0 {
            return QuantizedChainQuality {
                quality_q: Vec::new(),
                col0_mean_q: 0,
                col1_worst_q: 0,
            };
        }
        let mut quality_q = Vec::with_capacity(raw_b_factors.len());
        let mut max_q = 0u8;
        for &b in raw_b_factors {
            let q = if b.is_finite() && b > 0.0 {
                quantize_experimental_bfactor_half(b)
            } else {
                0
            };
            max_q = max_q.max(q);
            quality_q.push(q);
        }
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "Positive residue count is bounded and positive mean B-factor is quantized into 1..=255"
        )]
        let mean_pos_b = (pos_sum / (pos_count as f64)) as f32;
        return QuantizedChainQuality {
            quality_q,
            col0_mean_q: quantize_experimental_bfactor_half(mean_pos_b),
            col1_worst_q: max_q,
        };
    }

    let any_pos = raw_b_factors.iter().any(|&b| b.is_finite() && b > 0.0);
    let valid_global = global_plddt_override.filter(|g| g.is_finite() && *g >= 0.0);
    if raw_b_factors.is_empty() || (!any_pos && valid_global.is_none()) {
        return QuantizedChainQuality {
            quality_q: Vec::new(),
            col0_mean_q: UNANNOTATED_PLDDT_SENTINEL,
            col1_worst_q: UNANNOTATED_PLDDT_SENTINEL,
        };
    }

    // Detect ESMFold / Boltz fractional [0.0, 1.0] per-residue pLDDT scale strictly once here
    // (`INV-S1B-7`); `global_plddt_override` is already canonically normalized to [0.0, 100.0]
    // during metadata extraction and is never double-scaled.
    let fractional_scale = if any_pos
        && raw_b_factors
            .iter()
            .filter(|b| b.is_finite() && **b > 0.0)
            .all(|&b| b <= 1.0)
    {
        100.0_f32
    } else {
        1.0_f32
    };

    let mut quality_q = Vec::with_capacity(raw_b_factors.len());
    let mut sum_eff = 0.0_f64;
    let mut min_q = 100u8;
    for &b in raw_b_factors {
        let eff = if any_pos {
            if b.is_finite() {
                (b * fractional_scale).clamp(0.0, 100.0)
            } else {
                0.0
            }
        } else {
            valid_global.unwrap_or(0.0).clamp(0.0, 100.0)
        };
        sum_eff += f64::from(eff);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "eff is clamped to [0.0, 100.0] before u8 cast"
        )]
        let q = eff.round().clamp(0.0, 100.0) as u8;
        min_q = min_q.min(q);
        quality_q.push(q);
    }
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Mean predicted pLDDT is clamped to [0.0, 100.0] before u8 cast"
    )]
    let col0_mean_q = ((sum_eff / (raw_b_factors.len() as f64)) as f32)
        .round()
        .clamp(0.0, 100.0) as u8;
    QuantizedChainQuality {
        quality_q,
        col0_mean_q,
        col1_worst_q: min_q,
    }
}

/// Recomputes modality-pure `(mean_plddt, mean_b_factor)` summary scalars from a sliced `quality_q`
/// sub-range (used by domain slicing so cropped disordered tails never contaminate sub-domain scalars).
#[must_use]
pub fn recompute_quality_scalars_from_slice(
    quality_q: &[u8],
    is_experimental: bool,
) -> (Option<u8>, Option<f32>) {
    if quality_q.is_empty() {
        return (None, None);
    }
    if is_experimental {
        let mut pos_sum = 0.0_f64;
        let mut pos_count = 0usize;
        for &q in quality_q {
            if let Some(b_ang) = dequantize_experimental_bfactor_half(q) {
                pos_sum += f64::from(b_ang);
                pos_count += 1;
            }
        }
        if pos_count == 0 {
            (None, None)
        } else {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "Domain slice length fits in f64/f32 and positive B-factor mean is rounded to 0.01 A^2"
            )]
            let mean_b = (((pos_sum / (pos_count as f64)) * 100.0).round() / 100.0) as f32;
            (None, Some(mean_b))
        }
    } else {
        let mut sum_p = 0u64;
        let mut count_p = 0u64;
        for &q in quality_q {
            if q <= 100 {
                sum_p += u64::from(q);
                count_p += 1;
            }
        }
        if count_p == 0 {
            (None, None)
        } else {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Mean over 0..=100 pLDDT values is clamped to [0.0, 100.0]"
            )]
            let mean_p = ((sum_p as f64) / (count_p as f64))
                .round()
                .clamp(0.0, 100.0) as u8;
            (Some(mean_p), None)
        }
    }
}
