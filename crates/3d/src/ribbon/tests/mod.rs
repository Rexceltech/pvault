//! Unit tests for `pvault_3d::ribbon` (`INV-WASM-CANONICAL-3D-REPS`).

mod backbone_and_cartoon;
mod coloring_and_recolor;

use super::*;
use pvault_core::types::CentroidCol0;
use pvault_core::wire::WireColumnStat;

pub(super) fn make_helix_ca_trace(n: usize) -> Vec<[f32; 3]> {
    (0..n)
        .map(|i| {
            let theta = (i as f32) * 1.745_329_3;
            [2.3 * theta.cos(), 2.3 * theta.sin(), (i as f32) * 1.5]
        })
        .collect()
}

pub(super) fn make_sheet_ca_trace(n: usize) -> Vec<[f32; 3]> {
    (0..n)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            [(i as f32) * 3.3, 0.7 * sign, 0.0]
        })
        .collect()
}

pub(super) fn build_test_stats_10(seq: &[Residue; 10]) -> Vec<WireColumnStat> {
    (0..seq.len())
        .map(|i| {
            let h = if i < 5 { 0.20 } else { 2.15 };
            WireColumnStat {
                col_idx: CentroidCol0::try_from_usize(i).unwrap_or(CentroidCol0::ZERO),
                dominant_residue: seq[i],
                occupancy: 0.95,
                shannon_entropy_bits: h,
                info_content_bits: 4.321_928 - h,
                top_residues: [pvault_core::types::LogoResidueCount {
                    residue: seq[i],
                    count: 10,
                }; 4],
            }
        })
        .collect()
}
