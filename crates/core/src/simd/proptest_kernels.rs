//! Differential SIMD vs. scalar reference property tests for `pvault_core::simd` (`RM-122` Wave 3).

use super::soa_mask64::{
    a3m_match_identity_pct, count_shared_non_gap_and_matches, eval_u8_coupled_lut32_ge_mask64,
    eval_u8_range_mask64, eval_u16_range_mask64, first_mismatch_offset,
};
use super::striped_dp::{
    NEG_INF_I16, PrecomputedSimdRowI16, StripedPssmProfileI16, score_striped_pssm_i16_scalar,
    score_striped_pssm_i16_simd, score_uniform_i16_matrix_scalar, score_uniform_i16_matrix_simd,
};
use super::swar_pack::{unpack_5bit_to_u8, unpack_5bit_to_u8_scalar};
use crate::types::Residue;
use proptest::prelude::*;

fn scalar_u8_range_mask64(col: &[u8], lo: u8, hi: u8) -> u64 {
    if lo > hi {
        return 0;
    }
    let mut mask = 0u64;
    for (i, &v) in col.iter().take(64).enumerate() {
        if v >= lo && v <= hi {
            mask |= 1u64 << i;
        }
    }
    mask
}

fn scalar_u16_range_mask64(col: &[u16], lo: u16, hi: u16) -> u64 {
    let mut mask = 0u64;
    for (i, &v) in col.iter().take(64).enumerate() {
        if v >= lo && v <= hi {
            mask |= 1u64 << i;
        }
    }
    mask
}

fn scalar_u8_coupled_lut32_ge_mask64(val_col: &[u8], idx_col: &[u8], lut32: &[u8; 32]) -> u64 {
    let mut mask = 0u64;
    let n = val_col.len().min(idx_col.len()).min(64);
    for i in 0..n {
        let req = lut32[usize::from(idx_col[i].min(31))];
        if val_col[i] >= req {
            mask |= 1u64 << i;
        }
    }
    mask
}

fn a3m_char_strategy() -> impl Strategy<Value = u8> {
    (0usize..11).prop_map(|i| b"ACDEGLW-.ag"[i])
}

proptest! {
    #[test]
    fn proptest_soa_mask64_u8_u16_and_coupled_lut_parity(
        vals_u8 in prop::collection::vec(any::<u8>(), 0..=513),
        idx_u8 in prop::collection::vec(any::<u8>(), 0..=513),
        vals_u16 in prop::collection::vec(any::<u16>(), 0..=513),
        lo8 in any::<u8>(),
        hi8 in any::<u8>(),
        lo16 in any::<u16>(),
        hi16 in any::<u16>(),
        lut32 in prop::array::uniform32(any::<u8>()),
    ) {
        for chunk in vals_u8.chunks(64) {
            prop_assert_eq!(eval_u8_range_mask64(chunk, lo8, hi8), scalar_u8_range_mask64(chunk, lo8, hi8));
        }
        let (lo16, hi16) = (lo16.min(hi16), lo16.max(hi16));
        for chunk in vals_u16.chunks(64) {
            prop_assert_eq!(eval_u16_range_mask64(chunk, lo16, hi16), scalar_u16_range_mask64(chunk, lo16, hi16));
        }
        let min_len = vals_u8.len().min(idx_u8.len());
        for off in (0..min_len).step_by(64) {
            let end = (off + 64).min(min_len);
            prop_assert_eq!(
                eval_u8_coupled_lut32_ge_mask64(&vals_u8[off..end], &idx_u8[off..end], &lut32),
                scalar_u8_coupled_lut32_ge_mask64(&vals_u8[off..end], &idx_u8[off..end], &lut32)
            );
        }
    }

    #[test]
    fn proptest_soa_a3m_identity_and_mismatch_parity(
        len in 0usize..=513,
        a in prop::collection::vec(a3m_char_strategy(), 0..=513),
        b in prop::collection::vec(a3m_char_strategy(), 0..=513),
    ) {
        let n = len.min(a.len()).min(b.len());
        let sa = &a[..n];
        let sb = &b[..n];

        let mut exp_shared = 0usize;
        let mut exp_matches = 0usize;
        let mut non_gap_a = 0usize;
        let mut non_gap_b = 0usize;
        for (&ca, &cb) in sa.iter().zip(sb.iter()) {
            let is_res_a = ca != b'-';
            let is_res_b = cb != b'-';
            if is_res_a {
                non_gap_a += 1;
            }
            if is_res_b {
                non_gap_b += 1;
            }
            if is_res_a && is_res_b {
                exp_shared += 1;
                if ca == cb {
                    exp_matches += 1;
                }
            }
        }
        prop_assert_eq!(count_shared_non_gap_and_matches(sa, sb), (exp_shared, exp_matches));

        let denom = non_gap_a.min(non_gap_b);
        let exp_pct = (exp_matches * 100)
            .checked_div(denom)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        prop_assert_eq!(a3m_match_identity_pct(sa, sb), exp_pct);

        let exp_first_mismatch = sa
            .iter()
            .zip(sb.iter())
            .position(|(x, y)| x != y)
            .unwrap_or(n);
        prop_assert_eq!(first_mismatch_offset(sa, sb), exp_first_mismatch);
    }

    #[test]
    fn proptest_striped_dp_uniform_i16_and_pssm_simd_vs_scalar(
        q_len in 1usize..=96,
        c_len in 1usize..=96,
        raw_rows in prop::collection::vec(prop::array::uniform26(-8i8..=12i8), 1..=96),
        raw_bias in prop::collection::vec(-4i8..=4i8, 1..=96),
        raw_gaps in prop::collection::vec((-14i16..=-6i16, -3i16..=-1i16), 1..=96),
        centroid_idx in prop::collection::vec(0u8..20, 1..=96),
    ) {
        let q = q_len.min(raw_rows.len()).min(raw_bias.len()).min(raw_gaps.len());
        let c = c_len.min(centroid_idx.len());
        let centroid: Vec<Residue> = centroid_idx[..c]
            .iter()
            .map(|&idx| Residue::from_u8(idx).expect("valid aa"))
            .collect();

        // 1. Uniform i16 matrix SIMD vs scalar
        let rows_i16: Vec<PrecomputedSimdRowI16> = raw_rows[..q]
            .iter()
            .zip(&raw_bias[..q])
            .map(|(r, &bias)| PrecomputedSimdRowI16::try_from_row(r, bias, -11, -1).expect("fits i8"))
            .collect();
        let mut h_simd = vec![0i16; c + 17];
        let mut f_simd = vec![NEG_INF_I16; c + 17];
        let mut h_scalar = vec![0i16; c + 17];
        let mut f_scalar = vec![NEG_INF_I16; c + 17];

        let simd_score = score_uniform_i16_matrix_simd(&rows_i16, &centroid, &mut h_simd, &mut f_simd);
        let scalar_score = score_uniform_i16_matrix_scalar(&rows_i16, &centroid, &mut h_scalar, &mut f_scalar);
        prop_assert_eq!(simd_score, scalar_score);

        // 2. Striped PSSM i16 SIMD vs scalar
        let profile = StripedPssmProfileI16::try_new(&raw_rows[..q], &raw_bias[..q], &raw_gaps[..q])
            .expect("valid profile dimensions");
        let pssm_simd = score_striped_pssm_i16_simd(&profile, &centroid);
        let pssm_scalar = score_striped_pssm_i16_scalar(&profile, &centroid);
        prop_assert_eq!(pssm_simd, pssm_scalar);
    }

    #[test]
    fn proptest_unpack_5bit_simd_vs_scalar_parity(
        raw_bytes in prop::collection::vec(any::<u8>(), 0..=340),
        out_len in 0usize..=520,
    ) {
        let mut out_simd = vec![0xFFu8; out_len];
        let mut out_scalar = vec![0xFFu8; out_len];
        let ok_simd = unpack_5bit_to_u8(&raw_bytes, &mut out_simd);
        let ok_scalar = unpack_5bit_to_u8_scalar(&raw_bytes, &mut out_scalar);
        prop_assert_eq!(ok_simd, ok_scalar);
        if ok_simd {
            prop_assert_eq!(&out_simd, &out_scalar);
            prop_assert!(out_simd.iter().all(|&b| b < 32));
        }
    }
}
