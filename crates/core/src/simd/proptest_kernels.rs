//! Differential SIMD vs. scalar reference property tests for `pvault_core::simd` (`RM-122` Wave 3 & `RM-110` `INV-SIMD-AARCH64-PARITY`).

use super::soa_mask64::{
    a3m_match_identity_pct, count_shared_non_gap_and_matches, eval_u8_coupled_lut32_ge_mask64,
    eval_u8_range_mask16_exact, eval_u8_range_mask64, eval_u16_range_mask16_exact,
    eval_u16_range_mask64, eval_u32_adj_diff_range_mask64, eval_u32_adj_diff_range_mask64_scalar,
    first_mismatch_offset, minmax_raw_seq_biophys,
};
use super::stockholm_gap::{
    extract_stockholm_non_gap_positions, extract_stockholm_non_gap_positions_scalar,
};
use super::striped_dp::{
    JointLocalSwScratch, JointLocalSwSimdParams, NEG_INF_I16, NEG_INF_I32, PrecomputedSimdRowI16,
    ScoreOnlySimdRowParams, ScoreOnlySimdRowParamsI16, ScoreOnlySimdRowState,
    ScoreOnlySimdRowStateI16, SimdBitmaskCounter16, StripedProfileI32, StripedPssmProfileI16,
    score_local_sw_joint_1d_3di_simd, score_local_sw_joint_i32_scalar, score_striped_i32_scalar,
    score_striped_i32_simd, score_striped_pssm_i16_scalar, score_striped_pssm_i16_simd,
    score_uniform_i16_matrix_scalar, score_uniform_i16_matrix_simd,
    score_uniform_i32_matrix_scalar, score_uniform_i32_matrix_simd,
    step_score_only_row_uniform_i16_scalar, step_score_only_row_uniform_i16_simd,
    step_score_only_row_uniform_scalar, step_score_only_row_uniform_simd,
};
use super::swar_pack::{unpack_5bit_to_u8, unpack_5bit_to_u8_scalar};
use crate::blosum::FOLDSEEK_3DI_SCORES;
use crate::types::{RawSeqBiophys, Residue, State3Di};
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

fn scalar_minmax_raw_seq_biophys(members: &[RawSeqBiophys]) -> (RawSeqBiophys, RawSeqBiophys) {
    let Some(&first) = members.first() else {
        return (RawSeqBiophys::default(), RawSeqBiophys::default());
    };
    let mut min_b = first;
    let mut max_b = first;
    for &b in &members[1..] {
        min_b = min_b.min_elem(b);
        max_b = max_b.max_elem(b);
    }
    (min_b, max_b)
}

fn raw_seq_biophys_strategy() -> impl Strategy<Value = RawSeqBiophys> {
    prop::array::uniform14(any::<u8>()).prop_map(|bytes| bytemuck::pod_read_unaligned(&bytes))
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
        let (ord_lo8, ord_hi8) = (lo8.min(hi8), lo8.max(hi8));
        for arr in vals_u8.as_chunks::<16>().0 {
            let exp = u16::try_from(scalar_u8_range_mask64(arr, ord_lo8, ord_hi8)).expect("fits u16");
            prop_assert_eq!(eval_u8_range_mask16_exact(arr, ord_lo8, ord_hi8), exp);
        }
        for chunk in vals_u16.chunks(64) {
            prop_assert_eq!(eval_u16_range_mask64(chunk, lo16, hi16), scalar_u16_range_mask64(chunk, lo16, hi16));
        }
        let (ord_lo16, ord_hi16) = (lo16.min(hi16), lo16.max(hi16));
        for arr in vals_u16.as_chunks::<16>().0 {
            let exp = u16::try_from(scalar_u16_range_mask64(arr, ord_lo16, ord_hi16)).expect("fits u16");
            prop_assert_eq!(eval_u16_range_mask16_exact(arr, ord_lo16, ord_hi16), exp);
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
    fn proptest_u32_adj_diff_and_minmax_raw_seq_biophys_parity(
        offsets in prop::collection::vec(any::<u32>(), 0..=70),
        lo32 in any::<u32>(),
        hi32 in any::<u32>(),
        active_mask in any::<u64>(),
        members in prop::collection::vec(raw_seq_biophys_strategy(), 0..=129),
    ) {
        prop_assert_eq!(
            eval_u32_adj_diff_range_mask64(&offsets, lo32, hi32, active_mask),
            eval_u32_adj_diff_range_mask64_scalar(&offsets, lo32, hi32, active_mask)
        );
        let (ord_lo32, ord_hi32) = (lo32.min(hi32), lo32.max(hi32));
        prop_assert_eq!(
            eval_u32_adj_diff_range_mask64(&offsets, ord_lo32, ord_hi32, active_mask),
            eval_u32_adj_diff_range_mask64_scalar(&offsets, ord_lo32, ord_hi32, active_mask)
        );
        prop_assert_eq!(
            minmax_raw_seq_biophys(&members),
            scalar_minmax_raw_seq_biophys(&members)
        );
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

        // 3. Uniform i32 matrix SIMD vs scalar (matches i16 on short lengths)
        let mut h32_simd = vec![0i32; c + 9];
        h32_simd[c] = NEG_INF_I32;
        let mut f32_simd = vec![NEG_INF_I32; c + 9];
        let mut h32_scalar = vec![0i32; c + 9];
        h32_scalar[c] = NEG_INF_I32;
        let mut f32_scalar = vec![NEG_INF_I32; c + 9];
        let mat32_simd =
            score_uniform_i32_matrix_simd(&rows_i16, &centroid, &mut h32_simd, &mut f32_simd);
        let mat32_scalar =
            score_uniform_i32_matrix_scalar(&rows_i16, &centroid, &mut h32_scalar, &mut f32_scalar);
        prop_assert_eq!(mat32_simd, mat32_scalar);
        prop_assert_eq!(mat32_simd, scalar_score);

        // 4. Striped i32 SIMD vs scalar (matches i16 striped PSSM on short lengths)
        let gaps_i32: Vec<(i32, i32)> = raw_gaps[..q]
            .iter()
            .map(|&(go, ge)| (i32::from(go), i32::from(ge)))
            .collect();
        let profile32 = StripedProfileI32::try_new(&raw_rows[..q], &raw_bias[..q], &gaps_i32)
            .expect("valid i32 striped profile");
        let mut vh = Vec::new();
        let mut ve = Vec::new();
        let st32_simd = score_striped_i32_simd(&profile32, &centroid, &mut vh, &mut ve);
        let st32_scalar = score_striped_i32_scalar(&profile32, &centroid, &mut vh, &mut ve);
        prop_assert_eq!(st32_simd, st32_scalar);
        prop_assert_eq!(st32_simd, pssm_scalar);
    }

    #[test]
    fn proptest_step_score_only_row_i32_i16_and_bitmask_counter_parity(
        centroid_idx in prop::collection::vec(0u8..26, 0..=96),
        scores_q in prop::array::uniform26(-12i8..=15i8),
        q_bias in -6i8..=6i8,
        gap_open in -14i16..=-4i16,
        gap_ext in -3i16..=-1i16,
        free_e in any::<bool>(),
        init_h in prop::collection::vec(-200i16..=200i16, 1..=98),
        masks in prop::collection::vec(any::<u16>(), 0..=64),
    ) {
        let len = centroid_idx.len().min(init_h.len().saturating_sub(1));
        let centroid: Vec<Residue> = centroid_idx[..len]
            .iter()
            .map(|&idx| Residue::from_u8(idx).expect("valid residue"))
            .collect();
        let (e_open_i16, e_ext_i16) = if free_e { (0, 0) } else { (gap_open, gap_ext) };

        // 1. i32 uniform score-only row step
        let mut h32_simd: Vec<i32> = init_h[..=len].iter().map(|&v| i32::from(v)).collect();
        let mut f32_simd = vec![-1_000_000_000i32; len + 1];
        let mut h32_scalar = h32_simd.clone();
        let mut f32_scalar = f32_simd.clone();
        let params32 = ScoreOnlySimdRowParams {
            scores_q: &scores_q,
            q_bias,
            gap_open: i32::from(gap_open),
            gap_ext: i32::from(gap_ext),
            e_open: i32::from(e_open_i16),
            e_ext: i32::from(e_ext_i16),
            neg_inf: -1_000_000_000,
        };
        let mut st32_simd = ScoreOnlySimdRowState {
            prev_h_diag: 0,
            e_val: -1_000_000_000,
            h_left: h32_simd[0],
            h_row: &mut h32_simd,
            f_row: &mut f32_simd,
        };
        let mut st32_scalar = ScoreOnlySimdRowState {
            prev_h_diag: 0,
            e_val: -1_000_000_000,
            h_left: h32_scalar[0],
            h_row: &mut h32_scalar,
            f_row: &mut f32_scalar,
        };
        step_score_only_row_uniform_simd(&centroid, params32, &mut st32_simd);
        step_score_only_row_uniform_scalar(&centroid, params32, &mut st32_scalar);
        prop_assert_eq!(st32_simd.prev_h_diag, st32_scalar.prev_h_diag);
        prop_assert_eq!(st32_simd.e_val, st32_scalar.e_val);
        prop_assert_eq!(st32_simd.h_left, st32_scalar.h_left);
        prop_assert_eq!(h32_simd, h32_scalar);
        prop_assert_eq!(f32_simd, f32_scalar);

        // 2. i16 uniform score-only row step
        let mut h16_simd = init_h[..=len].to_vec();
        let mut f16_simd = vec![NEG_INF_I16; len + 1];
        let mut h16_scalar = h16_simd.clone();
        let mut f16_scalar = f16_simd.clone();
        let params16 = ScoreOnlySimdRowParamsI16 {
            scores_q: &scores_q,
            q_bias,
            gap_open,
            gap_ext,
            e_open: e_open_i16,
            e_ext: e_ext_i16,
            neg_inf: NEG_INF_I16,
        };
        let mut st16_simd = ScoreOnlySimdRowStateI16 {
            prev_h_diag: 0,
            e_val: NEG_INF_I16,
            h_left: h16_simd[0],
            h_row: &mut h16_simd,
            f_row: &mut f16_simd,
        };
        let mut st16_scalar = ScoreOnlySimdRowStateI16 {
            prev_h_diag: 0,
            e_val: NEG_INF_I16,
            h_left: h16_scalar[0],
            h_row: &mut h16_scalar,
            f_row: &mut f16_scalar,
        };
        step_score_only_row_uniform_i16_simd(&centroid, params16, &mut st16_simd);
        step_score_only_row_uniform_i16_scalar(&centroid, params16, &mut st16_scalar);
        prop_assert_eq!(st16_simd.prev_h_diag, st16_scalar.prev_h_diag);
        prop_assert_eq!(st16_simd.e_val, st16_scalar.e_val);
        prop_assert_eq!(st16_simd.h_left, st16_scalar.h_left);
        prop_assert_eq!(h16_simd, h16_scalar);
        prop_assert_eq!(f16_simd, f16_scalar);

        // 3. SimdBitmaskCounter16 (single + 8-batched) vs scalar lane accumulation
        let mut counter_single = SimdBitmaskCounter16::new();
        let mut counter_batched = SimdBitmaskCounter16::new();
        let mut expected = [0u16; 16];
        for &m in &masks {
            counter_single.accumulate_mask(m);
            for (lane, slot) in expected.iter_mut().enumerate() {
                *slot = slot.wrapping_add((m >> lane) & 1);
            }
        }
        let (chunks8, rem8) = masks.as_chunks::<8>();
        for &arr in chunks8 {
            counter_batched.accumulate_masks_8(arr);
        }
        for &m in rem8 {
            counter_batched.accumulate_mask(m);
        }
        let mut out_single = [0u16; 16];
        let mut out_batched = [0u16; 16];
        counter_single.store_into(&mut out_single);
        counter_batched.store_into(&mut out_batched);
        prop_assert_eq!(out_single, expected);
        prop_assert_eq!(out_batched, expected);
    }

    #[test]
    fn proptest_joint_local_sw_1d_3di_simd_vs_scalar(
        q_aa_idx in prop::collection::vec(0u8..26, 0..=64),
        q_3di_idx in prop::collection::vec(0u8..21, 0..=64),
        t_aa_idx in prop::collection::vec(0u8..26, 0..=64),
        t_3di_idx in prop::collection::vec(0u8..21, 0..=64),
        w_1d in 0i32..=3i32,
        w_3di in 1i32..=3i32,
        gap_first in -20i32..=-4i32,
        gap_ext_delta in 0i32..=4i32,
    ) {
        let q_len = q_aa_idx.len().min(q_3di_idx.len());
        let t_len = t_aa_idx.len().min(t_3di_idx.len());
        let query_aa: Vec<Residue> = q_aa_idx[..q_len]
            .iter()
            .map(|&idx| Residue::from_u8(idx).expect("valid residue"))
            .collect();
        let target_aa: Vec<Residue> = t_aa_idx[..t_len]
            .iter()
            .map(|&idx| Residue::from_u8(idx).expect("valid residue"))
            .collect();
        let query_3di: Vec<State3Di> = q_3di_idx[..q_len]
            .iter()
            .map(|&idx| State3Di::from_u8(idx).expect("valid 3di"))
            .collect();
        let target_3di: Vec<State3Di> = t_3di_idx[..t_len]
            .iter()
            .map(|&idx| State3Di::from_u8(idx).expect("valid 3di"))
            .collect();
        let gap_extend = (gap_first + gap_ext_delta).min(0);
        let params = JointLocalSwSimdParams {
            query_aa: &query_aa,
            query_3di: &query_3di,
            target_aa: &target_aa,
            target_3di: &target_3di,
            w_1d,
            w_3di,
            scores_3di: &FOLDSEEK_3DI_SCORES,
            gap_first,
            gap_extend,
        };
        let mut h16 = Vec::new();
        let mut f16 = Vec::new();
        let mut h32_simd = Vec::new();
        let mut f32_simd = Vec::new();
        let mut scratch = JointLocalSwScratch {
            h_row_i16: &mut h16,
            f_row_i16: &mut f16,
            h_row_i32: &mut h32_simd,
            f_row_i32: &mut f32_simd,
        };
        let simd_score = score_local_sw_joint_1d_3di_simd(&params, &mut scratch);

        let use_1d = w_1d != 0 && query_aa.len() >= q_len && target_aa.len() >= t_len;
        let mut h32_ref = Vec::new();
        let mut f32_ref = Vec::new();
        let scalar_score = if q_len == 0 || t_len == 0 {
            0
        } else {
            score_local_sw_joint_i32_scalar(&params, q_len, t_len, use_1d, &mut h32_ref, &mut f32_ref)
        };
        prop_assert_eq!(simd_score, scalar_score);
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

    #[test]
    fn proptest_stockholm_non_gap_simd_vs_scalar_parity(
        raw_bytes in prop::collection::vec(any::<u8>(), 0..=513),
        high_gap_idx in prop::collection::vec(0u8..40, 0..=513),
    ) {
        let mut c_simd = Vec::new();
        let mut r_simd = Vec::new();
        let mut c_ref = Vec::new();
        let mut r_ref = Vec::new();
        extract_stockholm_non_gap_positions(&raw_bytes, &mut c_simd, &mut r_simd)
            .expect("simd extract");
        extract_stockholm_non_gap_positions_scalar(&raw_bytes, &mut c_ref, &mut r_ref)
            .expect("scalar extract");
        prop_assert_eq!(&c_simd, &c_ref);
        prop_assert_eq!(&r_simd, &r_ref);

        // High-gap (90%+ '.'/'-') Stockholm distribution.
        let gapped: Vec<u8> = high_gap_idx
            .into_iter()
            .map(|v| match v {
                0..=27 => b'.',
                28..=36 => b'-',
                37 => b'A',
                38 => b'c',
                _ => b'*',
            })
            .collect();
        c_simd.clear();
        r_simd.clear();
        c_ref.clear();
        r_ref.clear();
        extract_stockholm_non_gap_positions(&gapped, &mut c_simd, &mut r_simd)
            .expect("simd extract gapped");
        extract_stockholm_non_gap_positions_scalar(&gapped, &mut c_ref, &mut r_ref)
            .expect("scalar extract gapped");
        prop_assert_eq!(&c_simd, &c_ref);
        prop_assert_eq!(&r_simd, &r_ref);
    }
}
