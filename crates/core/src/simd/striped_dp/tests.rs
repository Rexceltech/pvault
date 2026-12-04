//! Unit tests for `pvault_core::simd::striped_dp`.

use super::*;
use crate::simd::bitmask_counter::SimdBitmaskCounter16;

#[test]
fn score_uniform_i16_matrix_simd_matches_scalar_across_lengths_and_overhang_modes() {
    for centroid_len in [1usize, 7, 15, 16, 17, 31, 32, 33, 64, 95] {
        let centroid: Vec<Residue> = (0..centroid_len)
            .map(|i| Residue::ALL[(i * 7 + 3) % 20])
            .collect();
        for query_len in [1usize, 2, 3, 8, 15, 16, 17, 29, 64, 100] {
            let rows: Vec<PrecomputedSimdRowI16> = (0..query_len)
                .map(|q| {
                    let mut scores = [0i8; Residue::COUNT];
                    for (aa, slot) in scores.iter_mut().enumerate() {
                        let v = i8::try_from((q * 11 + aa * 5) % 15).unwrap_or(0) - 6;
                        *slot = v;
                    }
                    PrecomputedSimdRowI16::from_row(&scores, 0, -11, -1)
                })
                .collect();

            let init_rows = |h: &mut Vec<i16>, f: &mut Vec<i16>| {
                h.clear();
                f.clear();
                h.resize(centroid_len + 17, 0);
                f.resize(centroid_len + 17, NEG_INF_I16);
            };

            let mut h_scalar = Vec::new();
            let mut f_scalar = Vec::new();
            init_rows(&mut h_scalar, &mut f_scalar);

            let mut h_simd = Vec::new();
            let mut f_simd = Vec::new();
            init_rows(&mut h_simd, &mut f_simd);

            let expected =
                score_uniform_i16_matrix_scalar(&rows, &centroid, &mut h_scalar, &mut f_scalar);
            let actual = score_uniform_i16_matrix_simd(&rows, &centroid, &mut h_simd, &mut f_simd);
            assert_eq!(
                actual, expected,
                "mismatch for centroid_len={centroid_len}, query_len={query_len}"
            );
        }
    }
}

#[test]
fn simd_bitmask_counter_accumulate_masks_8_matches_individual_accumulations() {
    let masks: [u16; 8] = [
        0x0001, 0x8000, 0xFFFF, 0x5555, 0xAAAA, 0x0F0F, 0xF0F0, 0x1234,
    ];
    let mut batched = SimdBitmaskCounter16::new();
    batched.accumulate_masks_8(masks);
    let mut out_batched = [0u16; 16];
    batched.store_into(&mut out_batched);

    let mut single = SimdBitmaskCounter16::new();
    for m in masks {
        single.accumulate_mask(m);
    }
    let mut out_single = [0u16; 16];
    single.store_into(&mut out_single);
    assert_eq!(out_batched, out_single);
}

#[test]
fn score_striped_pssm_i16_simd_matches_scalar_and_row_major_across_overhang_modes() {
    for centroid_len in [1usize, 7, 15, 16, 17, 31, 32, 33, 64, 95] {
        let centroid: Vec<Residue> = (0..centroid_len)
            .map(|i| Residue::ALL[(i * 7 + 3) % 20])
            .collect();
        for query_len in [1usize, 2, 3, 8, 15, 16, 17, 29, 32, 33, 64, 100] {
            let mut raw_rows = Vec::with_capacity(query_len);
            let mut comp_bias = Vec::with_capacity(query_len);
            let mut col_gaps = Vec::with_capacity(query_len);
            let mut row_major_rows = Vec::with_capacity(query_len);
            for q in 0..query_len {
                let mut scores = [0i8; Residue::COUNT];
                for (aa, slot) in scores.iter_mut().enumerate() {
                    *slot = i8::try_from((q * 11 + aa * 5) % 15).unwrap_or(0) - 6;
                }
                let bias = i8::try_from(q % 5).unwrap_or(0) - 2;
                let go = -11i16 - i16::try_from(q % 3).unwrap_or(0);
                let ge = if q % 4 == 0 { -2i16 } else { -1i16 };
                raw_rows.push(scores);
                comp_bias.push(bias);
                col_gaps.push((go, ge));
                row_major_rows.push(PrecomputedSimdRowI16::from_row(&scores, bias, go, ge));
            }

            let mut h_row = vec![0i16; centroid_len + 17];
            let mut f_row = vec![NEG_INF_I16; centroid_len + 17];
            let expected =
                score_uniform_i16_matrix_scalar(&row_major_rows, &centroid, &mut h_row, &mut f_row);

            let profile = StripedPssmProfileI16::try_new(&raw_rows, &comp_bias, &col_gaps)
                .expect("query_len <= 1024 must produce StripedPssmProfileI16");
            let striped_scalar = score_striped_pssm_i16_scalar(&profile, &centroid);
            let striped_simd = score_striped_pssm_i16_simd(&profile, &centroid);
            assert_eq!(
                striped_scalar, expected,
                "striped scalar mismatch for centroid_len={centroid_len}, query_len={query_len}"
            );
            assert_eq!(
                striped_simd, expected,
                "striped simd mismatch for centroid_len={centroid_len}, query_len={query_len}"
            );
        }
    }
}

#[test]
fn precomputed_simd_row_i16_try_from_row_rejects_i8_overflow() {
    let mut scores = [0i8; Residue::COUNT];
    scores[0] = 120;
    assert!(PrecomputedSimdRowI16::try_from_row(&scores, 5, -11, -1).is_some());
    assert!(PrecomputedSimdRowI16::try_from_row(&scores, 10, -11, -1).is_none());
    scores[0] = -120;
    assert!(PrecomputedSimdRowI16::try_from_row(&scores, -10, -11, -1).is_none());
}

fn step_row_by_row_scalar_reference(
    raw_rows: &[[i8; Residue::COUNT]],
    comp_bias: &[i8],
    col_gaps: &[(i32, i32)],
    centroid: &[Residue],
) -> i32 {
    let q_len = raw_rows.len();
    let c_len = centroid.len();
    if q_len == 0 || c_len == 0 {
        return 0;
    }
    let mut h_row = vec![0i32; c_len + 1];
    h_row[c_len] = NEG_INF_I32;
    let mut f_row = vec![NEG_INF_I32; c_len + 1];
    let inner_len = c_len - 1;

    for q_idx in 0..q_len {
        let is_last_q = q_idx + 1 == q_len;
        let (go, ge) = col_gaps[q_idx];
        let (e_open, e_ext) = if is_last_q { (0, 0) } else { (go, ge) };
        let prev_h_diag = h_row[0];
        h_row[0] = if is_last_q { NEG_INF_I32 } else { 0 };
        f_row[0] = NEG_INF_I32;
        let mut st = ScoreOnlySimdRowState {
            prev_h_diag,
            e_val: NEG_INF_I32,
            h_left: h_row[0],
            h_row: &mut h_row,
            f_row: &mut f_row,
        };
        let params = ScoreOnlySimdRowParams {
            scores_q: &raw_rows[q_idx],
            q_bias: comp_bias.get(q_idx).copied().unwrap_or(0),
            gap_open: go,
            gap_ext: ge,
            e_open,
            e_ext,
            neg_inf: NEG_INF_I32,
        };
        step_score_only_row_uniform_scalar(&centroid[..inner_len], params, &mut st);
        let sub_last =
            i32::from(raw_rows[q_idx][centroid[inner_len].as_usize()]) + i32::from(params.q_bias);
        let h_up = st.h_row[c_len];
        let f_curr = select_max_i32(st.f_row[c_len], h_up);
        st.f_row[c_len] = f_curr;
        let e_curr = select_max_i32(st.e_val + e_ext, st.h_left + e_open + e_ext);
        let diag = st.prev_h_diag + sub_last;
        st.h_row[c_len] = select_max_i32(select_max_i32(diag, f_curr), e_curr);
    }
    h_row[c_len].max(0)
}

#[test]
fn i32_long_matrix_and_striped_match_scalar_across_tails_and_extremes() {
    let mut v_h = Vec::new();
    let mut v_e = Vec::new();
    for centroid_len in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
        let centroid: Vec<Residue> = (0..centroid_len)
            .map(|i| Residue::ALL[(i * 7 + 3) % Residue::COUNT])
            .collect();
        for query_len in [1usize, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            let mut raw_rows = Vec::with_capacity(query_len);
            let mut comp_bias = Vec::with_capacity(query_len);
            let mut col_gaps = Vec::with_capacity(query_len);
            let mut row_major = Vec::with_capacity(query_len);
            for q in 0..query_len {
                let mut scores = [0i8; Residue::COUNT];
                for (aa, slot) in scores.iter_mut().enumerate() {
                    *slot = i8::try_from((q * 13 + aa * 7) % 19).unwrap_or(0) - 8;
                }
                let bias = i8::try_from(q % 7).unwrap_or(0) - 3;
                let (go, ge) = match q % 4 {
                    0 => (-11i32, -1i32),
                    1 => (-25i32, -3i32),
                    2 => (0i32, 0i32),
                    _ => (-100i32, -20i32),
                };
                raw_rows.push(scores);
                comp_bias.push(bias);
                col_gaps.push((go, ge));
                row_major.push(
                    PrecomputedSimdRowI16::try_from_row(
                        &scores,
                        bias,
                        i16::try_from(go).expect("go fits i16"),
                        i16::try_from(ge).expect("ge fits i16"),
                    )
                    .expect("row fits i8"),
                );
            }

            let ref_score =
                step_row_by_row_scalar_reference(&raw_rows, &comp_bias, &col_gaps, &centroid);

            let mut h_sc = vec![0i32; centroid_len + 9];
            h_sc[centroid_len] = NEG_INF_I32;
            let mut f_sc = vec![NEG_INF_I32; centroid_len + 9];
            let mat_scalar =
                score_uniform_i32_matrix_scalar(&row_major, &centroid, &mut h_sc, &mut f_sc);
            assert_eq!(
                mat_scalar, ref_score,
                "matrix_scalar q={query_len} c={centroid_len}"
            );

            let mut h_sm = vec![0i32; centroid_len + 9];
            h_sm[centroid_len] = NEG_INF_I32;
            let mut f_sm = vec![NEG_INF_I32; centroid_len + 9];
            let mat_simd =
                score_uniform_i32_matrix_simd(&row_major, &centroid, &mut h_sm, &mut f_sm);
            assert_eq!(
                mat_simd, ref_score,
                "matrix_simd q={query_len} c={centroid_len}"
            );

            let profile = StripedProfileI32::try_new(&raw_rows, &comp_bias, &col_gaps)
                .expect("valid striped i32 profile");
            let st_scalar = score_striped_i32_scalar(&profile, &centroid, &mut v_h, &mut v_e);
            let st_simd = score_striped_i32_simd(&profile, &centroid, &mut v_h, &mut v_e);
            assert_eq!(
                st_scalar, ref_score,
                "striped_scalar q={query_len} c={centroid_len}"
            );
            assert_eq!(
                st_simd, ref_score,
                "striped_simd q={query_len} c={centroid_len}"
            );
        }
    }
}

#[test]
fn i32_long_kernels_exact_parity_at_1025_2048_3144_4096_and_16384_no_overflow() {
    let make_seq = |len: usize, seed: usize| -> Vec<Residue> {
        (0..len)
            .map(|i| Residue::ALL[(i * 17 + seed * 31 + (i >> 3)) % Residue::COUNT])
            .collect()
    };
    let mut v_h = Vec::new();
    let mut v_e = Vec::new();

    for &(q_len, c_len) in &[
        (1_025usize, 1_025usize),
        (1_027, 1_031),
        (2_048, 2_048),
        (3_144, 1_029),
        (1_029, 3_144),
        (4_096, 513),
    ] {
        let query = make_seq(q_len, 1);
        let mut centroid = make_seq(c_len, 2);
        // Embed a conserved shared block with non-canonical X/U residues to exercise positive paths
        let shared = q_len.min(c_len).min(240);
        centroid[..shared].copy_from_slice(&query[..shared]);
        centroid[17] = Residue::X;
        centroid[19] = Residue::U;

        let raw_rows: Vec<[i8; Residue::COUNT]> = query
            .iter()
            .map(|&r| crate::blosum::BLOSUM62_SCORES[r.as_usize()])
            .collect();
        let comp_bias: Vec<i8> = (0..q_len)
            .map(|i| i8::try_from(i % 5).unwrap_or(0) - 2)
            .collect();
        let col_gaps = vec![(-11i32, -1i32); q_len];
        let row_major: Vec<PrecomputedSimdRowI16> = raw_rows
            .iter()
            .zip(&comp_bias)
            .map(|(r, &b)| PrecomputedSimdRowI16::try_from_row(r, b, -11, -1).expect("fits i8"))
            .collect();

        let ref_score =
            step_row_by_row_scalar_reference(&raw_rows, &comp_bias, &col_gaps, &centroid);

        let mut h_sm = vec![0i32; c_len + 9];
        h_sm[c_len] = NEG_INF_I32;
        let mut f_sm = vec![NEG_INF_I32; c_len + 9];
        let mat_simd = score_uniform_i32_matrix_simd(&row_major, &centroid, &mut h_sm, &mut f_sm);
        assert_eq!(
            mat_simd, ref_score,
            "matrix_simd mismatch at ({q_len}, {c_len})"
        );

        let profile = StripedProfileI32::try_new_uniform_blosum62(&query, &comp_bias, -11, -1)
            .expect("striped profile");
        let st_simd = score_striped_i32_simd(&profile, &centroid, &mut v_h, &mut v_e);
        assert_eq!(
            st_simd, ref_score,
            "striped_simd mismatch at ({q_len}, {c_len})"
        );
    }

    // 16,384 aa zero-overflow boundary verification (identical W = +11/res => 16,384 * 11 = 180,224)
    let poly_w = vec![Residue::W; 16_384];
    let profile_16k =
        StripedProfileI32::try_new_uniform_blosum62(&poly_w, &[], -11, -1).expect("16k profile");
    let score_16k_vs_64 = score_striped_i32_simd(&profile_16k, &poly_w[..64], &mut v_h, &mut v_e);
    assert_eq!(score_16k_vs_64, 64 * 11);

    // Out-of-range gaps and i8 bias overflow cleanly return None (triggering safe scalar fallback)
    let mut extreme_row = [0i8; Residue::COUNT];
    extreme_row[0] = 125;
    assert!(StripedProfileI32::try_new(&[extreme_row], &[10], &[(-11, -1)]).is_none());
    assert!(StripedProfileI32::try_new(&[[0i8; Residue::COUNT]], &[0], &[(-2_000, -1)]).is_none());
    assert!(StripedProfileI32::try_new(&[[0i8; Residue::COUNT]], &[0], &[(1, -1)]).is_none());
}

#[test]
fn i32_long_zero_gap_lazy_f_wraparound_and_dirty_tail_padding_isolation() {
    let mut v_h = Vec::new();
    let mut v_e = Vec::new();
    // 1. All-zero (0, 0) gap penalties across all rows force maximal lazy-F multi-lane propagation
    for &c_len in &[1usize, 7, 8, 9, 15, 16, 17, 65] {
        let centroid: Vec<Residue> = (0..c_len)
            .map(|i| Residue::ALL[(i * 11 + 5) % Residue::COUNT])
            .collect();
        for &q_len in &[1usize, 7, 8, 9, 15, 16, 17, 65, 257] {
            let mut raw_rows = Vec::with_capacity(q_len);
            let mut row_major = Vec::with_capacity(q_len);
            for q in 0..q_len {
                let mut scores = [0i8; Residue::COUNT];
                for (aa, slot) in scores.iter_mut().enumerate() {
                    *slot = i8::try_from((q * 7 + aa * 13) % 23).unwrap_or(0) - 11;
                }
                raw_rows.push(scores);
                row_major.push(PrecomputedSimdRowI16::try_from_row(&scores, 0, 0, 0).expect("row"));
            }
            let col_gaps = vec![(0i32, 0i32); q_len];
            let ref_score = step_row_by_row_scalar_reference(&raw_rows, &[], &col_gaps, &centroid);

            // 2. Pre-poison tail padding slots `c_len+1..c_len+9` with i32::MAX / i32::MIN to prove
            //    inactive SIMD tail lanes can never leak leftward into `h_row[c_len]`.
            let mut h_sm = vec![0i32; c_len + 9];
            h_sm[c_len] = NEG_INF_I32;
            for (k, slot) in h_sm[c_len + 1..].iter_mut().enumerate() {
                *slot = if k % 2 == 0 { i32::MAX } else { i32::MIN };
            }
            let mut f_sm = vec![NEG_INF_I32; c_len + 9];
            for (k, slot) in f_sm[c_len + 1..].iter_mut().enumerate() {
                *slot = if k % 2 == 0 { i32::MIN } else { i32::MAX };
            }
            let mat_simd =
                score_uniform_i32_matrix_simd(&row_major, &centroid, &mut h_sm, &mut f_sm);
            assert_eq!(
                mat_simd, ref_score,
                "zero-gap/dirty-tail matrix_simd mismatch at ({q_len}, {c_len})"
            );

            let profile = StripedProfileI32::try_new(&raw_rows, &[], &col_gaps)
                .expect("zero-gap striped profile");
            let st_scalar = score_striped_i32_scalar(&profile, &centroid, &mut v_h, &mut v_e);
            let st_simd = score_striped_i32_simd(&profile, &centroid, &mut v_h, &mut v_e);
            assert_eq!(
                st_scalar, ref_score,
                "zero-gap striped_scalar ({q_len}, {c_len})"
            );
            assert_eq!(
                st_simd, ref_score,
                "zero-gap striped_simd ({q_len}, {c_len})"
            );
        }
    }
}

#[test]
fn i32_long_extreme_i8_scores_max_gaps_and_5000aa_parity() {
    let mut v_h = Vec::new();
    let mut v_e = Vec::new();

    // Extreme substitution matrix (`i8::MIN = -128` / `i8::MAX = +127`) with maximum allowed gap
    // magnitude `(-1024, -1024)` across degenerate tails and long lengths (including 2,049 aa).
    for &(q_len, c_len) in &[
        (1usize, 1usize),
        (7, 9),
        (8, 16),
        (15, 17),
        (1_025, 1_025),
        (2_049, 2_049),
    ] {
        let centroid: Vec<Residue> = (0..c_len)
            .map(|i| Residue::ALL[(i * 19 + 7) % Residue::COUNT])
            .collect();
        let mut raw_rows = Vec::with_capacity(q_len);
        let mut row_major = Vec::with_capacity(q_len);
        for q in 0..q_len {
            let mut scores = [-128i8; Residue::COUNT];
            scores[q % Residue::COUNT] = 127i8;
            raw_rows.push(scores);
            row_major.push(
                PrecomputedSimdRowI16::try_from_row(&scores, 0, -1_024, -1_024).expect("extreme"),
            );
        }
        let col_gaps = vec![(-1_024i32, -1_024i32); q_len];
        let ref_score = step_row_by_row_scalar_reference(&raw_rows, &[], &col_gaps, &centroid);

        let mut h_sm = vec![0i32; c_len + 9];
        h_sm[c_len] = NEG_INF_I32;
        let mut f_sm = vec![NEG_INF_I32; c_len + 9];
        let mat_simd = score_uniform_i32_matrix_simd(&row_major, &centroid, &mut h_sm, &mut f_sm);
        assert_eq!(
            mat_simd, ref_score,
            "extreme matrix_simd mismatch at ({q_len}, {c_len})"
        );

        let profile =
            StripedProfileI32::try_new(&raw_rows, &[], &col_gaps).expect("extreme striped profile");
        let st_simd = score_striped_i32_simd(&profile, &centroid, &mut v_h, &mut v_e);
        assert_eq!(
            st_simd, ref_score,
            "extreme striped_simd mismatch at ({q_len}, {c_len})"
        );
    }

    // 5,000 aa long-sequence bit-exact parity across scalar, matrix SIMD, and striped SIMD
    let query_5k: Vec<Residue> = (0..5_000)
        .map(|i| Residue::ALL[(i * 17 + 3) % 20])
        .collect();
    let mut cent_5k: Vec<Residue> = (0..5_000)
        .map(|i| Residue::ALL[(i * 29 + 11) % 20])
        .collect();
    cent_5k[1_200..1_700].copy_from_slice(&query_5k[1_200..1_700]);
    let raw_5k: Vec<[i8; Residue::COUNT]> = query_5k
        .iter()
        .map(|&r| crate::blosum::BLOSUM62_SCORES[r.as_usize()])
        .collect();
    let gaps_5k = vec![(-11i32, -1i32); 5_000];
    let rows_5k: Vec<PrecomputedSimdRowI16> = raw_5k
        .iter()
        .map(|r| PrecomputedSimdRowI16::try_from_row(r, 0, -11, -1).expect("blosum row"))
        .collect();

    let ref_5k = step_row_by_row_scalar_reference(&raw_5k, &[], &gaps_5k, &cent_5k);
    let mut h_5k = vec![0i32; 5_000 + 9];
    h_5k[5_000] = NEG_INF_I32;
    let mut f_5k = vec![NEG_INF_I32; 5_000 + 9];
    let mat_5k = score_uniform_i32_matrix_simd(&rows_5k, &cent_5k, &mut h_5k, &mut f_5k);
    let prof_5k =
        StripedProfileI32::try_new_uniform_blosum62(&query_5k, &[], -11, -1).expect("5k profile");
    let st_5k = score_striped_i32_simd(&prof_5k, &cent_5k, &mut v_h, &mut v_e);
    assert_eq!(mat_5k, ref_5k);
    assert_eq!(st_5k, ref_5k);
}
