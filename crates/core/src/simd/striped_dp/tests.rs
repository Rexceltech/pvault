//! Unit tests for `pvault_core::simd::striped_dp`.

use super::*;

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
