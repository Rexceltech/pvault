use super::bitmask_counter::SimdBitmaskCounter16;
use super::*;

#[test]
fn max_u16_64_matches_scalar_across_all_positions() {
    let mut bins = [0u16; 64];
    assert_eq!(max_u16_64(&bins), 0);
    for pos in 0u16..64 {
        bins.fill(17);
        bins[usize::from(pos)] = 65_000 + pos;
        assert_eq!(max_u16_64(&bins), max_u16_64_scalar(&bins));
    }
}

#[test]
fn count_pairwise_mismatches_and_shared_matches_scalar_on_all_boundary_lengths() {
    let gap = b'-';
    for len in [
        0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
    ] {
        let mut row_a = Vec::with_capacity(len);
        let mut row_b = Vec::with_capacity(len);
        for i in 0..len {
            let a = match i % 5 {
                0 => gap,
                1 => b'A',
                2 => b'C',
                3 => b'D',
                _ => b'E',
            };
            let b = match i % 7 {
                0 | 5 => gap,
                1 => b'A',
                2 => b'F',
                3 => b'D',
                4 => b'G',
                _ => b'E',
            };
            row_a.push(a);
            row_b.push(b);
        }
        assert_eq!(
            count_pairwise_mismatches_and_shared(&row_a, &row_b, gap),
            count_pairwise_mismatches_and_shared_scalar(&row_a, &row_b, gap),
            "mismatch at len={len}"
        );
    }
}

#[test]
fn first_mismatch_offset_matches_scalar_across_boundaries() {
    for len in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 64, 65, 100] {
        let a = vec![b'A'; len];
        let mut b = vec![b'A'; len];
        assert_eq!(first_mismatch_offset(&a, &b), len);
        for diff_pos in 0..len {
            b[diff_pos] = b'W';
            assert_eq!(
                first_mismatch_offset(&a, &b),
                first_mismatch_offset_scalar(&a, &b),
                "mismatch at len={len}, diff_pos={diff_pos}"
            );
            b[diff_pos] = b'A';
        }
    }
}

#[test]
fn extend_residues_ascii_upper_matches_per_residue_push() {
    let mut out = b"PREFIX-".to_vec();
    let residues = Residue::ALL;
    extend_residues_ascii_upper(&mut out, &residues);
    let mut expected = b"PREFIX-".to_vec();
    for &r in &residues {
        expected.push(r.to_ascii_upper());
    }
    assert_eq!(out, expected);
}

#[test]
fn extend_residues_ascii_lower_matches_per_residue_push() {
    let mut out = b"prefix-".to_vec();
    let residues = Residue::ALL;
    extend_residues_ascii_lower(&mut out, &residues);
    let mut expected = b"prefix-".to_vec();
    for &r in &residues {
        expected.push(r.to_ascii_lower());
    }
    assert_eq!(out, expected);
}

#[test]
fn count_shared_non_gap_and_matches_and_a3m_match_identity_pct_match_scalar() {
    for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 65, 129] {
        let mut a = Vec::with_capacity(len);
        let mut b = Vec::with_capacity(len);
        for i in 0..len {
            a.push(match i % 5 {
                0 => b'-',
                1 => b'A',
                2 => b'C',
                3 => b'D',
                _ => b'W',
            });
            b.push(match i % 6 {
                0 | 4 => b'-',
                1 => b'A',
                2 => b'Y',
                3 => b'D',
                _ => b'W',
            });
        }
        let mut exp_shared = 0usize;
        let mut exp_matches = 0usize;
        let mut exp_non_gap_a = 0usize;
        let mut exp_non_gap_b = 0usize;
        for (&ca, &cb) in a.iter().zip(b.iter()) {
            if ca != b'-' {
                exp_non_gap_a += 1;
            }
            if cb != b'-' {
                exp_non_gap_b += 1;
            }
            if ca != b'-' && cb != b'-' {
                exp_shared += 1;
                if ca == cb {
                    exp_matches += 1;
                }
            }
        }
        assert_eq!(
            count_shared_non_gap_and_matches(&a, &b),
            (exp_shared, exp_matches),
            "mismatch at len={len}"
        );
        let exp_denom = exp_non_gap_a.min(exp_non_gap_b);
        let exp_pct = (exp_matches * 100)
            .checked_div(exp_denom)
            .map_or(0, |pct| u8::try_from(pct.min(100)).unwrap_or(100));
        assert_eq!(a3m_match_identity_pct(&a, &b), exp_pct);
    }
}

#[test]
fn a3m_match_identity_pct_treats_dot_as_gap_and_excludes_unknown_and_ambiguous_matches() {
    // 1. All-X / all-x must report 0% identity (never 100%)
    assert_eq!(a3m_match_identity_pct(b"XXXX", b"XXXX"), 0);
    assert_eq!(a3m_match_identity_pct(b"xxxx", b"xxxx"), 0);
    assert_eq!(a3m_match_identity_pct(b"BBZZJJ**", b"BBZZJJ**"), 0);
    assert_eq!(a3m_match_identity_pct(b"bbzzjj**", b"bbzzjj**"), 0);

    // 2. X counts in non-gap denominator so masking half a sequence does not inflate to 100%
    assert_eq!(a3m_match_identity_pct(b"AAAAXXXX", b"AAAAXXXX"), 50);

    // 3. '.' is treated identically to '-' across all SIMD vector/tail boundaries (len 1..=129)
    for len in [1usize, 7, 15, 16, 17, 31, 32, 33, 64, 65, 129] {
        let mut a_dash = Vec::with_capacity(len);
        let mut b_dash = Vec::with_capacity(len);
        let mut a_dot = Vec::with_capacity(len);
        let mut b_dot = Vec::with_capacity(len);
        for i in 0..len {
            let ca = match i % 7 {
                0 | 4 => b'-',
                1 => b'A',
                2 => b'X',
                3 => b'C',
                5 => b'G',
                _ => b'W',
            };
            let cb = match i % 5 {
                0 => b'-',
                1 => b'A',
                2 => b'X',
                3 => b'D',
                _ => b'W',
            };
            a_dash.push(ca);
            b_dash.push(cb);
            a_dot.push(if ca == b'-' { b'.' } else { ca });
            b_dot.push(if cb == b'-' { b'.' } else { cb });
        }
        assert_eq!(
            a3m_match_identity_pct(&a_dash, &b_dash),
            a3m_match_identity_pct(&a_dot, &b_dot),
            "dot vs dash gap parity failed at len={len}"
        );
        assert_eq!(
            a3m_match_identity_pct(&a_dash, &b_dot),
            a3m_match_identity_pct(&a_dot, &b_dash),
            "mixed dot/dash gap parity failed at len={len}"
        );
    }

    // 4. All-gap slices ('-' / '.') return 0% without panic
    assert_eq!(a3m_match_identity_pct(b"....----", b"----...."), 0);
    // 5. Partial dot-padded domain matches exact shorter non-gap length
    assert_eq!(a3m_match_identity_pct(b"..ACDE..", b"GGACDEWW"), 100);
}

#[test]
fn packed_8x_5bit_lane_eq_mask_is_exact_without_cross_lane_borrow() {
    // Test adjacent lane values that would trigger cross-lane borrow in naive subtraction:
    // lane 0 = code, lane 1 = code ^ 1, lane 3 = code, lane 7 = code
    for code in 0u8..26 {
        let mut lanes = [0u8; 8];
        lanes[0] = code;
        lanes[1] = code ^ 1;
        lanes[2] = (code + 2) % 26;
        lanes[3] = code;
        lanes[4] = (code + 15) % 26;
        lanes[5] = code ^ 1;
        lanes[6] = (code + 7) % 26;
        lanes[7] = code;
        let mut w = 0u64;
        for (k, &v) in lanes.iter().enumerate() {
            w |= u64::from(v) << (5 * k);
        }
        let mask = packed_8x_5bit_lane_eq_mask(w, code);
        for (k, &v) in lanes.iter().enumerate() {
            let bit_set = (mask & (1u64 << (5 * k + 4))) != 0;
            assert_eq!(bit_set, v == code, "mismatch at code={code}, lane={k}");
        }
    }
}

#[test]
fn find_teddy_pair_candidates_matches_scalar_across_all_residues_and_lengths() {
    use crate::prosite::ResidueMask;
    // Include both low-nibble (< 16) and high-nibble (16..26) residues to verify cross-nibble matching:
    let lead = ResidueMask::from_residue(Residue::C) | ResidueMask::from_residue(Residue::W);
    let trail = ResidueMask::from_residue(Residue::H) | ResidueMask::from_residue(Residue::Y);

    for delta in [1u8, 3, 7, 13, 16, 31] {
        let masks = TeddyAnchorMasks::new(lead, trail, delta);
        for len in [0usize, 1, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97] {
            let mut buf = vec![Residue::A.as_u8(); len];
            assert_eq!(
                find_teddy_pair_candidates(&buf, &masks),
                find_teddy_pair_candidates_scalar(&buf, &masks)
            );
            let d = usize::from(delta);
            if len > d {
                for pos in 0..(len - d) {
                    // Test low-nibble lead + high-nibble trail, and vice-versa
                    for (l_code, t_code) in [
                        (Residue::C.as_u8(), Residue::Y.as_u8()),
                        (Residue::W.as_u8(), Residue::H.as_u8()),
                    ] {
                        buf[pos] = l_code;
                        buf[pos + d] = t_code;
                        assert_eq!(
                            find_teddy_pair_candidates(&buf, &masks),
                            Some(pos),
                            "failed at delta={delta}, len={len}, pos={pos}"
                        );
                        assert_eq!(
                            find_teddy_pair_candidates(&buf, &masks),
                            find_teddy_pair_candidates_scalar(&buf, &masks)
                        );
                        buf[pos] = Residue::A.as_u8();
                        buf[pos + d] = Residue::A.as_u8();
                    }
                }
            }
        }
    }

    // Also test delta = 0 (single-position anchor where lead == trail):
    let masks0 = TeddyAnchorMasks::new(lead, lead, 0);
    for len in [1usize, 16, 32, 65] {
        let mut buf = vec![Residue::A.as_u8(); len];
        for pos in 0..len {
            buf[pos] = Residue::W.as_u8();
            assert_eq!(find_teddy_pair_candidates(&buf, &masks0), Some(pos));
            buf[pos] = Residue::A.as_u8();
        }
    }
}

#[test]
fn eval_u16_range_mask64_matches_scalar_across_all_lengths_and_boundaries() {
    let mut buf = [0u16; 70];
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = match i % 7 {
            0 => 0,
            1 => 1,
            2 => 80 + u16::try_from(i).expect("fits"),
            3 => 350,
            4 => 32_767,
            5 => 32_768,
            _ => 65_535,
        };
    }
    let intervals = [
        (0u16, 0u16),
        (350, 350),
        (65_535, 65_535),
        (0, 1),
        (0, 32_767),
        (80, 350),
        (100, 99), // inverted lo > hi
        (32_767, 32_768),
        (32_768, 65_535),
        (0, 65_535),
    ];
    for &(lo, hi) in &intervals {
        for len in 0..=70 {
            let slice = &buf[..len];
            assert_eq!(
                eval_u16_range_mask64(slice, lo, hi),
                eval_u16_range_mask64_scalar(slice, lo, hi),
                "mismatch at len={len}, lo={lo}, hi={hi}"
            );
        }
    }
}

#[test]
fn eval_u8_range_mask64_specializations_match_scalar_across_all_lengths() {
    let mut buf = [0u8; 70];
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = match i % 7 {
            0 => 0,
            1 => 1,
            2 => 42,
            3 => 127,
            4 => 128,
            5 => 254,
            _ => 255,
        };
    }
    let intervals = [
        (0u8, 0u8),
        (42, 42),
        (128, 128),
        (255, 255),
        (0, 42),
        (0, 127),
        (0, 254),
        (0, 255),
        (1, 255),
        (42, 255),
        (128, 255),
        (1, 254),
        (42, 128),
        (200, 100), // lo > hi
    ];
    for &(lo, hi) in &intervals {
        for len in 0..=70 {
            let slice = &buf[..len];
            let n = len.min(64);
            let mut expected = 0u64;
            if lo <= hi {
                for (k, &b) in slice.iter().take(n).enumerate() {
                    if b >= lo && b <= hi {
                        expected |= 1u64 << k;
                    }
                }
            }
            assert_eq!(
                eval_u8_range_mask64(slice, lo, hi),
                expected,
                "mismatch at len={len}, lo={lo}, hi={hi}"
            );
        }
    }
}

#[test]
fn eval_u8_coupled_lut32_ge_mask64_matches_scalar_across_all_lanes() {
    let mut lut32 = [0u8; 32];
    for (w, slot) in lut32.iter_mut().enumerate() {
        *slot = 220u8.saturating_sub(u8::try_from(w * 5).expect("fits"));
    }
    let mut val_col = [0u8; 70];
    let mut idx_col = [0u8; 70];
    for i in 0..70 {
        let w = u8::try_from((i * 3) % 45).expect("fits");
        idx_col[i] = w;
        let req = lut32[usize::from(w).min(31)];
        val_col[i] = match i % 3 {
            0 => req.saturating_sub(1),
            1 => req,
            _ => req.saturating_add(1),
        };
    }
    for len in 0..=70 {
        assert_eq!(
            eval_u8_coupled_lut32_ge_mask64(&val_col[..len], &idx_col[..len], &lut32),
            eval_u8_coupled_lut32_ge_mask64_scalar(&val_col[..len], &idx_col[..len], &lut32),
            "coupled lut32 mismatch at len={len}"
        );
    }
}

#[test]
fn unpack_packed_residue_window_5bit_matches_slice_across_all_alignments() {
    let seq: Vec<Residue> = (0..95)
        .map(|i| Residue::ALL[i % Residue::ALL.len()])
        .collect();
    let packed = crate::packed::pack_residues_5bit(&seq);
    let mut out = Vec::new();
    for start in 0u16..32 {
        for len in 0u16..=64 {
            if usize::from(start + len) <= seq.len() {
                assert!(unpack_packed_residue_window_5bit(
                    &packed, start, len, &mut out
                ));
                assert_eq!(
                    out.as_slice(),
                    &seq[usize::from(start)..usize::from(start + len)],
                    "mismatch at start={start}, len={len}"
                );
            }
        }
    }
}

#[test]
fn eval_u8_and_u16_range_mask16_exact_match_scalar_across_all_boundaries() {
    let chunk_u8: [u8; 16] = [
        0, 1, 2, 42, 43, 127, 128, 129, 200, 250, 254, 255, 0, 128, 42, 255,
    ];
    let u8_intervals = [
        (0u8, 0u8),
        (42, 42),
        (128, 128),
        (255, 255),
        (0, 42),
        (0, 127),
        (0, 254),
        (0, 255),
        (1, 255),
        (42, 255),
        (128, 255),
        (1, 254),
        (42, 128),
    ];
    for &(lo, hi) in &u8_intervals {
        let mut expected = 0u16;
        for (k, &b) in chunk_u8.iter().enumerate() {
            if b >= lo && b <= hi {
                expected |= 1u16 << k;
            }
        }
        assert_eq!(
            eval_u8_range_mask16_exact(&chunk_u8, lo, hi),
            expected,
            "u8 mask16 mismatch at lo={lo}, hi={hi}"
        );
    }

    let chunk_u16: [u16; 16] = [
        0, 1, 80, 81, 350, 351, 32_767, 32_768, 32_769, 60_000, 65_534, 65_535, 0, 350, 32_768,
        65_535,
    ];
    let u16_intervals = [
        (0u16, 0u16),
        (350, 350),
        (65_535, 65_535),
        (0, 1),
        (0, 32_767),
        (80, 350),
        (32_767, 32_768),
        (32_768, 65_535),
        (0, 65_535),
    ];
    for &(lo, hi) in &u16_intervals {
        let mut expected = 0u16;
        for (k, &v) in chunk_u16.iter().enumerate() {
            if v >= lo && v <= hi {
                expected |= 1u16 << k;
            }
        }
        assert_eq!(
            eval_u16_range_mask16_exact(&chunk_u16, lo, hi),
            expected,
            "u16 mask16 mismatch at lo={lo}, hi={hi}"
        );
    }
}

#[test]
fn step_score_only_row_uniform_simd_matches_scalar_across_all_lengths_and_overhangs() {
    const NEG_INF: i32 = -1_000_000_000;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let gap_configs = [
        (-11, -1, -11, -1),
        (-11, -1, 0, 0),
        (-11, -1, -1, -1),
        (-8, -2, -8, -2),
    ];

    for &(gap_open, gap_ext, e_open, e_ext) in &gap_configs {
        for inner_len in 0usize..=200 {
            let mut centroid = Vec::with_capacity(inner_len);
            for _ in 0..inner_len {
                let r_idx =
                    usize::try_from(next_u64() % (Residue::COUNT as u64)).expect("fits usize");
                centroid.push(Residue::ALL[r_idx]);
            }

            let mut scores_q = [0i8; Residue::COUNT];
            for slot in &mut scores_q {
                *slot = i8::try_from((next_u64() % 28).cast_signed() - 12).expect("fits i8");
            }
            let q_bias = i8::try_from((next_u64() % 13).cast_signed() - 6).expect("fits i8");

            let stride = inner_len + 2;
            let mut h_simd = vec![0i32; stride];
            let mut f_simd = vec![0i32; stride];
            for col in 0..stride {
                h_simd[col] = i32::try_from((next_u64() % 80).cast_signed() - 40).expect("fits");
                f_simd[col] = if next_u64().trailing_zeros() >= 2 {
                    NEG_INF
                } else {
                    i32::try_from((next_u64() % 80).cast_signed() - 50).expect("fits")
                };
            }
            let mut h_scalar = h_simd.clone();
            let mut f_scalar = f_simd.clone();

            let init_prev_h_diag =
                i32::try_from((next_u64() % 60).cast_signed() - 30).expect("fits");
            let init_e_val = if (next_u64() & 1) == 0 {
                NEG_INF
            } else {
                i32::try_from((next_u64() % 60).cast_signed() - 40).expect("fits")
            };
            let init_h_left = h_simd[0];

            let params = ScoreOnlySimdRowParams {
                scores_q: &scores_q,
                q_bias,
                gap_open,
                gap_ext,
                e_open,
                e_ext,
                neg_inf: NEG_INF,
            };

            let mut state_simd = ScoreOnlySimdRowState {
                prev_h_diag: init_prev_h_diag,
                e_val: init_e_val,
                h_left: init_h_left,
                h_row: &mut h_simd,
                f_row: &mut f_simd,
            };
            step_score_only_row_uniform_simd(&centroid, params, &mut state_simd);

            let mut state_scalar = ScoreOnlySimdRowState {
                prev_h_diag: init_prev_h_diag,
                e_val: init_e_val,
                h_left: init_h_left,
                h_row: &mut h_scalar,
                f_row: &mut f_scalar,
            };
            step_score_only_row_uniform_scalar(&centroid, params, &mut state_scalar);

            assert_eq!(state_simd.prev_h_diag, state_scalar.prev_h_diag);
            assert_eq!(state_simd.e_val, state_scalar.e_val);
            assert_eq!(state_simd.h_left, state_scalar.h_left);
            assert_eq!(h_simd, h_scalar);
            assert_eq!(f_simd, f_scalar);
        }
    }
}

#[test]
fn step_score_only_row_uniform_simd_extremal_i8_no_overflow() {
    const NEG_INF: i32 = -1_000_000_000;
    for (score_val, bias_val) in [(i8::MAX, i8::MAX), (i8::MIN, i8::MIN)] {
        let scores_q = [score_val; Residue::COUNT];
        let centroid: Vec<Residue> = (0..35).map(|i| Residue::ALL[i % Residue::COUNT]).collect();
        let mut h_simd = vec![0i32; 37];
        let mut f_simd = vec![NEG_INF; 37];
        let mut h_scalar = h_simd.clone();
        let mut f_scalar = f_simd.clone();
        let params = ScoreOnlySimdRowParams {
            scores_q: &scores_q,
            q_bias: bias_val,
            gap_open: -11,
            gap_ext: -1,
            e_open: -11,
            e_ext: -1,
            neg_inf: NEG_INF,
        };
        let mut st_simd = ScoreOnlySimdRowState {
            prev_h_diag: 0,
            e_val: NEG_INF,
            h_left: 0,
            h_row: &mut h_simd,
            f_row: &mut f_simd,
        };
        let mut st_scalar = ScoreOnlySimdRowState {
            prev_h_diag: 0,
            e_val: NEG_INF,
            h_left: 0,
            h_row: &mut h_scalar,
            f_row: &mut f_scalar,
        };
        step_score_only_row_uniform_simd(&centroid, params, &mut st_simd);
        step_score_only_row_uniform_scalar(&centroid, params, &mut st_scalar);
        assert_eq!(h_simd, h_scalar);
        assert_eq!(f_simd, f_scalar);
    }
}

#[test]
fn simd_bitmask_counter_16_accumulates_all_lanes_and_bit_patterns() {
    let mut counter = SimdBitmaskCounter16::new();
    let mut expected = [0u16; 16];
    let mut out = [0u16; 16];
    counter.store_into(&mut out);
    assert_eq!(out, expected);

    let masks = [
        0u16, 0xFFFF, 0x5555, 0xAAAA, 0x00FF, 0xFF00, 0x8001, 0x0001, 0x8000,
    ];
    for &m in &masks {
        counter.accumulate_mask(m);
        for (lane, slot) in expected.iter_mut().enumerate() {
            if (m & (1u16 << lane)) != 0 {
                *slot += 1;
            }
        }
    }
    for (lane, slot) in expected.iter_mut().enumerate() {
        for _ in 0..=lane {
            counter.accumulate_mask(1u16 << lane);
            *slot += 1;
        }
    }
    counter.store_into(&mut out);
    assert_eq!(out, expected);
}

#[test]
fn eval_u32_adj_diff_range_mask64_matches_scalar_across_bounds_and_active_masks() {
    let mut offsets = [0u32; 65];
    let mut acc = 0u32;
    for (i, slot) in offsets.iter_mut().enumerate() {
        *slot = acc;
        let step = u32::try_from((i * 7 + 1) % 23).unwrap_or(1);
        acc = acc.wrapping_add(step);
    }
    let masks = [
        0u64,
        u64::MAX,
        0x5555_5555_5555_5555,
        0x00FF_0000_FF00_00FF,
        0x8000_0000_0000_0001,
    ];
    let bounds = [
        (0u32, u32::MAX),
        (0, 0),
        (1, 1),
        (5, 15),
        (10, 10),
        (20, u32::MAX),
        (15, 5),
    ];
    for &(lo, hi) in &bounds {
        for &active in &masks {
            let got = eval_u32_adj_diff_range_mask64(&offsets, lo, hi, active);
            let exp = eval_u32_adj_diff_range_mask64_scalar(&offsets, lo, hi, active);
            assert_eq!(
                got, exp,
                "mismatch for lo={lo}, hi={hi}, active={active:#x}"
            );

            // Partial slice (< 65 elements)
            let got_short = eval_u32_adj_diff_range_mask64(&offsets[..37], lo, hi, active);
            let exp_short = eval_u32_adj_diff_range_mask64_scalar(&offsets[..37], lo, hi, active);
            assert_eq!(got_short, exp_short);
        }
    }
}

#[test]
fn fast_exp_f32_scalar_matches_std_exp_within_tight_relative_error() {
    for step in -2500i32..=10_000 {
        let u = (step as f32) * 0.001;
        let x = -u;
        let got = fast_exp_f32_scalar(x);
        let exp = x.exp();
        let rel_err = ((got - exp).abs()) / exp.max(1e-30);
        assert!(
            rel_err < 2e-5,
            "fast_exp_f32_scalar({x}) = {got}, std = {exp}, rel_err = {rel_err}"
        );
    }
}

#[test]
fn splat_gaussian_density_row_matches_scalar_across_lengths_and_overlaps() {
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 72] {
        let mut d_simd = vec![0.125_f32; len];
        let mut b_simd = vec![0.0_f32; len];
        let mut n_simd = vec![u32::MAX; len];
        let mut d_ref = d_simd.clone();
        let mut b_ref = b_simd.clone();
        let mut n_ref = n_simd.clone();

        for (atom_idx, (dx0, r2_yz, r_eff)) in [
            (-5.2_f32, 0.36_f32, 2.12_f32),
            (-11.4_f32, 3.25_f32, 1.94_f32),
            (-2.1_f32, 18.0_f32, 2.22_f32),
            (-24.0_f32, 1.10_f32, 2.32_f32),
        ]
        .into_iter()
        .enumerate()
        {
            let beta = 2.25_f32;
            let cutoff = 2.15_f32 * r_eff;
            let params = GaussianRowSplatParams {
                dx0,
                step: 1.30,
                r2_yz,
                cutoff2: cutoff * cutoff,
                inv_r_eff2_beta: beta / (r_eff * r_eff),
                beta,
                atom_index: u32::try_from(atom_idx).unwrap_or(0),
            };
            splat_gaussian_density_row(params, &mut d_simd, &mut b_simd, &mut n_simd);
            splat_gaussian_density_row_scalar(params, &mut d_ref, &mut b_ref, &mut n_ref);
        }

        for i in 0..len {
            let diff_d = (d_simd[i] - d_ref[i]).abs();
            let diff_b = (b_simd[i] - b_ref[i]).abs();
            assert!(
                diff_d <= 1e-5 * d_ref[i].max(1.0),
                "density mismatch at len={len}, i={i}: simd={} vs ref={}",
                d_simd[i],
                d_ref[i]
            );
            assert!(
                diff_b <= 1e-5 * b_ref[i].max(1.0),
                "best_contrib mismatch at len={len}, i={i}: simd={} vs ref={}",
                b_simd[i],
                b_ref[i]
            );
            assert_eq!(
                n_simd[i], n_ref[i],
                "nearest_atom mismatch at len={len}, i={i}"
            );
        }
    }
}

proptest::proptest! {
    #[test]
    fn proptest_gaussian_splat_simd_equivalence(
        len in 0usize..=72,
        dx0 in -30.0_f32..10.0_f32,
        step in 1.10_f32..2.50_f32,
        r2_yz in 0.0_f32..25.0_f32,
        r_eff in 1.80_f32..2.40_f32,
        atom_index in 0u32..4096,
    ) {
        let beta = 2.25_f32;
        let cutoff = 2.15_f32 * r_eff;
        let params = GaussianRowSplatParams {
            dx0,
            step,
            r2_yz,
            cutoff2: cutoff * cutoff,
            inv_r_eff2_beta: beta / (r_eff * r_eff),
            beta,
            atom_index,
        };
        let mut d_simd = vec![0.05_f32; len];
        let mut b_simd = vec![0.20_f32; len];
        let mut n_simd = vec![7u32; len];
        let mut d_ref = d_simd.clone();
        let mut b_ref = b_simd.clone();
        let mut n_ref = n_simd.clone();

        splat_gaussian_density_row(params, &mut d_simd, &mut b_simd, &mut n_simd);
        splat_gaussian_density_row_scalar(params, &mut d_ref, &mut b_ref, &mut n_ref);

        for i in 0..len {
            let tol_d = 1e-5 * d_ref[i].max(1.0);
            let tol_b = 1e-5 * b_ref[i].max(1.0);
            proptest::prop_assert!((d_simd[i] - d_ref[i]).abs() <= tol_d);
            proptest::prop_assert!((b_simd[i] - b_ref[i]).abs() <= tol_b);
            if (b_simd[i] - 0.20).abs() > 1e-4 {
                proptest::prop_assert_eq!(n_simd[i], n_ref[i]);
            }
        }
    }
}

#[test]
fn extract_stockholm_non_gap_positions_matches_scalar_across_all_bytes_and_lengths()
-> anyhow::Result<()> {
    // 1. All 256 byte values 0..=255 at every unaligned sub-slice offset 0..33.
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    for start in 0..33 {
        let slice = &all_bytes[start..];
        let mut c_simd = Vec::new();
        let mut r_simd = Vec::new();
        let mut c_ref = Vec::new();
        let mut r_ref = Vec::new();
        extract_stockholm_non_gap_positions(slice, &mut c_simd, &mut r_simd)?;
        extract_stockholm_non_gap_positions_scalar(slice, &mut c_ref, &mut r_ref)?;
        assert_eq!(c_simd, c_ref, "cols mismatch at start={start}");
        assert_eq!(r_simd, r_ref, "res mismatch at start={start}");
    }

    // 2. Every length 0..=257 with mixed '.', '-', uppercase, lowercase, and sentinel bytes.
    for len in 0usize..=257 {
        let mut row = Vec::with_capacity(len);
        for i in 0..len {
            let b = match i % 11 {
                0 | 2 | 4 | 6 | 8 | 10 => b'.',
                1 | 3 | 5 | 7 => b'-',
                _ => b'A' + u8::try_from(i % 26).expect("i % 26 fits u8"),
            };
            row.push(b);
        }
        let mut c_simd = vec![999u32];
        let mut r_simd = vec![Residue::A];
        let mut c_ref = vec![999u32];
        let mut r_ref = vec![Residue::A];
        extract_stockholm_non_gap_positions(&row, &mut c_simd, &mut r_simd)?;
        extract_stockholm_non_gap_positions_scalar(&row, &mut c_ref, &mut r_ref)?;
        assert_eq!(c_simd, c_ref, "cols mismatch at len={len}");
        assert_eq!(r_simd, r_ref, "res mismatch at len={len}");
    }

    // 3. All-gap and single-residue-at-every-position across 0..=70.
    let mut row = vec![b'.'; 70];
    for i in (0..70).step_by(3) {
        row[i] = b'-';
    }
    let mut c_simd = Vec::new();
    let mut r_simd = Vec::new();
    extract_stockholm_non_gap_positions(&row, &mut c_simd, &mut r_simd)?;
    assert!(c_simd.is_empty());
    assert!(r_simd.is_empty());

    for pos in 0..70 {
        let saved = row[pos];
        row[pos] = b'W';
        c_simd.clear();
        r_simd.clear();
        extract_stockholm_non_gap_positions(&row, &mut c_simd, &mut r_simd)?;
        assert_eq!(c_simd, vec![u32::try_from(pos).expect("fits u32")]);
        assert_eq!(r_simd, vec![Residue::W]);
        row[pos] = saved;
    }

    Ok(())
}

#[test]
fn ekeberg_pair_ge_80pct_simd_matches_scalar_across_lengths_bytes_and_thresholds() {
    let count_non_gap = |row: &[u8]| -> u32 {
        u32::try_from(
            row.iter()
                .filter(|&&b| b < EKEBERG_CANONICAL_AA_BOUND)
                .count(),
        )
        .expect("len fits u32")
    };

    // 1. All lengths 0..=512 including exact 16/32 boundaries and high-bit bytes (128..=255).
    for len in 0usize..=512 {
        for mode in 0u8..4 {
            let mut a = vec![0u8; len];
            let mut b = vec![0u8; len];
            for i in 0..len {
                let hi_gap = u8::try_from(128 + (i % 128)).expect("fits u8");
                let base = u8::try_from(i % 20).expect("fits u8");
                a[i] = if i % 13 == 0 {
                    hi_gap
                } else if i % 17 == 0 {
                    20
                } else {
                    base
                };
                b[i] = match mode {
                    0 => a[i], // 100% identical
                    1 => {
                        if i % 5 == 0 {
                            (base + 1) % 20
                        } else {
                            a[i]
                        }
                    } // ~80% boundary
                    2 => {
                        if i % 4 == 0 {
                            hi_gap
                        } else {
                            a[i]
                        }
                    } // gap disagreements with high-bit bytes
                    _ => u8::try_from((i * 7 + 3) % 256).expect("fits u8"), // full 0..=255 sweep
                };
            }
            let ua = count_non_gap(&a);
            let ub = count_non_gap(&b);
            assert_eq!(
                ekeberg_pair_ge_80pct(&a, &b, ua, ub),
                ekeberg_pair_ge_80pct_scalar(&a, &b, ua, ub),
                "SIMD/scalar mismatch at len={len}, mode={mode}, ua={ua}, ub={ub}"
            );
            assert_eq!(
                ekeberg_pair_ge_80pct(&a, &b, ua, ub),
                ekeberg_pair_ge_80pct(&b, &a, ub, ua),
                "symmetry mismatch at len={len}, mode={mode}"
            );
        }
    }

    // 2. Exact 4/5 = 80% threshold boundary on 40-column rows (32/40 == true, 31/40 == false).
    let row_base = [3u8; 40];
    let mut row_80 = row_base;
    row_80[32..40].fill(4);
    let mut row_775 = row_base;
    row_775[31..40].fill(4);
    assert!(ekeberg_pair_ge_80pct(&row_base, &row_80, 40, 40));
    assert!(!ekeberg_pair_ge_80pct(&row_base, &row_775, 40, 40));

    // 3. High-bit bytes (>= 128) must ALWAYS be treated as gaps (>= 20), never as canonical AA!
    let all_hi_a = [200u8; 64];
    let all_hi_b = [200u8; 64];
    assert!(!ekeberg_pair_ge_80pct(&all_hi_a, &all_hi_b, 0, 0));
    let mut mixed_a = [5u8; 64];
    let mut mixed_b = [5u8; 64];
    mixed_a[0..32].fill(250);
    mixed_b[0..32].fill(250);
    assert!(ekeberg_pair_ge_80pct(&mixed_a, &mixed_b, 32, 32));
    mixed_b[32..40].fill(250); // 24 matches / 32 union = 75% < 80%
    assert!(!ekeberg_pair_ge_80pct(&mixed_a, &mixed_b, 32, 24));
    assert_eq!(
        ekeberg_pair_ge_80pct(&mixed_a, &mixed_b, 32, 24),
        ekeberg_pair_ge_80pct_scalar(&mixed_a, &mixed_b, 32, 24)
    );
}

#[test]
fn minmax_raw_seq_biophys_matches_scalar_across_lengths() {
    assert_eq!(
        minmax_raw_seq_biophys(&[]),
        (RawSeqBiophys::default(), RawSeqBiophys::default())
    );

    let make_record = |idx: usize| -> RawSeqBiophys {
        let mut bytes = [0u8; 14];
        let mut state = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
        for b in &mut bytes {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *b = (state >> 56) as u8;
        }
        bytemuck::pod_read_unaligned(&bytes)
    };

    for len in (0usize..=35).chain([63, 64, 65, 512, 1025]) {
        let records: Vec<RawSeqBiophys> = (0..len).map(make_record).collect();
        assert_eq!(
            minmax_raw_seq_biophys(&records),
            minmax_raw_seq_biophys_scalar(&records),
            "minmax_raw_seq_biophys mismatch at len={len}"
        );
    }
}

#[test]
fn minmax_raw_seq_biophys_matches_scalar_on_extremes_and_topology_bits() {
    let extremes = [
        RawSeqBiophys {
            pi_q: 0,
            gravy_q: i8::MIN,
            charge_q: i8::MAX,
            entropy_q: 0,
            ai_q: u8::MAX,
            cys: 0,
            pro: u8::MAX,
            trp_tyr: 127,
            aromatic_pct_q: 128,
            fcr_q: 0,
            a280_q: u8::MAX,
            max_hydro_19_q: -1,
            topology_q: 0x0F, // tm=15, cc=0, sp=0
            longest_idr: 0,
        },
        RawSeqBiophys {
            pi_q: u8::MAX,
            gravy_q: i8::MAX,
            charge_q: i8::MIN,
            entropy_q: u8::MAX,
            ai_q: 0,
            cys: u8::MAX,
            pro: 0,
            trp_tyr: 128,
            aromatic_pct_q: 127,
            fcr_q: u8::MAX,
            a280_q: 0,
            max_hydro_19_q: 0,
            topology_q: 0x70, // tm=0, cc=7, sp=0
            longest_idr: u8::MAX,
        },
        RawSeqBiophys {
            pi_q: 127,
            gravy_q: -1,
            charge_q: 0,
            entropy_q: 128,
            ai_q: 127,
            cys: 128,
            pro: 127,
            trp_tyr: 0,
            aromatic_pct_q: u8::MAX,
            fcr_q: 127,
            a280_q: 128,
            max_hydro_19_q: i8::MIN,
            topology_q: 0x80, // tm=0, cc=0, sp=1
            longest_idr: 128,
        },
        RawSeqBiophys {
            pi_q: 128,
            gravy_q: 0,
            charge_q: -1,
            entropy_q: 127,
            ai_q: 128,
            cys: 127,
            pro: 128,
            trp_tyr: u8::MAX,
            aromatic_pct_q: 0,
            fcr_q: 128,
            a280_q: 127,
            max_hydro_19_q: i8::MAX,
            topology_q: 0x25, // tm=5, cc=2, sp=0
            longest_idr: 127,
        },
    ];
    for len in 1usize..=17 {
        let mut buf = Vec::with_capacity(len);
        for i in 0..len {
            buf.push(extremes[i % extremes.len()]);
        }
        let (min_b, max_b) = minmax_raw_seq_biophys(&buf);
        let (exp_min, exp_max) = minmax_raw_seq_biophys_scalar(&buf);
        assert_eq!(
            (min_b, max_b),
            (exp_min, exp_max),
            "extreme mismatch at len={len}"
        );
        if len >= 4 {
            assert_eq!(min_b.gravy_q, i8::MIN);
            assert_eq!(max_b.gravy_q, i8::MAX);
            assert_eq!(min_b.charge_q, i8::MIN);
            assert_eq!(max_b.charge_q, i8::MAX);
            assert_eq!(min_b.max_hydro_19_q, i8::MIN);
            assert_eq!(max_b.max_hydro_19_q, i8::MAX);
            assert_eq!(min_b.topology_q, 0x00);
            assert_eq!(max_b.topology_q, 0xFF);
        }
    }
}
