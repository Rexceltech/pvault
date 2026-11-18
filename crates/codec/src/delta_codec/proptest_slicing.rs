//! Metamorphic & algebraic slicing property tests for `pvault_codec::delta_codec` (`RM-122` Wave 3).

use super::*;
use proptest::prelude::*;
use pvault_core::types::{CentroidColSpan0, QueryColSpan0, Residue};
use std::num::NonZeroU16;

fn residue_strategy() -> impl Strategy<Value = Residue> {
    (0u8..20).prop_map(|idx| Residue::from_u8(idx).expect("valid standard AA"))
}

fn entropy_bin_strategy() -> impl Strategy<Value = EntropyBin> {
    prop_oneof![
        Just(EntropyBin::Conserved),
        Just(EntropyBin::Low),
        Just(EntropyBin::Medium),
        Just(EntropyBin::High),
    ]
}

fn delta_for_centroid_len(c_len: usize) -> impl Strategy<Value = SequenceDelta> {
    let max_start = c_len.saturating_sub(1);
    (
        0usize..=max_start,
        prop::collection::vec(
            (0u8..4, 1usize..=8, prop::collection::vec(0u8..20, 1..=5)),
            0..=16,
        ),
    )
        .prop_map(move |(start_pos, raw_ops)| {
            let mut pos = start_pos;
            let mut ops = Vec::new();
            for (kind, len_raw, aa_bytes) in raw_ops {
                match kind {
                    0 => {
                        let rem = c_len.saturating_sub(pos);
                        if rem == 0 {
                            break;
                        }
                        let take = len_raw.min(rem);
                        if let Some(nz) = NonZeroU16::new(u16::try_from(take).unwrap_or(u16::MAX)) {
                            ops.push(DeltaOp::Match { len: nz });
                            pos += take;
                        }
                    }
                    1 => {
                        let rem = c_len.saturating_sub(pos);
                        if rem == 0 {
                            break;
                        }
                        let take = len_raw.min(rem).min(aa_bytes.len());
                        let ranks: Vec<SubRank> = aa_bytes[..take]
                            .iter()
                            .filter_map(|&b| SubRank::from_u8(b % 19))
                            .collect();
                        if !ranks.is_empty() {
                            pos += ranks.len();
                            ops.push(DeltaOp::Substitute { ranks });
                        }
                    }
                    2 => {
                        let rem = c_len.saturating_sub(pos);
                        if rem == 0 {
                            break;
                        }
                        let take = len_raw.min(rem);
                        if let Some(nz) = NonZeroU16::new(u16::try_from(take).unwrap_or(u16::MAX)) {
                            ops.push(DeltaOp::Delete { len: nz });
                            pos += take;
                        }
                    }
                    _ => {
                        // Insertions consume 0 centroid columns.
                        let residues: Vec<Residue> = aa_bytes
                            .iter()
                            .map(|&b| Residue::from_u8(b % 20).expect("valid aa"))
                            .collect();
                        if !residues.is_empty() {
                            ops.push(DeltaOp::Insert { residues });
                        }
                    }
                }
            }
            SequenceDelta {
                start_pos: u16::try_from(start_pos).unwrap_or(0),
                ops,
            }
        })
}

fn qc_for_centroid_len(c_len: usize) -> impl Strategy<Value = SequenceDelta> {
    (
        0u16..=8,
        prop::collection::vec((0u8..4, 1usize..=8), 0..=24),
    )
        .prop_map(move |(q_start, raw_ops)| {
            let mut c_pos = 0usize;
            let mut ops = Vec::new();
            for (kind, len_raw) in raw_ops {
                if c_pos >= c_len && kind != 2 {
                    continue;
                }
                match kind {
                    0 => {
                        let take = len_raw.min(c_len - c_pos);
                        if let Some(nz) = NonZeroU16::new(u16::try_from(take).unwrap_or(u16::MAX)) {
                            ops.push(DeltaOp::Match { len: nz });
                            c_pos += take;
                        }
                    }
                    1 => {
                        let take = len_raw.min(c_len - c_pos);
                        let ranks = vec![SubRank::from_u8(0).expect("r0"); take];
                        if !ranks.is_empty() {
                            c_pos += ranks.len();
                            ops.push(DeltaOp::Substitute { ranks });
                        }
                    }
                    2 => {
                        // Delete in q_to_c advances query axis without consuming centroid.
                        if let Some(nz) = NonZeroU16::new(u16::try_from(len_raw).unwrap_or(1)) {
                            ops.push(DeltaOp::Delete { len: nz });
                        }
                    }
                    _ => {
                        // Insert in q_to_c consumes centroid without advancing query.
                        let take = len_raw.min(c_len - c_pos);
                        if take > 0 {
                            ops.push(DeltaOp::Insert {
                                residues: vec![Residue::A; take],
                            });
                            c_pos += take;
                        }
                    }
                }
            }
            if c_pos < c_len
                && let Some(nz) = NonZeroU16::new(u16::try_from(c_len - c_pos).unwrap_or(1))
            {
                ops.push(DeltaOp::Match { len: nz });
            }
            SequenceDelta {
                start_pos: q_start,
                ops,
            }
        })
}

fn centroid_and_delta_strategy()
-> impl Strategy<Value = (Vec<Residue>, Vec<EntropyBin>, u8, SequenceDelta)> {
    (1usize..=96).prop_flat_map(|c_len| {
        (
            prop::collection::vec(residue_strategy(), c_len),
            prop::collection::vec(entropy_bin_strategy(), c_len),
            0u8..=100,
            delta_for_centroid_len(c_len),
        )
    })
}

fn strip_gaps_and_uppercase(a3m: &[u8]) -> Vec<u8> {
    a3m.iter()
        .copied()
        .filter(|&b| b != b'-' && b != b'.')
        .map(|b| b.to_ascii_uppercase())
        .collect()
}

fn eval_qc_query_len(q_to_c: &SequenceDelta) -> usize {
    let mut q_len = usize::from(q_to_c.start_pos);
    for op in &q_to_c.ops {
        match op {
            DeltaOp::Match { len } | DeltaOp::Delete { len } => q_len += usize::from(len.get()),
            DeltaOp::Substitute { ranks } => q_len += ranks.len(),
            DeltaOp::Insert { .. } => {}
        }
    }
    q_len
}

proptest! {
    #[test]
    fn proptest_delta_a3m_sequence_and_sliced_concat_parity(
        (centroid, bins, pct_id, delta) in centroid_and_delta_strategy(),
        n_prefix in prop::collection::vec(residue_strategy(), 0..=18),
        c_suffix in prop::collection::vec(residue_strategy(), 0..=18),
        split_frac in 0.0_f64..=1.0_f64,
    ) {
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let record = encode_member_frame(
            tables, &centroid, &bins, pct_id, &n_prefix, &c_suffix, &delta
        ).expect("encode_member_frame");
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, pct_id);

        // 1. SequenceVisitor vs A3mVisitor + exact overhang & EmittedRowSpan bijection
        let mut seq_out = Vec::new();
        decode_record_to_sequence_with_lut_into(&ctx, &record, &mut seq_out)
            .expect("sequence decode");
        let seq_len = u16::try_from(seq_out.len()).expect("u16 seq_len");
        prop_assert_eq!(&seq_out[..n_prefix.len()], n_prefix.as_slice());
        prop_assert_eq!(&seq_out[seq_out.len() - c_suffix.len()..], c_suffix.as_slice());

        let core_ascii: Vec<u8> = seq_out[n_prefix.len()..seq_out.len() - c_suffix.len()]
            .iter()
            .map(|r| r.to_ascii_upper())
            .collect();
        let mut a3m_out = Vec::new();
        let (_aligned_span, full_row_span) =
            decode_record_to_a3m_with_lut_into(&ctx, &record, seq_len, &mut a3m_out)
                .expect("a3m decode");
        prop_assert_eq!(strip_gaps_and_uppercase(&a3m_out), core_ascii.as_slice());
        prop_assert_eq!(usize::from(full_row_span.emitted_non_gap_len), core_ascii.len());

        // 2. SlicedA3mVisitor contiguous window concatenation == full A3mVisitor + EmittedRowSpan bijection
        let c_len = centroid.len();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "split_frac in [0.0, 1.0] scaled by c_len <= 96 fits cleanly in usize"
        )]
        let split = ((c_len as f64) * split_frac).round() as usize;
        let split = split.min(c_len);

        let mut left = Vec::new();
        if let Some(win_l) = CentroidColSpan0::from_raw(0, u16::try_from(split).expect("u16")) {
            let (_, span_l) =
                decode_record_to_a3m_sliced_with_lut_into(&ctx, &record, seq_len, win_l, &mut left)
                    .expect("left slice decode");
            let stripped_l = strip_gaps_and_uppercase(&left);
            prop_assert_eq!(usize::from(span_l.emitted_non_gap_len), stripped_l.len());
            if span_l.emitted_non_gap_len > 0 {
                let s = usize::from(span_l.member_start_1based) - 1;
                let e = s + usize::from(span_l.emitted_non_gap_len);
                let sub_ascii: Vec<u8> = seq_out[s..e].iter().map(|r| r.to_ascii_upper()).collect();
                prop_assert_eq!(stripped_l, sub_ascii);
            }
        }
        let mut right = Vec::new();
        if let Some(win_r) = CentroidColSpan0::from_raw(
            u16::try_from(split).expect("u16"),
            u16::try_from(c_len - split).expect("u16"),
        ) {
            let (_, span_r) = decode_record_to_a3m_sliced_with_lut_into(
                &ctx, &record, seq_len, win_r, &mut right
            )
            .expect("right slice decode");
            let stripped_r = strip_gaps_and_uppercase(&right);
            prop_assert_eq!(usize::from(span_r.emitted_non_gap_len), stripped_r.len());
            if span_r.emitted_non_gap_len > 0 {
                let s = usize::from(span_r.member_start_1based) - 1;
                let e = s + usize::from(span_r.emitted_non_gap_len);
                let sub_ascii: Vec<u8> = seq_out[s..e].iter().map(|r| r.to_ascii_upper()).collect();
                prop_assert_eq!(stripped_r, sub_ascii);
            }
        }
        let mut concat = left;
        concat.extend_from_slice(&right);
        prop_assert_eq!(concat, a3m_out);
    }

    #[test]
    fn proptest_delta_centroid_col_prefix_parity(
        (centroid, bins, pct_id, delta) in centroid_and_delta_strategy(),
        max_col_frac in 0.0_f64..=1.0_f64,
    ) {
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let record = try_encode_delta_record(tables, &centroid, &bins, pct_id, &delta)
            .expect("try_encode_delta_record");
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, pct_id);

        let c_len = centroid.len();
        let mut full_cols = vec![0u8; c_len];
        decode_record_to_centroid_columns_with_lut_into(&ctx, &record, &mut full_cols)
            .expect("full cols");

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "max_col_frac in [0.0, 1.0] scaled by c_len - 1 fits cleanly in usize"
        )]
        let max_col = (((c_len - 1) as f64) * max_col_frac).round() as usize;
        let max_col = max_col.min(c_len - 1);
        let mut prefix_cols = vec![0xAAu8; max_col + 1];
        decode_record_to_centroid_columns_prefix_with_lut_into(
            &ctx,
            &record,
            &mut prefix_cols,
            max_col,
        )
        .expect("prefix cols");
        prop_assert_eq!(&prefix_cols[..], &full_cols[..=max_col]);
    }

    #[test]
    fn proptest_transitive_a3m_slicing_and_sequence_conservation(
        (centroid, bins, pct_id, delta, q_to_c) in (1usize..=64).prop_flat_map(|c_len| {
            (
                prop::collection::vec(residue_strategy(), c_len),
                prop::collection::vec(entropy_bin_strategy(), c_len),
                0u8..=100,
                delta_for_centroid_len(c_len),
                qc_for_centroid_len(c_len),
            )
        }),
        n_prefix in prop::collection::vec(residue_strategy(), 0..=16),
        c_suffix in prop::collection::vec(residue_strategy(), 0..=16),
        q_split_frac in 0.0_f64..=1.0_f64,
    ) {
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let record = encode_member_frame(
            tables, &centroid, &bins, pct_id, &n_prefix, &c_suffix, &delta
        ).expect("encode_member_frame");
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, pct_id);

        let mut seq_out = Vec::new();
        decode_record_to_sequence_with_lut_into(&ctx, &record, &mut seq_out)
            .expect("seq decode");
        let seq_len = u16::try_from(seq_out.len()).expect("u16 seq_len");

        let query_len = eval_qc_query_len(&q_to_c);
        let mut full_trans = Vec::new();
        decode_record_to_transitive_query_a3m_with_lut_into(
            &ctx,
            &record,
            seq_len,
            query_len,
            &q_to_c,
            &mut full_trans,
        )
        .expect("full transitive a3m");

        // Stripping gaps and uppercasing lowercase insertions from transitive A3M preserves core sequence.
        let core_ascii: Vec<u8> = seq_out[n_prefix.len()..seq_out.len() - c_suffix.len()]
            .iter()
            .map(|r| r.to_ascii_upper())
            .collect();
        prop_assert_eq!(strip_gaps_and_uppercase(&full_trans), core_ascii);

        if query_len > 0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss,
                reason = "q_split_frac in [0.0, 1.0] scaled by query_len fits cleanly in usize"
            )]
            let split = ((query_len as f64) * q_split_frac).round() as usize;
            let split = split.min(query_len);

            let mut left = Vec::new();
            if let Some(win_l) = QueryColSpan0::from_raw(0, u16::try_from(split).expect("u16")) {
                let (_, span_l) = decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                    &ctx,
                    &record,
                    seq_len,
                    query_len,
                    &q_to_c,
                    win_l,
                    &mut left,
                )
                .expect("left transitive slice");
                let stripped_l = strip_gaps_and_uppercase(&left);
                prop_assert_eq!(usize::from(span_l.emitted_non_gap_len), stripped_l.len());
                if span_l.emitted_non_gap_len > 0 {
                    let s = usize::from(span_l.member_start_1based) - 1;
                    let e = s + usize::from(span_l.emitted_non_gap_len);
                    let sub_ascii: Vec<u8> =
                        seq_out[s..e].iter().map(|r| r.to_ascii_upper()).collect();
                    prop_assert_eq!(stripped_l, sub_ascii);
                }
            }
            let mut right = Vec::new();
            if let Some(win_r) = QueryColSpan0::from_raw(
                u16::try_from(split).expect("u16"),
                u16::try_from(query_len - split).expect("u16"),
            ) {
                let (_, span_r) = decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                    &ctx,
                    &record,
                    seq_len,
                    query_len,
                    &q_to_c,
                    win_r,
                    &mut right,
                )
                .expect("right transitive slice");
                let stripped_r = strip_gaps_and_uppercase(&right);
                prop_assert_eq!(usize::from(span_r.emitted_non_gap_len), stripped_r.len());
                if span_r.emitted_non_gap_len > 0 {
                    let s = usize::from(span_r.member_start_1based) - 1;
                    let e = s + usize::from(span_r.emitted_non_gap_len);
                    let sub_ascii: Vec<u8> =
                        seq_out[s..e].iter().map(|r| r.to_ascii_upper()).collect();
                    prop_assert_eq!(stripped_r, sub_ascii);
                }
            }
            let mut concat = left;
            concat.extend_from_slice(&right);
            prop_assert_eq!(concat, full_trans);
        }
    }
}
