//! Single-binary integration tests for `pvault_codec`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use proptest::prelude::*;
use pvault_codec::delta_codec::{
    decode_delta_record, decode_record_to_a3m_into, decode_record_to_sequence_into,
    encode_byte_aligned_opcodes, try_encode_delta_record,
};
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::blosum::decode_sub_rank;
use pvault_core::delta::{
    AlignedCol, compute_delta_stats, decode_sequence, extract_delta, transcode_to_a3m,
};
use pvault_core::packed::{compute_column_entropy_bins, pack_residues_5bit};
use pvault_core::types::{EntropyBin, Residue, SequenceDelta, SubRank};

fn arb_residue() -> impl Strategy<Value = Residue> {
    (0u8..26u8).prop_map(|v| Residue::from_u8(v).unwrap())
}

fn arb_homolog_case(
    max_len: usize,
) -> impl Strategy<Value = (Vec<Residue>, Vec<EntropyBin>, Vec<AlignedCol>)> {
    prop::collection::vec(
        (0u8..100u8, arb_residue(), 0u8..25u8, 0u8..4u8),
        1..=max_len,
    )
    .prop_map(|steps| {
        let mut centroid = Vec::with_capacity(steps.len());
        let mut ent_bins = Vec::with_capacity(steps.len());
        let mut cols = Vec::with_capacity(steps.len());

        for (op_roll, aa, rank_idx, ent) in steps {
            let rank = SubRank::from_u8(rank_idx % 8).unwrap();
            let ent_bin = EntropyBin::from_u2(ent);
            if op_roll < 75 {
                centroid.push(aa);
                ent_bins.push(ent_bin);
                cols.push(AlignedCol::MatchOrSub {
                    ref_aa: aa,
                    target_aa: aa,
                });
            } else if op_roll < 90 {
                centroid.push(aa);
                ent_bins.push(ent_bin);
                let mut_aa = decode_sub_rank(aa, rank);
                cols.push(AlignedCol::MatchOrSub {
                    ref_aa: aa,
                    target_aa: mut_aa,
                });
            } else if op_roll < 95 {
                cols.push(AlignedCol::Insert { target_aa: aa });
            } else {
                centroid.push(aa);
                ent_bins.push(ent_bin);
                cols.push(AlignedCol::Delete { ref_aa: aa });
            }
        }

        (centroid, ent_bins, cols)
    })
}

#[test]
fn test_long_run_overflow_varints() {
    let tables = FrozenStaticCdfTables::default_biological();
    let centroid = vec![Residue::A; 450];
    let ent_bins = vec![EntropyBin::Conserved; 450];
    let mut cols = Vec::new();
    for _ in 0..250 {
        cols.push(AlignedCol::MatchOrSub {
            ref_aa: Residue::A,
            target_aa: Residue::A,
        });
    }
    for _ in 0..80 {
        cols.push(AlignedCol::Insert {
            target_aa: Residue::G,
        });
    }
    for _ in 0..150 {
        cols.push(AlignedCol::Delete { ref_aa: Residue::A });
    }
    for _ in 0..50 {
        cols.push(AlignedCol::MatchOrSub {
            ref_aa: Residue::A,
            target_aa: Residue::A,
        });
    }

    let delta = extract_delta(cols);
    let (pct_id, _) = compute_delta_stats(centroid.len(), &delta);
    let encoded = try_encode_delta_record(&tables, &centroid, &ent_bins, pct_id, &delta).unwrap();
    let decoded = decode_delta_record(&tables, &centroid, &ent_bins, pct_id, &encoded).unwrap();
    assert_eq!(decoded, delta);
}

struct SyntheticHomologousCluster {
    centroid: Vec<Residue>,
    ent_bins: Vec<EntropyBin>,
    deltas: Vec<SequenceDelta>,
    pct_ids: Vec<u8>,
    raw_ascii_cluster: Vec<u8>,
}

fn generate_synthetic_homologous_cluster() -> SyntheticHomologousCluster {
    let centroid_len = 240usize;
    let mut rng_state = 0xCAFE_BABE_1234_5678u64;
    let mut next_u32 = || -> u32 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        (rng_state & 0xFFFF_FFFF) as u32
    };

    let canonical_aas = &Residue::ALL[0..20];
    let centroid: Vec<Residue> = (0..centroid_len)
        .map(|_| canonical_aas[(next_u32() as usize) % 20])
        .collect();
    let col_mut_prob: Vec<u32> = (0..centroid_len)
        .map(|i| match i % 40 {
            0..22 => 4,
            22..34 => 28,
            _ => 55,
        })
        .collect();

    let num_members = 200usize;
    let mut deltas = Vec::with_capacity(num_members);
    let mut pct_ids = Vec::with_capacity(num_members);
    let mut raw_ascii_cluster = Vec::new();
    let mut col_counts = vec![[0u32; 26]; centroid_len];

    for &aa in &centroid {
        raw_ascii_cluster.push(aa.to_ascii_upper());
    }
    raw_ascii_cluster.push(b'\n');
    for (i, &aa) in centroid.iter().enumerate() {
        col_counts[i][aa.as_usize()] += 1;
    }

    for _m in 0..num_members {
        let mut cols = Vec::with_capacity(centroid_len + 8);
        let mut member_seq = Vec::with_capacity(centroid_len + 8);
        let mut c_idx = 0usize;

        while c_idx < centroid_len {
            let ref_aa = centroid[c_idx];
            if (next_u32() % 100) < col_mut_prob[c_idx] {
                let sub_roll = next_u32() % 100;
                if sub_roll < 88 {
                    let r_roll = next_u32() % 100;
                    let rank_idx = match r_roll {
                        0..45 => 0,
                        45..70 => 1,
                        70..85 => 2,
                        85..93 => 3,
                        _ => 4 + u8::try_from(next_u32() % 6).unwrap_or(0),
                    };
                    let rank = SubRank::from_u8(rank_idx).unwrap();
                    let target_aa = decode_sub_rank(ref_aa, rank);
                    cols.push(AlignedCol::MatchOrSub { ref_aa, target_aa });
                    member_seq.push(target_aa);
                    col_counts[c_idx][target_aa.as_usize()] += 1;
                    c_idx += 1;
                } else if sub_roll < 95 {
                    let del_len = (1 + (next_u32() as usize % 3)).min(centroid_len - c_idx);
                    for d in 0..del_len {
                        cols.push(AlignedCol::Delete {
                            ref_aa: centroid[c_idx + d],
                        });
                    }
                    c_idx += del_len;
                } else {
                    let ins_len = 1 + (next_u32() as usize % 2);
                    for _ in 0..ins_len {
                        let ins_aa = canonical_aas[(next_u32() as usize) % 20];
                        cols.push(AlignedCol::Insert { target_aa: ins_aa });
                        member_seq.push(ins_aa);
                    }
                }
            } else {
                cols.push(AlignedCol::MatchOrSub {
                    ref_aa,
                    target_aa: ref_aa,
                });
                member_seq.push(ref_aa);
                col_counts[c_idx][ref_aa.as_usize()] += 1;
                c_idx += 1;
            }
        }

        for &aa in &member_seq {
            raw_ascii_cluster.push(aa.to_ascii_upper());
        }
        raw_ascii_cluster.push(b'\n');

        let delta = extract_delta(cols);
        let (pct_id, _) = compute_delta_stats(centroid_len, &delta);
        assert!(pct_id >= 50, "pct_id was {pct_id}");
        deltas.push(delta);
        pct_ids.push(pct_id);
    }

    let ent_bins = compute_column_entropy_bins(centroid_len, &col_counts);
    SyntheticHomologousCluster {
        centroid,
        ent_bins,
        deltas,
        pct_ids,
        raw_ascii_cluster,
    }
}

#[test]
fn test_rans_compression_ratio_vs_zstd19_and_byte_opcodes() {
    let SyntheticHomologousCluster {
        centroid,
        ent_bins,
        deltas,
        pct_ids,
        raw_ascii_cluster,
    } = generate_synthetic_homologous_cluster();

    let mut trainer = CorpusTrainer::new();
    for (delta, &pct_id) in deltas.iter().zip(pct_ids.iter()) {
        trainer.observe_delta(&centroid, &ent_bins, pct_id, delta);
    }
    let tables = trainer.build();

    let mut total_rans_bytes = pack_residues_5bit(&centroid).len();
    let mut total_byte_opcode_bytes = 0usize;

    for (delta, &pct_id) in deltas.iter().zip(pct_ids.iter()) {
        let rans_rec =
            try_encode_delta_record(&tables, &centroid, &ent_bins, pct_id, delta).unwrap();
        let opcode_rec = encode_byte_aligned_opcodes(delta).unwrap();

        let roundtrip =
            decode_delta_record(&tables, &centroid, &ent_bins, pct_id, &rans_rec).unwrap();
        assert_eq!(&roundtrip, delta);

        total_rans_bytes += rans_rec.len();
        total_byte_opcode_bytes += opcode_rec.len();
    }

    let zstd19_cluster = zstd::bulk::compress(&raw_ascii_cluster, 19).unwrap();
    let zstd19_bytes = zstd19_cluster.len();

    let ratio_vs_opcodes = (total_byte_opcode_bytes as f64) / (total_rans_bytes as f64);
    assert!(
        total_rans_bytes < zstd19_bytes,
        "Expected pvault-codec ({total_rans_bytes} B) < zstd -19 ({zstd19_bytes} B)",
    );
    assert!(
        ratio_vs_opcodes >= 2.0,
        "Expected >= 2.0x compression vs byte-aligned opcodes, got {ratio_vs_opcodes:.2}x ({total_byte_opcode_bytes} B vs {total_rans_bytes} B)",
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100_000))]

    #[test]
    fn prop_rans_delta_roundtrip_100k(
        (centroid, ent_bins, cols) in arb_homolog_case(64)
    ) {
        static TABLES: std::sync::OnceLock<FrozenStaticCdfTables> = std::sync::OnceLock::new();
        let tables = TABLES.get_or_init(FrozenStaticCdfTables::default_biological);

        let delta = extract_delta(cols);
        let (pct_id, _) = compute_delta_stats(centroid.len(), &delta);

        let record = try_encode_delta_record(tables, &centroid, &ent_bins, pct_id, &delta).unwrap();
        let decoded_delta = decode_delta_record(tables, &centroid, &ent_bins, pct_id, &record).unwrap();
        prop_assert_eq!(&decoded_delta, &delta);

        let expected_seq = decode_sequence(&centroid, &delta).unwrap();
        let mut streamed_seq = Vec::new();
        decode_record_to_sequence_into(
            tables,
            &centroid,
            &ent_bins,
            pct_id,
            &record,
            &mut streamed_seq,
        ).unwrap();
        prop_assert_eq!(&streamed_seq, &expected_seq);

        let expected_a3m = transcode_to_a3m(&centroid, &delta).unwrap();
        let mut streamed_a3m = Vec::new();
        decode_record_to_a3m_into(
            tables,
            &centroid,
            &ent_bins,
            pct_id,
            &record,
            u16::try_from(expected_seq.len()).unwrap(),
            &mut streamed_a3m,
        ).unwrap();
        prop_assert_eq!(&streamed_a3m, &expected_a3m);
    }
}

#[test]
fn test_rans_decode_lut_exhaustive_4096_slots() {
    let tables = FrozenStaticCdfTables::default_biological_ref();
    let luts = FrozenStaticCdfTables::default_decode_luts();

    for prev in 0..4 {
        for b in 0..4 {
            let model = &tables.cdf_op_transition[prev][b];
            let lut = &luts.lut_op_transition[prev][b];
            for slot in 0..4096u32 {
                assert_eq!(
                    model.lookup_slot_with_lut(lut, slot),
                    model.lookup_slot(slot)
                );
            }
        }
    }
    for op in 0..4 {
        for b in 0..4 {
            let model = &tables.cdf_run_len[op][b];
            let lut = &luts.lut_run_len[op][b];
            for slot in 0..4096u32 {
                assert_eq!(
                    model.lookup_slot_with_lut(lut, slot),
                    model.lookup_slot(slot)
                );
            }
        }
    }
    for aa in 0..26 {
        for e in 0..4 {
            let model = &tables.cdf_sub_rank[aa][e];
            let lut = &luts.lut_sub_rank[aa][e];
            for slot in 0..4096u32 {
                assert_eq!(
                    model.lookup_slot_with_lut(lut, slot),
                    model.lookup_slot(slot)
                );
            }
        }
        let model_ins = &tables.cdf_ins_aa[aa];
        let lut_ins = &luts.lut_ins_aa[aa];
        for slot in 0..4096u32 {
            assert_eq!(
                model_ins.lookup_slot_with_lut(lut_ins, slot),
                model_ins.lookup_slot(slot)
            );
        }
    }
}

#[test]
fn test_70k_insert_roundtrip() {
    use core::num::NonZeroU16;
    use pvault_codec::delta_codec::{decode_record_to_a3m_sliced_into, try_encode_delta_record};
    use pvault_core::delta::{DeltaEncoder, strip_a3m_row};
    use pvault_core::types::{DeltaOp, Span0};

    let tables = FrozenStaticCdfTables::default_biological();
    let centroid_4 = vec![Residue::M, Residue::K, Residue::L, Residue::A];
    let ent_4 = vec![EntropyBin::Conserved; 4];
    let ins_70k: Vec<Residue> = (0..70_000u32)
        .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap()).unwrap())
        .collect();

    let mut enc = DeltaEncoder::new();
    enc.emit_match_run(NonZeroU16::new(2).unwrap()).unwrap();
    enc.emit_insert_slice(&ins_70k).unwrap();
    enc.emit_match_run(NonZeroU16::new(2).unwrap()).unwrap();
    let split_delta = enc.into_delta();
    assert_eq!(split_delta.ops.len(), 4);

    let unsplit_delta = SequenceDelta {
        start_pos: 0,
        ops: vec![
            DeltaOp::Match {
                len: NonZeroU16::new(2).unwrap(),
            },
            DeltaOp::Insert {
                residues: ins_70k.clone(),
            },
            DeltaOp::Match {
                len: NonZeroU16::new(2).unwrap(),
            },
        ],
    };

    for delta in [&split_delta, &unsplit_delta] {
        let rec = try_encode_delta_record(&tables, &centroid_4, &ent_4, 100, delta).unwrap();
        let frame = pvault_codec::delta_codec::MemberFrameView::parse_unbounded(&rec).unwrap();
        assert_eq!(frame.core_delta.op_count(), 4);

        let mut seq_out = Vec::new();
        decode_record_to_sequence_into(&tables, &centroid_4, &ent_4, 100, &rec, &mut seq_out)
            .unwrap();
        assert_eq!(seq_out.len(), 70_004);
        assert_eq!(&seq_out[..2], &[Residue::M, Residue::K]);
        assert_eq!(&seq_out[2..70_002], ins_70k.as_slice());
        assert_eq!(&seq_out[70_002..], &[Residue::L, Residue::A]);

        let mut a3m_out = Vec::new();
        let luts = pvault_codec::delta_codec::resolve_decode_luts(&tables);
        let ctx = pvault_codec::delta_codec::DeltaDecodeContext::new(
            &tables,
            &luts,
            &centroid_4,
            &ent_4,
            100,
        );
        pvault_codec::delta_codec::decode_frame_to_a3m_with_lut_into(&ctx, frame, &mut a3m_out)
            .unwrap();
        assert_eq!(strip_a3m_row(&a3m_out).unwrap(), seq_out);

        let mut sliced_out = Vec::new();
        decode_record_to_a3m_sliced_into(
            &tables,
            &centroid_4,
            &ent_4,
            100,
            frame,
            Span0::from_raw(1, 2).unwrap(),
            &mut sliced_out,
        )
        .unwrap();
        assert_eq!(sliced_out.len(), 70_002);
        assert_eq!(sliced_out[0], b'K');
        assert_eq!(*sliced_out.last().unwrap(), b'L');
    }
}

#[test]
fn test_70k_substitute_and_op_count_overflow_guard() {
    use core::num::NonZeroU16;
    use pvault_codec::delta_codec::try_encode_delta_record;
    use pvault_core::types::DeltaOp;

    let tables = FrozenStaticCdfTables::default_biological();
    let centroid_70k: Vec<Residue> = (0..70_000u32)
        .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap()).unwrap())
        .collect();
    let ent_70k: Vec<EntropyBin> = (0..70_000u32)
        .map(|i| EntropyBin::from_u2(u8::try_from(i % 4).unwrap()))
        .collect();
    let ranks_70k: Vec<SubRank> = (0..70_000u32)
        .map(|i| SubRank::from_u8(u8::try_from(i % 8).unwrap()).unwrap())
        .collect();
    let expected_sub_seq: Vec<Residue> = centroid_70k
        .iter()
        .zip(ranks_70k.iter())
        .map(|(&c, &r)| decode_sub_rank(c, r))
        .collect();
    let unsplit_sub = SequenceDelta {
        start_pos: 0,
        ops: vec![DeltaOp::Substitute { ranks: ranks_70k }],
    };
    let rec_sub =
        try_encode_delta_record(&tables, &centroid_70k, &ent_70k, 50, &unsplit_sub).unwrap();
    let sub_frame = pvault_codec::delta_codec::MemberFrameView::parse_unbounded(&rec_sub).unwrap();
    assert_eq!(sub_frame.core_delta.op_count(), 2);

    let mut sub_seq_out = Vec::new();
    decode_record_to_sequence_into(
        &tables,
        &centroid_70k,
        &ent_70k,
        50,
        &rec_sub,
        &mut sub_seq_out,
    )
    .unwrap();
    assert_eq!(sub_seq_out, expected_sub_seq);

    let mut overflow_ops = Vec::with_capacity(65_536);
    for i in 0..65_536usize {
        if i % 2 == 0 {
            overflow_ops.push(DeltaOp::Match {
                len: NonZeroU16::MIN,
            });
        } else {
            overflow_ops.push(DeltaOp::Delete {
                len: NonZeroU16::MIN,
            });
        }
    }
    let overflow_delta = SequenceDelta {
        start_pos: 0,
        ops: overflow_ops,
    };
    assert!(
        try_encode_delta_record(&tables, &centroid_70k, &ent_70k, 50, &overflow_delta).is_err()
    );
}
