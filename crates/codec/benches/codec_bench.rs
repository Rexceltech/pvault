#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness builds deterministic synthetic fixtures with known bounded indices"
)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, accumulate_record_column_counts_with_lut, decode_delta_record_with_lut,
    decode_record_to_aa_composition_with_lut,
    decode_record_to_centroid_columns_prefix_with_lut_into,
    decode_record_to_sequence_with_lut_into, try_encode_delta_record,
};
use pvault_codec::tables::{FrozenStaticCdfTables, StaticDecodeLutTables};
use pvault_core::biophysics::AaComposition;
use pvault_core::blosum::decode_sub_rank;
use pvault_core::delta::{AlignedCol, compute_delta_stats, extract_delta};
use pvault_core::packed::compute_column_entropy_bins;
use pvault_core::types::{CentroidColSpan0, EntropyBin, Residue, SequenceDelta, SubRank};
use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Duration;

struct SyntheticClusterFixture {
    tables: &'static FrozenStaticCdfTables,
    luts: &'static StaticDecodeLutTables,
    centroid: Vec<Residue>,
    centroid_comp: AaComposition,
    ent_bins: Vec<EntropyBin>,
    deltas: Vec<SequenceDelta>,
    pct_ids: Vec<u8>,
    rans_records: Vec<Vec<u8>>,
    total_residues: u64,
    total_rans_bytes: u64,
}

fn cluster_fixture() -> &'static SyntheticClusterFixture {
    static FIXTURE: OnceLock<SyntheticClusterFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_u32 = || -> u32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            (rng_state & 0xFFFF_FFFF) as u32
        };

        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let canonical_aas = &Residue::ALL[0..20];
        let centroid_len = 256_usize;
        let member_count = 1024_usize;

        let centroid: Vec<Residue> = (0..centroid_len)
            .map(|_| canonical_aas[(next_u32() as usize) % 20])
            .collect();
        let centroid_comp = AaComposition::from_residues(&centroid);

        let col_mut_prob: Vec<u32> = (0..centroid_len)
            .map(|i| {
                if (i % 32) < 18 {
                    4
                } else if (i % 32) < 27 {
                    25
                } else {
                    50
                }
            })
            .collect();

        let mut col_counts = vec![[0u32; 26]; centroid_len];
        for (i, &aa) in centroid.iter().enumerate() {
            col_counts[i][aa.as_usize()] += 1;
        }

        let mut deltas = Vec::with_capacity(member_count);
        let mut pct_ids = Vec::with_capacity(member_count);
        let mut total_residues = 0_u64;

        for _ in 0..member_count {
            let mut cols = Vec::with_capacity(centroid_len + 8);
            let mut c_idx = 0usize;

            while c_idx < centroid_len {
                let ref_aa = centroid[c_idx];
                let mut_p = col_mut_prob[c_idx];
                let roll = next_u32() % 100;

                if roll < mut_p {
                    let sub_roll = next_u32() % 100;
                    if sub_roll < 88 {
                        let r_roll = next_u32() % 100;
                        let rank_idx = if r_roll < 45 {
                            0
                        } else if r_roll < 70 {
                            1
                        } else if r_roll < 85 {
                            2
                        } else if r_roll < 93 {
                            3
                        } else {
                            4 + ((next_u32() as usize) % 6)
                        };
                        let rank = SubRank::from_u8(rank_idx as u8).expect("valid SubRank");
                        let target_aa = decode_sub_rank(ref_aa, rank);
                        cols.push(AlignedCol::MatchOrSub { ref_aa, target_aa });
                        col_counts[c_idx][target_aa.as_usize()] += 1;
                        total_residues += 1;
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
                            total_residues += 1;
                        }
                    }
                } else {
                    cols.push(AlignedCol::MatchOrSub {
                        ref_aa,
                        target_aa: ref_aa,
                    });
                    col_counts[c_idx][ref_aa.as_usize()] += 1;
                    total_residues += 1;
                    c_idx += 1;
                }
            }

            let delta = extract_delta(cols);
            let (pct_id, _) = compute_delta_stats(centroid_len, &delta);
            deltas.push(delta);
            pct_ids.push(pct_id);
        }

        let ent_bins = compute_column_entropy_bins(centroid_len, &col_counts);
        let mut rans_records = Vec::with_capacity(member_count);
        let mut total_rans_bytes = 0_u64;
        for (delta, &pct_id) in deltas.iter().zip(pct_ids.iter()) {
            let rec = try_encode_delta_record(tables, &centroid, &ent_bins, pct_id, delta)
                .expect("try_encode_delta_record");
            total_rans_bytes += rec.len() as u64;
            rans_records.push(rec);
        }

        SyntheticClusterFixture {
            tables,
            luts,
            centroid,
            centroid_comp,
            ent_bins,
            deltas,
            pct_ids,
            rans_records,
            total_residues,
            total_rans_bytes,
        }
    })
}

fn bench_single_record_random_access(c: &mut Criterion) {
    // Historical IDs preserved from docs/evidence/2026-10-20-pfam-a-seed-benchmarks.md
    c.bench_function("rans_random_access_decode_delta_op", |b| {
        let fix = cluster_fixture();
        let ctx = DeltaDecodeContext::new(
            fix.tables,
            fix.luts,
            &fix.centroid,
            &fix.ent_bins,
            fix.pct_ids[0],
        );
        let rec0 = &fix.rans_records[0];
        b.iter(|| {
            let d = decode_delta_record_with_lut(black_box(&ctx), black_box(rec0))
                .expect("decode_delta_record_with_lut");
            black_box(d.ops.len())
        });
    });

    c.bench_function("rans_random_access_stream_sequence", |b| {
        let fix = cluster_fixture();
        let ctx = DeltaDecodeContext::new(
            fix.tables,
            fix.luts,
            &fix.centroid,
            &fix.ent_bins,
            fix.pct_ids[0],
        );
        let rec0 = &fix.rans_records[0];
        let mut out = Vec::with_capacity(fix.centroid.len() + 16);
        b.iter(|| {
            decode_record_to_sequence_with_lut_into(black_box(&ctx), black_box(rec0), &mut out)
                .expect("decode_record_to_sequence_with_lut_into");
            black_box(out.len())
        });
    });

    let mut group = c.benchmark_group("codec_single_record");
    group.sample_size(200);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(4));
    group.throughput(Throughput::Elements(256));
    group.bench_function("encode_single_delta_record_256aa", |b| {
        let fix = cluster_fixture();
        let d0 = &fix.deltas[0];
        let pct0 = fix.pct_ids[0];
        b.iter(|| {
            let rec = try_encode_delta_record(
                black_box(fix.tables),
                black_box(&fix.centroid),
                black_box(&fix.ent_bins),
                black_box(pct0),
                black_box(d0),
            )
            .expect("try_encode_delta_record");
            black_box(rec.len())
        });
    });

    group.finish();
}

fn bench_cluster_visitors_1024_members(c: &mut Criterion) {
    let mut group = c.benchmark_group("codec_visitors_1024_members");
    group.sample_size(100);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(1024 * 256));

    group.bench_function("visitor_1_sequence_delta_ast", |b| {
        let fix = cluster_fixture();
        b.iter(|| {
            let mut total_ops = 0usize;
            for (rec, &pct_id) in fix.rans_records.iter().zip(fix.pct_ids.iter()) {
                let ctx = DeltaDecodeContext::new(
                    fix.tables,
                    fix.luts,
                    &fix.centroid,
                    &fix.ent_bins,
                    pct_id,
                );
                let d = decode_delta_record_with_lut(&ctx, black_box(rec))
                    .expect("decode_delta_record_with_lut");
                total_ops += d.ops.len();
            }
            black_box((total_ops, fix.total_residues, fix.total_rans_bytes))
        });
    });

    group.bench_function("visitor_2_stream_sequence", |b| {
        let fix = cluster_fixture();
        let mut out = Vec::with_capacity(fix.centroid.len() + 32);
        b.iter(|| {
            let mut total_len = 0usize;
            for (rec, &pct_id) in fix.rans_records.iter().zip(fix.pct_ids.iter()) {
                let ctx = DeltaDecodeContext::new(
                    fix.tables,
                    fix.luts,
                    &fix.centroid,
                    &fix.ent_bins,
                    pct_id,
                );
                decode_record_to_sequence_with_lut_into(&ctx, black_box(rec), &mut out)
                    .expect("decode_record_to_sequence_with_lut_into");
                total_len += out.len();
            }
            black_box(total_len)
        });
    });

    group.bench_function("visitor_3_stream_a3m_full", |b| {
        let fix = cluster_fixture();
        let mut out = Vec::with_capacity(fix.centroid.len() + 32);
        b.iter(|| {
            let mut total_bytes = 0usize;
            for (rec, &pct_id) in fix.rans_records.iter().zip(fix.pct_ids.iter()) {
                out.clear();
                let ctx = DeltaDecodeContext::new(
                    fix.tables,
                    fix.luts,
                    &fix.centroid,
                    &fix.ent_bins,
                    pct_id,
                );
                let frame =
                    pvault_codec::delta_codec::MemberFrameView::parse_unbounded(black_box(rec))
                        .expect("parse_unbounded");
                pvault_codec::delta_codec::decode_frame_to_a3m_with_lut_into(&ctx, frame, &mut out)
                    .expect("decode_frame_to_a3m_with_lut_into");
                total_bytes += out.len();
            }
            black_box(total_bytes)
        });
    });

    group.bench_function("visitor_4_accumulate_column_counts", |b| {
        let fix = cluster_fixture();
        let c_len = fix.centroid.len();
        let mut match_diff = vec![0i32; c_len + 1];
        let mut sub_counts = vec![[0u32; Residue::COUNT]; c_len];
        b.iter(|| {
            match_diff.fill(0);
            for row in &mut sub_counts {
                row.fill(0);
            }
            for (rec, &pct_id) in fix.rans_records.iter().zip(fix.pct_ids.iter()) {
                let ctx = DeltaDecodeContext::new(
                    fix.tables,
                    fix.luts,
                    &fix.centroid,
                    &fix.ent_bins,
                    pct_id,
                );
                accumulate_record_column_counts_with_lut(
                    &ctx,
                    black_box(rec),
                    &mut match_diff,
                    &mut sub_counts,
                )
                .expect("accumulate_record_column_counts_with_lut");
            }
            black_box(match_diff[0])
        });
    });

    group.bench_function("visitor_5_stream_a3m_sliced_80col", |b| {
        let fix = cluster_fixture();
        let win = CentroidColSpan0::from_raw(40, 80).expect("80-col window");
        let mut out = Vec::with_capacity(112);
        b.iter(|| {
            let mut total_bytes = 0usize;
            for (rec, &pct_id) in fix.rans_records.iter().zip(fix.pct_ids.iter()) {
                out.clear();
                let ctx = DeltaDecodeContext::new(
                    fix.tables,
                    fix.luts,
                    &fix.centroid,
                    &fix.ent_bins,
                    pct_id,
                );
                let frame =
                    pvault_codec::delta_codec::MemberFrameView::parse_unbounded(black_box(rec))
                        .expect("parse_unbounded");
                pvault_codec::delta_codec::decode_frame_to_a3m_sliced_with_lut_into(
                    &ctx, frame, win, &mut out,
                )
                .expect("decode_frame_to_a3m_sliced_with_lut_into");
                total_bytes += out.len();
            }
            black_box(total_bytes)
        });
    });

    group.bench_function("visitor_6_stream_centroid_columns_prefix_96col", |b| {
        let fix = cluster_fixture();
        let mut out_cols = vec![0u8; fix.centroid.len()];
        b.iter(|| {
            let mut acc = 0u32;
            for (rec, &pct_id) in fix.rans_records.iter().zip(fix.pct_ids.iter()) {
                let ctx = DeltaDecodeContext::new(
                    fix.tables,
                    fix.luts,
                    &fix.centroid,
                    &fix.ent_bins,
                    pct_id,
                );
                decode_record_to_centroid_columns_prefix_with_lut_into(
                    &ctx,
                    black_box(rec),
                    &mut out_cols,
                    95,
                )
                .expect("decode_record_to_centroid_columns_prefix_with_lut_into");
                acc = acc.wrapping_add(u32::from(out_cols[0]));
            }
            black_box(acc)
        });
    });

    group.bench_function("visitor_7_stream_aa_composition", |b| {
        let fix = cluster_fixture();
        b.iter(|| {
            let mut total_cys = 0u32;
            for (rec, &pct_id) in fix.rans_records.iter().zip(fix.pct_ids.iter()) {
                let ctx = DeltaDecodeContext::new(
                    fix.tables,
                    fix.luts,
                    &fix.centroid,
                    &fix.ent_bins,
                    pct_id,
                );
                let comp = decode_record_to_aa_composition_with_lut(
                    &ctx,
                    fix.centroid_comp,
                    black_box(rec),
                )
                .expect("decode_record_to_aa_composition_with_lut");
                total_cys += u32::from(comp.cys_count());
            }
            black_box(total_cys)
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_single_record_random_access,
    bench_cluster_visitors_1024_members
);
criterion_main!(benches);
