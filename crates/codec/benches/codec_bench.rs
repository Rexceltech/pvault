#![expect(
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness builds deterministic synthetic fixtures with known bounded indices"
)]

use criterion::{Criterion, criterion_group, criterion_main};
use pvault_codec::delta_codec::{
    decode_delta_record, decode_record_to_sequence_into, encode_byte_aligned_opcodes,
    encode_delta_record,
};
use pvault_codec::tables::CorpusTrainer;
use pvault_core::blosum::decode_sub_rank;
use pvault_core::delta::{AlignedCol, compute_delta_stats, extract_delta};
use pvault_core::packed::{compute_column_entropy_bins, pack_residues_5bit};
use pvault_core::types::{EntropyBin, Residue, SubRank};
use std::hint::black_box;

struct FamilyFixture {
    centroid: Vec<Residue>,
    ent_bins: Vec<EntropyBin>,
    pct_ids: Vec<u8>,
    rans_records: Vec<Vec<u8>>,
    total_residues: usize,
    raw_ascii_bytes: usize,
    packed_5bit_bytes: usize,
    per_rec_zstd_dict_bytes: usize,
    byte_opcode_bytes: usize,
    pvault_codec_bytes: usize,
}

fn build_500_families_corpus() -> (
    pvault_codec::tables::FrozenStaticCdfTables,
    Vec<FamilyFixture>,
) {
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u32 = || -> u32 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        (rng_state & 0xFFFF_FFFF) as u32
    };

    let canonical_aas = &Residue::ALL[0..20];
    let num_families = 500usize;
    let members_per_family = 20usize; // 10,000 sequences across 500 families

    let mut trainer = CorpusTrainer::new();
    let mut raw_families = Vec::with_capacity(num_families);
    let mut zstd_training_samples = Vec::new();

    for fam_idx in 0..num_families {
        let centroid_len = 120 + ((fam_idx * 17) % 160);
        let centroid: Vec<Residue> = (0..centroid_len)
            .map(|_| canonical_aas[(next_u32() as usize) % 20])
            .collect();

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

        let mut deltas = Vec::with_capacity(members_per_family);
        let mut pct_ids = Vec::with_capacity(members_per_family);
        let mut member_seqs = Vec::with_capacity(members_per_family);

        for _m in 0..members_per_family {
            let mut cols = Vec::with_capacity(centroid_len + 8);
            let mut seq = Vec::with_capacity(centroid_len + 8);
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
                        let rank = SubRank::from_u8(rank_idx as u8).unwrap();
                        let target_aa = decode_sub_rank(ref_aa, rank);
                        cols.push(AlignedCol::MatchOrSub { ref_aa, target_aa });
                        seq.push(target_aa);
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
                            seq.push(ins_aa);
                        }
                    }
                } else {
                    cols.push(AlignedCol::MatchOrSub {
                        ref_aa,
                        target_aa: ref_aa,
                    });
                    seq.push(ref_aa);
                    col_counts[c_idx][ref_aa.as_usize()] += 1;
                    c_idx += 1;
                }
            }

            if zstd_training_samples.len() < 1000 {
                let ascii: Vec<u8> = seq.iter().map(|r| r.to_ascii_upper()).collect();
                zstd_training_samples.push(ascii);
            }

            let delta = extract_delta(cols);
            let (pct_id, _) = compute_delta_stats(centroid_len, &delta);
            deltas.push(delta);
            pct_ids.push(pct_id);
            member_seqs.push(seq);
        }

        let ent_bins = compute_column_entropy_bins(centroid_len, &col_counts);
        for (delta, &pct_id) in deltas.iter().zip(pct_ids.iter()) {
            trainer.observe_delta(&centroid, &ent_bins, pct_id, delta);
        }

        raw_families.push((centroid, ent_bins, deltas, pct_ids, member_seqs));
    }

    let tables = trainer.build();
    let zstd_dict = zstd::dict::from_samples(&zstd_training_samples, 16 * 1024).unwrap_or_default();
    let mut zstd_comp = zstd::bulk::Compressor::with_dictionary(3, &zstd_dict).unwrap();

    let mut fixtures = Vec::with_capacity(num_families);
    for (centroid, ent_bins, deltas, pct_ids, member_seqs) in raw_families {
        let mut total_residues = centroid.len();
        let mut raw_ascii_bytes = centroid.len();
        let mut packed_5bit_bytes = pack_residues_5bit(&centroid).len();
        let mut per_rec_zstd_dict_bytes = packed_5bit_bytes;
        let mut byte_opcode_bytes = packed_5bit_bytes;
        let mut pvault_codec_bytes = packed_5bit_bytes;
        let mut rans_records = Vec::with_capacity(deltas.len());

        for ((delta, &pct_id), seq) in deltas
            .into_iter()
            .zip(pct_ids.iter())
            .zip(member_seqs.iter())
        {
            total_residues += seq.len();
            raw_ascii_bytes += seq.len();
            packed_5bit_bytes += pack_residues_5bit(seq).len();

            let ascii_seq: Vec<u8> = seq.iter().map(|r| r.to_ascii_upper()).collect();
            let z_rec = zstd_comp.compress(&ascii_seq).unwrap();
            per_rec_zstd_dict_bytes += z_rec.len();

            let op_rec = encode_byte_aligned_opcodes(&delta);
            byte_opcode_bytes += op_rec.len();

            let rans_rec = encode_delta_record(&tables, &centroid, &ent_bins, pct_id, &delta);
            pvault_codec_bytes += rans_rec.len();
            rans_records.push(rans_rec);
        }

        fixtures.push(FamilyFixture {
            centroid,
            ent_bins,
            pct_ids,
            rans_records,
            total_residues,
            raw_ascii_bytes,
            packed_5bit_bytes,
            per_rec_zstd_dict_bytes,
            byte_opcode_bytes,
            pvault_codec_bytes,
        });
    }

    (tables, fixtures)
}

fn bench_codec(c: &mut Criterion) {
    let (tables, fixtures) = build_500_families_corpus();

    let tot_res: usize = fixtures.iter().map(|f| f.total_residues).sum();
    let tot_ascii: usize = fixtures.iter().map(|f| f.raw_ascii_bytes).sum();
    let tot_5bit: usize = fixtures.iter().map(|f| f.packed_5bit_bytes).sum();
    let tot_zstd: usize = fixtures.iter().map(|f| f.per_rec_zstd_dict_bytes).sum();
    let tot_opcodes: usize = fixtures.iter().map(|f| f.byte_opcode_bytes).sum();
    let tot_pvault: usize = fixtures.iter().map(|f| f.pvault_codec_bytes).sum();

    let bpr = |bytes: usize| (bytes as f64 * 8.0) / (tot_res as f64);
    println!("\n=== Corpus Compression Report (500 Families, {tot_res} Residues) ===");
    println!(
        "  Raw ASCII (8-bit)          : {:6.2} bpr ({tot_ascii} bytes)",
        bpr(tot_ascii)
    );
    println!(
        "  Solid 5-bit Packed         : {:6.2} bpr ({tot_5bit} bytes)",
        bpr(tot_5bit)
    );
    println!(
        "  Per-Record zstd + Dict     : {:6.2} bpr ({tot_zstd} bytes)",
        bpr(tot_zstd)
    );
    println!(
        "  Byte-Aligned Opcode Baseline   : {:6.2} bpr ({tot_opcodes} bytes)",
        bpr(tot_opcodes)
    );
    println!(
        "  pvault-codec (rANS + CDF)  : {:6.2} bpr ({tot_pvault} bytes) [{:.2}x vs opcodes]\n",
        bpr(tot_pvault),
        tot_opcodes as f64 / tot_pvault as f64
    );

    let fam0 = &fixtures[0];
    let rec0 = &fam0.rans_records[0];
    let pct0 = fam0.pct_ids[0];

    c.bench_function("rans_random_access_decode_delta_op", |b| {
        b.iter(|| {
            let d = decode_delta_record(
                black_box(&tables),
                black_box(&fam0.centroid),
                black_box(&fam0.ent_bins),
                black_box(pct0),
                black_box(rec0),
            )
            .unwrap();
            black_box(d)
        });
    });

    c.bench_function("rans_random_access_stream_sequence", |b| {
        let mut out = Vec::with_capacity(fam0.centroid.len() + 16);
        b.iter(|| {
            decode_record_to_sequence_into(
                black_box(&tables),
                black_box(&fam0.centroid),
                black_box(&fam0.ent_bins),
                black_box(pct0),
                black_box(rec0),
                &mut out,
            )
            .unwrap();
            black_box(out.len())
        });
    });
}

criterion_group!(benches, bench_codec);
criterion_main!(benches);
