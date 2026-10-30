#![expect(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness uses bounded deterministic synthetic fixtures"
)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_core::biophysics::{AaComposition, LinearPiPredicate, max_hydropathy_window_19};
use pvault_core::delta::compose_delta;
use pvault_core::packed::{
    count_conserved_entropy_2bit, pack_entropy_2bit, pack_residues_5bit, pack_residues_5bit_into,
    packed_5bit_byte_len, unpack_entropy_2bit, unpack_residues_5bit_into,
};
use pvault_core::search::{
    AlignerScratch, CompositionBiasMode, PrositePattern, QueryKmerScorer, ScoringMode,
    align_joint_1d_3di_into_scratch, align_query_to_centroid, align_query_to_centroid_with_options,
    align_query_to_centroid_with_threshold, score_joint_1d_3di_into_scratch,
};
use pvault_core::simd::{
    count_pairwise_mismatches_and_shared, extend_residues_ascii_upper, first_mismatch_offset,
    max_u16_64, minmax_raw_seq_biophys,
};
use pvault_core::types::{EntropyBin, RawSeqBiophys, Residue, SequenceDelta, State3Di};
use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Duration;

struct CoreBenchFixtures {
    centroid_residues: Vec<Residue>,
    centroid_packed: Vec<u8>,
    homolog_query: Vec<Residue>,
    distant_query: Vec<Residue>,
    packed_corpus: Vec<(Vec<u8>, u16)>,
    entropy_bins: Vec<EntropyBin>,
    entropy_packed: Vec<u8>,
    msa_row_a: Vec<u8>,
    msa_row_b: Vec<u8>,
    biophys_rows: Vec<RawSeqBiophys>,
    q_to_c: SequenceDelta,
    c_to_m: SequenceDelta,
    prosite_cx2c: PrositePattern,
    prosite_zinc_finger: PrositePattern,
    linear_pi_pred: LinearPiPredicate,
}

fn core_fixtures() -> &'static CoreBenchFixtures {
    static FIXTURES: OnceLock<CoreBenchFixtures> = OnceLock::new();
    FIXTURES.get_or_init(|| {
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_u32 = || -> u32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng & 0xFFFF_FFFF) as u32
        };

        let canonical = &Residue::ALL[..20];
        let centroid_len = 384_usize;
        let centroid_residues: Vec<Residue> = (0..centroid_len)
            .map(|_| canonical[(next_u32() as usize) % 20])
            .collect();
        let centroid_packed = pack_residues_5bit(&centroid_residues);

        // Homologous query (~75% identity + 1 N-terminal insertion)
        let mut homolog_query = Vec::with_capacity(centroid_len + 1);
        homolog_query.push(Residue::M);
        for (i, &r) in centroid_residues.iter().enumerate() {
            if i % 4 == 0 {
                homolog_query.push(canonical[(r.as_usize() + 3) % 20]);
            } else {
                homolog_query.push(r);
            }
        }

        // Distant non-homologous query (~15% identity, rejected by Pass-1 DP)
        let distant_query: Vec<Residue> = (0..centroid_len)
            .map(|_| canonical[(next_u32() as usize) % 20])
            .collect();

        // 1,024 packed centroids (~256 residues average) for k-mer prefilter & PROSITE scanning
        let mut packed_corpus = Vec::with_capacity(1024);
        for idx in 0..1024_usize {
            let len = 160 + ((idx * 19) % 192);
            let seq: Vec<Residue> = (0..len)
                .map(|_| canonical[(next_u32() as usize) % 20])
                .collect();
            packed_corpus.push((pack_residues_5bit(&seq), len as u16));
        }

        let entropy_bins: Vec<EntropyBin> = (0..centroid_len)
            .map(|i| match i % 4 {
                0 | 1 => EntropyBin::Conserved,
                2 => EntropyBin::Low,
                _ => EntropyBin::Medium,
            })
            .collect();
        let entropy_packed = pack_entropy_2bit(&entropy_bins);

        let msa_row_a: Vec<u8> = centroid_residues
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if i % 11 == 0 {
                    b'-'
                } else {
                    r.to_ascii_upper()
                }
            })
            .collect();
        let msa_row_b: Vec<u8> = homolog_query[1..]
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if i % 13 == 0 {
                    b'-'
                } else {
                    r.to_ascii_upper()
                }
            })
            .collect();

        let biophys_rows: Vec<RawSeqBiophys> = (0..512)
            .map(|_| {
                let seq: Vec<Residue> = (0..128)
                    .map(|_| canonical[(next_u32() as usize) % 20])
                    .collect();
                RawSeqBiophys::from_residues(&seq)
            })
            .collect();

        let q_to_c = align_query_to_centroid(&homolog_query, &centroid_residues).query_to_centroid;
        let c_to_m =
            align_query_to_centroid(&centroid_residues, &homolog_query[1..]).query_to_centroid;

        let prosite_cx2c = PrositePattern::compile("C-x(2)-C").expect("compile C-x(2)-C");
        let prosite_zinc_finger =
            PrositePattern::compile("C-x(2,4)-C-x(12)-H-x(3,5)-H").expect("compile C2H2");
        let linear_pi_pred = LinearPiPredicate::from_predicate(|pi| (5.5..=7.5).contains(&pi));

        CoreBenchFixtures {
            centroid_residues,
            centroid_packed,
            homolog_query,
            distant_query,
            packed_corpus,
            entropy_bins,
            entropy_packed,
            msa_row_a,
            msa_row_b,
            biophys_rows,
            q_to_c,
            c_to_m,
            prosite_cx2c,
            prosite_zinc_finger,
            linear_pi_pred,
        }
    })
}

fn bench_packed_and_simd(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_simd_and_packed");
    group.sample_size(100);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(4));

    group.throughput(Throughput::Elements(384));
    group.bench_function("pack_residues_5bit_384aa", |b| {
        let fix = core_fixtures();
        let mut out = vec![0u8; packed_5bit_byte_len(fix.centroid_residues.len())];
        b.iter(|| {
            pack_residues_5bit_into(black_box(&fix.centroid_residues), &mut out);
            black_box(out[0])
        });
    });

    group.bench_function("unpack_residues_5bit_384aa", |b| {
        let fix = core_fixtures();
        let mut out = Vec::with_capacity(fix.centroid_residues.len());
        b.iter(|| {
            let ok = unpack_residues_5bit_into(
                black_box(&fix.centroid_packed),
                fix.centroid_residues.len(),
                &mut out,
            );
            black_box((ok, out.len()))
        });
    });

    group.bench_function("extend_residues_ascii_upper_384aa", |b| {
        let fix = core_fixtures();
        let mut out = Vec::with_capacity(fix.centroid_residues.len());
        b.iter(|| {
            out.clear();
            extend_residues_ascii_upper(&mut out, black_box(&fix.centroid_residues));
            black_box(out.len())
        });
    });

    group.bench_function("unpack_entropy_2bit_384col", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let bins = unpack_entropy_2bit(black_box(&fix.entropy_packed), fix.entropy_bins.len());
            black_box(bins.len())
        });
    });

    group.bench_function("count_conserved_entropy_2bit_384col", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let n = count_conserved_entropy_2bit(
                black_box(&fix.entropy_packed),
                fix.entropy_bins.len(),
            );
            black_box(n)
        });
    });

    group.bench_function("count_pairwise_mismatches_and_shared_384col", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let pair = count_pairwise_mismatches_and_shared(
                black_box(&fix.msa_row_a),
                black_box(&fix.msa_row_b),
                b'-',
            );
            black_box(pair)
        });
    });

    group.bench_function("first_mismatch_offset_384col", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let off = first_mismatch_offset(black_box(&fix.msa_row_a), black_box(&fix.msa_row_a));
            black_box(off)
        });
    });

    group.throughput(Throughput::Elements(64));
    group.bench_function("max_u16_64_histogram", |b| {
        let mut bins = [17u16; 64];
        bins[43] = 999;
        b.iter(|| black_box(max_u16_64(black_box(&bins))));
    });

    group.throughput(Throughput::Elements(512));
    group.bench_function("minmax_raw_seq_biophys_512_members", |b| {
        let fix = core_fixtures();
        b.iter(|| black_box(minmax_raw_seq_biophys(black_box(&fix.biophys_rows))));
    });

    group.finish();
}

fn bench_search_and_alignment(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_search_and_dp");
    group.sample_size(100);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(4));

    group.bench_function("kmer_prefilter_1024_centroids", |b| {
        let fix = core_fixtures();
        let scorer = QueryKmerScorer::new(&fix.homolog_query);
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                if scorer
                    .evaluate_packed_centroid(black_box(packed), *len, 60)
                    .is_candidate()
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("prosite_scan_cx2c_1024_packed_centroids", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                if fix.prosite_cx2c.is_match_packed(black_box(packed), *len) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("prosite_scan_c2h2_1024_packed_centroids", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                if fix
                    .prosite_zinc_finger
                    .is_match_packed(black_box(packed), *len)
                {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("elm_scan_cdk_1024_packed_centroids", |b| {
        let fix = core_fixtures();
        let elm_cdk = PrositePattern::compile("([ST])P.[KR]").expect("compile ELM CDK");
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                if elm_cdk.is_match_packed(black_box(packed), *len) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("elm_scan_kdel_1024_packed_centroids", |b| {
        let fix = core_fixtures();
        let elm_kdel =
            PrositePattern::compile("[KRHQSAP][DENQT]EL$").expect("compile ELM TRG_ER_KDEL_1");
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                if elm_kdel.is_match_packed(black_box(packed), *len) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("prosite_scan_char_class_1024_packed_centroids", |b| {
        let fix = core_fixtures();
        let char_class =
            PrositePattern::compile("[LIVM]-x(2)-[DE]-x(3)-[RK]").expect("compile char class");
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                if char_class.is_match_packed(black_box(packed), *len) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    bench_sw_dp_and_delta(&mut group);

    group.finish();
}

fn bench_sw_dp_and_delta(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    group.bench_function("sw_dp_pass1_reject_384aa", |b| {
        let fix = core_fixtures();
        let mut scratch = AlignerScratch::new();
        b.iter(|| {
            let aln = align_query_to_centroid_with_threshold(
                black_box(&fix.distant_query),
                black_box(&fix.centroid_residues),
                60,
                &mut scratch,
            );
            black_box(aln.is_some())
        });
    });

    group.bench_function("sw_dp_pass2_traceback_384aa", |b| {
        let fix = core_fixtures();
        let mut scratch = AlignerScratch::new();
        b.iter(|| {
            let aln = align_query_to_centroid_with_threshold(
                black_box(&fix.homolog_query),
                black_box(&fix.centroid_residues),
                60,
                &mut scratch,
            )
            .expect("homologous alignment");
            black_box(aln.score)
        });
    });

    register_entropy_and_joint_dp_benches(group);

    group.bench_function("compose_delta_single_member", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let d = compose_delta(
                black_box(&fix.homolog_query),
                black_box(&fix.centroid_residues),
                black_box(&fix.q_to_c),
                black_box(&fix.c_to_m),
            )
            .expect("compose_delta");
            black_box(d.ops.len())
        });
    });
}

fn register_entropy_and_joint_dp_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    group.bench_function("sw_dp_entropy_weighted_384aa", |b| {
        let fix = core_fixtures();
        let mut scratch = AlignerScratch::new();
        b.iter(|| {
            let aln = align_query_to_centroid_with_options(
                black_box(&fix.homolog_query),
                black_box(&fix.centroid_residues),
                60,
                CompositionBiasMode::LocalSlidingWindow20,
                ScoringMode::EntropyWeightedCore,
                Some(black_box(&fix.entropy_bins)),
                &mut scratch,
            )
            .expect("entropy-weighted alignment");
            black_box(aln.score)
        });
    });

    group.bench_function("joint_1d_3di_score_and_trace_384aa", |b| {
        let fix = core_fixtures();
        let q_3di: Vec<State3Di> = (0..fix.homolog_query.len())
            .map(|i| State3Di::ALL[i % 20])
            .collect();
        let t_3di: Vec<State3Di> = (0..fix.centroid_residues.len())
            .map(|i| State3Di::ALL[i % 20])
            .collect();
        let mut scratch = AlignerScratch::new();
        b.iter(|| {
            let s = score_joint_1d_3di_into_scratch(
                black_box(&fix.homolog_query),
                black_box(&q_3di),
                black_box(&fix.centroid_residues),
                black_box(&t_3di),
                1,
                2,
                &mut scratch,
            )
            .expect("joint score");
            let aln = align_joint_1d_3di_into_scratch(
                black_box(&fix.homolog_query),
                black_box(&q_3di),
                black_box(&fix.centroid_residues),
                black_box(&t_3di),
                1,
                2,
                &mut scratch,
            );
            black_box((s.0, aln.score))
        });
    });
}

fn bench_biophysics(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_biophysics");
    group.sample_size(100);
    group.warm_up_time(Duration::from_secs(2));
    group.measurement_time(Duration::from_secs(4));

    group.throughput(Throughput::Elements(384));
    group.bench_function("aa_composition_from_packed_5bit_384aa", |b| {
        let fix = core_fixtures();
        let len = fix.centroid_residues.len() as u16;
        b.iter(|| {
            let comp = AaComposition::from_packed_5bit(black_box(&fix.centroid_packed), len)
                .expect("comp");
            black_box(comp.total_len())
        });
    });

    group.bench_function("aa_composition_isoelectric_point_bisection", |b| {
        let fix = core_fixtures();
        let comp = AaComposition::from_residues(&fix.centroid_residues);
        b.iter(|| black_box(black_box(&comp).isoelectric_point()));
    });

    group.bench_function("aa_composition_linear_pi_predicate", |b| {
        let fix = core_fixtures();
        let comp = AaComposition::from_residues(&fix.centroid_residues);
        b.iter(|| black_box(fix.linear_pi_pred.matches(black_box(&comp))));
    });

    group.bench_function("aa_composition_shannon_entropy_lut", |b| {
        let fix = core_fixtures();
        let comp = AaComposition::from_residues(&fix.centroid_residues);
        b.iter(|| black_box(black_box(&comp).shannon_entropy_bits()));
    });

    group.bench_function("max_hydropathy_window_19_384aa", |b| {
        let fix = core_fixtures();
        b.iter(|| black_box(max_hydropathy_window_19(black_box(&fix.centroid_residues))));
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_packed_and_simd,
    bench_search_and_alignment,
    bench_biophysics
);
criterion_main!(benches);
