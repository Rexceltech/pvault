#![expect(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness uses bounded deterministic synthetic fixtures"
)]

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_core::biophysics::{
    AaComposition, BiophysicsMetric, CompiledBiophysPredicate, LinearPiPredicate,
    PackedTopologyInput, SoaBiophysView, TerminusKind, count_coiled_coils_28,
    count_coiled_coils_28_packed, eval_terminal_biophysics_packed,
    mark_coiled_coil_heptad_core_mask, max_hydropathy_window_19,
};
use pvault_core::delta::compose_delta;
use pvault_core::epistasis::{
    ApcMiInitMode, BatchEvalOptions, BatchParentPolicy, ColumnEpistasisReport,
    DEFAULT_EPISTASIS_CONTACT_CUTOFF_A, EpistasisCoordinateFrame, HoistedClusterEpistasisTable,
    HoistedColumn3dContacts, HoistedEpistasisBuildInput, NON_GAP_BITMASK_SLOT, SampledRowBitmask,
};
use pvault_core::packed::{
    count_conserved_entropy_2bit, pack_entropy_2bit, pack_residues_5bit, pack_residues_5bit_into,
    packed_5bit_byte_len, unpack_entropy_2bit, unpack_residues_5bit_into,
};
use pvault_core::prosite::{PrositePattern, scan_sequence_motifs};
use pvault_core::search::{
    AlignerScratch, CompositionBiasMode, JointScoringWeights, OwnedJointQueryCompBias,
    Pssm3MerDiagonalPrefilter, PssmAlignmentOptions, QueryKmerScorer, QueryPssmProfile,
    ScoringMode, SeqAlignmentOptions, align_joint_1d_3di_into_scratch,
    align_joint_1d_3di_with_scores_and_bias_into_scratch, align_pssm_to_centroid_with_score_floor,
    align_query_to_centroid, align_query_to_centroid_with_seq_options,
    align_query_to_centroid_with_threshold, score_joint_1d_3di_into_scratch,
    score_joint_1d_3di_with_scores_and_bias_into_scratch,
};
use pvault_core::simd::{
    NEG_INF_I32, PrecomputedSimdRowI16, SimdVecI32, StripedProfileI32,
    count_pairwise_mismatches_and_shared, eval_u8_range_mask64, extend_residues_ascii_upper,
    first_mismatch_offset, max_u16_64, minmax_raw_seq_biophys, score_striped_i32_simd,
    score_uniform_i32_matrix_simd,
};
use pvault_core::types::{
    BIOPHYS_ZONE_U8_COLUMN_COUNT, BiophysicsColumnId, CURRENT_BIOPHYS_ALGO_FINGERPRINT, ClusterId,
    EntropyBin, PVSOA_BIOPHYS_MAGIC, RawBiophysColumnDesc, RawSeqBiophys, RawSoaBiophysHeader,
    Residue, SequenceDelta, State3Di, ZoneMatch, aligned_member_u8_col_byte_len,
    aligned_zone_mw_byte_len, soa_biophys_zones_offset,
};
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
                RawSeqBiophys::from_polypeptide(pvault_core::types::PolypeptideSlice::full_length(
                    &seq,
                ))
            })
            .collect();

        let q_to_c = align_query_to_centroid(&homolog_query, &centroid_residues).query_to_centroid;
        let c_to_m =
            align_query_to_centroid(&centroid_residues, &homolog_query[1..]).query_to_centroid;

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

    group.bench_function("pssm_3mer_prefilter_1024_centroids", |b| {
        let fix = core_fixtures();
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&fix.homolog_query);
        let prefilter = Pssm3MerDiagonalPrefilter::build(&pssm);
        b.iter(|| {
            let mut sum = 0u64;
            for (packed, len) in &fix.packed_corpus {
                sum += u64::from(prefilter.score_packed_5bit(black_box(packed), *len));
            }
            black_box(sum)
        });
    });

    bench_sw_dp_and_delta(&mut group);

    group.bench_function("pssm_profile_construct_and_slice_384aa", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let pssm = QueryPssmProfile::from_query_blosum62_prior(black_box(&fix.homolog_query));
            let sub = pssm.slice_subwindow(black_box(&fix.homolog_query[..192]), 0, 192);
            black_box(sub.len())
        });
    });

    group.bench_function("prosite_packed_subwindow_unaligned_1024_seqs", |b| {
        let fix = core_fixtures();
        let pat = PrositePattern::compile("[ASTG]-x(4)-[LIVM]-x(4)-[DEKR]")
            .expect("valid prosite pattern");
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                let slice_len = len.saturating_sub(3);
                if pat.is_match_packed_subwindow(black_box(packed), 3, slice_len) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("prosite_multibranch_4way_packed_1024_seqs", |b| {
        let fix = core_fixtures();
        let pat = PrositePattern::compile("([RK].[ST]P|[DE].[ST]P|[NQ].[ST]P|[FWY].[ST]P)")
            .expect("valid 4-branch pattern");
        b.iter(|| {
            let mut hits = 0usize;
            for (packed, len) in &fix.packed_corpus {
                if pat.is_match_packed(black_box(packed), *len) {
                    hits += 1;
                }
            }
            black_box(hits)
        });
    });

    group.bench_function("prosite_catalog_scan_512aa", |b| {
        let fix = core_fixtures();
        let mut seq_512 = Vec::with_capacity(512);
        while seq_512.len() < 512 {
            let need = 512 - seq_512.len();
            let take = need.min(fix.centroid_residues.len());
            seq_512.extend_from_slice(&fix.centroid_residues[..take]);
        }
        // Warm up COMPILED_CATALOG_MOTIFS LazyLock outside the timed loop.
        let _warm = scan_sequence_motifs(
            pvault_core::types::PolypeptideSlice::full_length(&seq_512),
            None,
            true,
        );
        b.iter(|| {
            let hits = scan_sequence_motifs(
                pvault_core::types::PolypeptideSlice::full_length(black_box(&seq_512)),
                None,
                true,
            );
            black_box(hits.len())
        });
    });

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

    register_long_seq_dp_benches(group);
    register_joint_dp_benches(group);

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

fn bench_deterministic_seq(len: usize, mut rng: u64) -> Vec<Residue> {
    let canonical = &Residue::ALL[..20];
    (0..len)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let idx = usize::try_from(rng % 20).expect("mod 20 fits usize");
            canonical[idx]
        })
        .collect()
}

fn register_long_seq_dp_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    let q_2048 = bench_deterministic_seq(2_048, 0xA1B2_C3D4_E5F6_0718);
    let t_2048 = bench_deterministic_seq(2_048, 0x9182_7364_5546_3728);

    group.bench_function("sw_dp_pass1_score_only_384aa_i16", |b| {
        let fix = core_fixtures();
        let mut scratch = AlignerScratch::new();
        let opts = SeqAlignmentOptions {
            min_pct_id: 20,
            min_score: 50_000,
            comp_bias: CompositionBiasMode::Disabled,
            scoring_mode: ScoringMode::StandardBlosum62,
            centroid_entropy_bins: None,
            precomputed_comp_bias: None,
        };
        b.iter(|| {
            let res = align_query_to_centroid_with_seq_options(
                black_box(&fix.distant_query),
                black_box(&fix.centroid_residues),
                opts,
                &mut scratch,
            );
            black_box(res.is_some())
        });
    });

    group.bench_function("sw_dp_pass1_score_only_2048aa_seq", |b| {
        let mut scratch = AlignerScratch::new();
        let opts = SeqAlignmentOptions {
            min_pct_id: 20,
            min_score: 500_000,
            comp_bias: CompositionBiasMode::Disabled,
            scoring_mode: ScoringMode::StandardBlosum62,
            centroid_entropy_bins: None,
            precomputed_comp_bias: None,
        };
        b.iter(|| {
            let res = align_query_to_centroid_with_seq_options(
                black_box(&q_2048),
                black_box(&t_2048),
                opts,
                &mut scratch,
            );
            black_box(res.is_some())
        });
    });

    group.bench_function("sw_dp_pass1_score_only_2048aa_pssm", |b| {
        let pssm = QueryPssmProfile::from_query_blosum62_prior(&q_2048);
        let mut scratch = AlignerScratch::new();
        let opts = PssmAlignmentOptions {
            min_pct_id: 20,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            scoring_mode: ScoringMode::StandardBlosum62,
            centroid_entropy_bins: None,
        };
        let _ = align_pssm_to_centroid_with_score_floor(
            &q_2048,
            &pssm,
            &t_2048,
            opts,
            500_000,
            None,
            &mut scratch,
        );
        b.iter(|| {
            let res = align_pssm_to_centroid_with_score_floor(
                black_box(&q_2048),
                black_box(&pssm),
                black_box(&t_2048),
                opts,
                500_000,
                None,
                &mut scratch,
            );
            black_box(res.is_some())
        });
    });

    register_long_seq_dp_kernel_benches(group, &q_2048, &t_2048);
}

fn register_long_seq_dp_kernel_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    q_2048: &[Residue],
    t_2048: &[Residue],
) {
    group.bench_function("sw_dp_pass1_score_only_2048aa_matrix_i32", |b| {
        let rows: Vec<PrecomputedSimdRowI16> = q_2048
            .iter()
            .map(|&r| {
                PrecomputedSimdRowI16::from_row(
                    &pvault_core::blosum::BLOSUM62_SCORES[r.as_usize()],
                    0,
                    -11,
                    -1,
                )
            })
            .collect();
        let mut h_row = vec![0i32; t_2048.len() + 9];
        let mut f_row = vec![NEG_INF_I32; t_2048.len() + 9];
        b.iter(|| {
            h_row[..t_2048.len()].fill(0);
            h_row[t_2048.len()] = NEG_INF_I32;
            f_row.fill(NEG_INF_I32);
            let s = score_uniform_i32_matrix_simd(
                black_box(&rows),
                black_box(t_2048),
                &mut h_row,
                &mut f_row,
            );
            black_box(s)
        });
    });

    group.bench_function("sw_dp_pass1_score_only_2048aa_striped_i32", |b| {
        let profile = StripedProfileI32::try_new_uniform_blosum62(q_2048, &[], -11, -1)
            .expect("2048aa striped i32 profile");
        let mut v_h: Vec<SimdVecI32> = Vec::with_capacity(profile.num_segs());
        let mut v_e: Vec<SimdVecI32> = Vec::with_capacity(profile.num_segs());
        b.iter(|| {
            let s =
                score_striped_i32_simd(black_box(&profile), black_box(t_2048), &mut v_h, &mut v_e);
            black_box(s)
        });
    });
}

fn register_joint_dp_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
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

    group.bench_function("joint_1d_3di_score_and_trace_biased_384aa", |b| {
        let fix = core_fixtures();
        let q_3di: Vec<State3Di> = (0..fix.homolog_query.len())
            .map(|i| State3Di::ALL[i % 20])
            .collect();
        let t_3di: Vec<State3Di> = (0..fix.centroid_residues.len())
            .map(|i| State3Di::ALL[i % 20])
            .collect();
        let weights = JointScoringWeights::from_weights(1, 2);
        let owned_bias = OwnedJointQueryCompBias::compute(
            &fix.homolog_query,
            &q_3di,
            1,
            2,
            CompositionBiasMode::LocalSlidingWindow20,
        );
        let bias = owned_bias.as_view();
        let mut scratch = AlignerScratch::new();
        b.iter(|| {
            let s = score_joint_1d_3di_with_scores_and_bias_into_scratch(
                black_box(&fix.homolog_query),
                black_box(&q_3di),
                black_box(&fix.centroid_residues),
                black_box(&t_3di),
                weights,
                bias,
                &mut scratch,
            )
            .expect("joint score biased");
            let aln = align_joint_1d_3di_with_scores_and_bias_into_scratch(
                black_box(&fix.homolog_query),
                black_box(&q_3di),
                black_box(&fix.centroid_residues),
                black_box(&t_3di),
                weights,
                bias,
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

    group.bench_function("mass_spec_proteoform_and_digest_500aa", |b| {
        use pvault_core::biophysics::{
            DigestProteaseKind, ElementalFormula, MassBasis, MassSpecAnalysisRequest,
            NativeMsCofactorBindingSpec, NativeMsCofactorKind, analyze_mass_spec_residues,
        };
        let pattern = b"MGSSHHHHHHSSGLVPRGSHMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGACDE";
        let mut seq_500 = Vec::with_capacity(500);
        for i in 0..500 {
            if let Some(r) = Residue::from_ascii(pattern[i % pattern.len()]) {
                seq_500.push(r);
            }
        }
        let obs_mass = ElementalFormula::from_residues(&seq_500)
            .expect("500aa formula")
            .average_mass_da()
            + 178.1418;
        let req = MassSpecAnalysisRequest {
            observed_mass_da: Some(obs_mass),
            mass_basis: MassBasis::Average,
            oligomer_copies: Some(2),
            cofactors: vec![NativeMsCofactorBindingSpec {
                kind: NativeMsCofactorKind::Zn,
                copies_per_monomer: 1,
            }],
            digest_protease: Some(DigestProteaseKind::Trypsin),
            missed_cleavages: 1,
            target_positions_1based: vec![20, 150, 320],
            variants: vec!["v1=I23L".to_owned(), "v2=K26Q".to_owned()],
            ..Default::default()
        };
        b.iter(|| {
            black_box(
                analyze_mass_spec_residues(black_box(&seq_500), black_box(&req))
                    .expect("500aa mass spec"),
            )
        });
    });

    register_raw_seq_biophys_mixed_bench(&mut group);
    register_coiled_coil_benches(&mut group);
    register_terminal_biophysics_benches(&mut group);

    register_zone_benches(&mut group);
    register_planar_member_benches(&mut group);

    group.finish();
}

fn register_terminal_biophysics_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    group.throughput(Throughput::Elements(1));
    group.bench_function("eval_terminal_biophysics_packed_nt24", |b| {
        let fix = core_fixtures();
        let len = fix.centroid_residues.len();
        b.iter(|| {
            black_box(eval_terminal_biophysics_packed(
                black_box(&fix.centroid_packed),
                black_box(len),
                TerminusKind::NTerm,
                24,
                pvault_core::types::SequenceTermini::BOTH_INTACT,
            ))
        });
    });

    group.bench_function("eval_terminal_biophysics_packed_ct24", |b| {
        let fix = core_fixtures();
        let len = fix.centroid_residues.len();
        b.iter(|| {
            black_box(eval_terminal_biophysics_packed(
                black_box(&fix.centroid_packed),
                black_box(len),
                TerminusKind::CTerm,
                24,
                pvault_core::types::SequenceTermini::BOTH_INTACT,
            ))
        });
    });

    group.throughput(Throughput::Elements(1024));
    group.bench_function("eval_terminal_biophysics_packed_nt24_1024_seqs", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let mut acc_gravy = 0.0f32;
            let mut acc_charge = 0.0f32;
            for (packed, len) in black_box(fix.packed_corpus.as_slice()) {
                let m = eval_terminal_biophysics_packed(
                    packed,
                    usize::from(*len),
                    TerminusKind::NTerm,
                    24,
                    pvault_core::types::SequenceTermini::BOTH_INTACT,
                );
                acc_gravy += m.gravy;
                acc_charge += m.net_charge_ph74;
            }
            black_box((acc_gravy, acc_charge))
        });
    });

    group.bench_function("eval_terminal_biophysics_packed_ct24_1024_seqs", |b| {
        let fix = core_fixtures();
        b.iter(|| {
            let mut acc_gravy = 0.0f32;
            let mut acc_charge = 0.0f32;
            for (packed, len) in black_box(fix.packed_corpus.as_slice()) {
                let m = eval_terminal_biophysics_packed(
                    packed,
                    usize::from(*len),
                    TerminusKind::CTerm,
                    24,
                    pvault_core::types::SequenceTermini::BOTH_INTACT,
                );
                acc_gravy += m.gravy;
                acc_charge += m.net_charge_ph74;
            }
            black_box((acc_gravy, acc_charge))
        });
    });
}

fn register_raw_seq_biophys_mixed_bench(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    // Mixed realistic 256-sequence corpus (~70% cytosolic globular, ~20% TM with primary +
    // cooperative/interfacial W-Y helices, ~10% (Fragment) / SP-bearing) for RawSeqBiophys kernel profiling.
    let mut rng = 0x51A7_9E37_79B9_7F4A_u64;
    let canonical = &Residue::ALL[..20];
    let tm_primary: Vec<Residue> = b"WWYLLVVAAFIILLVVAAYWW"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let tm_coop: Vec<Residue> = b"AAAAAAAAAAAAAAAAAAA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let sp_leader: Vec<Residue> = b"MKKLLLLLLLLLLLLSSAQA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mixed_corpus: Vec<(Vec<Residue>, pvault_core::types::SequenceTermini)> = (0..256usize)
        .map(|idx| {
            let len = 180 + ((idx * 29) % 160);
            let mut seq: Vec<Residue> = (0..len)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let idx = usize::try_from(rng % 20).expect("mod 20 fits usize");
                    canonical[idx]
                })
                .collect();
            let kind = idx % 10;
            if kind == 0 || kind == 1 {
                seq[30..30 + tm_coop.len()].copy_from_slice(&tm_coop);
                seq[90..90 + tm_primary.len()].copy_from_slice(&tm_primary);
                (seq, pvault_core::types::SequenceTermini::BOTH_INTACT)
            } else if kind == 2 {
                seq[..sp_leader.len()].copy_from_slice(&sp_leader);
                let term = if (idx / 10).is_multiple_of(2) {
                    pvault_core::types::SequenceTermini::NONE
                } else {
                    pvault_core::types::SequenceTermini::BOTH_INTACT
                };
                (seq, term)
            } else {
                (seq, pvault_core::types::SequenceTermini::BOTH_INTACT)
            }
        })
        .collect();
    group.throughput(Throughput::Elements(mixed_corpus.len() as u64));
    group.bench_function("raw_seq_biophys_mixed_256_seqs", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for (seq, termini) in black_box(mixed_corpus.as_slice()) {
                let bio = RawSeqBiophys::from_polypeptide(
                    pvault_core::types::PolypeptideSlice::with_termini(seq, *termini),
                );
                acc = acc.wrapping_add(u64::from(bio.topology_q) + u64::from(bio.pi_q));
            }
            black_box(acc)
        });
    });
}

fn register_coiled_coil_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    // Human alpha-tropomyosin (TPM1_HUMAN, P09493, 284 aa) — canonical coiled-coil positive.
    const TPM1_284: &[u8] = concat!(
        "MDAIKKKMQMLKLDKENALDRAEQAEADKKAAEDRSKQLEDELVSLQKKLKGTEDELDKY",
        "SEALKDAQEKLELAEKKATDAEADVASLNRRIQLVEEELDRAQERLATALQKLEEAEKAA",
        "DESERGMKVIESRAQKDEEKMEIQEIQLKEAKHIAEDADRKYEEVARKLVIIESDLERAE",
        "ERAELSEGKCAELEEELKTVTNNLKSLEAQAEKYSQKEDRYEEEIKVLSDKLKEAETRAE",
        "FAERSVTKLEKSIDDLEDELYAQKLKYKAISEELDHALNDMTSI"
    )
    .as_bytes();
    // 400-aa deterministic globular negative (sperm whale myoglobin 153 aa + hen egg-white
    // lysozyme 129 aa + human ubiquitin 76 aa + 42 aa BPTI core = 400 aa, zero coiled coils).
    const GLOBULAR_400: &[u8] = concat!(
        "VLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASED",
        "LKKHGVTVLTALGAILKKKGHHEAELKPLAQSHATKHKIPIKYLEFISEAIIHVLHSRHP",
        "GDFGADAQGAMNKALELFRKDIAAKYKELGYQG",
        "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINS",
        "RWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDV",
        "QAWIRGCRL",
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYN",
        "IQKESTLHLVLRLRGG",
        "RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKR"
    )
    .as_bytes();

    let tpm1: Vec<Residue> = TPM1_284
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let tpm1_packed = pack_residues_5bit(&tpm1);
    let globular: Vec<Residue> = GLOBULAR_400
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let globular_packed = pack_residues_5bit(&globular);

    group.throughput(Throughput::Elements(tpm1.len() as u64));
    group.bench_function("coiled_coil_pos_tpm1_284aa", |b| {
        b.iter(|| black_box(count_coiled_coils_28(black_box(&tpm1))));
    });
    group.bench_function("coiled_coil_pos_tpm1_284aa_packed", |b| {
        b.iter(|| {
            black_box(count_coiled_coils_28_packed(
                PackedTopologyInput::with_termini(
                    black_box(&tpm1_packed),
                    tpm1.len(),
                    pvault_core::types::SequenceTermini::NONE,
                ),
            ))
        });
    });
    group.bench_function("coiled_coil_heptad_mask_pos_284aa", |b| {
        let mut mask = vec![false; tpm1.len()];
        b.iter(|| {
            mask.fill(false);
            mark_coiled_coil_heptad_core_mask(black_box(&tpm1), &mut mask);
            black_box(mask[0])
        });
    });

    group.throughput(Throughput::Elements(globular.len() as u64));
    group.bench_function("coiled_coil_neg_globular_400aa", |b| {
        b.iter(|| black_box(count_coiled_coils_28(black_box(&globular))));
    });
    group.bench_function("coiled_coil_neg_globular_400aa_packed", |b| {
        b.iter(|| {
            black_box(count_coiled_coils_28_packed(
                PackedTopologyInput::with_termini(
                    black_box(&globular_packed),
                    globular.len(),
                    pvault_core::types::SequenceTermini::NONE,
                ),
            ))
        });
    });
    group.bench_function("coiled_coil_heptad_mask_neg_400aa", |b| {
        let mut mask = vec![false; globular.len()];
        b.iter(|| {
            mask.fill(false);
            mark_coiled_coil_heptad_core_mask(black_box(&globular), &mut mask);
            black_box(mask[0])
        });
    });
}

fn build_synthetic_zone_soa_buf(
    num_seqs: usize,
    num_clusters: usize,
) -> (Vec<RawSoaBiophysHeader>, usize) {
    let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
    let col_stride = aligned_member_u8_col_byte_len(num_seqs);
    let zones_offset = soa_biophys_zones_offset(num_seqs, num_seqs);
    let n_bits_offset =
        pvault_core::types::soa_intact_n_term_bits_offset(num_seqs, num_clusters, num_seqs);
    let c_bits_offset =
        pvault_core::types::soa_intact_c_term_bits_offset(num_seqs, num_clusters, num_seqs);
    let cz_offset =
        pvault_core::types::soa_cluster_termini_zones_offset(num_seqs, num_clusters, num_seqs);
    let total_len =
        cz_offset + pvault_core::types::aligned_cluster_termini_zones_byte_len(num_clusters);
    let mut aligned: Vec<RawSoaBiophysHeader> =
        vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
    let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
    for (i, desc) in columns.iter_mut().enumerate() {
        desc.column_id = i as u8;
        if i == BiophysicsColumnId::MeanResidueMass.as_usize() {
            desc.offset = zones_offset as u64;
            desc.byte_len = 0;
        } else {
            desc.offset = (hdr_len + i * col_stride) as u64;
            desc.byte_len = num_seqs as u32;
        }
    }
    let hdr = RawSoaBiophysHeader {
        magic: PVSOA_BIOPHYS_MAGIC,
        num_seqs: num_seqs as u64,
        num_multi_clusters: num_clusters as u64,
        zones_offset: zones_offset as u64,
        columns,
        intact_n_term_bits_offset: n_bits_offset as u64,
        intact_c_term_bits_offset: c_bits_offset as u64,
        cluster_termini_zones_offset: cz_offset as u64,
        biophys_algo_fingerprint: CURRENT_BIOPHYS_ALGO_FINGERPRINT,
    };
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

    let c_stride = aligned_member_u8_col_byte_len(num_clusters);
    let mw_stride = aligned_zone_mw_byte_len(num_clusters);
    let max_cols_off = zones_offset + BIOPHYS_ZONE_U8_COLUMN_COUNT * c_stride;
    let min_mw_off = max_cols_off + BIOPHYS_ZONE_U8_COLUMN_COUNT * c_stride;
    let max_mw_off = min_mw_off + mw_stride;
    let mass_off = max_mw_off + mw_stride;
    for c in 0..num_clusters {
        let base_pi = ((c * 17) % 180) as u8;
        buf[zones_offset + c] = base_pi;
        buf[max_cols_off + c] = base_pi.saturating_add(30);
        let base_gravy = ((c * 13) % 200) as u8;
        buf[zones_offset + c_stride + c] = base_gravy;
        buf[max_cols_off + c_stride + c] = base_gravy.saturating_add(40);
        let base_mw = (1000 + (c * 23) % 8000) as u16;
        let hi_mw = base_mw.saturating_add(1200);
        buf[min_mw_off + c * 2..min_mw_off + c * 2 + 2].copy_from_slice(&base_mw.to_le_bytes());
        buf[max_mw_off + c * 2..max_mw_off + c * 2 + 2].copy_from_slice(&hi_mw.to_le_bytes());
        buf[mass_off + c] = 110;
    }
    (aligned, total_len)
}

fn register_zone_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    const NUM_CLUSTERS: usize = 1024;
    const NUM_SEQS: usize = 4096;
    let (aligned, total_len) = build_synthetic_zone_soa_buf(NUM_SEQS, NUM_CLUSTERS);
    let buf: &[u8] = &bytemuck::cast_slice(&aligned)[..total_len];

    let preds = [
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |pi| {
            (5.5..=8.5).contains(&pi)
        }),
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::Gravy, |g| {
            (-0.5..=1.0).contains(&g)
        }),
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |mw| {
            (20_000.0..=60_000.0).contains(&mw)
        }),
    ];

    group.throughput(Throughput::Elements(NUM_CLUSTERS as u64));
    group.bench_function("evaluate_zone_chunk64_1024_clusters", |b| {
        let soa = SoaBiophysView::from_bytes(buf, NUM_SEQS, NUM_CLUSTERS).expect("soa");
        b.iter(|| {
            let mut alive_total = 0u32;
            let mut all_total = 0u32;
            let mut c = 0usize;
            while c < NUM_CLUSTERS {
                let (alive, all_m) =
                    soa.evaluate_zone_chunk64(black_box(&preds), c, 64, u64::MAX, u64::MAX);
                alive_total += alive.count_ones();
                all_total += all_m.count_ones();
                c += 64;
            }
            black_box((alive_total, all_total))
        });
    });

    group.bench_function("evaluate_zone_scalar_1024_clusters", |b| {
        let soa = SoaBiophysView::from_bytes(buf, NUM_SEQS, NUM_CLUSTERS).expect("soa");
        b.iter(|| {
            let mut alive_total = 0u32;
            let mut all_total = 0u32;
            for c in 0..NUM_CLUSTERS {
                match soa.evaluate_zone_at(black_box(&preds), c) {
                    ZoneMatch::NoneMatch => {}
                    ZoneMatch::AllMatch => {
                        alive_total += 1;
                        all_total += 1;
                    }
                    ZoneMatch::SomeMayMatch => {
                        alive_total += 1;
                    }
                }
            }
            black_box((alive_total, all_total))
        });
    });
}

fn register_planar_member_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    const NUM_SEQS: usize = 4096;
    let pct_id: Vec<u8> = (0..NUM_SEQS).map(|i| ((i * 31) % 101) as u8).collect();
    let cov: Vec<u8> = (0..NUM_SEQS).map(|i| ((i * 47) % 101) as u8).collect();
    group.throughput(Throughput::Elements(NUM_SEQS as u64));
    group.bench_function("planar_pct_id_cov_simd64_4096_members", |b| {
        b.iter(|| {
            let mut matches = 0u32;
            let mut idx = 0usize;
            while idx < NUM_SEQS {
                let m_pct = eval_u8_range_mask64(black_box(&pct_id[idx..idx + 64]), 50, 95);
                let m_cov = eval_u8_range_mask64(black_box(&cov[idx..idx + 64]), 70, 100);
                matches += (m_pct & m_cov).count_ones();
                idx += 64;
            }
            black_box(matches)
        });
    });

    group.bench_function("planar_pct_id_cov_scalar_4096_members", |b| {
        b.iter(|| {
            let mut matches = 0u32;
            for i in 0..NUM_SEQS {
                let p = black_box(pct_id[i]);
                let cv = black_box(cov[i]);
                if (50..=95).contains(&p) && (70..=100).contains(&cv) {
                    matches += 1;
                }
            }
            black_box(matches)
        });
    });
}

fn bench_epistasis_contacts(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_epistasis_contacts");
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    for n_cols in [384_usize, 1024_usize] {
        let coords: Vec<Option<[f32; 3]>> = (0..n_cols)
            .map(|i| {
                if i % 37 == 11 {
                    None
                } else {
                    #[expect(clippy::cast_precision_loss, reason = "benchmark index <= 1024")]
                    let t = (i as f32) * 0.28;
                    let r = 8.0 + 3.0 * (t * 0.31).sin();
                    Some([r * t.cos(), r * t.sin(), f32::from((i % 48) as u8) * 0.45])
                }
            })
            .collect();
        group.throughput(Throughput::Elements(n_cols as u64));
        group.bench_function(format!("from_ca_coords_{n_cols}aa"), |b| {
            b.iter(|| {
                let contacts = HoistedColumn3dContacts::from_ca_coords(
                    black_box(&coords),
                    DEFAULT_EPISTASIS_CONTACT_CUTOFF_A,
                );
                black_box((contacts.offsets.len(), contacts.neighbors.len()))
            });
        });
    }
    group.finish();
}

fn build_aav2_batch_bench_fixture(
    diverge_parent_from_centroid: bool,
) -> (HoistedClusterEpistasisTable, Vec<Residue>, Vec<String>) {
    let mut rng = 0xD1B5_4A32_D192_ED03_u64;
    let mut next_u32 = || -> u32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng & 0xFFFF_FFFF) as u32
    };
    let canonical = &Residue::ALL[..20];
    let len = 735usize;
    let centroid: Vec<Residue> = (0..len)
        .map(|_| canonical[(next_u32() as usize) % 20])
        .collect();

    let mut masks = vec![[SampledRowBitmask::default(); 21]; len];
    for r in 0..64 {
        for (c, &res) in centroid.iter().enumerate() {
            masks[c][res.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[-3.5f32; 20]; len];
    for (c, &res) in centroid.iter().enumerate() {
        dms[c][res.as_usize()] = 0.0;
    }
    let report = ColumnEpistasisReport {
        cluster_id: ClusterId::new(1).expect("cid"),
        evaluated_seqs: 64,
        active_columns: len as u16,
        coordinate_frame: EpistasisCoordinateFrame::Centroid,
        top_couplings: Vec::new(),
    };
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 64,
        effective_neff: 80.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; len],
        dominant_residues: centroid.clone(),
        epistasis_report: report,
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    });

    let parent: Vec<Residue> = if diverge_parent_from_centroid {
        // ~85% identity homolog with 1 N-half deletion & 1 C-half insertion (representative UniRef30 cluster)
        let mut p = Vec::with_capacity(len);
        for (i, &res) in centroid.iter().enumerate() {
            if i == 120 {
                continue;
            }
            if i % 7 == 3 && !(555..600).contains(&i) {
                p.push(canonical[(res.as_usize() + 5) % 20]);
            } else {
                p.push(res);
            }
            if i == 660 {
                p.push(Residue::G);
            }
        }
        p
    } else {
        centroid
    };

    // 128 AAV2 VR-VIII-style variants differing strictly inside residues [560..588]
    let mut batch = Vec::with_capacity(128);
    for idx in 0..128usize {
        let mut v = Vec::with_capacity(parent.len() + 6);
        v.extend_from_slice(&parent[..560]);
        let mode = idx % 4;
        match mode {
            0 => {
                // 3-aa deletion + 2 subs in VR-VIII
                v.extend_from_slice(&parent[560..570]);
                v.extend_from_slice(&parent[573..588]);
                v[563] = canonical[(v[563].as_usize() + 1 + (idx % 18)) % 20];
                v[568] = canonical[(v[568].as_usize() + 3 + (idx % 16)) % 20];
            }
            1 => {
                // 4-aa insertion + 1 sub in VR-VIII
                v.extend_from_slice(&parent[560..574]);
                for k in 0..4 {
                    v.push(canonical[(idx + k * 7) % 20]);
                }
                v.extend_from_slice(&parent[574..588]);
                v[565] = canonical[(v[565].as_usize() + 2 + (idx % 17)) % 20];
            }
            2 => {
                // 1-aa deletion in VR-VIII
                let del_at = 562 + (idx % 20);
                v.extend_from_slice(&parent[560..del_at]);
                v.extend_from_slice(&parent[del_at + 1..588]);
            }
            _ => {
                // 6 substitutions + 2-aa insertion in VR-VIII
                v.extend_from_slice(&parent[560..572]);
                v.push(canonical[(idx * 3) % 20]);
                v.push(canonical[(idx * 5 + 1) % 20]);
                v.extend_from_slice(&parent[572..588]);
                for off in [561, 564, 567, 570, 576, 581] {
                    v[off] = canonical[(v[off].as_usize() + 4 + (idx % 15)) % 20];
                }
            }
        }
        v.extend_from_slice(&parent[588..]);
        let seq: String = v.iter().map(|r| r.to_char()).collect();
        batch.push(seq);
    }

    (table, parent, batch)
}

fn bench_epistasis_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("core_epistasis_batch");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(128));

    let (table_eq, parent_eq, batch_eq) = build_aav2_batch_bench_fixture(false);
    group.bench_function("batch_eval_128x735aa_aav2_indels_wt_eq_centroid", |b| {
        let opts = BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_eq),
            ..BatchEvalOptions::default()
        };
        b.iter(|| {
            let ranked = table_eq
                .evaluate_construct_batch_with_options(black_box(&batch_eq), opts)
                .expect("batch eval");
            black_box(ranked.entries.len())
        });
    });

    let (table_ne, parent_ne, batch_ne) = build_aav2_batch_bench_fixture(true);
    group.bench_function("batch_eval_128x735aa_aav2_indels_wt_ne_centroid", |b| {
        let opts = BatchEvalOptions {
            parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_ne),
            ..BatchEvalOptions::default()
        };
        b.iter(|| {
            let ranked = table_ne
                .evaluate_construct_batch_with_options(black_box(&batch_ne), opts)
                .expect("batch eval");
            black_box(ranked.entries.len())
        });
    });

    group.finish();
}

#[repr(C, align(64))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BenchAligned64Block([u8; 64]);

fn build_synthetic_pv3dcof2_arena(num_contact_chains: usize) -> Vec<BenchAligned64Block> {
    use pvault_core::types::{
        CofactorCode, LIGAND_FLAG_COORD_VALENCE_VERIFIED, PV3D_COFACTOR_MAGIC,
        RawCofactorSubArenaHeader, RawLigandChemistryDesc, expected_cofactor_sub_arena_layout,
    };

    let codes = [
        CofactorCode::from_ascii_trimmed("ATP").expect("ATP"),
        CofactorCode::from_ascii_trimmed("B22").expect("B22"),
        CofactorCode::from_ascii_trimmed("SF4").expect("SF4"),
        CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
    ];
    let total_ligs = num_contact_chains * 2;
    let total_pos = total_ligs * 4;
    let total_direct_metal_pos = num_contact_chains * 2;
    let mut hdr = RawCofactorSubArenaHeader {
        magic: PV3D_COFACTOR_MAGIC,
        num_cofactors: u32::try_from(codes.len()).expect("fits"),
        num_contact_chains: u32::try_from(num_contact_chains).expect("fits"),
        total_chain_cofactors: u32::try_from(total_ligs).expect("fits"),
        total_contact_positions: u32::try_from(total_pos).expect("fits"),
        bitmap_arena_byte_len: 0,
        flags: 0,
        padded_byte_len: 0,
        total_direct_metal_positions: u32::try_from(total_direct_metal_pos).expect("fits"),
        reserved_u32: 0,
        reserved: [0; 2],
    };
    let layout = expected_cofactor_sub_arena_layout(&hdr).expect("layout");
    hdr.padded_byte_len = layout.padded_byte_len as u64;

    let mut aligned: Vec<BenchAligned64Block> =
        vec![bytemuck::Zeroable::zeroed(); layout.padded_byte_len / 64];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned);
    bytes[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    bytes[layout.codes.0..layout.codes.1].copy_from_slice(bytemuck::cast_slice(&codes));

    let mut descs: Vec<RawLigandChemistryDesc> = Vec::with_capacity(total_ligs);
    let mut contact_chain_ids: Vec<u32> = Vec::with_capacity(num_contact_chains);
    let mut chain_cofactor_offsets: Vec<u32> = Vec::with_capacity(num_contact_chains + 1);
    let mut ligand_pos_offsets: Vec<u32> = Vec::with_capacity(total_ligs + 1);
    let mut direct_metal_pos_offsets: Vec<u32> = Vec::with_capacity(total_ligs + 1);
    let mut chain_cofactor_ids: Vec<u16> = Vec::with_capacity(total_ligs);
    let mut ligand_contact_positions: Vec<u16> = Vec::with_capacity(total_pos);
    let mut direct_metal_contact_positions: Vec<u16> = Vec::with_capacity(total_direct_metal_pos);
    chain_cofactor_offsets.push(0u32);
    ligand_pos_offsets.push(0u32);
    direct_metal_pos_offsets.push(0u32);

    for c in 0..num_contact_chains {
        contact_chain_ids.push(u32::try_from(c * 2).expect("fits"));
        for l in 0..2u16 {
            let dict_id = if l == 0 { 1 } else { 3 };
            chain_cofactor_ids.push(dict_id);
            descs.push(RawLigandChemistryDesc {
                donor_atom_count: if l == 1 { 3 } else { 5 },
                cys_donors: 0,
                his_asp_glu_donors: if l == 1 { 3 } else { 1 },
                min_dist_tenth_a: if l == 1 { 21 } else { 29 },
                flags: if l == 1 {
                    LIGAND_FLAG_COORD_VALENCE_VERIFIED
                } else {
                    0
                },
                reserved: 0,
            });
            for p in 0..4u16 {
                ligand_contact_positions.push(l * 50 + p * 5);
            }
            if l == 1 {
                direct_metal_contact_positions.push(l * 50);
                direct_metal_contact_positions.push(l * 50 + 5);
            }
            ligand_pos_offsets.push(u32::try_from(ligand_contact_positions.len()).expect("fits"));
            direct_metal_pos_offsets
                .push(u32::try_from(direct_metal_contact_positions.len()).expect("fits"));
        }
        chain_cofactor_offsets.push(u32::try_from(chain_cofactor_ids.len()).expect("fits"));
    }

    bytes[layout.chemistry_descs.0..layout.chemistry_descs.1]
        .copy_from_slice(bytemuck::cast_slice(&descs));
    bytes[layout.bitmap_offsets.0..layout.bitmap_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(&[0u32; 5]));
    bytes[layout.contact_chain_ids.0..layout.contact_chain_ids.1]
        .copy_from_slice(bytemuck::cast_slice(&contact_chain_ids));
    bytes[layout.chain_cofactor_offsets.0..layout.chain_cofactor_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(&chain_cofactor_offsets));
    bytes[layout.ligand_pos_offsets.0..layout.ligand_pos_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(&ligand_pos_offsets));
    bytes[layout.chain_cofactor_ids.0..layout.chain_cofactor_ids.1]
        .copy_from_slice(bytemuck::cast_slice(&chain_cofactor_ids));
    bytes[layout.ligand_contact_positions.0..layout.ligand_contact_positions.1]
        .copy_from_slice(bytemuck::cast_slice(&ligand_contact_positions));
    bytes[layout.direct_metal_pos_offsets.0..layout.direct_metal_pos_offsets.1]
        .copy_from_slice(bytemuck::cast_slice(&direct_metal_pos_offsets));
    bytes[layout.direct_metal_contact_positions.0..layout.direct_metal_contact_positions.1]
        .copy_from_slice(bytemuck::cast_slice(&direct_metal_contact_positions));
    aligned
}

fn bench_pv3dcof2(c: &mut Criterion) {
    use pvault_core::types::CofactorSubArenaView;

    let mut group = c.benchmark_group("core_pv3dcof2");
    let arena = build_synthetic_pv3dcof2_arena(4_096);
    let arena_bytes: &[u8] = bytemuck::cast_slice(&arena);
    let expected_chains = 8_192usize;

    group.bench_function("pv3dcof2_open_validated_o1_4096_chains", |b| {
        b.iter(|| {
            let view = CofactorSubArenaView::from_validated_sub_slice(
                black_box(arena_bytes),
                black_box(expected_chains),
            )
            .expect("valid PV3DCOF2");
            black_box(view.num_contact_chains())
        });
    });

    let view = CofactorSubArenaView::from_validated_sub_slice(arena_bytes, expected_chains)
        .expect("valid PV3DCOF2");
    group.bench_function("pv3dcof2_chain_ligand_entries_iter_lookup", |b| {
        b.iter(|| {
            let mut acc = 0usize;
            for entry in view.chain_ligand_entries_iter(black_box(4_096)) {
                acc +=
                    usize::from(entry.chemistry.donor_atom_count) + entry.contact_positions.len();
            }
            black_box(acc)
        });
    });

    group.finish();
}

fn bench_pvtopo_a1(c: &mut Criterion) {
    use pvault_core::biophysics::pvtopo::{
        LineageTax6, PVTOPO_MSA_CHANNELS, PVTOPO_STRUCT_3D_CHANNELS, PvTopo3dInput, PvTopoInput,
        PvTopoMsaInput, PvTopoScratch, SyntheticPvTopo05Spec, build_synthetic_pvtopo05_from_spec,
        infer_pvtopo,
    };

    let mut group = c.benchmark_group("pvtopo_a1");
    let dilations = [1u16, 2, 4, 8, 16, 32];
    let temps = [1.1356_f32, 1.1536, 1.1536, 1.1598];
    let mut spec_k1 = SyntheticPvTopo05Spec::canonical(1, 128, 6, &dilations, temps);
    spec_k1.loc_head_bottleneck = 64;
    let mut spec_k5 = SyntheticPvTopo05Spec::canonical(5, 128, 6, &dilations, temps);
    spec_k5.loc_head_bottleneck = 64;
    let buf_k1 =
        build_synthetic_pvtopo05_from_spec(&spec_k1).expect("build synthetic K=1 PVTOPO05");
    let buf_k5 =
        build_synthetic_pvtopo05_from_spec(&spec_k5).expect("build synthetic K=5 PVTOPO05");
    let view_k1 = buf_k1.as_view().expect("view K=1");
    let view_k5 = buf_k5.as_view().expect("view K=5");

    let seq400: Vec<Residue> = (0..400).map(|i| Residue::ALL[i % 20]).collect();
    let msa400 = vec![0.05_f32; 400 * PVTOPO_MSA_CHANNELS];
    let has_msa400 = vec![true; 400];
    let s3d400 = vec![0.5_f32; 400 * PVTOPO_STRUCT_3D_CHANNELS];
    let has_3d400 = vec![true; 400];
    let inp400 = PvTopoInput::from_residues(&seq400)
        .with_msa(PvTopoMsaInput {
            profile_f32: &msa400,
            has_msa_col: &has_msa400,
            n_eff: 64.0,
        })
        .with_struct_3d(PvTopo3dInput {
            features_f32: &s3d400,
            has_3d_col: &has_3d400,
        })
        .with_lineage_tax6(LineageTax6::EukNonPlastid);

    group.throughput(Throughput::Elements(400));
    group.bench_function("pvtopo_a1_400aa_1member", |b| {
        let mut scratch = PvTopoScratch::new();
        b.iter(|| {
            let pred = infer_pvtopo(black_box(&view_k1), black_box(&inp400), &mut scratch)
                .expect("pvtopo K=1 400aa");
            black_box(pred.log_z)
        });
    });

    group.bench_function("pvtopo_a1_400aa_5fold", |b| {
        let mut scratch = PvTopoScratch::new();
        b.iter(|| {
            let pred = infer_pvtopo(black_box(&view_k5), black_box(&inp400), &mut scratch)
                .expect("pvtopo K=5 400aa");
            black_box(pred.log_z)
        });
    });

    let seq4000: Vec<Residue> = (0..4_000).map(|i| Residue::ALL[i % 20]).collect();
    let msa4000 = vec![0.05_f32; 4_000 * PVTOPO_MSA_CHANNELS];
    let has_msa4000 = vec![true; 4_000];
    let s3d4000 = vec![0.5_f32; 4_000 * PVTOPO_STRUCT_3D_CHANNELS];
    let has_3d4000 = vec![true; 4_000];
    let inp4000 = PvTopoInput::from_residues(&seq4000)
        .with_msa(PvTopoMsaInput {
            profile_f32: &msa4000,
            has_msa_col: &has_msa4000,
            n_eff: 64.0,
        })
        .with_struct_3d(PvTopo3dInput {
            features_f32: &s3d4000,
            has_3d_col: &has_3d4000,
        })
        .with_lineage_tax6(LineageTax6::EukNonPlastid);

    group.throughput(Throughput::Elements(4_000));
    group.bench_function("pvtopo_a1_4000aa_1member", |b| {
        let mut scratch = PvTopoScratch::new();
        b.iter(|| {
            let pred = infer_pvtopo(black_box(&view_k1), black_box(&inp4000), &mut scratch)
                .expect("pvtopo K=1 4000aa");
            black_box(pred.log_z)
        });
    });

    group.finish();
}

fn bench_pvs1_wire(c: &mut Criterion) {
    use pvault_core::wire::{WireStructureCoords, decode_structure_pvs1, encode_structure_pvs1};

    let n = 400usize;
    let backbone: Vec<[[f32; 3]; 5]> = (0..n)
        .map(|i| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "benchmark residue index < 400 fits exactly in f32"
            )]
            let fi = i as f32;
            let ang = fi * 1.745_329_3_f32;
            let ca = [2.3 * ang.cos(), 2.3 * ang.sin(), 1.5 * fi];
            let n_atom = [ca[0] - 0.851, ca[1] - 1.123, ca[2] - 0.427];
            let c_atom = [ca[0] + 0.914, ca[1] + 1.082, ca[2] + 0.553];
            let o_atom = [ca[0] + 1.452, ca[1] + 1.718, ca[2] + 1.184];
            let cb_atom = if i % 10 == 0 {
                ca
            } else {
                [ca[0] + 0.324, ca[1] - 1.241, ca[2] + 0.812]
            };
            [n_atom, ca, c_atom, o_atom, cb_atom]
        })
        .collect();
    let ca_only: Vec<[f32; 3]> = backbone.iter().map(|a| a[1]).collect();
    let encoded_bb =
        encode_structure_pvs1(0, WireStructureCoords::Backbone5(&backbone)).expect("encode bb");
    let encoded_ca =
        encode_structure_pvs1(0, WireStructureCoords::CaOnly(&ca_only)).expect("encode ca");

    let mut group = c.benchmark_group("core_wire_pvs1");
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function("pvs1_encode_400aa_backbone5", |b| {
        b.iter(|| {
            black_box(
                encode_structure_pvs1(0, WireStructureCoords::Backbone5(black_box(&backbone)))
                    .expect("encode"),
            )
        });
    });
    group.bench_function("pvs1_decode_400aa_backbone5", |b| {
        b.iter(|| black_box(decode_structure_pvs1(black_box(&encoded_bb)).expect("decode")));
    });
    group.bench_function("pvs1_encode_400aa_ca_only", |b| {
        b.iter(|| {
            black_box(
                encode_structure_pvs1(0, WireStructureCoords::CaOnly(black_box(&ca_only)))
                    .expect("encode"),
            )
        });
    });
    group.bench_function("pvs1_decode_400aa_ca_only", |b| {
        b.iter(|| black_box(decode_structure_pvs1(black_box(&encoded_ca)).expect("decode")));
    });
    group.finish();
}

fn build_bench_helical_coords(seq_len: usize) -> Vec<f32> {
    let mut coords = vec![0.0_f32; seq_len * 12];
    for idx in 0..seq_len {
        let pos = idx as f32;
        let cx = 3.8 * (pos * 0.4).cos() + 0.3 * pos;
        let cy = 3.8 * (pos * 0.4).sin();
        let cz = 1.5 * pos;
        coords[idx * 12..idx * 12 + 12].copy_from_slice(&[
            cx - 0.5,
            cy,
            cz,
            cx,
            cy,
            cz,
            cx + 0.5,
            cy + 0.2,
            cz,
            cx + 0.7,
            cy - 0.4,
            cz + 0.2,
        ]);
    }
    coords
}

fn bench_pvvep08_s3d_192aa(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    seq_len: usize,
) {
    use pvault_core::biophysics::pvvep::{
        Pvvep07ProteinInput, Pvvep07Scratch, Pvvep08WeightsView, PvvepStruct3dInput,
        PvvepStructureModality, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
        run_pvvep08_struct3d_forward,
    };

    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        s3d_hidden_dim: 128,
        s3d_num_layers: 3,
        s3d_k_neighbors: 32,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("view PVVEP08");
    let coords = build_bench_helical_coords(seq_len);
    let coord_mask = vec![true; seq_len];
    let s3d_in = PvvepStruct3dInput {
        coord_n_ca_c_o: &coords,
        coord_mask: &coord_mask,
        dssp_3di_u8: None,
        hse_up_down: None,
        plddt: None,
        modality: PvvepStructureModality::AlphaFold,
        resolution_hundredths: 0,
    };
    let input = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: Some(s3d_in),
        struct_3d_extra: None,
        evo_msa: None,
        regime_override: None,
    };
    group.bench_function("pvvep08_s3d_192aa_d128_3l_1m", |b| {
        let mut scratch = Pvvep07Scratch::new();
        b.iter(|| {
            let out =
                run_pvvep08_struct3d_forward(black_box(&view), black_box(&input), &mut scratch)
                    .expect("pvvep08 s3d forward");
            black_box(out.h_i[0][0])
        });
    });
}

fn bench_pvvep08_evo_v6_192aa(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    seq_len: usize,
) {
    use pvault_core::biophysics::pvvep::{
        NUM_PHYLO_SHELLS_V4, Pvvep07EvoMsaInput, Pvvep07ProteinInput, Pvvep07Scratch,
        Pvvep08WeightsView, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
        run_pvvep08_evo_forward,
    };

    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 0,
        num_members_evo: 1,
        evo_hidden_dim: 128,
        evo_num_layers: 4,
        evo_k_neighbors: 24,
        evo_j_low_rank: 16,
        evo_hopfield_rank: 0,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("view EvoV6");
    let shell_buf = vec![12u8; seq_len * 20];
    let shell_refs: [Option<&[u8]>; NUM_PHYLO_SHELLS_V4] = [Some(&shell_buf); NUM_PHYLO_SHELLS_V4];
    let has_msa_col = vec![true; seq_len];
    let tier_scalars = vec![0.5_f32; seq_len * 4];
    let evo_in = Pvvep07ProteinInput {
        seq_len,
        crop_start: 0,
        orig_len: seq_len,
        struct_3d: None,
        struct_3d_extra: None,
        evo_msa: Some(Pvvep07EvoMsaInput {
            shell_profiles_u8: shell_refs,
            shell_log1p_neff: [3.2, 3.6, 4.0, 4.4, 4.8],
            tier_neff: 256.0,
            tier_scalars: Some(&tier_scalars),
            has_msa_col: &has_msa_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        }),
        regime_override: None,
    };
    group.bench_function("pvvep08_evo_v6_192aa_d128_4l_k24_r16_1m", |b| {
        let mut scratch = Pvvep07Scratch::new();
        b.iter(|| {
            let out = run_pvvep08_evo_forward(black_box(&view), black_box(&evo_in), &mut scratch)
                .expect("pvvep08 evo v6 forward");
            black_box(out.h_i[0][0])
        });
    });
}

fn bench_pvvep08_forward(c: &mut Criterion) {
    let seq_len = 192usize;
    let mut group = c.benchmark_group("pvvep08_forward");
    group.sample_size(20);
    group.throughput(Throughput::Elements(seq_len as u64));
    bench_pvvep08_s3d_192aa(&mut group, seq_len);
    bench_pvvep08_evo_v6_192aa(&mut group, seq_len);
    group.finish();
}

struct Pvvep500BenchFixture {
    seq_len: usize,
    wt_aa: Vec<u8>,
    coords: Vec<f32>,
    coord_mask: Vec<bool>,
    plddt: Vec<f32>,
    shell_buf: Vec<u8>,
    has_msa_col: Vec<bool>,
    tier_scalars: Vec<f32>,
}

impl Pvvep500BenchFixture {
    fn new(seq_len: usize) -> Self {
        let mut coords = vec![0.0_f32; seq_len * 12];
        for i in 0..seq_len {
            let t = (i as f32) * 1.1;
            let x = 2.3 * t.cos();
            let y = 2.3 * t.sin();
            let z = 1.5 * t;
            let row = &mut coords[i * 12..(i + 1) * 12];
            row[0..3].copy_from_slice(&[x - 0.5, y - 0.3, z - 0.2]);
            row[3..6].copy_from_slice(&[x, y, z]);
            row[6..9].copy_from_slice(&[x + 0.6, y + 0.4, z + 0.3]);
            row[9..12].copy_from_slice(&[x + 0.8, y + 0.7, z + 0.5]);
        }
        let wt_aa: Vec<u8> = (0..seq_len).map(|i| (i % 20) as u8).collect();
        Self {
            seq_len,
            wt_aa,
            coords,
            coord_mask: vec![true; seq_len],
            plddt: vec![88.0_f32; seq_len],
            shell_buf: vec![12u8; seq_len * 20],
            has_msa_col: vec![true; seq_len],
            tier_scalars: vec![0.5_f32; seq_len * 4],
        }
    }

    fn as_input(&self) -> pvault_core::biophysics::pvvep::Pvvep07ProteinInput<'_> {
        use pvault_core::biophysics::pvvep::{
            NUM_PHYLO_SHELLS_V4, Pvvep07EvoMsaInput, Pvvep07ProteinInput, PvvepStruct3dInput,
            PvvepStructureModality,
        };
        Pvvep07ProteinInput {
            seq_len: self.seq_len,
            crop_start: 0,
            orig_len: self.seq_len,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &self.coords,
                coord_mask: &self.coord_mask,
                dssp_3di_u8: None,
                hse_up_down: None,
                plddt: Some(&self.plddt),
                modality: PvvepStructureModality::AlphaFold,
                resolution_hundredths: 0,
            }),
            struct_3d_extra: None,
            evo_msa: Some(Pvvep07EvoMsaInput {
                shell_profiles_u8: [Some(&self.shell_buf); NUM_PHYLO_SHELLS_V4],
                shell_log1p_neff: [3.2, 3.6, 4.0, 4.4, 4.8],
                tier_neff: 256.0,
                tier_scalars: Some(&self.tier_scalars),
                has_msa_col: &self.has_msa_col,
                tkf91_indel_f16: None,
                evo_clade_jump_u8: None,
                evo_clade_depth_u8: None,
                boltz_loo_b4_f16: None,
                boltz_loo_b16_f16: None,
                e_ind_wtfree_f16: None,
                apc_mi: None,
                gauss_dca: None,
                gauss_dca_j_pairs: None,
                has_gauss_dca: false,
                prod_gemme_delta_e: None,
            }),
            regime_override: None,
        }
    }
}

fn bench_pvvep08_500aa_variant(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    fx: &Pvvep500BenchFixture,
    use_pca4: bool,
    tag: &str,
) {
    use pvault_core::biophysics::pvvep::{
        Pvvep07Scratch, Pvvep08FusionMode, Pvvep08WeightsView, SyntheticPvvep08Spec,
        build_synthetic_pvvep08_buf, infer_pvvep08, run_pvvep08_evo_forward,
        run_pvvep08_struct3d_forward, score_pvvep08_indel_edit_span_unified_mdi_nats,
    };

    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        s3d_hidden_dim: 128,
        s3d_num_layers: 4,
        s3d_k_neighbors: 32,
        evo_hidden_dim: 160,
        evo_num_layers: 4,
        evo_k_neighbors: 24,
        evo_j_low_rank: 16,
        evo_hopfield_rank: 8,
        evo_use_blosum_pca4_edge: use_pca4,
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        ..SyntheticPvvep08Spec::default()
    });
    let view = Pvvep08WeightsView::from_bytes(buf.as_bytes()).expect("view PVVEP08");
    let input = fx.as_input();
    if !use_pca4 {
        group.bench_function("pvvep08_s3d_v4_500aa_d128_4l", |b| {
            let mut scratch = Pvvep07Scratch::new();
            b.iter(|| {
                let out =
                    run_pvvep08_struct3d_forward(black_box(&view), black_box(&input), &mut scratch)
                        .expect("s3d_v4 forward");
                black_box(out.h_i[0][0])
            });
        });
    }
    group.bench_function(format!("pvvep08_evo_v6_500aa_d160_4l_{tag}"), |b| {
        let mut scratch = Pvvep07Scratch::new();
        b.iter(|| {
            let out = run_pvvep08_evo_forward(black_box(&view), black_box(&input), &mut scratch)
                .expect("evo_v6 forward");
            black_box(out.h_i[0][0])
        });
    });
    group.bench_function(
        format!("pvvep08_500aa_full_d160_4l_{tag}_fuse_indel"),
        |b| {
            let mut scratch = Pvvep07Scratch::new();
            b.iter(|| {
                let fused =
                    infer_pvvep08(black_box(&view), black_box(&input), &fx.wt_aa, &mut scratch)
                        .expect("pvvep08 infer");
                let del = score_pvvep08_indel_edit_span_unified_mdi_nats(
                    &fused,
                    &fx.wt_aa,
                    (120, 123),
                    b"",
                );
                let ins = score_pvvep08_indel_edit_span_unified_mdi_nats(
                    &fused,
                    &fx.wt_aa,
                    (240, 240),
                    b"AG",
                );
                black_box(del + ins)
            });
        },
    );
}

fn bench_pvvep08_500aa(c: &mut Criterion) {
    let fx = Pvvep500BenchFixture::new(500);
    let mut group = c.benchmark_group("pvvep08_500aa");
    group.sample_size(10);
    group.throughput(Throughput::Elements(fx.seq_len as u64));
    bench_pvvep08_500aa_variant(&mut group, &fx, false, "pca4_off");
    bench_pvvep08_500aa_variant(&mut group, &fx, true, "pca4_on");
    group.finish();
}

criterion_group!(
    benches,
    bench_packed_and_simd,
    bench_search_and_alignment,
    bench_biophysics,
    bench_epistasis_contacts,
    bench_epistasis_batch,
    bench_pv3dcof2,
    bench_pvtopo_a1,
    bench_pvvep08_forward,
    bench_pvvep08_500aa,
    bench_pvs1_wire
);
criterion_main!(benches);
