#![expect(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "Criterion sorting benchmark harness uses expect on local Pfam and UniRef30 vault data"
)]

mod common;

use common::MeasurementTier;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_core::types::{LengthBucket, TaxId};
use pvault_query::dsl::{FilterClusterSortOrder, FilterExpr, FilterPageRequest, FilterSortOrder};
use pvault_query::service::{HomologClusterHitDto, HomologSortOrder};
use roaring::RoaringBitmap;
use std::hint::black_box;
use std::sync::OnceLock;

const BENCH_CLUSTER_SORT_ORDERS: &[FilterClusterSortOrder] = &[
    FilterClusterSortOrder::ClusterIdAsc,
    FilterClusterSortOrder::ClusterIdDesc,
    FilterClusterSortOrder::MatchedMembersDesc,
    FilterClusterSortOrder::MatchedMembersAsc,
    FilterClusterSortOrder::MembersDesc,
    FilterClusterSortOrder::MembersAsc,
    FilterClusterSortOrder::CentroidLenDesc,
    FilterClusterSortOrder::CentroidLenAsc,
];

const BENCH_SORT_ORDERS: &[FilterSortOrder] = &[
    FilterSortOrder::SeqIdAsc,
    FilterSortOrder::SeqLenDesc,
    FilterSortOrder::PctIdDesc,
    FilterSortOrder::GravyAsc,
    FilterSortOrder::PiAsc,
    FilterSortOrder::CysCountAsc,
    FilterSortOrder::MwDesc,
    FilterSortOrder::ClusterSizeDesc,
];

fn homolog_hits_1024_fixture() -> &'static Vec<HomologClusterHitDto> {
    static FIXTURE: OnceLock<Vec<HomologClusterHitDto>> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let mut rng = 0xD1B5_4A32_D192_ED03_u64;
        let mut next_u32 = || -> u32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng & 0xFFFF_FFFF) as u32
        };

        (0..1024_u32)
            .map(|i| {
                let r = next_u32();
                let score = 80 + (r % 900).cast_signed();
                let bit_score = (score as f32) * 0.45;
                let e_value = 10.0_f64.powf(-(f64::from(score) * 0.08));
                let pct_id = (30 + (r % 71)) as u8;
                let cov_t = (40 + ((r >> 8) % 61)) as u8;
                let members = 1 + ((r >> 16) % 5000);
                HomologClusterHitDto {
                    vault: None,
                    cluster_id: i,
                    family_name: None,
                    centroid_seq_id: i * 16,
                    centroid_accession: format!("UNIREF_{i:06}"),
                    centroid_description: String::new(),
                    centroid_tax_id: Some(9606),
                    centroid_taxon_label: None,
                    alignment_score: score,
                    bit_score,
                    e_value,
                    pct_id_to_query: pct_id,
                    pct_id_aligned: pct_id,
                    core_pct_id: pct_id,
                    cov_query: cov_t,
                    cov_target: cov_t,
                    query_span: pvault_core::types::ConstructSpan1::from_raw_1based(1, 200)
                        .expect("valid span"),
                    centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, 200)
                        .expect("valid span"),
                    centroid_len: 220,
                    aln_len: 200,
                    matches_1d: u16::from(pct_id) * 2,
                    mismatches_1d: 200 - u16::from(pct_id) * 2,
                    gap_opens: 0,
                    cigar: "200M".to_owned(),
                    member_count: members,
                    has_3d: i.is_multiple_of(4),
                    exact_member_match: false,
                    exact_member_seq_id: None,
                    exact_member_accession: None,
                    best_member_seq_id: None,
                    best_member_accession: None,
                    best_member_pct_id: None,
                }
            })
            .collect()
    })
}

struct SortBitmapFixtures {
    filtered_bm: RoaringBitmap,
    full_bm: RoaringBitmap,
}

/// Strictly single-threaded Tier-0 bitmap fixture (`INV-BENCH-THREAD-ISOLATION` & `INV-BENCH-LAZY-INIT`).
fn pfam_seed_sort_bitmaps() -> &'static SortBitmapFixtures {
    static FIXTURE: OnceLock<SortBitmapFixtures> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let reader = common::pfam_seed_reader();
        let meta = reader.metadata();
        let seed_mask = reader
            .pfam_tier_bitmap(pvault_core::types::PfamTier::Seed)
            .map(|arc| (*arc).clone());
        let human = TaxId::new(9606).expect("TaxId(9606)");
        let raw_filtered = meta
            .bitmap_for_tax(human)
            .unwrap_or_else(|| meta.bitmap_for_length_bucket(LengthBucket::ALL[0]).clone());
        let filtered_bm = seed_mask
            .as_ref()
            .map_or(raw_filtered.clone(), |m| &raw_filtered & m);
        let full_bm = seed_mask.unwrap_or_else(|| {
            let num_seqs = meta.num_seqs();
            let mut bm = RoaringBitmap::new();
            bm.insert_range(0..num_seqs);
            bm
        });
        SortBitmapFixtures {
            filtered_bm,
            full_bm,
        }
    })
}

/// Strictly single-threaded Tier-0 human subset bitmap on `uniref30_2302` (`INV-BENCH-THREAD-ISOLATION`).
fn uniref30_filtered_sort_bitmap() -> &'static RoaringBitmap {
    static FIXTURE: OnceLock<RoaringBitmap> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let reader = common::uniref30_reader();
        let meta = reader.metadata();
        let human = TaxId::new(9606).expect("TaxId(9606)");
        let human_bm = meta.bitmap_for_tax(human).unwrap_or_default();
        let len_bm = meta.bitmap_for_length_bucket(LengthBucket::ALL[1]);
        &human_bm & len_bm
    })
}

fn uniref30_full_sort_bitmap() -> &'static RoaringBitmap {
    static FIXTURE: OnceLock<RoaringBitmap> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let reader = common::uniref30_reader();
        let num_seqs = reader.metadata().num_seqs();
        let mut full_bm = RoaringBitmap::new();
        full_bm.insert_range(0..num_seqs);
        full_bm
    })
}

fn bench_sort_single_thread(c: &mut Criterion) {
    {
        let mut group = c.benchmark_group("homolog_sort_hits_1024");
        MeasurementTier::Micro.configure_group(&mut group, Some(Throughput::Elements(1024)));
        for &order in &[
            HomologSortOrder::ScoreDesc,
            HomologSortOrder::PctIdDesc,
            HomologSortOrder::CovQueryDesc,
            HomologSortOrder::MemberCountDesc,
            HomologSortOrder::CentroidLenAsc,
            HomologSortOrder::CentroidLenDesc,
        ] {
            group.bench_function(order.as_str(), |b| {
                let template = homolog_hits_1024_fixture();
                let mut scratch = template.clone();
                b.iter(|| {
                    scratch.clone_from_slice(template);
                    order.sort_clusters(black_box(&mut scratch));
                    black_box(scratch[0].cluster_id)
                });
            });
        }
        group.finish();
    }

    if common::pfam_seed_vault_path().exists() {
        let mut filt_group = c.benchmark_group("pfam_seed_filtered_sort_top50");
        MeasurementTier::Micro.configure_group(&mut filt_group, None);
        for &sort in BENCH_SORT_ORDERS {
            let page = FilterPageRequest::new_interactive(0, Some(50)).with_sort(sort);
            filt_group.bench_function(sort.as_str(), |b| {
                let fx = pfam_seed_sort_bitmaps();
                let svc = common::pfam_seed_service_plain();
                b.iter(|| {
                    let ids = svc
                        .select_sorted_page_raw_ids(black_box(&fx.filtered_bm), black_box(page))
                        .expect("pfam_seed filtered select_sorted_page_raw_ids");
                    black_box(ids.len())
                });
            });
        }
        filt_group.finish();

        let full_count = pfam_seed_sort_bitmaps().full_bm.len();
        let mut full_group = c.benchmark_group("pfam_seed_full_sort_top50");
        MeasurementTier::StandardVault
            .configure_group(&mut full_group, Some(Throughput::Elements(full_count)));
        for &sort in BENCH_SORT_ORDERS {
            let page = FilterPageRequest::new_interactive(0, Some(50)).with_sort(sort);
            full_group.bench_function(sort.as_str(), |b| {
                let fx = pfam_seed_sort_bitmaps();
                let svc = common::pfam_seed_service_plain();
                b.iter(|| {
                    let ids = svc
                        .select_sorted_page_raw_ids(black_box(&fx.full_bm), black_box(page))
                        .expect("pfam_seed full select_sorted_page_raw_ids");
                    black_box(ids.len())
                });
            });
        }
        full_group.finish();
        let mut c_group = c.benchmark_group("pfam_seed_cluster_sort_top50");
        MeasurementTier::StandardVault.configure_group(&mut c_group, None);
        for &csort in BENCH_CLUSTER_SORT_ORDERS {
            c_group.bench_function(csort.as_str(), |b| {
                let fx = pfam_seed_sort_bitmaps();
                let svc = common::pfam_seed_service_plain();
                b.iter(|| {
                    let recs = svc.materialize_filtered_cluster_page(
                        black_box(&fx.full_bm),
                        black_box(0),
                        black_box(50),
                        black_box(csort),
                    );
                    black_box(recs.len())
                });
            });
        }
        c_group.finish();

        let mut trunc_group = c.benchmark_group("pfam_seed_truncated_domain_sort_top50");
        MeasurementTier::Micro.configure_group(&mut trunc_group, None);
        let gravy_gt_0_expr = FilterExpr::parse("gravy > 0.0").expect("gravy > 0.0");
        let gravy_gt_0_bm = common::pfam_seed_service_plain()
            .evaluate_filter_expr(&gravy_gt_0_expr)
            .expect("eval gravy > 0.0");
        let gravy_asc_page =
            FilterPageRequest::new_interactive(0, Some(50)).with_sort(FilterSortOrder::GravyAsc);
        trunc_group.bench_function("gravy_gt_0_asc", |b| {
            let svc = common::pfam_seed_service_plain();
            b.iter(|| {
                let ids = svc
                    .select_sorted_page_raw_ids_with_expr(
                        black_box(&gravy_gt_0_bm),
                        black_box(gravy_asc_page),
                        Some(black_box(&gravy_gt_0_expr)),
                    )
                    .expect("pfam_seed truncated domain sort");
                black_box(ids.len())
            });
        });
        trunc_group.finish();
    }

    if common::uniref30_vault_path().exists() {
        let mut u30_filt_group = c.benchmark_group("uniref30_filtered_human_sort_top50");
        MeasurementTier::StandardVault.configure_group(&mut u30_filt_group, None);
        for &sort in BENCH_SORT_ORDERS {
            let page = FilterPageRequest::new_interactive(0, Some(50)).with_sort(sort);
            u30_filt_group.bench_function(sort.as_str(), |b| {
                let bm = uniref30_filtered_sort_bitmap();
                let svc = common::uniref30_service_plain();
                b.iter(|| {
                    let ids = svc
                        .select_sorted_page_raw_ids(black_box(bm), black_box(page))
                        .expect("uniref30 filtered select_sorted_page_raw_ids");
                    black_box(ids.len())
                });
            });
        }
        u30_filt_group.finish();

        let mut u30_clust_group = c.benchmark_group("uniref30_filtered_cluster_sort_top50");
        MeasurementTier::StandardVault.configure_group(&mut u30_clust_group, None);
        for &csort in BENCH_CLUSTER_SORT_ORDERS {
            u30_clust_group.bench_function(csort.as_str(), |b| {
                let bm = uniref30_filtered_sort_bitmap();
                let svc = common::uniref30_service_plain();
                b.iter(|| {
                    let recs = svc.materialize_filtered_cluster_page(
                        black_box(bm),
                        black_box(0),
                        black_box(50),
                        black_box(csort),
                    );
                    black_box(recs.len())
                });
            });
        }
        u30_clust_group.finish();
    }
}

fn bench_sort_multi_thread(c: &mut Criterion) {
    if common::pfam_seed_vault_path().exists() {
        let mut mat_group = c.benchmark_group("pfam_seed_materialize_sorted_page50");
        MeasurementTier::StandardVault.configure_group(&mut mat_group, None);
        for &sort in &[
            FilterSortOrder::SeqIdAsc,
            FilterSortOrder::GravyAsc,
            FilterSortOrder::MwDesc,
            FilterSortOrder::ClusterSizeDesc,
        ] {
            let page = FilterPageRequest::new_interactive(0, Some(50)).with_sort(sort);
            mat_group.bench_function(sort.as_str(), |b| {
                common::ensure_rayon_pool();
                let fx = pfam_seed_sort_bitmaps();
                let svc = common::pfam_seed_service_plain();
                b.iter(|| {
                    let recs = svc
                        .materialize_filter_page(black_box(&fx.filtered_bm), black_box(page))
                        .expect("pfam_seed materialize_filter_page");
                    black_box(recs.len())
                });
            });
        }
        mat_group.finish();
    }

    if common::uniref30_vault_path().exists() {
        let u30_count = u64::from(common::uniref30_reader().metadata().num_seqs());
        let mut u30_full_group = c.benchmark_group("uniref30_full_sort_top50");
        MeasurementTier::LargeCorpus
            .configure_group(&mut u30_full_group, Some(Throughput::Elements(u30_count)));
        for &sort in &[
            FilterSortOrder::SeqIdAsc,
            FilterSortOrder::SeqLenDesc,
            FilterSortOrder::PctIdDesc,
            FilterSortOrder::GravyAsc,
            FilterSortOrder::CysCountAsc,
            FilterSortOrder::ClusterSizeDesc,
        ] {
            let page = FilterPageRequest::new_interactive(0, Some(50)).with_sort(sort);
            u30_full_group.bench_function(sort.as_str(), |b| {
                common::ensure_rayon_pool();
                let full_bm = uniref30_full_sort_bitmap();
                let svc = common::uniref30_service_plain();
                b.iter(|| {
                    let ids = svc
                        .select_sorted_page_raw_ids(black_box(full_bm), black_box(page))
                        .expect("uniref30 full select_sorted_page_raw_ids");
                    black_box(ids.len())
                });
            });
        }
        u30_full_group.finish();

        let mut u30_trunc_group = c.benchmark_group("uniref30_truncated_domain_sort_top50");
        MeasurementTier::StandardVault.configure_group(&mut u30_trunc_group, None);
        let u30_gravy_expr = FilterExpr::parse("gravy > 0.0").expect("gravy > 0.0");
        let u30_gravy_bm = common::uniref30_service_plain()
            .evaluate_filter_expr(&u30_gravy_expr)
            .expect("uniref30 eval gravy > 0.0");
        let gravy_asc_page =
            FilterPageRequest::new_interactive(0, Some(50)).with_sort(FilterSortOrder::GravyAsc);
        u30_trunc_group.bench_function("gravy_gt_0_asc", |b| {
            let svc = common::uniref30_service_plain();
            b.iter(|| {
                let ids = svc
                    .select_sorted_page_raw_ids_with_expr(
                        black_box(&u30_gravy_bm),
                        black_box(gravy_asc_page),
                        Some(black_box(&u30_gravy_expr)),
                    )
                    .expect("uniref30 truncated domain sort");
                black_box(ids.len())
            });
        });
        u30_trunc_group.finish();
    }
}

criterion_group!(benches, bench_sort_single_thread, bench_sort_multi_thread);
criterion_main!(benches);
